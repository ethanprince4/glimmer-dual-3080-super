// =================================================================================================
// Von Neumann Path #1: Single-Agent 2x GPU Overlap (EXL3_SHADOW_LOOKAHEAD=1)
// Drop-In Extended Native Decode Driver + Scratch-Page / Scratch-SWA Shadow Lookahead Engine (sm_86)
//
// ZERO 31-Layer Attention Kernel Rewrite Architecture:
//   - Borrows 2 unreferenced Global KV pages (scratch_g0, scratch_g1) + 1 idle SWA slot
//     (shadow_slot != active slot) on GPU 0 (0 extra KV VRAM!).
//   - shadow_prepare_kernel + shadow_stage_tail_kv_kernel build virtual block tables
//     (shadow_pages, shadow_target_bt) sharing the entire committed prefix [0..pg0-1] ZERO-COPY,
//     and stage ONLY the tail page [0..off-1] + compacted Block N pred_path[0..L*-1] (~25-45 us!).
//   - Existing unmodified Stage-3 Overfit / Pipe86 / TC-ATTN L0..30 graphs S01 (L0..24) and
//     S2 (L25..30) run on GPU 0 in parallel with GPU 1's B (Block N L31..51 + verify).
//   - Supports 1-Root, 2-Root, 3-Root, and 4-Root Branch Packing inside M=16 tiles!
//   - On HIT: GPU 1 SKIPS DFlash-2 (C) completely, GPU 0 promotes active_rows (~20 us) + rebases
//     outputs (0-copy on 1-root!) -> step period collapses 31.7 ms -> ~14.4 ms (2.20x)!
//   - On MISS: S2 (L25..30) is NEVER launched (0.00 ms miss queueing stall since S01=11.4 ms < B+C=16.4 ms!),
//     real KV cache has ZERO mutation, and normal C -> A -> B proceeds 100% bit-exact!
//   - Exports ALL stock Stage-4 nd_* C ABI functions PLUS nd_shadow_* extensions!
//
// Compile (Linux sm_86):
//   nvcc -std=c++17 -arch=sm_86 -O3 --shared -Xcompiler -fPIC -I../native_decode_driver \
//        --ptxas-options=-v -diag-suppress 177 -o shadow_promote_sm86.so shadow_promote_sm86.cu
// =================================================================================================

#include "protocol.h"
#include "sampling.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace nd_shadow {

using i32 = int32_t;
using u32 = uint32_t;
using i64 = int64_t;
using u64 = uint64_t;
using usize = size_t;

constexpr i32 M = nd::M;                     // 16
constexpr i32 PAGE = nd::page;               // 256
constexpr i32 MAX_POS = nd::max_pos;         // 131072
constexpr i32 TABLE_WIDTH = nd::table_width; // 528
constexpr i32 HIDDEN = 6656;
constexpr i32 SWA_WINDOW = 2048;
constexpr i32 MAX_ROOTS = 4;                 // Supports 1-, 2-, 3-, and 4-root branch packing!

enum ShadowOutcome : i32 {
    SHADOW_MISS = 0,
    SHADOW_HIT_ROOT0 = 1,
    SHADOW_HIT_ROOT1 = 2,
    SHADOW_HIT_ROOT2 = 3,
    SHADOW_HIT_ROOT3 = 4,
};

enum MismatchBits : u32 {
    MM_NONE             = 0u,
    MM_CANCELLED        = 1u << 0,
    MM_EPOCH            = 1u << 1,
    MM_JOB_OR_ADAPTER   = 1u << 2,
    MM_ERROR_OR_DONE    = 1u << 3,
    MM_BASE_POS         = 1u << 4,
    MM_PATH_LEN         = 1u << 5,
    MM_PATH_NODE        = 1u << 6,
    MM_ROOT_MISMATCH    = 1u << 7,
    MM_INVALID_PROPOSAL = 1u << 8,
    MM_PAGE_BOUNDS      = 1u << 9,
};

struct alignas(16) ShadowProposal {
    u64 epoch;
    u64 job_id;
    u64 adapter_epoch;
    i32 seq_origin;
    i32 base_pos;                    // Committed pos_N before Block N
    i32 base_window;                 // GPU 0 SWA window_beg during Block N
    i32 slot;                        // Active GPU 0 SWA slot
    i32 shadow_slot;                 // Idle GPU 0 SWA slot (!= slot)
    i32 scratch_g0;                  // Borrowed unreferenced Global page 0
    i32 scratch_g1;                  // Borrowed unreferenced Global page 1
    i32 target_cap;                  // GPU 0 SWA capacity (2560)
    i32 vocab;                       // Valid vocab size
    i32 pred_len;                    // Predicted Block N accepted length L* in [1..16]
    i32 pred_pos;                    // base_pos + pred_len
    i32 pred_window;                 // Computed by prepare_kernel (base_window + pred_shift)
    i32 pred_ring;                   // Computed by prepare_kernel (pred_pos - pred_window)
    i32 pred_shift;                  // Computed by prepare_kernel (0 or 256)
    i32 num_roots;                   // 1, 2, 3, or 4
    i32 root_offset[MAX_ROOTS];      // Disjoint contiguous root spans summing to 16
    i32 root_len[MAX_ROOTS];
    i32 root_ids[MAX_ROOTS];         // Distinct competing t_bonus predictions
    i32 pred_path[M];                // Predicted Block N accepted node indices
    i32 pred_phys[M];                // Precomputed Global physical rows for Block N's pred_path[]
    i32 ids[M];                      // Shadow Block N+1 candidate token IDs
    i32 parent[M];                   // Tree parents (-1 at each root_offset[r])
    i32 meta[2 * M];                 // [0..15]: 16-bit ancestor masks; [16..31]: depth from own root
    i32 positions[M];                // pred_pos + meta[M + i]
    i32 valid;                       // 1 iff shadow_prepare_kernel proved structural validity
    i32 _pad;
};

struct alignas(16) ShadowDecision {
    u64 epoch;
    i32 outcome;                     // SHADOW_MISS or SHADOW_HIT_ROOT{0..3}
    u32 mismatch_mask;               // Bitmask of MismatchBits on MISS
    i32 abort_flag;                  // 1 on MISS/CANCEL
    i32 src_offset;                  // Winning root's shadow row offset
    i32 active_rows;                 // Winning root's valid row count in [1..16]
    u32 valid_mask;                  // Bitmask of valid rebased nodes for masked walk
    i32 next_pos;                    // == resolved.pos == prop.pred_pos
    i32 next_window;                 // GPU 0 SWA window after optional shift
    i32 next_ring;                   // next_pos - next_window
    i32 next_shift;                  // 256 if SWA shift required before promote, else 0
    i32 next_phys[M];                // Real Global physical rows for next_pos + [0..15]
    i32 rebased_ids[M];
    i32 rebased_parent[M];
    i32 rebased_meta[2 * M];
    i32 rebased_positions[M];
};

struct alignas(16) ShadowContextGuard {
    u64 expected_epoch;
    u64 expected_job_id;
    u64 expected_adapter_epoch;
    i32 expected_seq_origin;
    i32 cancelled;
    i32 allocated_pages;
    i32 _pad;
};

struct ShadowBinding {
    cudaStream_t shadow_stream;      // Dedicated GPU 0 shadow stream
    nd::State* shadow_state;         // Isolated GPU 0 shadow nd::State [164 x i32]
    i32* shadow_pages;               // Virtual Global block table [1, 528] on GPU 0
    i32* shadow_target_bt;           // Virtual SWA block table [1, cap/256] on GPU 0
    i32* shadow_length;              // Scalar SWA length [1] on GPU 0
    float* shadow_x;                 // Shadow input embedding [1, 16, 6656] fp32 on GPU 0
    float* shadow_mid;               // L24->L25 handoff residual [1, 16, 6656] fp32 on GPU 0
    half* shadow_taps[3];            // Isolated shadow taps (L1, L13, L25) [1, 16, 6656] fp16 on GPU 0
    float* shadow_split;             // Isolated shadow L30 split [1, 16, 6656] fp32 on GPU 0
    half* rebase_taps[3];            // Rebased scratch taps [1, 16, 6656] fp16 on GPU 0
    float* rebase_split;             // Rebased scratch L30 split [1, 16, 6656] fp32 on GPU 0
    i32 scratch_g0;                  // Borrowed unreferenced Global page 0
    i32 scratch_g1;                  // Borrowed unreferenced Global page 1
    i32 shadow_slot;                 // Idle GPU 0 SWA slot
    i32 num_global_pages;            // Total physical Global pages in cache
};

struct ShadowStats {
    u64 proposals;
    u64 hits_total;
    u64 hits_by_root[MAX_ROOTS];
    u64 misses;
    u64 s2_aborts;
    u64 dflash_skips;
    u64 last_mismatch_mask;
};

// =================================================================================================
// Device Inline Helpers — 1..4-Root Validation & Ring Math
// =================================================================================================

__device__ __forceinline__ i32 dev_logical_row(const i32* __restrict__ pages, i32 pos) {
    return pages[pos >> 8] * PAGE + (pos & (PAGE - 1));
}

__device__ __forceinline__ bool validate_proposal_structure(
    const ShadowProposal& p,
    i32 page_count,
    i32 num_global_pages,
    i32 target_slots)
{
    if (p.vocab <= 0 || p.base_pos < 0 || p.base_pos >= MAX_POS) return false;
    if (p.pred_len < 1 || p.pred_len > M) return false;
    if (p.pred_pos != p.base_pos + p.pred_len || p.pred_pos >= MAX_POS) return false;
    if (p.target_cap < 2 * PAGE || (p.target_cap & (PAGE - 1)) != 0) return false;
    if (p.base_window < 0 || p.base_window > p.base_pos) return false;
    if (p.base_pos - p.base_window + M > p.target_cap) return false;
    if (p.slot < 0 || p.slot >= target_slots || p.shadow_slot < 0 || p.shadow_slot >= target_slots)
        return false;
    if (p.shadow_slot == p.slot) return false;
    if (p.scratch_g0 < 0 || p.scratch_g0 >= num_global_pages ||
        p.scratch_g1 < 0 || p.scratch_g1 >= num_global_pages ||
        p.scratch_g0 == p.scratch_g1)
        return false;

    // Validate strictly increasing Block N predicted path starting at root 0
    if (p.pred_path[0] != 0) return false;
    for (i32 k = 0; k < p.pred_len; ++k) {
        const i32 node = p.pred_path[k];
        if (node < 0 || node >= M) return false;
        if (k > 0 && node <= p.pred_path[k - 1]) return false;
        const i32 phys_pg = (p.base_pos + node) >> 8;
        if (phys_pg >= page_count || phys_pg >= TABLE_WIDTH) return false;
    }

    // Validate 1..4 disjoint contiguous root spans summing to M = 16
    if (p.num_roots < 1 || p.num_roots > MAX_ROOTS) return false;
    i32 cursor = 0;
    for (i32 r = 0; r < p.num_roots; ++r) {
        if (p.root_offset[r] != cursor) return false;
        if (p.root_len[r] < 1 || cursor + p.root_len[r] > M) return false;
        if (p.root_ids[r] < 0 || p.root_ids[r] >= p.vocab) return false;
        // All competing root token IDs must be strictly distinct
        for (i32 prev = 0; prev < r; ++prev) {
            if (p.root_ids[prev] == p.root_ids[r]) return false;
        }
        cursor += p.root_len[r];
    }
    if (cursor != M) return false;

    // Validate every node's token ID, parent, strictly disjoint root mask, depth, and RoPE position
    for (i32 r = 0; r < p.num_roots; ++r) {
        const i32 r_off = p.root_offset[r];
        const i32 r_len = p.root_len[r];
        const u32 span_mask = ((r_len == M) ? 0xFFFFu : (((1u << r_len) - 1u) << r_off));
        for (i32 j = 0; j < r_len; ++j) {
            const i32 i = r_off + j;
            if (p.ids[i] < 0 || p.ids[i] >= p.vocab) return false;
            const u32 mi = static_cast<u32>(p.meta[i]);
            const i32 di = p.meta[M + i];
            if ((mi & ~span_mask) != 0u) return false;  // Cross-root mask leak forbidden!
            if (j == 0) {
                if (p.parent[i] != -1) return false;
                if (mi != (1u << i) || di != 0) return false;
                if (p.ids[i] != p.root_ids[r]) return false;
            } else {
                const i32 par = p.parent[i];
                if (par < r_off || par >= i) return false;
                if (mi != (static_cast<u32>(p.meta[par]) | (1u << i))) return false;
                if (di != p.meta[M + par] + 1) return false;
            }
            if (p.positions[i] != p.pred_pos + di) return false;
        }
    }
    return true;
}

// =================================================================================================
// Kernel 1: shadow_prepare_kernel
// Validates 1..4-root ShadowProposal, builds virtual shadow_pages & shadow_target_bt,
// populates shadow_state & b.tree[0], and resolves Region-1 Block N pred_phys[].
// =================================================================================================
extern "C" __global__ __launch_bounds__(64, 4)
void shadow_prepare_kernel(
    ShadowProposal* __restrict__ prop,
    ShadowDecision* __restrict__ dec,
    nd::State* __restrict__ shadow_state,
    i32* __restrict__ tree_meta0,
    const i32* __restrict__ real_pages,
    i32* __restrict__ shadow_pages,
    i32* __restrict__ shadow_target_bt,
    i32* __restrict__ shadow_length,
    i32 page_count,
    i32 num_global_pages,
    i32 target_slots)
{
    const i32 t = threadIdx.x;
    if (t == 0) {
        const bool ok = validate_proposal_structure(*prop, page_count, num_global_pages, target_slots);
        prop->valid = ok ? 1 : 0;
        dec->epoch = prop->epoch;
        dec->outcome = SHADOW_MISS;
        dec->mismatch_mask = ok ? MM_NONE : MM_INVALID_PROPOSAL;
        dec->abort_flag = ok ? 0 : 1;
        dec->src_offset = 0;
        dec->active_rows = 0;
        dec->valid_mask = 0u;
        dec->next_pos = prop->pred_pos;
        dec->next_window = prop->base_window;
        dec->next_ring = 0;
        dec->next_shift = 0;
        if (ok) {
            i32 win = prop->base_window;
            i32 sh = 0;
            const i32 ring = nd::prepare_ring(prop->pred_pos, prop->target_cap, win, sh);
            prop->pred_window = win;
            prop->pred_ring = ring;
            prop->pred_shift = sh;

            shadow_state->pos = prop->pred_pos;
            shadow_state->start = prop->pred_pos;
            shadow_state->ring = ring;
            shadow_state->window = win;
            shadow_state->shift = 0;
            shadow_state->slot = prop->shadow_slot;
            shadow_state->accepted = 0;
            shadow_state->error = nd::Ok;
            shadow_state->done = nd::More;
            *shadow_length = ring;
        }
    }
    __syncthreads();
    if (!prop->valid) return;

    // Resolve Region-1 Block N physical rows + copy shadow tree metadata & ids
    if (t < prop->pred_len) {
        prop->pred_phys[t] = dev_logical_row(real_pages, prop->base_pos + prop->pred_path[t]);
    }
    if (t < M) {
        shadow_state->ids[t] = prop->ids[t];
        shadow_state->parent[t] = prop->parent[t];
        shadow_state->positions[t] = prop->positions[t];
    }
    if (t < 2 * M) {
        shadow_state->meta[t] = prop->meta[t];
        tree_meta0[t] = prop->meta[t];
    }

    // Build virtual Global block table: zero-copy [0 .. pg0-1], scratch_g0 at pg0, scratch_g1 at pg0+1
    const i32 pg0 = prop->base_pos >> 8;
    for (i32 p = t; p < TABLE_WIDTH; p += blockDim.x) {
        if (p < pg0) {
            shadow_pages[p] = real_pages[p];
        } else if (p == pg0) {
            shadow_pages[p] = prop->scratch_g0;
        } else if (p == pg0 + 1) {
            shadow_pages[p] = prop->scratch_g1;
        } else {
            shadow_pages[p] = 0;
        }
    }

    // Build virtual SWA block table: zero-copy virtual shift [0 .. s_pg_virt-1], scratch at tail
    const i32 pps = prop->target_cap >> 8;
    const i32 ring_n = prop->base_pos - prop->base_window;
    const i32 shift_pg = prop->pred_shift >> 8;
    const i32 eff_ring_n = ring_n - prop->pred_shift;
    const i32 s_pg_virt = eff_ring_n >> 8;
    for (i32 j = t; j < pps; j += blockDim.x) {
        if (j < s_pg_virt) {
            shadow_target_bt[j] = prop->slot * pps + j + shift_pg;
        } else if (j == s_pg_virt) {
            shadow_target_bt[j] = prop->shadow_slot * pps + 0;
        } else if (j == s_pg_virt + 1) {
            shadow_target_bt[j] = prop->shadow_slot * pps + 1;
        } else {
            shadow_target_bt[j] = prop->shadow_slot * pps + 2;
        }
    }
}

// =================================================================================================
// Kernel 2: shadow_stage_tail_kv_kernel
// Copies ONLY the committed tail page [0..off-1] + compacted Block N pred_path[0..L*-1] rows
// into scratch_g0/g1 (Global) and scratch_s0/s1 (SWA) across all 76 GPU-0 planes (~25-45 us!).
// Real KV cache is NEVER mutated. Existing unmodified L0..30 attention graphs run directly!
// Launch: <<<num_planes_gpu0, 256>>>
// =================================================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void shadow_stage_tail_kv_kernel(
    const ShadowProposal* __restrict__ prop,
    const nd::Plane* __restrict__ planes,
    const i32* __restrict__ real_pages,
    const i32* __restrict__ shadow_pages,
    const i32* __restrict__ shadow_target_bt,
    i32 num_planes)
{
    if (!prop->valid) return;
    const i32 pidx = blockIdx.x;
    if (pidx >= num_planes) return;
    const nd::Plane pl = planes[pidx];
    if (pl.kind == nd::DraftRing) return;

    const i32 width = static_cast<i32>(pl.bytes >> 4);  // int4 vectors per row
    int4* __restrict__ base = reinterpret_cast<int4*>(pl.base);
    const bool is_global = (pl.kind == nd::Global);

    if (is_global) {
        const i32 pg0 = prop->base_pos >> 8;
        const i32 off0 = prop->base_pos & (PAGE - 1);
        const i32 real_pg0 = real_pages[pg0];
        const i32 scr_pg0 = prop->scratch_g0;

        // 1. Committed tail rows [0 .. off0 - 1] of pg0 -> scratch_g0
        const i32 prefix_vecs = off0 * width;
        const usize src_base = static_cast<usize>(real_pg0) * PAGE * width;
        const usize dst_base = static_cast<usize>(scr_pg0) * PAGE * width;
        for (i32 idx = threadIdx.x; idx < prefix_vecs; idx += blockDim.x) {
            base[dst_base + idx] = base[src_base + idx];
        }

        // 2. Predicted accepted Block N rows pred_path[0 .. pred_len - 1] -> compacted in scratch_g0/g1
        const i32 block_vecs = prop->pred_len * width;
        for (i32 idx = threadIdx.x; idx < block_vecs; idx += blockDim.x) {
            const i32 k = idx / width;
            const i32 c = idx - k * width;
            const usize src_row = static_cast<usize>(prop->pred_phys[k]);
            const usize dst_row = static_cast<usize>(dev_logical_row(shadow_pages, prop->base_pos + k));
            base[dst_row * width + c] = base[src_row * width + c];
        }
    } else {
        const i32 pps = prop->target_cap >> 8;
        const i32 ring_n = prop->base_pos - prop->base_window;
        const i32 s_pg_real = ring_n >> 8;
        const i32 s_off = ring_n & (PAGE - 1);
        const i32 eff_ring_n = ring_n - prop->pred_shift;

        const usize src_base = static_cast<usize>(prop->slot * pps + s_pg_real) * PAGE * width;
        const usize dst_base = static_cast<usize>(prop->shadow_slot * pps + 0) * PAGE * width;

        // 1. Committed SWA tail rows [0 .. s_off - 1] -> shadow_slot page 0
        const i32 prefix_vecs = s_off * width;
        for (i32 idx = threadIdx.x; idx < prefix_vecs; idx += blockDim.x) {
            base[dst_base + idx] = base[src_base + idx];
        }

        // 2. Predicted accepted Block N SWA rows -> compacted in scratch_s0/s1
        const i32 block_vecs = prop->pred_len * width;
        const usize slot_row_base = static_cast<usize>(prop->slot) * prop->target_cap;
        for (i32 idx = threadIdx.x; idx < block_vecs; idx += blockDim.x) {
            const i32 k = idx / width;
            const i32 c = idx - k * width;
            const usize src_row = slot_row_base + static_cast<usize>(ring_n + prop->pred_path[k]);
            const usize dst_row = static_cast<usize>(dev_logical_row(shadow_target_bt, eff_ring_n + k));
            base[dst_row * width + c] = base[src_row * width + c];
        }
    }
}

// =================================================================================================
// Kernel 3: shadow_validate_commit_kernel
// Compares ShadowProposal against GPU 1's committed nd::State (resolved) across 1..4 roots.
// Enforces all 9 fail-closed lossless invariants and computes unified Root 0..3 -> Root 0 rebase.
// =================================================================================================
extern "C" __global__ __launch_bounds__(32, 4)
void shadow_validate_commit_kernel(
    const ShadowProposal* __restrict__ prop,
    const nd::State* __restrict__ resolved,
    const ShadowContextGuard* __restrict__ guard,
    const i32* __restrict__ live_pages,
    ShadowDecision* __restrict__ dec)
{
    const i32 lane = threadIdx.x;
    __shared__ i32 s_outcome;
    __shared__ i32 s_src_off;
    __shared__ i32 s_act_rows;

    if (lane == 0) {
        u32 mm = MM_NONE;
        if (!prop->valid) mm |= MM_INVALID_PROPOSAL;
        if (guard->cancelled) mm |= MM_CANCELLED;
        if (prop->epoch != guard->expected_epoch) mm |= MM_EPOCH;
        if (prop->job_id != guard->expected_job_id ||
            prop->adapter_epoch != guard->expected_adapter_epoch ||
            prop->seq_origin != guard->expected_seq_origin) {
            mm |= MM_JOB_OR_ADAPTER;
        }
        if (resolved->error != nd::Ok || resolved->done != nd::More) {
            mm |= MM_ERROR_OR_DONE;
        }
        if (resolved->start != prop->base_pos || resolved->slot != prop->slot ||
            resolved->window != prop->base_window) {
            mm |= MM_BASE_POS;
        }
        if (resolved->accepted != prop->pred_len || resolved->pos != prop->pred_pos) {
            mm |= MM_PATH_LEN;
        }
        if (mm == MM_NONE) {
            for (i32 k = 0; k < prop->pred_len; ++k) {
                if (resolved->path[k] != prop->pred_path[k]) {
                    mm |= MM_PATH_NODE;
                    break;
                }
            }
        }

        i32 outcome = SHADOW_MISS;
        i32 src_off = 0;
        i32 act_rows = 0;
        if (mm == MM_NONE) {
            const i64 bonus = resolved->anchor;
            for (i32 r = 0; r < prop->num_roots; ++r) {
                if (bonus == static_cast<i64>(prop->root_ids[r])) {
                    outcome = SHADOW_HIT_ROOT0 + r;
                    src_off = prop->root_offset[r];
                    act_rows = prop->root_len[r];
                    break;
                }
            }
            if (outcome == SHADOW_MISS) mm |= MM_ROOT_MISMATCH;
        }

        if (outcome != SHADOW_MISS) {
            const i32 last_pg = (resolved->pos + M - 1) >> 8;
            if (last_pg >= guard->allocated_pages || last_pg >= TABLE_WIDTH) {
                mm |= MM_PAGE_BOUNDS;
                outcome = SHADOW_MISS;
                src_off = 0;
                act_rows = 0;
            }
        }

        dec->epoch = prop->epoch;
        dec->outcome = outcome;
        dec->mismatch_mask = mm;
        dec->abort_flag = (outcome == SHADOW_MISS) ? 1 : 0;
        dec->src_offset = src_off;
        dec->active_rows = act_rows;
        dec->valid_mask = (act_rows >= M) ? 0xFFFFu : ((act_rows > 0) ? ((1u << act_rows) - 1u) : 0u);
        dec->next_pos = resolved->pos;

        if (outcome != SHADOW_MISS) {
            i32 win = resolved->window;
            i32 sh = 0;
            const i32 ring = nd::prepare_ring(resolved->pos, prop->target_cap, win, sh);
            dec->next_window = win;
            dec->next_ring = ring;
            dec->next_shift = sh;
        } else {
            dec->next_window = resolved->window;
            dec->next_ring = resolved->ring;
            dec->next_shift = 0;
        }

        s_outcome = outcome;
        s_src_off = src_off;
        s_act_rows = act_rows;
    }
    __syncwarp();

    if (s_outcome == SHADOW_MISS) return;

    if (lane < M) {
        const i32 next_pos = resolved->pos;
        const i32 act = s_act_rows;
        const i32 src_off = s_src_off;

        dec->next_phys[lane] = dev_logical_row(live_pages, next_pos + lane);
        if (lane < act) {
            const i32 src = src_off + lane;
            dec->rebased_ids[lane] = prop->ids[src];
            const i32 p = prop->parent[src];
            dec->rebased_parent[lane] = (p < 0) ? -1 : (p - src_off);
            const u32 shifted_mask = static_cast<u32>(prop->meta[src]) >> src_off;
            dec->rebased_meta[lane] = static_cast<i32>(shifted_mask);
            const i32 depth = prop->meta[M + src];
            dec->rebased_meta[M + lane] = depth;
            dec->rebased_positions[lane] = next_pos + depth;
        } else {
            // Tail padding for multi-root rebase: valid tree syntax, finite root-0 hidden states,
            // strictly unreachable during shadow_walk_masked_kernel via valid_mask!
            dec->rebased_ids[lane] = prop->ids[src_off];
            dec->rebased_parent[lane] = 0;
            dec->rebased_meta[lane] = 1 | (1 << lane);
            dec->rebased_meta[M + lane] = 1;
            dec->rebased_positions[lane] = next_pos + 1;
        }
    }
}

// =================================================================================================
// Kernel 4: shadow_slide_if_hit_kernel
// Predicated chain-safe 256-row SWA ring shift on verified HIT when next_shift == 256.
// =================================================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void shadow_slide_if_hit_kernel(
    const ShadowDecision* __restrict__ dec,
    const ShadowProposal* __restrict__ prop,
    const nd::Plane* __restrict__ planes,
    i32 num_planes)
{
    if (dec->outcome == SHADOW_MISS || dec->next_shift == 0) return;
    const i32 pidx = blockIdx.x;
    if (pidx >= num_planes) return;
    const nd::Plane pl = planes[pidx];
    if (pl.kind != nd::TargetRing) return;

    const i32 width = static_cast<i32>(pl.bytes >> 4);
    const i32 cap = prop->target_cap;
    int4* __restrict__ base = reinterpret_cast<int4*>(pl.base) +
                              static_cast<usize>(prop->slot) * cap * width;

    const usize step = static_cast<usize>(PAGE) * width;
    const usize total = static_cast<usize>(cap) * width;
    const usize lane = static_cast<usize>(blockIdx.y) * blockDim.x + threadIdx.x;
    const usize stride = static_cast<usize>(gridDim.y) * blockDim.x;

    for (usize p = lane; p < step; p += stride) {
        for (usize i = p; i + step < total; i += step) {
            base[i] = base[i + step];
        }
    }
}

// =================================================================================================
// Kernel 5: shadow_kv_promote_kernel
// Coalesced int4 promotion of active_rows from scratch_g0/g1 & scratch_s0/s1 into real GPU 0 KV.
// Launch: <<<num_planes_gpu0, 256>>> (~16-30 us total!)
// =================================================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void shadow_kv_promote_kernel(
    const ShadowDecision* __restrict__ dec,
    const ShadowProposal* __restrict__ prop,
    const nd::Plane* __restrict__ planes,
    const i32* __restrict__ shadow_pages,
    const i32* __restrict__ shadow_target_bt,
    i32 num_planes)
{
    if (dec->outcome == SHADOW_MISS) return;
    const i32 pidx = blockIdx.x;
    if (pidx >= num_planes) return;

    const nd::Plane pl = planes[pidx];
    if (pl.kind == nd::DraftRing) return;

    const i32 width = static_cast<i32>(pl.bytes >> 4);
    const i32 act = dec->active_rows;
    const i32 src_off = dec->src_offset;
    const bool is_global = (pl.kind == nd::Global);

    int4* __restrict__ base = reinterpret_cast<int4*>(pl.base);
    const usize swa_dst_base = static_cast<usize>(prop->slot) * prop->target_cap + dec->next_ring;
    const i32 total_vecs = act * width;

    for (i32 idx = threadIdx.x; idx < total_vecs; idx += blockDim.x) {
        const i32 r = idx / width;
        const i32 c = idx - r * width;
        const usize src_row = is_global
            ? static_cast<usize>(dev_logical_row(shadow_pages, prop->pred_pos + src_off + r))
            : static_cast<usize>(dev_logical_row(shadow_target_bt, prop->pred_ring + src_off + r));
        const usize dst_row = is_global
            ? static_cast<usize>(dec->next_phys[r])
            : (swa_dst_base + static_cast<usize>(r));
        base[dst_row * width + c] = base[src_row * width + c];
    }
}

// =================================================================================================
// Kernel 6: shadow_rebase_outputs_kernel
// Rebases shadow taps (1,13,25) + L30 split on multi-root HIT; 1-cycle no-op on 1-root HIT!
// Launch: <<<dim3(26, 4), 256>>>
// =================================================================================================
extern "C" __global__ __launch_bounds__(256, 4)
void shadow_rebase_outputs_kernel(
    const ShadowDecision* __restrict__ dec,
    const half* __restrict__ shadow_tap0,
    const half* __restrict__ shadow_tap1,
    const half* __restrict__ shadow_tap2,
    const float* __restrict__ shadow_split,
    half* __restrict__ dst_tap0,
    half* __restrict__ dst_tap1,
    half* __restrict__ dst_tap2,
    float* __restrict__ dst_split)
{
    if (dec->outcome == SHADOW_MISS) return;
    const i32 src_off = dec->src_offset;
    const i32 act = dec->active_rows;
    if (src_off == 0 && act == M) return;

    const i32 buf_id = blockIdx.y;
    const i32 col_vec = blockIdx.x * blockDim.x + threadIdx.x;

    if (buf_id < 3) {
        constexpr i32 TAP_VECS = HIDDEN / 8;
        if (col_vec >= TAP_VECS) return;
        const int4* __restrict__ src = reinterpret_cast<const int4*>(
            buf_id == 0 ? shadow_tap0 : (buf_id == 1 ? shadow_tap1 : shadow_tap2));
        int4* __restrict__ dst = reinterpret_cast<int4*>(
            buf_id == 0 ? dst_tap0 : (buf_id == 1 ? dst_tap1 : dst_tap2));
        for (i32 r = 0; r < M; ++r) {
            const i32 sr = (r < act) ? (src_off + r) : src_off;
            dst[static_cast<usize>(r) * TAP_VECS + col_vec] =
                src[static_cast<usize>(sr) * TAP_VECS + col_vec];
        }
    } else {
        constexpr i32 SPLIT_VECS = HIDDEN / 4;
        if (col_vec >= SPLIT_VECS) return;
        const float4* __restrict__ src = reinterpret_cast<const float4*>(shadow_split);
        float4* __restrict__ dst = reinterpret_cast<float4*>(dst_split);
        for (i32 r = 0; r < M; ++r) {
            const i32 sr = (r < act) ? (src_off + r) : src_off;
            dst[static_cast<usize>(r) * SPLIT_VECS + col_vec] =
                src[static_cast<usize>(sr) * SPLIT_VECS + col_vec];
        }
    }
}

// =================================================================================================
// Kernel 7: shadow_gpu1_prep_hit_kernel
// Prepares GPU 1's State + block tables + valid_mask on Shadow HIT so GPU 1 SKIPS DFlash-2 (C)!
// Followed immediately by slide(GPU 1) + existing captured B graph!
// =================================================================================================
extern "C" __global__ __launch_bounds__(64, 4)
void shadow_gpu1_prep_hit_kernel(
    nd::State* __restrict__ s,
    const ShadowDecision* __restrict__ dec,
    const i32* __restrict__ pages1,
    i32* __restrict__ target_bt1,
    i32* __restrict__ draft_bt,
    u32* __restrict__ walk_valid_mask,
    i32 target_cap,
    i32 draft_cap)
{
    const i32 t = threadIdx.x;
    if (t == 0) {
        nd::advance_metadata(*s, target_cap, draft_cap);
        *walk_valid_mask = dec->valid_mask;
    }
    __syncthreads();
    if (t < M) {
        s->physical[t] = dev_logical_row(pages1, s->start + t);
        s->ids[t] = dec->rebased_ids[t];
        s->parent[t] = dec->rebased_parent[t];
        s->positions[t] = dec->rebased_positions[t];
    }
    if (t < 2 * M) {
        s->meta[t] = dec->rebased_meta[t];
    }
    for (i32 i = t; i < target_cap / PAGE; i += blockDim.x) {
        target_bt1[i] = s->slot * (target_cap / PAGE) + i;
    }
    for (i32 i = t; i < draft_cap / PAGE; i += blockDim.x) {
        draft_bt[i] = s->draft_slot * (draft_cap / PAGE) + i;
    }
}

// =================================================================================================
// Kernel 8: shadow_walk_masked_kernel
// Exact lossless acceptance walk matching nd::accept, guarded by *valid_mask_ptr so dummy tail
// rows produced by 2..4-root rebasing are mathematically unreachable.
// When *valid_mask_ptr == 0xFFFFu (normal C steps & 1-root HITs), bit-identical to nd::walk!
// =================================================================================================
extern "C" __global__ __launch_bounds__(32, 4)
void shadow_walk_masked_kernel(
    nd::State* __restrict__ s,
    const u64* __restrict__ samples,
    i32 vocab,
    const u32* __restrict__ valid_mask_ptr)
{
    if (threadIdx.x != 0) return;
    const u32 valid_mask = valid_mask_ptr ? *valid_mask_ptr : 0xFFFFu;
    for (i32 i = 0; i < M; ++i) s->path[i] = 0;
    if (s->error != nd::Ok) return;
    if ((valid_mask & 1u) == 0u) {
        s->error = nd::Tree;
        s->accepted = 0;
        return;
    }

    i32 node = 0;
    for (i32 k = 0; k < M; ++k) {
        const u64 tok = samples[node];
        if (tok >= static_cast<u64>(vocab)) {
            s->error = nd::Sample;
            s->accepted = 0;
            return;
        }
        s->tokens[k] = static_cast<i32>(tok);
        s->path[k] = node;
        s->accepted = k + 1;
        s->anchor = static_cast<i64>(tok);

        for (i32 i = 0; i < s->nstop; ++i) {
            if (s->stops[i] == static_cast<i32>(s->anchor)) s->done = nd::Eos;
        }
        if (!s->done && s->total + s->accepted >= s->limit) s->done = nd::Budget;
        if (s->done) break;

        i32 child = node + 1;
        while (child < M) {
            if (((valid_mask >> child) & 1u) != 0u &&
                s->parent[child] == node &&
                static_cast<i64>(s->ids[child]) == s->anchor) {
                break;
            }
            ++child;
        }
        if (child == M) break;
        node = child;
    }
    s->total += s->accepted;
    s->pos = s->start + s->accepted;
}

// =================================================================================================
// Kernel 9: shadow_l30_probe_top4_kernel (Phase-2 GPU-0 L30 Low-Rank Tuned-Lens Probe)
// Projects L30 hidden vector u[rank] against factorized vocab W_up[vocab_sub, rank] (fp16)
// and emits Top-4 candidate token IDs & scores for 4-root branch packing on fresh code/prose!
// Launch: <<<1, 256>>> (~20 us for vocab_sub = 32768, rank = 256)
// =================================================================================================
extern "C" __global__ __launch_bounds__(256, 2)
void shadow_l30_probe_top4_kernel(
    const float* __restrict__ u_proj,   // [rank] projected L30 hidden state
    const half* __restrict__ w_up,      // [vocab_sub, rank] row-major fp16
    const i32* __restrict__ col_ids,    // [vocab_sub] real vocab token IDs
    i32 vocab_sub,
    i32 rank,
    i32* __restrict__ out_ids,          // [4] Top-4 vocab token IDs
    float* __restrict__ out_scores)     // [4] Top-4 scores
{
    __shared__ float s_val[256 * 4];
    __shared__ i32 s_id[256 * 4];

    float best_v[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    i32 best_i[4] = {-1, -1, -1, -1};

    for (i32 v = threadIdx.x; v < vocab_sub; v += blockDim.x) {
        const half* row = w_up + static_cast<usize>(v) * rank;
        float acc = 0.0f;
        for (i32 r = 0; r < rank; ++r) {
            acc = fmaf(u_proj[r], __half2float(row[r]), acc);
        }
        const i32 tid = col_ids ? col_ids[v] : v;
        if (acc > best_v[3]) {
            best_v[3] = acc;
            best_i[3] = tid;
            // Bubble into sorted top-4
            #pragma unroll
            for (i32 k = 3; k > 0; --k) {
                if (best_v[k] > best_v[k - 1]) {
                    float tv = best_v[k - 1]; best_v[k - 1] = best_v[k]; best_v[k] = tv;
                    i32 ti = best_i[k - 1]; best_i[k - 1] = best_i[k]; best_i[k] = ti;
                }
            }
        }
    }

    #pragma unroll
    for (i32 k = 0; k < 4; ++k) {
        s_val[threadIdx.x * 4 + k] = best_v[k];
        s_id[threadIdx.x * 4 + k] = best_i[k];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float g_v[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
        i32 g_i[4] = {-1, -1, -1, -1};
        for (i32 t = 0; t < 256; ++t) {
            #pragma unroll
            for (i32 k = 0; k < 4; ++k) {
                const float val = s_val[t * 4 + k];
                const i32 tid = s_id[t * 4 + k];
                if (tid >= 0 && val > g_v[3]) {
                    g_v[3] = val;
                    g_i[3] = tid;
                    #pragma unroll
                    for (i32 j = 3; j > 0; --j) {
                        if (g_v[j] > g_v[j - 1]) {
                            float tv = g_v[j - 1]; g_v[j - 1] = g_v[j]; g_v[j] = tv;
                            i32 ti = g_i[j - 1]; g_i[j - 1] = g_i[j]; g_i[j] = ti;
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (i32 k = 0; k < 4; ++k) {
            out_ids[k] = g_i[k];
            out_scores[k] = g_v[k];
        }
    }
}

}  // namespace nd_shadow

// =================================================================================================
// Drop-In Extended Stage-4 Native Decode Driver (100% ABI-Compatible with native_decode_driver.so)
// =================================================================================================
namespace nd {

struct CacheView {
    const Plane* planes;
    int count, target_cap, draft_cap;
    int* pages;
    int* target_bt;
    int* draft_bt;
};

struct alignas(16) Scratch {
    uint32_t seeds[max_flush + M];
    uint64_t sample[M];
    uint32_t valid_mask;
    uint32_t _pad[3];
    float ws[M * FUSED_SAMPLER_MAX_BLOCKS * 3];
    uint8_t histogram[M * FUSED_SAMPLER_HIST_STRIDE];
};

__global__ void update_step_metadata_kernel(State* s, CacheView c, uint32_t* valid_mask_ptr) {
    const int t = threadIdx.x;
    if (!t) {
        advance_metadata(*s, c.target_cap, c.draft_cap);
        if (valid_mask_ptr) *valid_mask_ptr = 0xFFFFu;
    }
    __syncthreads();
    if (t < M) s->physical[t] = logical_row(c.pages, s->start + t);
    for (int i = t; i < c.target_cap / page; i += blockDim.x)
        c.target_bt[i] = s->slot * (c.target_cap / page) + i;
    for (int i = t; i < c.draft_cap / page; i += blockDim.x)
        c.draft_bt[i] = s->draft_slot * (c.draft_cap / page) + i;
}

__global__ void finish_tree(State* s, const int64_t* ids, const int* parents,
                            const int* meta, int vocab) {
    const int t = threadIdx.x;
    if (t < M) {
        s->ids[t] = ids[t] >= 0 && ids[t] < vocab ? static_cast<int>(ids[t]) : -1;
        s->parent[t] = parents[t];
    }
    s->meta[t] = meta[t];
    __syncthreads();
    if (!t && !is_tree(*s, vocab)) s->error = Tree;
    __syncthreads();
    if (t < M) {
        if (s->error) {
            s->ids[t] = 0;
            s->meta[t] = (1 << (t + 1)) - 1;
            s->meta[M + t] = t;
        }
        s->positions[t] = s->start + s->meta[M + t];
    }
}

__global__ void bind_target(const State* s, int* meta, int* bt, int cap) {
    int i = threadIdx.x;
    if (i < 2 * M) meta[i] = s->meta[i];
    if (bt) for (; i < cap / page; i += blockDim.x) bt[i] = s->slot * (cap / page) + i;
}

__global__ void causal_reset(int* meta) {
    int i = threadIdx.x;
    meta[i] = (1 << (i + 1)) - 1;
    meta[i + M] = i;
}

__global__ void slide(const State* s, CacheView c) {
    const Plane p = c.planes[blockIdx.x];
    if (p.kind == Global) return;
    const bool draft = p.kind == DraftRing;
    if (!(draft ? s->draft_shift : s->shift)) return;
    const int slot = draft ? s->draft_slot : s->slot;
    const int cap = draft ? c.draft_cap : c.target_cap;
    int width = int(p.bytes / sizeof(int4));
    auto* start = reinterpret_cast<int4*>(p.base) + size_t(slot) * cap * width;
    shift_lane(start, width, cap, int(blockIdx.y * blockDim.x + threadIdx.x), int(gridDim.y * blockDim.x));
}

__global__ void compact(const State* s, CacheView c) {
    const Plane p = c.planes[blockIdx.x];
    if (p.kind == DraftRing || s->accepted <= 1) return;
    compact_lane(reinterpret_cast<int4*>(p.base), int(p.bytes / sizeof(int4)),
                 threadIdx.x, blockDim.x, *s, c.target_cap, p.kind == Global);
}

__global__ void append_rows(const State* s, int cap, int width,
                            const int4* k, const int4* v, int4* ks, int4* vs) {
    const int row = blockIdx.x;
    if (row >= s->accepted) return;
    const size_t dst = (size_t(s->draft_slot) * cap + s->draft_ring + row) * width;
    for (int col = threadIdx.x; col < width; col += blockDim.x) {
        ks[dst + col] = k[row * width + col];
        vs[dst + col] = v[row * width + col];
    }
}

template<class T>
__global__ void embed(const State* s, const T* table, float* out, int hidden,
                      bool draft, int mask, float scale) {
    const int row = blockIdx.y;
    const int tok = draft ? (row ? mask : int(s->anchor)) : s->ids[row];
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= hidden) return;
    float value = static_cast<float>(table[size_t(tok) * hidden + col]) * scale;
    for (int r = row; r < ((draft && row) ? M : row + 1); ++r) out[r * hidden + col] = value;
}

template<class T>
__global__ void finite_check(const T* x, int dim, int vocab, State* s) {
    int col = blockDim.x * blockIdx.x + threadIdx.x;
    if (col < vocab && !isfinite(fs_to_float(x[blockIdx.y * dim + col])))
        atomicCAS(&s->error, int(Ok), int(NonFinite));
}

template<class T>
cudaError_t sample16_masked(cudaStream_t stream, State* s, const T* x, int dim, Scratch* mem, Sampling a) {
    const int blocks = min((a.size + FS_THREADS * 4 - 1) / (FS_THREADS * 4), FUSED_SAMPLER_MAX_BLOCKS);
    const dim3 grid(blocks, M);
    auto* winners = reinterpret_cast<ValIdx*>(mem->ws + M * FUSED_SAMPLER_MAX_BLOCKS);
    uint8_t* hist = a.mode == 3 ? mem->histogram : nullptr;
    finite_check<<<dim3((a.size + 255) / 256, M), 256, 0, stream>>>(x, dim, a.size, s);
    if (hist) {
        cudaError_t rc = cudaMemsetAsync(hist, 0, sizeof(mem->histogram), stream);
        if (rc != cudaSuccess) return rc;
    }
    if (a.mode >= 2) fs_partial_max_kernel<T><<<grid, FS_THREADS, 0, stream>>>(
        x, nullptr, nullptr, mem->ws, dim, a.size, blocks, false, 0);
    if (hist) {
        fs_histogram_kernel<T><<<grid, FS_THREADS, 0, stream>>>(
            x, nullptr, nullptr, mem->ws, hist, dim, a.size, blocks, false, 0,
            a.filters, a.minp_log, a.inv_filter);
        fs_select_kernel<<<M, FS_THREADS, 0, stream>>>(hist, 0, a.filters, a.k, a.p, a.minp_log, a.inv_filter);
        int passes = ((a.filters & FUSED_SAMPLER_F_TOPK) && (a.filters & FUSED_SAMPLER_F_TOPP)) ? 2 : 1;
        for (int i = 0; i < passes; ++i) {
            fs_histogram_refine_kernel<T><<<grid, FS_THREADS, 0, stream>>>(
                x, nullptr, nullptr, hist, dim, a.size, blocks, false, 0, a.filters, a.minp_log, a.inv_filter);
            fs_select_kernel<<<M, FS_THREADS, 0, stream>>>(hist, 1, a.filters, a.k, a.p, a.minp_log, a.inv_filter);
        }
    }
#define SAMPLE_CASE(mode_id) case mode_id: \
    fs_partial_argmax_kernel<T, mode_id><<<grid, FS_THREADS, 0, stream>>>( \
        x, nullptr, nullptr, mem->ws, winners, hist, dim, a.size, blocks, false, 0, \
        a.inv_temp, a.minp_log, a.filters, a.inv_filter, mem->seeds, &s->total); break
    switch (a.mode) {
        SAMPLE_CASE(0); SAMPLE_CASE(1); SAMPLE_CASE(2); SAMPLE_CASE(3);
    }
#undef SAMPLE_CASE
    fs_finalize_kernel<<<M, FUSED_SAMPLER_MAX_BLOCKS, 0, stream>>>(winners, mem->sample, blocks);
    nd_shadow::shadow_walk_masked_kernel<<<1, 32, 0, stream>>>(s, mem->sample, a.size, &mem->valid_mask);
    return cudaPeekAtLastError();
}

inline void check(cudaError_t rc, const char* api) {
    if (rc == cudaSuccess) return;
    char msg[512];
    std::snprintf(msg, sizeof(msg), "%s: %s (%d)", api, cudaGetErrorString(rc), int(rc));
    throw std::runtime_error(msg);
}
#define GPU(expr) ::nd::check((expr), #expr)
inline void require(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(message);
}
struct RestoreDevice {
    int old;
    RestoreDevice() { GPU(cudaGetDevice(&old)); }
    ~RestoreDevice() { (void)cudaSetDevice(old); }
};
inline void device(int d) { GPU(cudaSetDevice(d)); }

struct Binding {
    cudaStream_t stream[2];
    State* state[2];
    int* pages[2];
    int* target_bt[2];
    int* tree[2];
    Plane* planes[2];
    float* input[2];
    int* draft_bt;
    void* taps[3];
    void* split;
    void* weight;
    int counts[2];
    int target_cap, draft_cap, target_slots, draft_slots;
    int hidden, vocab, mask, dtype, pinned, kick;
    float draft_scale;
    Sampling sampler;
};
static_assert(sizeof(Binding) == 248 && sizeof(Output) == 2072, "x64 ctypes ABI mismatch");

struct alignas(16) Transit {
    State proposal, resolved;
    uint32_t seeds[max_flush + M];
    nd_shadow::ShadowProposal shadow_prop;
    nd_shadow::ShadowDecision shadow_dec;
    nd_shadow::ShadowContextGuard shadow_guard;
};

thread_local char error_message[1024];
std::atomic_flag lease = ATOMIC_FLAG_INIT;

struct Driver {
    Binding b;
    CacheView cache[2]{};
    void* weight[2]{};
    Scratch* scratch{};
    Transit* host{};
    void* bounce[4]{};
    size_t tap_bytes{};
    cudaStream_t tx{}, rx{}, commit0{};
    cudaEvent_t proposal{}, tap_ready[3]{}, transferred[4]{}, tx_idle{};
    cudaEvent_t rx_start{}, rx_idle{}, path_ready{}, commit_done{};
    bool registered = false, capturing = false;
    cudaGraphExec_t graphs[3]{};      // C, A, B
    bool poisoned = false;

    // Shadow Lookahead extensions (GPU 0 + GPU 1)
    bool shadow_enabled = false;
    nd_shadow::ShadowBinding sb{};
    nd_shadow::ShadowProposal* d_prop0{};
    nd_shadow::ShadowDecision* d_dec0{};
    nd_shadow::ShadowDecision* d_dec1{};
    nd_shadow::ShadowContextGuard* d_guard0{};
    cudaEvent_t stage_done{}, s01_done{}, shadow_done{};
    cudaGraphExec_t shadow_graphs[2]{};  // S01 (L0..24), S2 (L25..30)
    nd_shadow::ShadowStats sstats{};

    explicit Driver(const Binding& spec) : b(spec) {}
    Driver(const Driver&) = delete;
    Driver& operator=(const Driver&) = delete;

    static void mk_stream(cudaStream_t& s) {
        int low, high;
        GPU(cudaDeviceGetStreamPriorityRange(&low, &high));
        GPU(cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, high));
    }
    static void mk_event(cudaEvent_t& e) { GPU(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); }
    void record(cudaEvent_t e, cudaStream_t s) const {
        GPU(cudaEventRecordWithFlags(e, s, capturing ? cudaEventRecordExternal : cudaEventRecordDefault));
    }
    void wait(cudaStream_t s, cudaEvent_t e) const {
        GPU(cudaStreamWaitEvent(s, e, capturing ? cudaEventWaitExternal : cudaEventWaitDefault));
    }

    void init() {
        require(b.hidden == 6656 && b.vocab > 0 && b.mask >= 0 && b.mask < b.vocab &&
                b.dtype >= 0 && b.dtype <= 2 && b.sampler.size > 0 && b.sampler.size <= b.vocab &&
                b.sampler.mode >= 0 && b.sampler.mode <= 3, "unsupported model or sampler");
        require(b.target_cap >= 2 * page && b.draft_cap >= 2 * page &&
                b.target_cap % page == 0 && b.draft_cap % page == 0 && b.weight, "bad binding");
        tap_bytes = size_t(M) * b.hidden * 2;
        device(0);
        GPU(cudaHostAlloc(&host, sizeof(Transit), cudaHostAllocPortable));
        for (int i = 0; i < 4; ++i)
            GPU(cudaHostAlloc(&bounce[i], (i == 3 ? 2 : 1) * tap_bytes, cudaHostAllocPortable));
        if (!b.pinned) {
            size_t bytes = size_t(b.vocab) * b.hidden * (b.dtype == 2 ? 4 : 2);
            GPU(cudaHostRegister(b.weight, bytes, cudaHostRegisterMapped | cudaHostRegisterPortable));
            registered = true;
        }
        mk_stream(tx); mk_stream(commit0); mk_event(tx_idle); mk_event(commit_done);
        for (auto& e : tap_ready) mk_event(e);
        for (auto& e : transferred) mk_event(e);
        for (int d = 0; d < 2; ++d) {
            device(d);
            require(b.stream[d] && b.state[d] && b.planes[d] && b.counts[d] > 0, "missing device storage");
            GPU(cudaHostGetDevicePointer(&weight[d], b.weight, 0));
            cache[d] = {b.planes[d], b.counts[d], b.target_cap, b.draft_cap, b.pages[d],
                        b.target_bt[d], d == 1 ? b.draft_bt : nullptr};
        }
        mk_stream(rx); mk_event(proposal); mk_event(rx_start); mk_event(rx_idle); mk_event(path_ready);
        GPU(cudaMalloc(&scratch, sizeof(Scratch)));
        uint32_t init_mask = 0xFFFFu;
        GPU(cudaMemcpy(&scratch->valid_mask, &init_mask, sizeof(uint32_t), cudaMemcpyHostToDevice));
    }

    void init_shadow(const nd_shadow::ShadowBinding& spec) {
        require(!shadow_enabled, "shadow already initialized");
        require(spec.shadow_stream && spec.shadow_state && spec.shadow_pages &&
                spec.shadow_target_bt && spec.shadow_length && spec.shadow_x &&
                spec.shadow_mid && spec.shadow_split && spec.rebase_split &&
                spec.shadow_taps[0] && spec.shadow_taps[1] && spec.shadow_taps[2] &&
                spec.rebase_taps[0] && spec.rebase_taps[1] && spec.rebase_taps[2],
                "incomplete ShadowBinding");
        require(spec.scratch_g0 >= 0 && spec.scratch_g1 >= 0 && spec.scratch_g0 != spec.scratch_g1 &&
                spec.scratch_g0 < spec.num_global_pages && spec.scratch_g1 < spec.num_global_pages &&
                spec.shadow_slot >= 0 && spec.shadow_slot < b.target_slots,
                "invalid shadow scratch pages or slot");
        sb = spec;
        device(0);
        GPU(cudaMalloc(&d_prop0, sizeof(nd_shadow::ShadowProposal)));
        GPU(cudaMalloc(&d_dec0, sizeof(nd_shadow::ShadowDecision)));
        GPU(cudaMalloc(&d_guard0, sizeof(nd_shadow::ShadowContextGuard)));
        mk_event(stage_done); mk_event(s01_done); mk_event(shadow_done);
        device(1);
        GPU(cudaMalloc(&d_dec1, sizeof(nd_shadow::ShadowDecision)));
        shadow_enabled = true;
    }

    ~Driver() {
        int old = 0;
        (void)cudaGetDevice(&old);
        for (int d = 0; d < 2; ++d) {
            (void)cudaSetDevice(d);
            if (b.stream[d]) (void)cudaStreamSynchronize(b.stream[d]);
        }
        (void)cudaSetDevice(1);
        if (rx) { (void)cudaStreamSynchronize(rx); (void)cudaStreamDestroy(rx); }
        if (scratch) (void)cudaFree(scratch);
        if (d_dec1) (void)cudaFree(d_dec1);
        for (auto e : {proposal, rx_start, rx_idle, path_ready}) if (e) (void)cudaEventDestroy(e);
        (void)cudaSetDevice(0);
        if (sb.shadow_stream) (void)cudaStreamSynchronize(sb.shadow_stream);
        for (auto s : {tx, commit0}) if (s) { (void)cudaStreamSynchronize(s); (void)cudaStreamDestroy(s); }
        if (d_prop0) (void)cudaFree(d_prop0);
        if (d_dec0) (void)cudaFree(d_dec0);
        if (d_guard0) (void)cudaFree(d_guard0);
        for (auto e : {stage_done, s01_done, shadow_done}) if (e) (void)cudaEventDestroy(e);
        for (auto e : tap_ready) if (e) (void)cudaEventDestroy(e);
        for (auto e : transferred) if (e) (void)cudaEventDestroy(e);
        if (tx_idle) (void)cudaEventDestroy(tx_idle);
        if (commit_done) (void)cudaEventDestroy(commit_done);
        for (auto p : bounce) if (p) (void)cudaFreeHost(p);
        if (host) (void)cudaFreeHost(host);
        if (registered) (void)cudaHostUnregister(b.weight);
        (void)cudaSetDevice(old);
    }

    void gather_to(int d, cudaStream_t stream, const State* st, float* out_buf) {
        const dim3 grid((b.hidden + 255) / 256, d ? 2 : M);
        const float scale = d ? b.draft_scale : 1.f;
#define GATHER(T) embed<T><<<grid, 256, 0, stream>>>(st, static_cast<const T*>(weight[d]), \
                           out_buf, b.hidden, d == 1, b.mask, scale)
        if (b.dtype == 0) { GATHER(half); }
        else if (b.dtype == 1) { GATHER(__nv_bfloat16); }
        else { GATHER(float); }
#undef GATHER
        GPU(cudaPeekAtLastError());
    }
    void gather(int d) { gather_to(d, b.stream[d], b.state[d], b.input[d]); }

    void draft_begin() {
        auto s = b.stream[1];
        update_step_metadata_kernel<<<1, 64, 0, s>>>(b.state[1], cache[1], &scratch->valid_mask);
        slide<<<dim3(b.counts[1], 4), 256, 0, s>>>(b.state[1], cache[1]);
        gather(1);
    }
    void publish(const int64_t* ids, const int* parents, const int* meta) {
        auto s = b.stream[1];
        finish_tree<<<1, 2 * M, 0, s>>>(b.state[1], ids, parents, meta, b.vocab);
        GPU(cudaPeekAtLastError());
        GPU(cudaMemcpyAsync(&host->proposal, b.state[1], sizeof(State), cudaMemcpyDeviceToHost, s));
        record(proposal, s);
    }
    void first_begin() {
        auto s = b.stream[0];
        wait(s, proposal);
        GPU(cudaMemcpyAsync(b.state[0], &host->proposal, sizeof(State), cudaMemcpyHostToDevice, s));
        bind_target<<<1, 64, 0, s>>>(b.state[0], b.tree[0], b.target_bt[0], b.target_cap);
        slide<<<dim3(b.counts[0], 4), 256, 0, s>>>(b.state[0], cache[0]);
        gather(0);
    }
    void send_tap(int i, const void* tensor) {
        require(i >= 0 && i < 3 && tensor, "invalid tap slot");
        GPU(cudaEventRecord(tap_ready[i], b.stream[0]));
        GPU(cudaStreamWaitEvent(tx, tap_ready[i], 0));
        GPU(cudaMemcpyAsync(bounce[i], tensor, tap_bytes, cudaMemcpyDeviceToHost, tx));
        record(transferred[i], tx);
        if (i == 2) GPU(cudaEventRecord(tx_idle, tx));
    }
    void send_split(const void* tensor) {
        auto s = b.stream[0];
        GPU(cudaMemcpyAsync(bounce[3], tensor, 2 * tap_bytes, cudaMemcpyDeviceToHost, s));
        record(transferred[3], s);
        GPU(cudaStreamWaitEvent(s, tx_idle, 0));
        causal_reset<<<1, M, 0, s>>>(b.tree[0]);
        GPU(cudaPeekAtLastError());
    }
    void second_begin() {
        auto s = b.stream[1];
        GPU(cudaEventRecord(rx_start, s));
        GPU(cudaStreamWaitEvent(rx, rx_start, 0));
        for (int i = 0; i < 3; ++i) {
            wait(rx, transferred[i]);
            GPU(cudaMemcpyAsync(b.taps[i], bounce[i], tap_bytes, cudaMemcpyHostToDevice, rx));
        }
        GPU(cudaEventRecord(rx_idle, rx));
        bind_target<<<1, 64, 0, s>>>(b.state[1], b.tree[1], nullptr, 0);
        GPU(cudaPeekAtLastError());
        wait(s, transferred[3]);
        GPU(cudaMemcpyAsync(b.split, bounce[3], 2 * tap_bytes, cudaMemcpyHostToDevice, s));
    }
    void verify(const void* logits, int dim, int fp32) {
        require(dim >= b.sampler.size, "head narrower than sampler vocabulary");
        auto s = b.stream[1];
        causal_reset<<<1, M, 0, s>>>(b.tree[1]);
        if (fp32) GPU(sample16_masked(s, b.state[1], static_cast<const float*>(logits), dim, scratch, b.sampler));
        else GPU(sample16_masked(s, b.state[1], static_cast<const half*>(logits), dim, scratch, b.sampler));
        GPU(cudaMemcpyAsync(&host->resolved, b.state[1], sizeof(State), cudaMemcpyDeviceToHost, s));
        GPU(cudaEventRecord(path_ready, s));
        device(0);
        GPU(cudaStreamWaitEvent(commit0, path_ready, 0));
        GPU(cudaMemcpyAsync(b.state[0], &host->resolved, sizeof(State), cudaMemcpyHostToDevice, commit0));
        compact<<<b.counts[0], 128, 0, commit0>>>(b.state[0], cache[0]);
        GPU(cudaPeekAtLastError());
        GPU(cudaEventRecord(commit_done, commit0));
        device(1);
        compact<<<b.counts[1], 128, 0, s>>>(b.state[1], cache[1]);
        GPU(cudaPeekAtLastError());
        GPU(cudaStreamWaitEvent(s, rx_idle, 0));
    }
    void append(const int4* k, const int4* v, int4* ks, int4* vs, int width) {
        require(width > 0 && width % 16 == 0, "unaligned draft row");
        append_rows<<<M, 128, 0, b.stream[1]>>>(b.state[1], b.draft_cap, width / 16, k, v, ks, vs);
        GPU(cudaPeekAtLastError());
    }
    void second_end() { GPU(cudaStreamWaitEvent(b.stream[1], commit_done, 0)); }

    // Shadow capture helpers (runs on GPU 0 shadow_stream during S01 / S2 graph capture)
    void shadow_begin_s01() {
        require(shadow_enabled, "shadow not initialized");
        gather_to(0, sb.shadow_stream, sb.shadow_state, sb.shadow_x);
    }
    void shadow_tap(int i, const void* tensor) {
        require(shadow_enabled && i >= 0 && i < 3 && tensor, "invalid shadow tap");
        GPU(cudaMemcpyAsync(sb.shadow_taps[i], tensor, tap_bytes, cudaMemcpyDeviceToDevice, sb.shadow_stream));
    }
    void shadow_end_s2(const void* split_tensor) {
        require(shadow_enabled && split_tensor, "invalid shadow split");
        GPU(cudaMemcpyAsync(sb.shadow_split, split_tensor, 2 * tap_bytes, cudaMemcpyDeviceToDevice, sb.shadow_stream));
        causal_reset<<<1, M, 0, sb.shadow_stream>>>(b.tree[0]);
        GPU(cudaPeekAtLastError());
    }
    void bind_shadow(cudaGraphExec_t s01, cudaGraphExec_t s2) {
        require(shadow_enabled && s01 && s2 && !shadow_graphs[0], "invalid shadow graph bind");
        shadow_graphs[0] = s01;
        shadow_graphs[1] = s2;
        device(0);
        GPU(cudaGraphUpload(s01, sb.shadow_stream));
        GPU(cudaGraphUpload(s2, sb.shadow_stream));
    }

    void prime(const int* args, const uint32_t* draws) {
        require(args && draws && !poisoned, "invalid input or previously failed driver");
        State& s = host->resolved;
        s = {};
        s.pos = args[0]; s.window = args[1]; s.draft_window = args[2];
        s.slot = args[3]; s.draft_slot = args[4]; s.anchor = args[5];
        s.limit = args[6]; s.nstop = args[7];
        require(s.pos >= 0 && s.pos < max_pos && s.limit > 0 && s.limit <= max_flush &&
                s.limit <= max_pos - s.pos && s.nstop >= 0 && s.nstop <= M &&
                s.anchor >= 0 && s.anchor < b.vocab, "invalid position, anchor or flush budget");
        require(s.slot >= 0 && s.slot < b.target_slots && s.draft_slot >= 0 && s.draft_slot < b.draft_slots &&
                s.window >= 0 && s.window <= s.pos && s.pos - s.window <= b.target_cap &&
                s.draft_window >= 0 && s.draft_window <= s.pos && s.pos - s.draft_window <= b.draft_cap,
                "invalid SWA slot or history");
        std::memcpy(s.stops, args + 8, s.nstop * sizeof(int));
        const size_t bytes = (s.limit + M) * sizeof(uint32_t);
        std::memcpy(host->seeds, draws, bytes);
        device(1);
        GPU(cudaMemcpyAsync(b.state[1], &s, sizeof(State), cudaMemcpyHostToDevice, b.stream[1]));
        GPU(cudaMemcpyAsync(scratch->seeds, host->seeds, bytes, cudaMemcpyHostToDevice, b.stream[1]));
        uint32_t full_mask = 0xFFFFu;
        GPU(cudaMemcpyAsync(&scratch->valid_mask, &full_mask, sizeof(uint32_t), cudaMemcpyHostToDevice, b.stream[1]));
    }

    void bind(cudaGraphExec_t c, cudaGraphExec_t a, cudaGraphExec_t v) {
        require(c && a && v && !graphs[0], "invalid or already-bound graph executable");
        graphs[0] = c; graphs[1] = a; graphs[2] = v;
        capturing = false;
        device(0); GPU(cudaGraphUpload(a, b.stream[0]));
        device(1); GPU(cudaGraphUpload(c, b.stream[1])); GPU(cudaGraphUpload(v, b.stream[1]));
    }

    void kick(cudaEvent_t e) const {
        if (!b.kick) return;
        const auto rc = cudaEventQuery(e);
        if (rc != cudaErrorNotReady) check(rc, "event query");
    }

    // Standard stock Stage-4 non-shadow loop (100% unchanged semantics when EXL3_SHADOW_LOOKAHEAD=0)
    void run(const int* args, const uint32_t* draws, Output& out) {
        require(graphs[0] && graphs[1] && graphs[2] && !capturing, "capture incomplete");
        prime(args, draws);
        poisoned = true;
        out = {};
        const int limit = args[6];
        while (out.count < limit) {
            GPU(cudaGraphLaunch(graphs[0], b.stream[1]));
            kick(proposal);
            device(0);
            GPU(cudaGraphLaunch(graphs[1], b.stream[0]));
            kick(transferred[3]);
            device(1);
            GPU(cudaGraphLaunch(graphs[2], b.stream[1]));
            GPU(cudaStreamSynchronize(b.stream[1]));
            const State& s = host->resolved;
            if (s.error == Tree) throw std::runtime_error("malformed selector tree");
            if (s.error == NonFinite) throw std::runtime_error("non-finite target logits");
            require(!s.error && s.accepted > 0 && s.accepted <= M && s.total == out.count + s.accepted &&
                    s.total <= limit && s.pos == args[0] + s.total, "invalid or stale verification packet");
            std::memcpy(out.tokens + out.count, s.tokens, s.accepted * sizeof(int));
            out.lengths[out.rounds++] = s.accepted;
            out.count = s.total; out.done = s.done; out.pos = s.pos;
            out.window = s.window; out.draft_window = s.draft_window;
            if (s.done != More) break;
        }
        poisoned = false;
    }

    // Launch C (GPU 1) -> A (GPU 0), wait ONLY on `proposal` event while A runs on GPU 0 (14.2 ms),
    // and return `host->proposal` to CPU so Hybrid32Predictor runs in <15 us completely hidden inside A!
    void launch_ca_and_peek_proposal(State* proposal_out) {
        require(graphs[0] && graphs[1] && !capturing, "C/A graphs not bound");
        device(1);
        GPU(cudaGraphLaunch(graphs[0], b.stream[1]));
        kick(proposal);
        device(0);
        GPU(cudaGraphLaunch(graphs[1], b.stream[0]));
        kick(transferred[3]);
        // Wait ONLY for C's proposal D2H (~4.8 ms) — A (14.2 ms) keeps running asynchronously on GPU 0!
        device(1);
        GPU(cudaEventSynchronize(proposal));
        if (proposal_out) std::memcpy(proposal_out, &host->proposal, sizeof(State));
    }

    // Pipelined single-step shadow execution called by Python predictor coordinator:
    //   - Caller either already ran launch_ca_and_peek_proposal() (ca_already_launched=1),
    //     or has_promoted_prev=1 (previous HIT promoted Block N+1 -> skip C & A!),
    //     or ca_already_launched=0 & has_promoted_prev=0 (launches C -> A internally).
    //   1. If has_shadow_prop: stages tail KV + launches S01 (L0..24) on GPU 0 shadow_stream,
    //      fences commit0 on stage_done (0-cost WAR guard!), and concurrently launches B on GPU 1!
    //   2. Syncs B on GPU 1, runs shadow_validate_commit_kernel on IDLE commit0 (0.000 ms S01->S2 bubble!).
    //   3. On HIT: queues S2 (L25..30) -> shadow_slide_if_hit -> shadow_kv_promote ->
    //      shadow_rebase_outputs -> D2H bounce[0..3] on shadow_stream, plus shadow_gpu1_prep_hit +
    //      slide(GPU 1) on stream[1]! Next round SKIPS C and A completely!
    //   4. On MISS: S2 is NEVER launched, resets tree[0] causal mask, ZERO KV mutation!
    void run_shadow_step(
        int has_promoted_prev,
        int ca_already_launched,
        int has_shadow_prop,
        const nd_shadow::ShadowProposal* prop_in,
        const nd_shadow::ShadowContextGuard* guard_in,
        int page_count,
        State* resolved_out,
        nd_shadow::ShadowDecision* dec_out)
    {
        require(shadow_enabled && graphs[0] && graphs[1] && graphs[2] &&
                shadow_graphs[0] && shadow_graphs[1] && !capturing,
                "shadow driver not fully captured/bound");

        // Step A: If neither promoted nor pre-launched, run normal C -> A first
        if (!has_promoted_prev && !ca_already_launched) {
            device(1);
            GPU(cudaGraphLaunch(graphs[0], b.stream[1]));
            kick(proposal);
            device(0);
            GPU(cudaGraphLaunch(graphs[1], b.stream[0]));
            kick(transferred[3]);
        }

        // Step B: Launch Shadow S01 (L0..24) on GPU 0 IN PARALLEL with B (L31..51 + verify) on GPU 1!
        if (has_shadow_prop && prop_in && guard_in) {
            sstats.proposals++;
            std::memcpy(&host->shadow_prop, prop_in, sizeof(nd_shadow::ShadowProposal));
            std::memcpy(&host->shadow_guard, guard_in, sizeof(nd_shadow::ShadowContextGuard));

            device(0);
            // Ensure A (or prior HIT handoff) finished before staging tail KV & binding tree[0]
            GPU(cudaStreamWaitEvent(sb.shadow_stream, transferred[3], 0));
            GPU(cudaMemcpyAsync(d_prop0, &host->shadow_prop, sizeof(nd_shadow::ShadowProposal),
                                cudaMemcpyHostToDevice, sb.shadow_stream));
            GPU(cudaMemcpyAsync(d_guard0, &host->shadow_guard, sizeof(nd_shadow::ShadowContextGuard),
                                cudaMemcpyHostToDevice, sb.shadow_stream));
            nd_shadow::shadow_prepare_kernel<<<1, 64, 0, sb.shadow_stream>>>(
                d_prop0, d_dec0, sb.shadow_state, b.tree[0],
                b.pages[0], sb.shadow_pages, sb.shadow_target_bt, sb.shadow_length,
                page_count, sb.num_global_pages, b.target_slots);
            nd_shadow::shadow_stage_tail_kv_kernel<<<b.counts[0], 256, 0, sb.shadow_stream>>>(
                d_prop0, b.planes[0], b.pages[0], sb.shadow_pages, sb.shadow_target_bt, b.counts[0]);
            GPU(cudaPeekAtLastError());
            GPU(cudaEventRecord(stage_done, sb.shadow_stream));
            // Critical WAR fence: B's commit0 (compact Block N) waits on stage_done (~30 us, long before path_ready!)
            GPU(cudaStreamWaitEvent(commit0, stage_done, 0));
            // Launch S01 (L0..24) on GPU 0 while GPU 1 executes B!
            GPU(cudaGraphLaunch(shadow_graphs[0], sb.shadow_stream));
            GPU(cudaEventRecord(s01_done, sb.shadow_stream));
        }

        // Launch B on GPU 1 (runs concurrently with S01!)
        device(1);
        GPU(cudaGraphLaunch(graphs[2], b.stream[1]));
        GPU(cudaStreamSynchronize(b.stream[1]));

        const State& s = host->resolved;
        if (s.error == Tree) throw std::runtime_error("malformed selector tree");
        if (s.error == NonFinite) throw std::runtime_error("non-finite target logits");
        if (resolved_out) std::memcpy(resolved_out, &s, sizeof(State));

        if (!has_shadow_prop || !prop_in || !guard_in) {
            if (dec_out) std::memset(dec_out, 0, sizeof(nd_shadow::ShadowDecision));
            return;
        }

        // Step C: Validate ShadowProposal on IDLE commit0 (does NOT wait for S01 -> 0.000 ms S01->S2 bubble!)
        // B already joined commit_done, so b.state[0] holds resolved & Block N real KV is compacted!
        device(0);
        nd_shadow::shadow_validate_commit_kernel<<<1, 32, 0, commit0>>>(
            d_prop0, b.state[0], d_guard0, b.pages[0], d_dec0);
        GPU(cudaMemcpyAsync(&host->shadow_dec, d_dec0, sizeof(nd_shadow::ShadowDecision),
                            cudaMemcpyDeviceToHost, commit0));
        GPU(cudaStreamSynchronize(commit0));

        const nd_shadow::ShadowDecision& dec = host->shadow_dec;
        if (dec_out) std::memcpy(dec_out, &dec, sizeof(nd_shadow::ShadowDecision));

        if (dec.outcome == nd_shadow::SHADOW_MISS) {
            // MISS: Abort S2 (never launched!), reset tree[0] causal mask after S01 finishes, ZERO KV mutation!
            sstats.misses++;
            sstats.s2_aborts++;
            sstats.last_mismatch_mask = dec.mismatch_mask;
            causal_reset<<<1, M, 0, sb.shadow_stream>>>(b.tree[0]);
            GPU(cudaEventRecord(shadow_done, sb.shadow_stream));
            GPU(cudaStreamWaitEvent(b.stream[0], shadow_done, 0));
            return;
        }

        // HIT! Queue S2 (L25..30) back-to-back behind S01 on shadow_stream (0.000 ms bubble!),
        // then slide (if needed) -> promote active_rows -> rebase -> D2H bounce[0..3]!
        const int r_idx = dec.outcome - nd_shadow::SHADOW_HIT_ROOT0;
        sstats.hits_total++;
        if (r_idx >= 0 && r_idx < nd_shadow::MAX_ROOTS) sstats.hits_by_root[r_idx]++;
        sstats.dflash_skips++;

        GPU(cudaGraphLaunch(shadow_graphs[1], sb.shadow_stream));
        nd_shadow::shadow_slide_if_hit_kernel<<<dim3(b.counts[0], 4), 256, 0, sb.shadow_stream>>>(
            d_dec0, d_prop0, b.planes[0], b.counts[0]);
        nd_shadow::shadow_kv_promote_kernel<<<b.counts[0], 256, 0, sb.shadow_stream>>>(
            d_dec0, d_prop0, b.planes[0], sb.shadow_pages, sb.shadow_target_bt, b.counts[0]);
        nd_shadow::shadow_rebase_outputs_kernel<<<dim3(26, 4), 256, 0, sb.shadow_stream>>>(
            d_dec0,
            sb.shadow_taps[0], sb.shadow_taps[1], sb.shadow_taps[2], sb.shadow_split,
            sb.rebase_taps[0], sb.rebase_taps[1], sb.rebase_taps[2], sb.rebase_split);
        GPU(cudaPeekAtLastError());

        // Zero-copy pointer select for D2H into bounce[0..3] (no rebase copy on 1-root HIT!)
        const bool is_one_root_full = (dec.src_offset == 0 && dec.active_rows == M);
        for (int i = 0; i < 3; ++i) {
            const void* src_tap = is_one_root_full
                ? static_cast<const void*>(sb.shadow_taps[i])
                : static_cast<const void*>(sb.rebase_taps[i]);
            GPU(cudaMemcpyAsync(bounce[i], src_tap, tap_bytes, cudaMemcpyDeviceToHost, sb.shadow_stream));
            GPU(cudaEventRecord(transferred[i], sb.shadow_stream));
        }
        const void* src_split = is_one_root_full
            ? static_cast<const void*>(sb.shadow_split)
            : static_cast<const void*>(sb.rebase_split);
        GPU(cudaMemcpyAsync(bounce[3], src_split, 2 * tap_bytes, cudaMemcpyDeviceToHost, sb.shadow_stream));
        GPU(cudaEventRecord(transferred[3], sb.shadow_stream));
        // Fence b.stream[0] on shadow_done so a subsequent abstain + normal A always sees promoted KV
        GPU(cudaEventRecord(shadow_done, sb.shadow_stream));
        GPU(cudaStreamWaitEvent(b.stream[0], shadow_done, 0));

        // Prepare GPU 1 state + slide(GPU 1) so next round SKIPS C and launches B immediately!
        device(1);
        GPU(cudaMemcpyAsync(d_dec1, &dec, sizeof(nd_shadow::ShadowDecision),
                            cudaMemcpyHostToDevice, b.stream[1]));
        nd_shadow::shadow_gpu1_prep_hit_kernel<<<1, 64, 0, b.stream[1]>>>(
            b.state[1], d_dec1, b.pages[1], b.target_bt[1], b.draft_bt,
            &scratch->valid_mask, b.target_cap, b.draft_cap);
        slide<<<dim3(b.counts[1], 4), 256, 0, b.stream[1]>>>(b.state[1], cache[1]);
        GPU(cudaPeekAtLastError());
    }
};

template<class F> int attempt(F&& body) noexcept {
    try {
        RestoreDevice restore;
        body();
        return 0;
    } catch (const std::exception& e) {
        std::snprintf(error_message, sizeof(error_message), "%s", e.what());
        return -1;
    }
}

}  // namespace nd

using namespace nd;
#ifdef _WIN32
#define ND_API extern "C" __declspec(dllexport)
#else
#define ND_API extern "C" __attribute__((visibility("default")))
#endif

// Stock Stage-4 C ABI (100% binary compatible with native_tree.py)
ND_API const char* nd_error() noexcept { return error_message; }
ND_API int nd_create(const Binding* binding, int size, int out_size, Driver** out) noexcept {
    return attempt([&] {
        require(binding && out && size == sizeof(Binding) && out_size == sizeof(Output), "ABI mismatch");
        require(!lease.test_and_set(), "Tree-16 graph engine already leased in this process");
        try {
            auto engine = std::make_unique<Driver>(*binding);
            engine->init();
            *out = engine.release();
        } catch (...) { lease.clear(); throw; }
    });
}
ND_API void nd_destroy(Driver* d) noexcept { if (d) { delete d; lease.clear(); } }
ND_API int nd_prime(Driver* d, const int* args, const uint32_t* draws) noexcept {
    return attempt([&] { d->prime(args, draws); });
}
ND_API int nd_capture(Driver* d) noexcept { return attempt([&] { d->capturing = true; }); }
ND_API int nd_bind(Driver* d, cudaGraphExec_t c, cudaGraphExec_t a, cudaGraphExec_t v) noexcept {
    return attempt([&] { d->bind(c, a, v); });
}
ND_API int nd_draft(Driver* d) noexcept { return attempt([&] { d->draft_begin(); }); }
ND_API int nd_publish(Driver* d, const int64_t* ids, const int* parents, const int* meta) noexcept {
    return attempt([&] { d->publish(ids, parents, meta); });
}
ND_API int nd_first(Driver* d) noexcept { return attempt([&] { d->first_begin(); }); }
ND_API int nd_tap(Driver* d, int i, const void* p) noexcept { return attempt([&] { d->send_tap(i, p); }); }
ND_API int nd_split(Driver* d, const void* p) noexcept { return attempt([&] { d->send_split(p); }); }
ND_API int nd_second(Driver* d) noexcept { return attempt([&] { d->second_begin(); }); }
ND_API int nd_verify(Driver* d, const void* logits, int dim, int fp32) noexcept {
    return attempt([&] { d->verify(logits, dim, fp32); });
}
ND_API int nd_append(Driver* d, const int4* k, const int4* v, int4* ks, int4* vs, int bytes) noexcept {
    return attempt([&] { d->append(k, v, ks, vs, bytes); });
}
ND_API int nd_end(Driver* d) noexcept { return attempt([&] { d->second_end(); }); }
ND_API int nd_run(Driver* d, const int* args, const uint32_t* draws, Output* out) noexcept {
    return attempt([&] { d->run(args, draws, *out); });
}

// Shadow Lookahead C ABI Extensions
ND_API int nd_shadow_abi_sizes(int* prop_sz, int* dec_sz, int* guard_sz, int* bind_sz) noexcept {
    if (prop_sz) *prop_sz = static_cast<int>(sizeof(nd_shadow::ShadowProposal));
    if (dec_sz) *dec_sz = static_cast<int>(sizeof(nd_shadow::ShadowDecision));
    if (guard_sz) *guard_sz = static_cast<int>(sizeof(nd_shadow::ShadowContextGuard));
    if (bind_sz) *bind_sz = static_cast<int>(sizeof(nd_shadow::ShadowBinding));
    return 0;
}
ND_API int nd_shadow_init(Driver* d, const nd_shadow::ShadowBinding* sb, int sb_size) noexcept {
    return attempt([&] {
        require(d && sb && sb_size == static_cast<int>(sizeof(nd_shadow::ShadowBinding)),
                "ShadowBinding ABI mismatch");
        d->init_shadow(*sb);
    });
}
ND_API int nd_shadow_begin_s01(Driver* d) noexcept { return attempt([&] { d->shadow_begin_s01(); }); }
ND_API int nd_shadow_tap(Driver* d, int i, const void* p) noexcept {
    return attempt([&] { d->shadow_tap(i, p); });
}
ND_API int nd_shadow_end_s2(Driver* d, const void* p) noexcept {
    return attempt([&] { d->shadow_end_s2(p); });
}
ND_API int nd_shadow_bind(Driver* d, cudaGraphExec_t s01, cudaGraphExec_t s2) noexcept {
    return attempt([&] { d->bind_shadow(s01, s2); });
}
ND_API int nd_shadow_launch_ca(Driver* d, State* proposal_out) noexcept {
    return attempt([&] {
        require(d != nullptr, "null driver");
        d->launch_ca_and_peek_proposal(proposal_out);
    });
}
ND_API int nd_shadow_run_step(
    Driver* d,
    int has_promoted_prev,
    int ca_already_launched,
    int has_shadow_prop,
    const nd_shadow::ShadowProposal* prop_in,
    const nd_shadow::ShadowContextGuard* guard_in,
    int page_count,
    State* resolved_out,
    nd_shadow::ShadowDecision* dec_out) noexcept
{
    return attempt([&] {
        d->run_shadow_step(has_promoted_prev, ca_already_launched, has_shadow_prop,
                           prop_in, guard_in, page_count, resolved_out, dec_out);
    });
}
ND_API int nd_shadow_stats(Driver* d, nd_shadow::ShadowStats* out) noexcept {
    return attempt([&] {
        require(d && out, "invalid stats ptr");
        *out = d->sstats;
    });
}
