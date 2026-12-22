#if !defined(USE_ROCM)

#include "glimmer_sparse_head_m16.cuh"
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <ATen/cuda/CUDAContext.h>
#include <cmath>
#include "../util.h"
#include "../util.cuh"
#include "../ptx.cuh"
#include "../quant/exl3_devctx.cuh"

namespace {

static constexpr int SP_MAX_CTAS = 136; // 2 waves on 68-SM RTX 3080
static constexpr int SP_TOPK     = 16;

__device__ __forceinline__ float apply_monotone_transforms(
    float v,
    float head_pre_scale,
    float head_softcap,
    float head_post_scale,
    float draft_scale,
    float draft_softcap)
{
    if (v <= -1e30f) return -INFINITY;
    if (head_pre_scale != 1.0f) v *= head_pre_scale;
    if (head_softcap > 0.0f)    v = tanhf(v / head_softcap) * head_softcap;
    if (head_post_scale != 1.0f) v *= head_post_scale;
    if (draft_scale != 1.0f)    v *= draft_scale;
    if (draft_softcap > 0.0f)   v = tanhf(v / draft_softcap) * draft_softcap;
    return v;
}

// Warp-wide argmax with lane tracking (deterministic tie-break: smaller lane wins)
__device__ __forceinline__ void warp_argmax_lane(float& v, int32_t& id, int& win_lane)
{
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        float ov   = __shfl_xor_sync(0xffffffffu, v, offset);
        int32_t oi = __shfl_xor_sync(0xffffffffu, id, offset);
        int ol     = __shfl_xor_sync(0xffffffffu, win_lane, offset);
        if (ov > v || (ov == v && ol < win_lane))
        {
            v = ov;
            id = oi;
            win_lane = ol;
        }
    }
}

// =================================================================================================
// Stage 1: Persistent Tensor-Core INT8 Group-128 GEMM + In-SMEM Running Top-16
//
// Grid : min(136, CEIL_DIVIDE(n_active, 128)) CTAs, 4 warps = 128 threads/CTA
// Tile : M <= 16, N_TILE = 128 (4 warps x 32 cols = 4 m16n8 sub-tiles/warp), K_GROUP = 128
// SMEM : 11,008 bytes (< 11 KB -> 2-4 CTAs/SM)
// =================================================================================================
__global__ __launch_bounds__(128, 2)
void glimmer_sparse_head_i8_m16_topk16_kernel
(
    const half* __restrict__ A,              // [size_m, size_k] fp16
    const int8_t* __restrict__ W_i8,         // [size_k, n_alloc] int8 row-major
    const half* __restrict__ W_sc,           // [size_k/128, n_alloc] fp16 row-major
    const float* __restrict__ bias,          // [n_alloc] fp32 or nullptr
    const int64_t* __restrict__ cols,        // [>= n_active] int64 vocab IDs
    float* __restrict__ part_v,              // [gridDim.x, size_m, 16] fp32
    int32_t* __restrict__ part_c,            // [gridDim.x, size_m, 16] int32 vocab IDs
    const int size_m,
    const int size_k,
    const int n_alloc,
    const int n_active,
    const int vocab_size,
    const float head_pre_scale,
    const float head_softcap,
    const float head_post_scale,
    const float draft_scale,
    const float draft_softcap
)
{
    constexpr int N_TILE = 128;
    constexpr int W_STRIDE = 144; // 128 + 16B padding: 16B-aligned for cp.async AND bank-conflict-free!
    constexpr int A_COLS = 16;    // 128 halfs = 16 int4s per row

    // Aliased SMEM union (kloop and epil never overlap in time)
    __shared__ union {
        struct {
            alignas(16) half   a[16 * 128];         // 4096 B: 128-K group of A (XOR-swizzled)
            alignas(16) int8_t w[2][16][W_STRIDE];  // 4608 B: double-buffered 16x128 int8 tile
            alignas(16) half   sc[N_TILE];          //  256 B: 128 group scales
        } kloop;
        struct {
            alignas(16) float   out[16][N_TILE];    // 8192 B: staged FP32 logits for 128 cols
            alignas(16) int32_t tok[N_TILE];        //  512 B: vocab IDs (-1 if invalid)
        } epil;
    } sh;

    // Running Top-16 per row across all N_TILEs owned by this persistent CTA
    __shared__ float   cta_top_v[16][SP_TOPK];
    __shared__ int32_t cta_top_c[16][SP_TOPK];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    // Initialize running CTA Top-16 to (-INF, -1)
    for (int idx = tid; idx < 16 * SP_TOPK; idx += 128)
    {
        cta_top_v[idx >> 4][idx & 15] = -INFINITY;
        cta_top_c[idx >> 4][idx & 15] = -1;
    }
    __syncthreads();

    const int num_n_tiles = (n_active + N_TILE - 1) / N_TILE;
    const int num_groups  = size_k >> 7; // size_k / 128

    // ldmatrix.x4 address indices for A (16x16 per step)
    const int ld_r  = lane_id & 15;
    const int ld_c0 = lane_id >> 4; // 0 or 1

    // B fragment indices (mma.m16n8k16.row.col)
    const int b_k_lo = (lane_id & 3) * 2;        // 0, 2, 4, 6
    const int b_n_in_8 = lane_id >> 2;           // 0..7
    const int warp_n0 = warp_id * 32;

    // C fragment indices (mma.m16n8k16)
    const int c_row0 = lane_id >> 2;             // 0..7
    const int c_row1 = c_row0 + 8;               // 8..15
    const int c_col_in_8 = (lane_id & 3) * 2;    // 0, 2, 4, 6

    // cp.async indices for W_i8 [16, 128] (128 threads -> 1 int4/thread!)
    const int w_k_loc = tid >> 3;                // 0..15
    const int w_n_off = (tid & 7) << 4;          // 0, 16, ..., 112

    for (int tile_n = blockIdx.x; tile_n < num_n_tiles; tile_n += gridDim.x)
    {
        const int n0 = tile_n * N_TILE;

        FragC acc_total[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc_total[j][0] = acc_total[j][1] = acc_total[j][2] = acc_total[j][3] = 0.0f;

        // Iterate over 128-element quantization groups along K
        for (int grp = 0; grp < num_groups; ++grp)
        {
            const int k_grp = grp << 7;

            // 1. Load A[0..M-1, k_grp..k_grp+127] into sh.kloop.a (256 int4s -> 2 per thread)
            int4* dst_a = reinterpret_cast<int4*>(sh.kloop.a);
            #pragma unroll
            for (int step = 0; step < 2; ++step)
            {
                const int idx = step * 128 + tid; // 0..255
                const int m = idx >> 4;           // 0..15
                const int c = idx & 15;           // 0..15 (int4 col)
                const int c_swiz = c ^ (m & 7);
                if (m < size_m)
                    cp_async(dst_a + m * A_COLS + c_swiz,
                             reinterpret_cast<const int4*>(A + (size_t) m * size_k + k_grp) + c);
                else
                    dst_a[m * A_COLS + c_swiz] = make_int4(0, 0, 0, 0);
            }

            // 2. Load group scales W_sc[grp, n0..n0+127] (1 half/thread)
            sh.kloop.sc[tid] = W_sc[(size_t) grp * n_alloc + n0 + tid];

            // 3. Prefetch stage 0 of W_i8 (s = 0 -> k = k_grp + 0..15) with L2::evict_first
            cp_async_stream(
                &sh.kloop.w[0][w_k_loc][w_n_off],
                W_i8 + (size_t)(k_grp + w_k_loc) * n_alloc + n0 + w_n_off
            );
            cp_async_fence();
            cp_async_wait<0>();
            __syncthreads();

            // Zero group-local FP32 accumulators (scales are factored outside the 8 inner MMAs!)
            FragC acc_grp[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                acc_grp[j][0] = acc_grp[j][1] = acc_grp[j][2] = acc_grp[j][3] = 0.0f;

            // 4. Inner 8 steps of K_STEP = 16 (double-buffered sh.kloop.w)
            #pragma unroll
            for (int s = 0; s < 8; ++s)
            {
                const int cur = s & 1;
                const int nxt = cur ^ 1;
                if (s < 7)
                {
                    const int k_nxt = k_grp + ((s + 1) << 4);
                    cp_async_stream(
                        &sh.kloop.w[nxt][w_k_loc][w_n_off],
                        W_i8 + (size_t)(k_nxt + w_k_loc) * n_alloc + n0 + w_n_off
                    );
                    cp_async_fence();
                }

                // Load FragA via ldmatrix.x4 from XOR-swizzled sh.kloop.a
                const int a_c = (s << 1) + ld_c0;
                const int a_swiz = a_c ^ (ld_r & 7);
                FragA frag_a;
                ldsm4(frag_a, reinterpret_cast<const int4*>(sh.kloop.a) + ld_r * A_COLS + a_swiz);

                // Dequant 4 m16n8 sub-tiles from sh.kloop.w[cur] directly into FragB and run MMA!
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    const int n_col = warp_n0 + j * 8 + b_n_in_8;
                    float w0 = (float) sh.kloop.w[cur][b_k_lo + 0][n_col];
                    float w1 = (float) sh.kloop.w[cur][b_k_lo + 1][n_col];
                    float w2 = (float) sh.kloop.w[cur][b_k_lo + 8][n_col];
                    float w3 = (float) sh.kloop.w[cur][b_k_lo + 9][n_col];
                    FragB frag_b;
                    frag_b[0] = __floats2half2_rn(w0, w1);
                    frag_b[1] = __floats2half2_rn(w2, w3);
                    ptx_mma_m16n8k16(frag_a, frag_b, acc_grp[j]);
                }

                if (s < 7)
                {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }

            // 5. Multiply group FP32 accumulators by group scale ONCE and fold into acc_total!
            #pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                const int col0 = warp_n0 + j * 8 + c_col_in_8;
                const float sc0 = __half2float(sh.kloop.sc[col0]);
                const float sc1 = __half2float(sh.kloop.sc[col0 + 1]);
                acc_total[j][0] = fmaf(acc_grp[j][0], sc0, acc_total[j][0]);
                acc_total[j][1] = fmaf(acc_grp[j][1], sc1, acc_total[j][1]);
                acc_total[j][2] = fmaf(acc_grp[j][2], sc0, acc_total[j][2]);
                acc_total[j][3] = fmaf(acc_grp[j][3], sc1, acc_total[j][3]);
            }
            __syncthreads(); // ensure sh.kloop is completely consumed before next grp or epil!
        }

        // --- Epilogue: stage 128 columns into sh.epil, mask invalid cols, update running Top-16 ---
        {
            const int g_col = n0 + tid;
            int32_t tok_id = -1;
            if (g_col < n_active)
            {
                int64_t cid = cols[g_col];
                if (cid >= 0 && cid < vocab_size) tok_id = (int32_t) cid;
            }
            sh.epil.tok[tid] = tok_id;
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const int col0 = warp_n0 + j * 8 + c_col_in_8;
            const int col1 = col0 + 1;
            const bool valid0 = (sh.epil.tok[col0] >= 0);
            const bool valid1 = (sh.epil.tok[col1] >= 0);
            const float b0 = (bias && valid0) ? bias[n0 + col0] : 0.0f;
            const float b1 = (bias && valid1) ? bias[n0 + col1] : 0.0f;

            sh.epil.out[c_row0][col0] = valid0 ? (acc_total[j][0] + b0) : -INFINITY;
            sh.epil.out[c_row0][col1] = valid1 ? (acc_total[j][1] + b1) : -INFINITY;
            sh.epil.out[c_row1][col0] = valid0 ? (acc_total[j][2] + b0) : -INFINITY;
            sh.epil.out[c_row1][col1] = valid1 ? (acc_total[j][3] + b1) : -INFINITY;
        }
        __syncthreads();

        // Each warp merges 128 new candidates + 16 running candidates into cta_top[m] for its rows!
        // 4 warps handle rows m = warp_id, warp_id+4, warp_id+8, warp_id+12.
        for (int m = warp_id; m < size_m; m += 4)
        {
            float   rv[5];
            int32_t rt[5];
            #pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                const int col = lane_id + k * 32;
                rv[k] = sh.epil.out[m][col];
                rt[k] = sh.epil.tok[col];
            }
            if (lane_id < SP_TOPK)
            {
                rv[4] = cta_top_v[m][lane_id];
                rt[4] = cta_top_c[m][lane_id];
            }
            else
            {
                rv[4] = -INFINITY;
                rt[4] = -1;
            }

            // 16 exact warp-argmax passes (~0.1 us/row!)
            #pragma unroll
            for (int r = 0; r < SP_TOPK; ++r)
            {
                float best_v = rv[0];
                int32_t best_t = rt[0];
                int best_slot = 0;
                #pragma unroll
                for (int s = 1; s < 5; ++s)
                {
                    if (rv[s] > best_v)
                    {
                        best_v = rv[s];
                        best_t = rt[s];
                        best_slot = s;
                    }
                }
                float wv = best_v;
                int32_t wt = best_t;
                int wlane = lane_id;
                warp_argmax_lane(wv, wt, wlane);

                if (lane_id == 0)
                {
                    cta_top_v[m][r] = wv;
                    cta_top_c[m][r] = wt;
                }
                if (lane_id == wlane)
                {
                    if (best_slot == 0) rv[0] = -INFINITY;
                    else if (best_slot == 1) rv[1] = -INFINITY;
                    else if (best_slot == 2) rv[2] = -INFINITY;
                    else if (best_slot == 3) rv[3] = -INFINITY;
                    else rv[4] = -INFINITY;
                }
            }
        }
        __syncthreads(); // ensure sh.epil is free before next persistent tile_n enters sh.kloop!
    }

    // Write this CTA's final Top-16 per row with monotone transforms applied ONLY to the 16 winners!
    const int total_out = size_m * SP_TOPK;
    const size_t cta_base = (size_t) blockIdx.x * total_out;
    for (int idx = tid; idx < total_out; idx += 128)
    {
        const int m = idx >> 4;
        const int r = idx & 15;
        float v = apply_monotone_transforms(
            cta_top_v[m][r], head_pre_scale, head_softcap, head_post_scale, draft_scale, draft_softcap);
        part_v[cta_base + idx] = v;
        part_c[cta_base + idx] = cta_top_c[m][r];
    }
}

// =================================================================================================
// Stage 2: Exact Top-16 Merge across num_ctas (<= 136) partial results per row
//   Grid: size_m CTAs (15 CTAs), 256 threads/CTA (8 warps)
//   Each warp finds Top-16 of its slice, then warp 0 merges 8 * 16 = 128 -> exact final Top-16!
// =================================================================================================
__global__ __launch_bounds__(256)
void glimmer_sparse_topk16_merge_kernel
(
    const float* __restrict__ part_v,        // [num_ctas, size_m, 16]
    const int32_t* __restrict__ part_c,      // [num_ctas, size_m, 16]
    float* __restrict__ out_unary,           // [size_m, 16] fp32
    int64_t* __restrict__ out_cands,         // [size_m, 16] int64
    const int num_ctas,
    const int size_m
)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int row_stride = size_m * SP_TOPK;
    const int total_cands = num_ctas * SP_TOPK; // <= 136 * 16 = 2176

    // Stage all total_cands (<= 2176 -> 17.4 KB SMEM) and extract exact Top-16 via 16 block-wide argmax passes (~3 us)
    __shared__ float   s_all_v[SP_MAX_CTAS * SP_TOPK];
    __shared__ int32_t s_all_c[SP_MAX_CTAS * SP_TOPK];
    __shared__ float   s_bmax_v[8];
    __shared__ int32_t s_bmax_c[8];
    __shared__ int32_t s_bmax_idx[8];

    for (int i = tid; i < total_cands; i += 256)
    {
        const int cta = i >> 4;
        const int r   = i & 15;
        const size_t off = (size_t) cta * row_stride + m * SP_TOPK + r;
        s_all_v[i] = part_v[off];
        s_all_c[i] = part_c[off];
    }
    __syncthreads();

    // 16 exact block-wide argmax extractions over s_all_v[0..total_cands-1]
    for (int rank = 0; rank < SP_TOPK; ++rank)
    {
        float best_v = -INFINITY;
        int32_t best_c = -1;
        int32_t best_i = -1;

        for (int i = tid; i < total_cands; i += 256)
        {
            float v = s_all_v[i];
            if (v > best_v)
            {
                best_v = v;
                best_c = s_all_c[i];
                best_i = i;
            }
        }

        // Warp reduce
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            float ov   = __shfl_xor_sync(0xffffffffu, best_v, offset);
            int32_t oc = __shfl_xor_sync(0xffffffffu, best_c, offset);
            int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
            if (ov > best_v || (ov == best_v && oi >= 0 && (best_i < 0 || oi < best_i)))
            {
                best_v = ov;
                best_c = oc;
                best_i = oi;
            }
        }
        if (lane == 0)
        {
            s_bmax_v[warp] = best_v;
            s_bmax_c[warp] = best_c;
            s_bmax_idx[warp] = best_i;
        }
        __syncthreads();

        if (warp == 0)
        {
            float wv   = (lane < 8) ? s_bmax_v[lane]   : -INFINITY;
            int32_t wc = (lane < 8) ? s_bmax_c[lane]   : -1;
            int32_t wi = (lane < 8) ? s_bmax_idx[lane] : -1;
            #pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1)
            {
                float ov   = __shfl_xor_sync(0xffffffffu, wv, offset);
                int32_t oc = __shfl_xor_sync(0xffffffffu, wc, offset);
                int32_t oi = __shfl_xor_sync(0xffffffffu, wi, offset);
                if (ov > wv || (ov == wv && oi >= 0 && (wi < 0 || oi < wi)))
                {
                    wv = ov; wc = oc; wi = oi;
                }
            }
            if (lane == 0)
            {
                out_unary[m * SP_TOPK + rank] = wv;
                out_cands[m * SP_TOPK + rank] = (int64_t) wc;
                if (wi >= 0) s_all_v[wi] = -INFINITY;
            }
        }
        __syncthreads();
    }
}

} // anonymous namespace

void glimmer_sparse_head_m16_topk16
(
    const at::Tensor& x,
    const at::Tensor& weight_i8,
    const at::Tensor& weight_scale,
    const c10::optional<at::Tensor>& bias,
    const at::Tensor& cols,
    int64_t n_active,
    int64_t vocab_size,
    at::Tensor& out_unary,
    at::Tensor& out_cands,
    float head_pre_scale,
    float head_softcap,
    float head_post_scale,
    float draft_scale,
    float draft_softcap
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(x.is_contiguous() && x.dtype() == at::kHalf, "glimmer_sparse_head_m16_topk16: x must be contiguous fp16");
    TORCH_CHECK(weight_i8.is_contiguous() && weight_i8.dtype() == at::kChar && weight_i8.dim() == 2,
                "glimmer_sparse_head_m16_topk16: weight_i8 must be contiguous int8 [K, N_alloc]");
    TORCH_CHECK(weight_scale.is_contiguous() && weight_scale.dtype() == at::kHalf && weight_scale.dim() == 2,
                "glimmer_sparse_head_m16_topk16: weight_scale must be contiguous fp16 [K/128, N_alloc]");
    TORCH_CHECK(cols.is_contiguous() && cols.dtype() == at::kLong,
                "glimmer_sparse_head_m16_topk16: cols must be contiguous int64");
    TORCH_CHECK(out_unary.is_contiguous() && out_unary.dtype() == at::kFloat,
                "glimmer_sparse_head_m16_topk16: out_unary must be contiguous fp32");
    TORCH_CHECK(out_cands.is_contiguous() && out_cands.dtype() == at::kLong,
                "glimmer_sparse_head_m16_topk16: out_cands must be contiguous int64");

    const int size_k  = (int) weight_i8.size(0);
    const int n_alloc = (int) weight_i8.size(1);
    const int size_m  = (int) (x.numel() / size_k);

    TORCH_CHECK(size_m >= 1 && size_m <= 16, "glimmer_sparse_head_m16_topk16: M must be in [1..16]");
    TORCH_CHECK((size_k % 128) == 0 && (n_alloc % 128) == 0,
                "glimmer_sparse_head_m16_topk16: K and N_alloc must be multiples of 128");
    TORCH_CHECK(weight_scale.size(0) == size_k / 128 && weight_scale.size(1) == n_alloc,
                "glimmer_sparse_head_m16_topk16: weight_scale shape mismatch");
    TORCH_CHECK(n_active >= 16 && n_active <= n_alloc && cols.numel() >= n_active,
                "glimmer_sparse_head_m16_topk16: invalid n_active or cols");
    TORCH_CHECK(out_unary.numel() == (int64_t) size_m * SP_TOPK && out_cands.numel() == (int64_t) size_m * SP_TOPK,
                "glimmer_sparse_head_m16_topk16: output shape mismatch");

    const float* bias_ptr = nullptr;
    if (bias.has_value())
    {
        TORCH_CHECK(bias.value().is_contiguous() && bias.value().dtype() == at::kFloat && bias.value().numel() >= n_alloc,
                    "glimmer_sparse_head_m16_topk16: bias must be contiguous fp32 [>= N_alloc]");
        bias_ptr = (const float*) bias.value().data_ptr();
    }

    const int num_n_tiles = (int) ((n_active + 127) / 128);
    const int num_ctas = (num_n_tiles < SP_MAX_CTAS) ? num_n_tiles : SP_MAX_CTAS;

    // Carve 278 KB partial buffers out of pre-allocated 16 MB DevCtx workspace (100% Graph-safe!)
    uint8_t* ws = (uint8_t*) DevCtx::instance().get_ws(x.device().index());
    TORCH_CHECK(ws != nullptr, "glimmer_sparse_head_m16_topk16: DevCtx workspace unavailable");
    const size_t part_elems = (size_t) num_ctas * size_m * SP_TOPK;
    const size_t part_bytes = ((part_elems * sizeof(float) + 255) & ~(size_t)255);
    float*   part_v = reinterpret_cast<float*>(ws);
    int32_t* part_c = reinterpret_cast<int32_t*>(ws + part_bytes);

    glimmer_sparse_head_i8_m16_topk16_kernel<<<num_ctas, 128, 0, stream>>>(
        (const half*) x.data_ptr(),
        (const int8_t*) weight_i8.data_ptr(),
        (const half*) weight_scale.data_ptr(),
        bias_ptr,
        (const int64_t*) cols.data_ptr(),
        part_v,
        part_c,
        size_m, size_k, n_alloc, (int) n_active, (int) vocab_size,
        head_pre_scale, head_softcap, head_post_scale, draft_scale, draft_softcap
    );

    glimmer_sparse_topk16_merge_kernel<<<size_m, 256, 0, stream>>>(
        part_v, part_c,
        (float*) out_unary.data_ptr(),
        (int64_t*) out_cands.data_ptr(),
        num_ctas, size_m
    );
    cuda_check(cudaPeekAtLastError());
}

#endif
