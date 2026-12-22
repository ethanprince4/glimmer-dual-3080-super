#include "glimmer_mlp_sparse_m16_sol.cuh"
#include "sol_ptx_l2.cuh"

namespace {

#define SP_D __device__ __forceinline__
constexpr uint32_t Full = 0xffffffffu;
constexpr int Chunk = 4;

SP_D int laneid() { return threadIdx.x & 31; }
SP_D int swizzle(int row, int vec) { return row * 8 + (vec ^ (row & 7)); }
SP_D int producer(int chunk) { return (chunk & 1) * 128; }
SP_D int col_out(int warp, int frag, int lane) { return warp * 16 + frag * 8 + 2 * (lane & 3); }

SP_D float h32(float x) {
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1)
        x = fmaf(x, (laneid() & i) ? -1.f : 1.f, __shfl_xor_sync(Full, x, i));
    return x * 0.17677669529663688f;
}

SP_D float4 had128(float4 v) {
    float a = v.x + v.y, b = v.x - v.y, c = v.z + v.w, d = v.z - v.w;
    return make_float4(h32(a + c) * .5f, h32(b + d) * .5f, h32(a - c) * .5f, h32(b - d) * .5f);
}

// Exact orthonormal H_16 across each 4-lane tile group (zero cross-tile mixing)
SP_D float4 had16(float4 v) {
    float a = v.x + v.y, b = v.x - v.y, c = v.z + v.w, d = v.z - v.w;
    v.x = a + c; v.y = b + d; v.z = a - c; v.w = b - d;
    #pragma unroll
    for (int i = 1; i < 4; i <<= 1) {
        const float sign = (laneid() & i) ? -1.f : 1.f;
        v.x = fmaf(v.x, sign, __shfl_xor_sync(Full, v.x, i));
        v.y = fmaf(v.y, sign, __shfl_xor_sync(Full, v.y, i));
        v.z = fmaf(v.z, sign, __shfl_xor_sync(Full, v.z, i));
        v.w = fmaf(v.w, sign, __shfl_xor_sync(Full, v.w, i));
    }
    return make_float4(v.x * 0.25f, v.y * 0.25f, v.z * 0.25f, v.w * 0.25f);
}

SP_D float4 read4(const half* p) {
    const half2* q = reinterpret_cast<const half2*>(p);
    float2 lo = __half22float2(q[0]), hi = __half22float2(q[1]);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

SP_D void write4(half* p, float4 x) {
    half2* q = reinterpret_cast<half2*>(p);
    q[0] = __floats2half2_rn(x.x, x.y);
    q[1] = __floats2half2_rn(x.z, x.w);
}

SP_D float sp_silu(float x) { return x / (1.0f + __expf(-x)); }

SP_D uint4 matrix4(const void* ptr) {
    uint4 a;
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(addr));
    return a;
}

SP_D void mma_half(uint4 a, uint2 b, uint2& c) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
                 : "+r"(c.x), "+r"(c.y)
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

SP_D float low_h(uint32_t x)  { return __half2float(__ushort_as_half(static_cast<unsigned short>(x))); }
SP_D float high_h(uint32_t x) { return low_h(x >> 16); }

SP_D uint32_t mul1_pair(uint32_t a, uint32_t b) {
    uint32_t s0 = __dp4a(a * 0x83dcd12du, 0x01010101u, 0x6400u);
    uint32_t s1 = __dp4a(b * 0x83dcd12du, 0x01010101u, 0x6400u);
    const uint32_t v = __byte_perm(s0, s1, 0x5410u);
    const uint32_t scale_h2 = 0x1eee1eeeu;
    const uint32_t bias_h2  = 0xc931c931u;
    uint32_t result;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(result) : "r"(v), "r"(scale_h2), "r"(bias_h2));
    return result;
}

SP_D uint4 decode_k4(uint32_t b) {
    const uint32_t a = __shfl_sync(Full, b, (laneid() + 31) & 31);
    const uint32_t m = __funnelshift_r(b, a, 20);
    return make_uint4(
        mul1_pair((m >> 8) & 65535u, (m >> 4) & 65535u),
        mul1_pair(m & 65535u, b >> 16),
        mul1_pair((b >> 12) & 65535u, (b >> 8) & 65535u),
        mul1_pair((b >> 4) & 65535u, b & 65535u));
}

struct Stages { uint4 a[3][128]; }; // 6,144 B
union SolEpilShared {
    Stages st;
    float  sh_f[8][136]; // 4,352 B (padded stride 136 -> zero bank conflicts, <= 6,144 B!)
};
static_assert(sizeof(SolEpilShared) == 6144);

struct Packet { uint32_t x[Chunk]; };
struct Sum    { float4 c[2]; };

SP_D void fold(uint2 (&sub)[2], Sum& sum) {
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint2 a = sub[j];
        float4& r = sum.c[j];
        r.x += low_h(a.x);
        r.y += high_h(a.x);
        r.z += low_h(a.y);
        r.w += high_h(a.y);
        sub[j] = make_uint2(0, 0);
    }
}

SP_D void issue_a_strided(Stages& s, const half* x, int size_m, int stride_k, int tid, int ck, int buf_idx) {
    if ((tid & 128) == producer(ck)) {
        const int v = tid & 127;
        const int row = v >> 3;
        const int col = v & 7;
        const bool valid = (row < size_m);
        sol_bw::cp16_256b(
            s.a[buf_idx] + swizzle(row, col),
            valid ? (x + size_t(row) * stride_k + ck * 64 + col * 8) : x,
            valid);
    }
    sol_bw::cp_commit();
}

SP_D Packet issue_b_ef(const uint32_t* base, size_t stride, int ck, uint64_t ef_policy) {
    Packet p;
    #pragma unroll
    for (int j = 0; j < Chunk; ++j)
        p.x[j] = sol_bw::ldg_ef_256b(base + size_t(ck * Chunk + j) * stride, ef_policy);
    return p;
}

// =================================================================================================
// Stage 0: Input Hadamard (reads x once -> guh[0] & guh[1]) + Zero-Launch Meta Reset
// =================================================================================================
__global__ __launch_bounds__(256, 4)
void glimmer_sp_sol_had_in_gu_kernel(
    const half* __restrict__ x,
    half* __restrict__ guh,
    const half* __restrict__ suh_g,
    const half* __restrict__ suh_u,
    GlimmerSparseMlpSolMeta* __restrict__ meta,
    int size_m,
    int hidden_size)
{
    if (blockIdx.x == 0) {
        const int tid = threadIdx.x;
        if (tid < GLIMMER_SP_MASK32_WORDS)
            meta->active_tile_mask[tid] = 0u;
        else if (tid < GLIMMER_SP_MASK32_WORDS + GLIMMER_SP_BMASK_WORDS)
            meta->active_block_mask[tid - GLIMMER_SP_MASK32_WORDS] = 0u;
        else if (tid == GLIMMER_SP_MASK32_WORDS + GLIMMER_SP_BMASK_WORDS)
            meta->n_active_tiles = 0;
        else if (tid == GLIMMER_SP_MASK32_WORDS + GLIMMER_SP_BMASK_WORDS + 1)
            meta->n_active_blocks = 0;
    }

    const int blocks_k = hidden_size >> 7;
    const int w = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (w >= size_m * blocks_k) return;

    const int m = w / blocks_k;
    const int k0 = (w - m * blocks_k) << 7;
    const int lane = laneid();
    const size_t off = size_t(m) * hidden_size + k0 + (lane << 2);

    float4 xv = read4(x + off);
    float4 sg = read4(suh_g + k0 + (lane << 2));
    float4 su = read4(suh_u + k0 + (lane << 2));
    write4(guh + off, had128(make_float4(xv.x * sg.x, xv.y * sg.y, xv.z * sg.z, xv.w * sg.w)));
    write4(guh + size_t(size_m) * hidden_size + off,
           had128(make_float4(xv.x * su.x, xv.y * su.y, xv.z * su.z, xv.w * su.w)));
}

// =================================================================================================
// Stage A: Dense 8-Warp Pipe86-SOL gate_proj (ks=1, 256t, <=64 regs, 8-K-tile B prefetch, L2::EF)
// =================================================================================================
template <int METRIC>
__global__ __launch_bounds__(256, 4)
void glimmer_sp_sol_gate_ks1_kernel(
    const half* __restrict__ A_gate,
    const uint32_t* __restrict__ B_gate,
    const half* __restrict__ svh_gate,
    half* __restrict__ silu_gate_out,
    GlimmerSparseMlpSolMeta* __restrict__ meta,
    int size_m,
    int size_k,
    int size_n,
    float threshold)
{
    __shared__ SolEpilShared sm;
    const uint64_t ef = sol_bw::l2_evict_first_policy();

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = laneid();
    const int tile_n = blockIdx.x;
    const int n0     = tile_n * 128;
    if (n0 >= size_n) return;

    const int n_chunks  = size_k >> 6;
    const size_t stride = size_t(size_n) * 2;
    const uint32_t* b   = B_gate + size_t(tile_n * 8 + warp) * 32 + lane;

    issue_a_strided(sm.st, A_gate, size_m, size_k, tid, 0, 0);
    Packet cur  = issue_b_ef(b, stride, 0, ef);
    issue_a_strided(sm.st, A_gate, size_m, size_k, tid, 1, 1);
    Packet next = issue_b_ef(b, stride, 1, ef);

    Sum sum{};
    uint2 sub[2] = {};

    #pragma unroll 1
    for (int j = 0; j < n_chunks; ++j) {
        Packet future{};
        if (j + 2 < n_chunks) future = issue_b_ef(b, stride, j + 2, ef);
        sol_bw::cp_wait<1>();
        __syncthreads();
        if (j + 2 < n_chunks) issue_a_strided(sm.st, A_gate, size_m, size_k, tid, j + 2, (j + 2) % 3);
        else sol_bw::cp_commit();

        #pragma unroll
        for (int t = 0; t < Chunk; ++t) {
            uint4 fa = matrix4(sm.st.a[j % 3] + swizzle(lane & 15, t * 2 + (lane >> 4)));
            uint4 fb = decode_k4(cur.x[t]);
            mma_half(fa, make_uint2(fb.x, fb.y), sub[0]);
            mma_half(fa, make_uint2(fb.z, fb.w), sub[1]);
        }
        if ((j & 3) == 3 || j == n_chunks - 1) fold(sub, sum);
        cur  = next;
        next = future;
    }
    sol_bw::cp_wait<0>();

    const int r0 = lane >> 2;
    const int lc = n0 + (lane << 2);
    const float4 sc = read4(svh_gate + lc);
    float lane_stat = 0.0f;

    #pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float* dst = &sm.sh_f[r0][col_out(warp, j, lane)];
            dst[0] = (pass == 0) ? sum.c[j].x : sum.c[j].z;
            dst[1] = (pass == 0) ? sum.c[j].y : sum.c[j].w;
        }
        __syncthreads();

        const int m = pass * 8 + warp;
        if (m < size_m) {
            float4 v = had128(*reinterpret_cast<const float4*>(&sm.sh_f[warp][lane << 2]));
            v.x = sp_silu(v.x * sc.x);
            v.y = sp_silu(v.y * sc.y);
            v.z = sp_silu(v.z * sc.z);
            v.w = sp_silu(v.w * sc.w);
            write4(silu_gate_out + size_t(m) * size_n + lc, v);

            if constexpr (METRIC == GLIMMER_SP_METRIC_MAX_ABS) {
                float rmax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                lane_stat = fmaxf(lane_stat, rmax);
            } else {
                lane_stat += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
    }

    if constexpr (METRIC == GLIMMER_SP_METRIC_MAX_ABS) {
        lane_stat = fmaxf(lane_stat, __shfl_xor_sync(Full, lane_stat, 1));
        lane_stat = fmaxf(lane_stat, __shfl_xor_sync(Full, lane_stat, 2));
    } else {
        lane_stat += __shfl_xor_sync(Full, lane_stat, 1);
        lane_stat += __shfl_xor_sync(Full, lane_stat, 2);
    }

    __syncthreads();
    if ((lane & 3) == 0)
        sm.sh_f[warp][lane >> 2] = lane_stat;
    __syncthreads();

    if (tid == 0) {
        const float thresh_tile_sq = threshold * threshold * float(size_m * 16);
        const float thresh_blk_sq  = threshold * threshold * float(size_m * 128);
        uint32_t local_bits = 0u;
        float blk_stat = 0.0f;

        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            float st = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if constexpr (METRIC == GLIMMER_SP_METRIC_MAX_ABS)
                    st = fmaxf(st, sm.sh_f[w][s]);
                else
                    st += sm.sh_f[w][s];
            }
            if constexpr (METRIC == GLIMMER_SP_METRIC_MAX_ABS)
                blk_stat = fmaxf(blk_stat, st);
            else
                blk_stat += st;

            const bool is_live = (threshold <= 0.0f) ? true
                : (METRIC == GLIMMER_SP_METRIC_MAX_ABS ? (st >= threshold) : (st >= thresh_tile_sq));
            if (is_live) local_bits |= (1u << s);
        }

        if (local_bits != 0u) {
            atomicOr(&meta->active_tile_mask[tile_n >> 2], local_bits << ((tile_n & 3) * 8));
            int dst_slot = atomicAdd(&meta->n_active_tiles, __popc(local_bits));
            #pragma unroll
            for (int s = 0; s < 8; ++s)
                if (local_bits & (1u << s))
                    meta->active_tiles[dst_slot++] = static_cast<uint16_t>(tile_n * 8 + s);
        }

        const bool blk_live = (threshold <= 0.0f) ? true
            : (METRIC == GLIMMER_SP_METRIC_MAX_ABS ? (blk_stat >= threshold) : (blk_stat >= thresh_blk_sq));
        if (blk_live) {
            atomicOr(&meta->active_block_mask[tile_n >> 5], 1u << (tile_n & 31));
            int b_slot = atomicAdd(&meta->n_active_blocks, 1);
            meta->active_blocks[b_slot] = static_cast<uint16_t>(tile_n);
        }
    }
}

// =================================================================================================
// Stage B1 (Mode 0: H128 Block-Skipping): 8-Warp Pipe86-SOL Sparse up_proj + Fused SwiGLU + H128
// =================================================================================================
__global__ __launch_bounds__(256, 4)
void glimmer_sp_sol_up_h128_kernel(
    const half* __restrict__ A_up,
    const uint32_t* __restrict__ B_up,
    const half* __restrict__ svh_up,
    const half* __restrict__ silu_gate,
    const half* __restrict__ suh_down,
    const GlimmerSparseMlpSolMeta* __restrict__ meta,
    half* __restrict__ down_xh_blk,
    int size_m,
    int size_k,
    int size_n)
{
    const int n_blk = meta->n_active_blocks;
    if (int(blockIdx.x) >= n_blk) return;

    __shared__ SolEpilShared sm;
    const uint64_t ef = sol_bw::l2_evict_first_policy();

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = laneid();

    const int blk_slot   = int(blockIdx.x);
    const int orig_block = int(meta->active_blocks[blk_slot]);
    const int n0         = orig_block * 128;

    const int n_chunks  = size_k >> 6;
    const size_t stride = size_t(size_n) * 2;
    const uint32_t* b   = B_up + size_t(orig_block * 8 + warp) * 32 + lane;

    issue_a_strided(sm.st, A_up, size_m, size_k, tid, 0, 0);
    Packet cur  = issue_b_ef(b, stride, 0, ef);
    issue_a_strided(sm.st, A_up, size_m, size_k, tid, 1, 1);
    Packet next = issue_b_ef(b, stride, 1, ef);

    Sum sum{};
    uint2 sub[2] = {};

    #pragma unroll 1
    for (int j = 0; j < n_chunks; ++j) {
        Packet future{};
        if (j + 2 < n_chunks) future = issue_b_ef(b, stride, j + 2, ef);
        sol_bw::cp_wait<1>();
        __syncthreads();
        if (j + 2 < n_chunks) issue_a_strided(sm.st, A_up, size_m, size_k, tid, j + 2, (j + 2) % 3);
        else sol_bw::cp_commit();

        #pragma unroll
        for (int t = 0; t < Chunk; ++t) {
            uint4 fa = matrix4(sm.st.a[j % 3] + swizzle(lane & 15, t * 2 + (lane >> 4)));
            uint4 fb = decode_k4(cur.x[t]);
            mma_half(fa, make_uint2(fb.x, fb.y), sub[0]);
            mma_half(fa, make_uint2(fb.z, fb.w), sub[1]);
        }
        if ((j & 3) == 3 || j == n_chunks - 1) fold(sub, sum);
        cur  = next;
        next = future;
    }
    sol_bw::cp_wait<0>();

    const int r0 = lane >> 2;
    const int lc = n0 + (lane << 2);
    const float4 sv_u = read4(svh_up + lc);
    const float4 sd   = read4(suh_down + lc);
    half* blk_dst     = down_xh_blk + size_t(blk_slot) * size_m * 128;

    #pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float* dst = &sm.sh_f[r0][col_out(warp, j, lane)];
            dst[0] = (pass == 0) ? sum.c[j].x : sum.c[j].z;
            dst[1] = (pass == 0) ? sum.c[j].y : sum.c[j].w;
        }
        __syncthreads();

        const int m = pass * 8 + warp;
        if (m < size_m) {
            float4 u = had128(*reinterpret_cast<const float4*>(&sm.sh_f[warp][lane << 2]));
            float4 sg = read4(silu_gate + size_t(m) * size_n + lc);
            float4 a = make_float4(
                sg.x * (u.x * sv_u.x) * sd.x,
                sg.y * (u.y * sv_u.y) * sd.y,
                sg.z * (u.z * sv_u.z) * sd.z,
                sg.w * (u.w * sv_u.w) * sd.w);
            write4(blk_dst + size_t(m) * 128 + (lane << 2), had128(a));
        }
    }
}

// =================================================================================================
// Stage B1 (Mode 1: H16 Tile-Skipping): 8-Warp Pipe86-SOL Sparse up_proj + Fused SwiGLU + H16
// =================================================================================================
__global__ __launch_bounds__(256, 4)
void glimmer_sp_sol_up_h16_kernel(
    const half* __restrict__ A_up,
    const uint32_t* __restrict__ B_up,
    const half* __restrict__ svh_up,
    const half* __restrict__ silu_gate,
    const half* __restrict__ suh_down,
    const GlimmerSparseMlpSolMeta* __restrict__ meta,
    half* __restrict__ down_xh_tiles,
    int size_m,
    int size_k,
    int size_n)
{
    const int n_tiles   = meta->n_active_tiles;
    const int cta_slot0 = int(blockIdx.x) * 8;
    if (cta_slot0 >= n_tiles) return;

    __shared__ SolEpilShared sm;
    const uint64_t ef = sol_bw::l2_evict_first_policy();

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = laneid();

    const int my_slot  = cta_slot0 + warp;
    const bool t_valid = (my_slot < n_tiles);
    const int my_tile  = t_valid ? int(meta->active_tiles[my_slot]) : 0;

    const int n_chunks  = size_k >> 6;
    const size_t stride = size_t(size_n) * 2;
    const uint32_t* b   = B_up + size_t(my_tile) * 32 + lane;

    auto issue_b_pred = [&](int ck) -> Packet {
        Packet p{};
        if (t_valid) {
            #pragma unroll
            for (int j = 0; j < Chunk; ++j)
                p.x[j] = sol_bw::ldg_ef_256b(b + size_t(ck * Chunk + j) * stride, ef);
        }
        return p;
    };

    issue_a_strided(sm.st, A_up, size_m, size_k, tid, 0, 0);
    Packet cur  = issue_b_pred(0);
    issue_a_strided(sm.st, A_up, size_m, size_k, tid, 1, 1);
    Packet next = issue_b_pred(1);

    Sum sum{};
    uint2 sub[2] = {};

    #pragma unroll 1
    for (int j = 0; j < n_chunks; ++j) {
        Packet future{};
        if (j + 2 < n_chunks) future = issue_b_pred(j + 2);
        sol_bw::cp_wait<1>();
        __syncthreads();
        if (j + 2 < n_chunks) issue_a_strided(sm.st, A_up, size_m, size_k, tid, j + 2, (j + 2) % 3);
        else sol_bw::cp_commit();

        #pragma unroll
        for (int t = 0; t < Chunk; ++t) {
            uint4 fa = matrix4(sm.st.a[j % 3] + swizzle(lane & 15, t * 2 + (lane >> 4)));
            uint4 fb = decode_k4(cur.x[t]);
            mma_half(fa, make_uint2(fb.x, fb.y), sub[0]);
            mma_half(fa, make_uint2(fb.z, fb.w), sub[1]);
        }
        if ((j & 3) == 3 || j == n_chunks - 1) fold(sub, sum);
        cur  = next;
        next = future;
    }
    sol_bw::cp_wait<0>();

    const int r0           = lane >> 2;
    const int sub_tile     = lane >> 2;
    const int lane_in_tile = lane & 3;
    const int local_slot   = cta_slot0 + sub_tile;
    const int chunk4       = local_slot >> 2;
    const int sub4         = local_slot & 3;
    const int n_chunks4    = (n_tiles + 3) >> 2;
    const bool slot_live   = (local_slot < n_tiles);
    const bool chunk_live  = (chunk4 < n_chunks4);
    const int g_tile       = slot_live ? int(meta->active_tiles[local_slot]) : 0;
    const int g_col        = (g_tile << 4) + (lane_in_tile << 2);

    const float4 sv_u = slot_live ? read4(svh_up + g_col)   : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 sd   = slot_live ? read4(suh_down + g_col) : make_float4(0.f, 0.f, 0.f, 0.f);

    #pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float* dst = &sm.sh_f[r0][col_out(warp, j, lane)];
            dst[0] = (pass == 0) ? sum.c[j].x : sum.c[j].z;
            dst[1] = (pass == 0) ? sum.c[j].y : sum.c[j].w;
        }
        __syncthreads();

        const int m = pass * 8 + warp;
        if (m < size_m && chunk_live) {
            float4 u = had16(*reinterpret_cast<const float4*>(&sm.sh_f[warp][lane << 2]));
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
            if (slot_live) {
                float4 sg = read4(silu_gate + size_t(m) * size_n + g_col);
                a.x = sg.x * (u.x * sv_u.x) * sd.x;
                a.y = sg.y * (u.y * sv_u.y) * sd.y;
                a.z = sg.z * (u.z * sv_u.z) * sd.z;
                a.w = sg.w * (u.w * sv_u.w) * sd.w;
            }
            a = had16(a);
            const size_t dst_off = (size_t(chunk4) * size_m + m) * 64 + (sub4 << 4) + (lane_in_tile << 2);
            write4(down_xh_tiles + dst_off, a);
        }
    }
}

// =================================================================================================
// Stage B2 (Mode 0: H128 Block-Skipping): 8-Warp Pipe86-SOL Sparse down_proj (L2-hot FP16 partials)
// =================================================================================================
template <bool PARTIALS_FP16>
__global__ __launch_bounds__(256, 4)
void glimmer_sp_sol_down_h128_kernel(
    const half* __restrict__ down_xh_blk,
    const uint32_t* __restrict__ B_down,
    const GlimmerSparseMlpSolMeta* __restrict__ meta,
    void* __restrict__ partials,
    int size_m,
    int size_n,
    int ksplit)
{
    __shared__ Stages st;
    const uint64_t ef = sol_bw::l2_evict_first_policy();

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = laneid();
    const int tile_n = blockIdx.x;
    const int ks_id  = blockIdx.y;
    const int n0     = tile_n * 128;
    if (n0 >= size_n) return;

    const int n_blk   = meta->n_active_blocks;
    const int blk_beg = (n_blk * ks_id) / ksplit;
    const int blk_end = (n_blk * (ks_id + 1)) / ksplit;
    const int c_beg   = blk_beg << 1;
    const int c_end   = blk_end << 1;

    Sum sum{};
    if (c_beg < c_end) {
        const size_t stride = size_t(size_n) * 2;
        const uint32_t* b_base = B_down + size_t(tile_n * 8 + warp) * 32 + lane;

        auto issue_a_ci = [&](int ci, int buf_idx) {
            if ((tid & 128) == producer(ci - c_beg)) {
                const int v = tid & 127, row = v >> 3, col = v & 7;
                const bool valid = (row < size_m);
                const half* src_blk = down_xh_blk + size_t(ci >> 1) * size_m * 128 + ((ci & 1) << 6);
                sol_bw::cp16_256b(st.a[buf_idx] + swizzle(row, col),
                                  valid ? (src_blk + size_t(row) * 128 + col * 8) : src_blk, valid);
            }
            sol_bw::cp_commit();
        };

        auto issue_b_ci = [&](int ci) -> Packet {
            const int orig_blk = int(meta->active_blocks[ci >> 1]);
            const int k_base = (orig_blk << 3) + ((ci & 1) << 2);
            Packet p;
            #pragma unroll
            for (int t = 0; t < Chunk; ++t)
                p.x[t] = sol_bw::ldg_ef_256b(b_base + size_t(k_base + t) * stride, ef);
            return p;
        };

        issue_a_ci(c_beg, 0);
        Packet cur  = issue_b_ci(c_beg);
        issue_a_ci(c_beg + 1, 1);
        Packet next = issue_b_ci(c_beg + 1);

        uint2 sub[2] = {};
        const int count = c_end - c_beg;

        #pragma unroll 1
        for (int j = 0; j < count; ++j) {
            Packet future{};
            if (j + 2 < count) future = issue_b_ci(c_beg + j + 2);
            sol_bw::cp_wait<1>();
            __syncthreads();
            if (j + 2 < count) issue_a_ci(c_beg + j + 2, (j + 2) % 3);
            else sol_bw::cp_commit();

            #pragma unroll
            for (int t = 0; t < Chunk; ++t) {
                uint4 fa = matrix4(st.a[j % 3] + swizzle(lane & 15, t * 2 + (lane >> 4)));
                uint4 fb = decode_k4(cur.x[t]);
                mma_half(fa, make_uint2(fb.x, fb.y), sub[0]);
                mma_half(fa, make_uint2(fb.z, fb.w), sub[1]);
            }
            if ((j & 3) == 3 || j == count - 1) fold(sub, sum);
            cur  = next;
            next = future;
        }
    }

    const int r0 = lane >> 2;
    const int r1 = r0 + 8;
    if constexpr (PARTIALS_FP16) {
        half* pbase = static_cast<half*>(partials) + size_t(ks_id) * size_m * size_n + n0;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = col_out(warp, j, lane);
            if (r0 < size_m) *reinterpret_cast<half2*>(pbase + size_t(r0) * size_n + c) = __floats2half2_rn(sum.c[j].x, sum.c[j].y);
            if (r1 < size_m) *reinterpret_cast<half2*>(pbase + size_t(r1) * size_n + c) = __floats2half2_rn(sum.c[j].z, sum.c[j].w);
        }
    } else {
        float* pbase = static_cast<float*>(partials) + size_t(ks_id) * size_m * size_n + n0;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = col_out(warp, j, lane);
            if (r0 < size_m) *reinterpret_cast<float2*>(pbase + size_t(r0) * size_n + c) = make_float2(sum.c[j].x, sum.c[j].y);
            if (r1 < size_m) *reinterpret_cast<float2*>(pbase + size_t(r1) * size_n + c) = make_float2(sum.c[j].z, sum.c[j].w);
        }
    }
}

// =================================================================================================
// Stage B2 (Mode 1: H16 Tile-Skipping): 8-Warp Pipe86-SOL Sparse down_proj (L2-hot FP16 partials)
// =================================================================================================
template <bool PARTIALS_FP16>
__global__ __launch_bounds__(256, 4)
void glimmer_sp_sol_down_h16_kernel(
    const half* __restrict__ down_xh_tiles,
    const uint32_t* __restrict__ B_down,
    const GlimmerSparseMlpSolMeta* __restrict__ meta,
    void* __restrict__ partials,
    int size_m,
    int size_n,
    int ksplit)
{
    __shared__ Stages st;
    const uint64_t ef = sol_bw::l2_evict_first_policy();

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = laneid();
    const int tile_n = blockIdx.x;
    const int ks_id  = blockIdx.y;
    const int n0     = tile_n * 128;
    if (n0 >= size_n) return;

    const int n_tiles  = meta->n_active_tiles;
    const int n_chunks = (n_tiles + 3) >> 2;
    const int c_beg    = (n_chunks * ks_id) / ksplit;
    const int c_end    = (n_chunks * (ks_id + 1)) / ksplit;
    const int slot_end = ((c_end << 2) < n_tiles) ? (c_end << 2) : n_tiles;

    Sum sum{};
    if (c_beg < c_end) {
        const size_t stride = size_t(size_n) * 2;
        const uint32_t* b_base = B_down + size_t(tile_n * 8 + warp) * 32 + lane;

        auto issue_a_ci = [&](int ci, int buf_idx) {
            if ((tid & 128) == producer(ci - c_beg)) {
                const int v = tid & 127, row = v >> 3, col = v & 7;
                const bool valid = (row < size_m);
                const half* src_c = down_xh_tiles + size_t(ci) * size_m * 64;
                sol_bw::cp16_256b(st.a[buf_idx] + swizzle(row, col),
                                  valid ? (src_c + size_t(row) * 64 + col * 8) : src_c, valid);
            }
            sol_bw::cp_commit();
        };

        auto issue_b_ci = [&](int ci) -> Packet {
            Packet p{};
            const int s0 = ci << 2;
            #pragma unroll
            for (int t = 0; t < Chunk; ++t) {
                if (s0 + t < slot_end) {
                    const int kt = int(meta->active_tiles[s0 + t]);
                    p.x[t] = sol_bw::ldg_ef_256b(b_base + size_t(kt) * stride, ef);
                }
            }
            return p;
        };

        const int count = c_end - c_beg;
        issue_a_ci(c_beg, 0);
        Packet cur = issue_b_ci(c_beg);
        Packet next{};
        if (count > 1) {
            issue_a_ci(c_beg + 1, 1);
            next = issue_b_ci(c_beg + 1);
        } else {
            sol_bw::cp_commit();
        }

        uint2 sub[2] = {};
        #pragma unroll 1
        for (int j = 0; j < count; ++j) {
            Packet future{};
            if (j + 2 < count) future = issue_b_ci(c_beg + j + 2);
            sol_bw::cp_wait<1>();
            __syncthreads();
            if (j + 2 < count) issue_a_ci(c_beg + j + 2, (j + 2) % 3);
            else sol_bw::cp_commit();

            const int rem = slot_end - ((c_beg + j) << 2);
            const int lim = (rem < Chunk) ? rem : Chunk;
            #pragma unroll
            for (int t = 0; t < Chunk; ++t) {
                if (t < lim) {
                    uint4 fa = matrix4(st.a[j % 3] + swizzle(lane & 15, t * 2 + (lane >> 4)));
                    uint4 fb = decode_k4(cur.x[t]);
                    mma_half(fa, make_uint2(fb.x, fb.y), sub[0]);
                    mma_half(fa, make_uint2(fb.z, fb.w), sub[1]);
                }
            }
            if ((j & 3) == 3 || j == count - 1) fold(sub, sum);
            cur  = next;
            next = future;
        }
    }

    const int r0 = lane >> 2;
    const int r1 = r0 + 8;
    if constexpr (PARTIALS_FP16) {
        half* pbase = static_cast<half*>(partials) + size_t(ks_id) * size_m * size_n + n0;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = col_out(warp, j, lane);
            if (r0 < size_m) *reinterpret_cast<half2*>(pbase + size_t(r0) * size_n + c) = __floats2half2_rn(sum.c[j].x, sum.c[j].y);
            if (r1 < size_m) *reinterpret_cast<half2*>(pbase + size_t(r1) * size_n + c) = __floats2half2_rn(sum.c[j].z, sum.c[j].w);
        }
    } else {
        float* pbase = static_cast<float*>(partials) + size_t(ks_id) * size_m * size_n + n0;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = col_out(warp, j, lane);
            if (r0 < size_m) *reinterpret_cast<float2*>(pbase + size_t(r0) * size_n + c) = make_float2(sum.c[j].x, sum.c[j].y);
            if (r1 < size_m) *reinterpret_cast<float2*>(pbase + size_t(r1) * size_n + c) = make_float2(sum.c[j].z, sum.c[j].w);
        }
    }
}

template <bool OUT_FP32, bool PARTIALS_FP16>
__global__ __launch_bounds__(256, 4)
void glimmer_sp_sol_reduce_had_out_kernel(
    const void* __restrict__ partials,
    void* __restrict__ C,
    const half* __restrict__ svh,
    int size_m,
    int size_n,
    int ksplit)
{
    const int w = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int nb128 = size_n >> 7;
    if (w >= size_m * nb128) return;
    const int m    = w / nb128;
    const int col  = (w - m * nb128) << 7;
    const int lane = laneid();

    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int ks = 0; ks < ksplit; ++ks) {
        const size_t off = (size_t(ks) * size_m + m) * size_n + col + (lane << 2);
        float4 v = PARTIALS_FP16
            ? read4(static_cast<const half*>(partials) + off)
            : *reinterpret_cast<const float4*>(static_cast<const float*>(partials) + off);
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    acc = had128(acc);
    float4 sc = read4(svh + col + (lane << 2));
    acc.x *= sc.x; acc.y *= sc.y; acc.z *= sc.z; acc.w *= sc.w;

    const size_t out_off = size_t(m) * size_n + col + (lane << 2);
    if constexpr (OUT_FP32)
        *reinterpret_cast<float4*>(static_cast<float*>(C) + out_off) = acc;
    else
        write4(static_cast<half*>(C) + out_off, acc);
}

#undef SP_D
} // namespace

void* glimmer_sparse_mlp_sol_had_in_fn() {
    return reinterpret_cast<void*>(glimmer_sp_sol_had_in_gu_kernel);
}

void* glimmer_sparse_mlp_sol_reduce_fn(bool out_fp32, bool partials_fp16) {
    if (out_fp32)
        return partials_fp16
            ? reinterpret_cast<void*>(glimmer_sp_sol_reduce_had_out_kernel<true, true>)
            : reinterpret_cast<void*>(glimmer_sp_sol_reduce_had_out_kernel<true, false>);
    return partials_fp16
        ? reinterpret_cast<void*>(glimmer_sp_sol_reduce_had_out_kernel<false, true>)
        : reinterpret_cast<void*>(glimmer_sp_sol_reduce_had_out_kernel<false, false>);
}

cudaError_t glimmer_mlp_sparse_m16_sol_launch(
    const half*     x_ptr,
    const uint16_t* B_gate, const half* suh_gate, const half* svh_gate,
    const uint16_t* B_up,   const half* suh_up,   const half* svh_up,
    const uint16_t* B_down, const half* suh_down, const half* svh_down,
    half*           guh_ptr,
    half*           silu_gate_ptr,
    half*           down_xh_ptr,
    void*           workspace_ptr,
    void*           d_ptr,
    const GlimmerSparseMlpSolConfig& cfg,
    cudaStream_t    stream)
{
    if (cfg.size_m < 1 || cfg.size_m > GLIMMER_SP_MAX_M) return cudaErrorInvalidValue;
    if (cfg.hidden_size < 128 || (cfg.hidden_size & 127) != 0) return cudaErrorInvalidValue;
    if (cfg.interm_size < 128 || (cfg.interm_size & 127) != 0) return cudaErrorInvalidValue;
    if (cfg.interm_size > GLIMMER_SP_MAX_TILES16 * 16) return cudaErrorInvalidValue;
    if (cfg.ks_down < 1 || cfg.ks_down > 32) return cudaErrorInvalidValue;
    if (!x_ptr || !B_gate || !B_up || !B_down || !guh_ptr || !silu_gate_ptr ||
        !down_xh_ptr || !workspace_ptr || !d_ptr)
        return cudaErrorInvalidValue;

    const size_t meta_bytes = (sizeof(GlimmerSparseMlpSolMeta) + 255ULL) & ~255ULL;
    auto* meta = reinterpret_cast<GlimmerSparseMlpSolMeta*>(workspace_ptr);
    void* partials = reinterpret_cast<uint8_t*>(workspace_ptr) + meta_bytes;

    const auto* B_gate32 = reinterpret_cast<const uint32_t*>(B_gate);
    const auto* B_up32   = reinterpret_cast<const uint32_t*>(B_up);
    const auto* B_down32 = reinterpret_cast<const uint32_t*>(B_down);

    const int in_warps = cfg.size_m * (cfg.hidden_size >> 7);
    glimmer_sp_sol_had_in_gu_kernel<<<(in_warps + 7) / 8, 256, 0, stream>>>(
        x_ptr, guh_ptr, suh_gate, suh_up, meta, cfg.size_m, cfg.hidden_size);

    const int nb_f = cfg.interm_size >> 7;
    if (cfg.metric == GLIMMER_SP_METRIC_RMS) {
        glimmer_sp_sol_gate_ks1_kernel<GLIMMER_SP_METRIC_RMS><<<nb_f, 256, 0, stream>>>(
            guh_ptr, B_gate32, svh_gate, silu_gate_ptr, meta,
            cfg.size_m, cfg.hidden_size, cfg.interm_size, cfg.threshold);
    } else {
        glimmer_sp_sol_gate_ks1_kernel<GLIMMER_SP_METRIC_MAX_ABS><<<nb_f, 256, 0, stream>>>(
            guh_ptr, B_gate32, svh_gate, silu_gate_ptr, meta,
            cfg.size_m, cfg.hidden_size, cfg.interm_size, cfg.threshold);
    }

    const half* A_up = guh_ptr + size_t(cfg.size_m) * cfg.hidden_size;
    const dim3 grid_down(cfg.hidden_size >> 7, cfg.ks_down);

    if (cfg.granularity == GLIMMER_SP_H16_TILE) {
        glimmer_sp_sol_up_h16_kernel<<<nb_f, 256, 0, stream>>>(
            A_up, B_up32, svh_up, silu_gate_ptr, suh_down, meta, down_xh_ptr,
            cfg.size_m, cfg.hidden_size, cfg.interm_size);
        if (cfg.partials_fp16)
            glimmer_sp_sol_down_h16_kernel<true><<<grid_down, 256, 0, stream>>>(
                down_xh_ptr, B_down32, meta, partials, cfg.size_m, cfg.hidden_size, cfg.ks_down);
        else
            glimmer_sp_sol_down_h16_kernel<false><<<grid_down, 256, 0, stream>>>(
                down_xh_ptr, B_down32, meta, partials, cfg.size_m, cfg.hidden_size, cfg.ks_down);
    } else {
        glimmer_sp_sol_up_h128_kernel<<<nb_f, 256, 0, stream>>>(
            A_up, B_up32, svh_up, silu_gate_ptr, suh_down, meta, down_xh_ptr,
            cfg.size_m, cfg.hidden_size, cfg.interm_size);
        if (cfg.partials_fp16)
            glimmer_sp_sol_down_h128_kernel<true><<<grid_down, 256, 0, stream>>>(
                down_xh_ptr, B_down32, meta, partials, cfg.size_m, cfg.hidden_size, cfg.ks_down);
        else
            glimmer_sp_sol_down_h128_kernel<false><<<grid_down, 256, 0, stream>>>(
                down_xh_ptr, B_down32, meta, partials, cfg.size_m, cfg.hidden_size, cfg.ks_down);
    }

    const int out_warps = cfg.size_m * (cfg.hidden_size >> 7);
    if (cfg.out_fp32) {
        if (cfg.partials_fp16)
            glimmer_sp_sol_reduce_had_out_kernel<true, true><<<(out_warps + 7) / 8, 256, 0, stream>>>(
                partials, d_ptr, svh_down, cfg.size_m, cfg.hidden_size, cfg.ks_down);
        else
            glimmer_sp_sol_reduce_had_out_kernel<true, false><<<(out_warps + 7) / 8, 256, 0, stream>>>(
                partials, d_ptr, svh_down, cfg.size_m, cfg.hidden_size, cfg.ks_down);
    } else {
        if (cfg.partials_fp16)
            glimmer_sp_sol_reduce_had_out_kernel<false, true><<<(out_warps + 7) / 8, 256, 0, stream>>>(
                partials, d_ptr, svh_down, cfg.size_m, cfg.hidden_size, cfg.ks_down);
        else
            glimmer_sp_sol_reduce_had_out_kernel<false, false><<<(out_warps + 7) / 8, 256, 0, stream>>>(
                partials, d_ptr, svh_down, cfg.size_m, cfg.hidden_size, cfg.ks_down);
    }
    return cudaPeekAtLastError();
}
