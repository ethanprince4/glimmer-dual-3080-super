#if !defined(USE_ROCM)

#include <cuda_fp16.h>
#include <math_constants.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include "glimmer_reg_m64_reuse.cuh"
#include "../util.h"
#include "../util.cuh"
#include "../ptx.cuh"
#include "exl3_devctx.cuh"
#include "codebook.cuh"
#include "hadamard_inner.cuh"

namespace {

static int _reg_m64_reuse_mode = -1;
static bool reg_m64_reuse_enabled_impl()
{
    if (_reg_m64_reuse_mode < 0)
    {
        const char* e = std::getenv("EXL3_REG_M64_REUSE");
        _reg_m64_reuse_mode = e ? atoi(e) : 1;
    }
    return _reg_m64_reuse_mode != 0;
}

static int _m64_fp16_partials_mode = -1;
static int m64_fp16_partials_mode()
{
    if (_m64_fp16_partials_mode < 0)
    {
        const char* e = std::getenv("EXL3_REG_M64_FP16_PARTIALS");
        // Default 1: auto-select FP16 partials when FP32 partials exceed RTX 3080 L2 budget
        // or would exceed the 16 MB workspace at the chosen ksplit.
        _m64_fp16_partials_mode = e ? atoi(e) : 1;
    }
    return _m64_fp16_partials_mode;
}

static constexpr size_t M64_WS_BYTES      = WORKSPACE_SIZE;                  // 16 MB
static constexpr size_t M64_WS_FLOATS     = WORKSPACE_SIZE / sizeof(float);  // 4M floats
static constexpr size_t M64_WS_HALFS      = WORKSPACE_SIZE / sizeof(half);   // 8M halfs
static constexpr size_t RTX3080_L2_BUDGET = 4400000ULL;                      // 4.2 MiB safe L2 cap

static void* get_m64_ws_bytes(int device, size_t need_bytes)
{
    if (need_bytes > M64_WS_BYTES) return nullptr;
    return DevCtx::instance().get_ws(device);
}

// Pure-register 128-element Walsh-Hadamard transform (ZERO SMEM)
__device__ __forceinline__ void m64_had128_f4(float4& v, int lane)
{
    float s0 = v.x + v.y, d0 = v.x - v.y;
    float s1 = v.z + v.w, d1 = v.z - v.w;
    v.x = s0 + s1;
    v.y = d0 + d1;
    v.z = s0 - s1;
    v.w = d0 - d1;
    shuffle_had_f4x32(v.x, v.y, v.z, v.w, lane);
    v.x *= 0.088388347648f;
    v.y *= 0.088388347648f;
    v.z *= 0.088388347648f;
    v.w *= 0.088388347648f;
}

__device__ __forceinline__ float4 m64_load_h4_f4(const half* p)
{
    const half2* p2 = (const half2*) p;
    float2 a = __half22float2(p2[0]);
    float2 b = __half22float2(p2[1]);
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ void m64_store_f4_h4(half* p, const float4& v)
{
    half2* p2 = (half2*) p;
    p2[0] = __floats2half2_rn(v.x, v.y);
    p2[1] = __floats2half2_rn(v.z, v.w);
}

// Finite-clamped float2 -> half2 store for FP16 split-K partials (prevents Inf -> NaN on outlier rows)
__device__ __forceinline__ half2 m64_clamp_f2_h2(float a, float b)
{
    return __floats2half2_rn(
        fminf(fmaxf(a, -65504.0f), 65504.0f),
        fminf(fmaxf(b, -65504.0f), 65504.0f)
    );
}

// -------------------------------------------------------------------------------------------------
// Zero-SMEM warp-shuffle register dequantizers for ALL Muse-Glimmer & Aktor mul1 (cb=2) bitrates:
//   K in {3, 3.5, 4, 5, 6}
// Dequantized ONCE per 16x16 B tile and reused across MTILES in {2, 3, 4} M=16 activation tiles!
// -------------------------------------------------------------------------------------------------

__device__ __forceinline__ void m64_dq8_4bits(uint32_t b_word, int lane_id, FragB& frag0, FragB& frag1)
{
    uint32_t a = __shfl_sync(0xffffffffu, b_word, (lane_id + 31) & 31);
    uint32_t b = b_word;
    uint32_t s, w0, w1, w2, w3, w4, w5, w6, w7;
    FSHF_IMM(s, b, a, 20);
    w7 = b & 0xffffu;
    BFE16_IMM(w6, b, 4);
    BFE16_IMM(w5, b, 8);
    BFE16_IMM(w4, b, 12);
    BFE16_IMM(w3, b, 16);
    w2 = s & 0xffffu;
    BFE16_IMM(w1, s, 4);
    BFE16_IMM(w0, s, 8);
    frag0[0] = decode_3inst_2<2>(w0, w1);
    frag0[1] = decode_3inst_2<2>(w2, w3);
    frag1[0] = decode_3inst_2<2>(w4, w5);
    frag1[1] = decode_3inst_2<2>(w6, w7);
}

__device__ __forceinline__ void m64_dq8_3bits(uint32_t b_word, int src_a, int src_b, int s0, FragB& frag0, FragB& frag1)
{
    uint32_t a = __shfl_sync(0xffffffffu, b_word, src_a);
    uint32_t b = __shfl_sync(0xffffffffu, b_word, src_b);
    uint32_t hi = a >> s0;
    uint32_t t7 = __funnelshift_r(b, a, s0);
    uint32_t t3;
    FSHF_IMM(t3, t7, hi, 12);
    uint32_t w7 = t7 & 0xffffu, w6, w5, w4, w3, w2, w1, w0;
    BFE16_IMM(w6, t7, 3);
    BFE16_IMM(w5, t7, 6);
    BFE16_IMM(w4, t7, 9);
    w3 = t3 & 0xffffu;
    BFE16_IMM(w2, t3, 3);
    BFE16_IMM(w1, t3, 6);
    BFE16_IMM(w0, t3, 9);
    frag0[0] = decode_3inst_2<2>(w0, w1);
    frag0[1] = decode_3inst_2<2>(w2, w3);
    frag1[0] = decode_3inst_2<2>(w4, w5);
    frag1[1] = decode_3inst_2<2>(w6, w7);
}

__device__ __forceinline__ void m64_dq8_35bits(
    uint32_t b_word, int lo7, int hi7, int s7, int lo3, int hi3, int s3,
    FragB& frag0, FragB& frag1)
{
    uint32_t a7 = __shfl_sync(0xffffffffu, b_word, lo7);
    uint32_t b7 = __shfl_sync(0xffffffffu, b_word, hi7);
    uint32_t t7 = __funnelshift_r(b7, a7, s7);
    uint32_t w7 = t7 & 0xffffu, w6, w5, w4;
    BFE16_IMM(w6, t7, 4);
    BFE16_IMM(w5, t7, 7);
    BFE16_IMM(w4, t7, 11);

    uint32_t a3 = __shfl_sync(0xffffffffu, b_word, lo3);
    uint32_t b3 = __shfl_sync(0xffffffffu, b_word, hi3);
    uint32_t t3 = __funnelshift_r(b3, a3, s3);
    uint32_t w3 = t3 & 0xffffu, w2, w1, w0;
    BFE16_IMM(w2, t3, 4);
    BFE16_IMM(w1, t3, 7);
    BFE16_IMM(w0, t3, 11);

    frag0[0] = decode_3inst_2<2>(w0, w1);
    frag0[1] = decode_3inst_2<2>(w2, w3);
    frag1[0] = decode_3inst_2<2>(w4, w5);
    frag1[1] = decode_3inst_2<2>(w6, w7);
}

__device__ __forceinline__ uint32_t m64_shfl40(uint32_t b0, uint32_t b1, int idx)
{
    uint32_t lo = __shfl_sync(0xffffffffu, b0, idx & 31);
    uint32_t hi = __shfl_sync(0xffffffffu, b1, idx & 7);
    return (idx < 32) ? lo : hi;
}

__device__ __forceinline__ void m64_dq8_5bits(
    uint32_t b0, uint32_t b1, int idx0, int idx1, int idx2, int sh,
    FragB& frag0, FragB& frag1)
{
    uint32_t u0 = m64_shfl40(b0, b1, idx0);
    uint32_t u1 = m64_shfl40(b0, b1, idx1);
    uint32_t u2 = m64_shfl40(b0, b1, idx2);
    uint32_t lo  = __funnelshift_r(u2, u1, sh);
    uint32_t mid = __funnelshift_r(u1, u0, sh);
    uint32_t m0, w0, w1, w2, w3, w4, w5, w6, w7;
    FSHF_IMM(m0, lo, mid, 20);
    w7 = lo & 0xffffu;
    BFE16_IMM(w6, lo, 5);
    BFE16_IMM(w5, lo, 10);
    BFE16_IMM(w4, lo, 15);
    w3 = m0 & 0xffffu;
    BFE16_IMM(w2, m0, 5);
    BFE16_IMM(w1, m0, 10);
    BFE16_IMM(w0, m0, 15);
    frag0[0] = decode_3inst_2<2>(w0, w1);
    frag0[1] = decode_3inst_2<2>(w2, w3);
    frag1[0] = decode_3inst_2<2>(w4, w5);
    frag1[1] = decode_3inst_2<2>(w6, w7);
}

__device__ __forceinline__ uint32_t m64_shfl48(uint32_t b0, uint32_t b1, int idx)
{
    uint32_t lo = __shfl_sync(0xffffffffu, b0, idx & 31);
    uint32_t hi = __shfl_sync(0xffffffffu, b1, idx & 15);
    return (idx < 32) ? lo : hi;
}

__device__ __forceinline__ void m64_dq8_6bits(
    uint32_t b0, uint32_t b1, int i0, int i1, int i2, int is_even,
    FragB& frag0, FragB& frag1)
{
    uint32_t u0 = m64_shfl48(b0, b1, i0);
    uint32_t u1 = m64_shfl48(b0, b1, i1);
    uint32_t u2 = m64_shfl48(b0, b1, i2);
    uint32_t t_lo = is_even ? __funnelshift_r(u2, u1, 16) : u1;
    uint32_t t_hi = is_even ? __funnelshift_r(u1, u0, 16) : u0;
    uint32_t s1;
    FSHF_IMM(s1, t_lo, t_hi, 18);
    uint32_t w7 = t_lo & 0xffffu, w6, w5, w4, w3, w2, w1, w0;
    BFE16_IMM(w6, t_lo, 6);
    BFE16_IMM(w5, t_lo, 12);
    w4 = s1 & 0xffffu;
    BFE16_IMM(w3, s1, 6);
    BFE16_IMM(w2, s1, 12);
    BFE16_IMM(w1, t_hi, 4);
    BFE16_IMM(w0, t_hi, 10);
    frag0[0] = decode_3inst_2<2>(w0, w1);
    frag0[1] = decode_3inst_2<2>(w2, w3);
    frag1[0] = decode_3inst_2<2>(w4, w5);
    frag1[1] = decode_3inst_2<2>(w6, w7);
}

template <int bits, bool half_k>
struct M64DqMeta
{
    int p0, p1, p2, p3, p4, p5;

    __device__ __forceinline__ M64DqMeta(int lane_id) : p0(0), p1(0), p2(0), p3(0), p4(0), p5(0)
    {
        if constexpr (!half_k && bits == 3)
        {
            const int t_offset = lane_id << 3;
            const int b1 = (t_offset + 257) * 3;
            const int b0 = b1 - 16;
            const int b2 = b1 + 21;
            p0 = (b0 >> 5) >= 24 ? (b0 >> 5) - 24 : (b0 >> 5);
            p1 = ((b2 - 1) >> 5) >= 24 ? ((b2 - 1) >> 5) - 24 : ((b2 - 1) >> 5);
            p2 = (-b2) & 31;
        }
        else if constexpr (half_k && bits == 3)
        {
            const int e7 = ((lane_id << 2) + 4) * 7 + 896;
            const int e3 = e7 - 14;
            int l7 = (e7 - 27) >> 5, h7 = (e7 - 1) >> 5;
            p0 = l7 >= 28 ? l7 - 28 : l7;
            p1 = h7 >= 28 ? h7 - 28 : h7;
            p2 = (-e7) & 31;
            int l3 = (e3 - 27) >> 5, h3 = (e3 - 1) >> 5;
            p3 = l3 >= 28 ? l3 - 28 : l3;
            p4 = h3 >= 28 ? h3 - 28 : h3;
            p5 = (-e3) & 31;
        }
        else if constexpr (!half_k && bits == 5)
        {
            const int idx2 = ((40 * lane_id + 1319) >> 5) - 40;
            const int idx1 = idx2 - 1;
            const int idx0 = idx1 ? idx1 - 1 : 39;
            p0 = idx0; p1 = idx1; p2 = idx2;
            p3 = (24 - (lane_id << 3)) & 31;
        }
        else if constexpr (!half_k && bits == 6)
        {
            const int is_even = ((lane_id & 1) == 0);
            const int kk = lane_id >> 1;
            const int i0 = is_even ? ((3 * kk + 47) % 48) : ((3 * kk + 49) % 48);
            const int i1 = (i0 + 1 == 48) ? 0 : (i0 + 1);
            const int i2 = (i1 + 1 == 48) ? 0 : (i1 + 1);
            p0 = i0; p1 = i1; p2 = i2; p3 = is_even;
        }
    }

    __device__ __forceinline__ void dq(uint32_t b0, uint32_t b1, int lane_id, FragB& fb0, FragB& fb1) const
    {
        if constexpr (!half_k && bits == 4)      m64_dq8_4bits(b0, lane_id, fb0, fb1);
        else if constexpr (!half_k && bits == 3) m64_dq8_3bits(b0, p0, p1, p2, fb0, fb1);
        else if constexpr (half_k && bits == 3)  m64_dq8_35bits(b0, p0, p1, p2, p3, p4, p5, fb0, fb1);
        else if constexpr (!half_k && bits == 5) m64_dq8_5bits(b0, b1, p0, p1, p2, p3, fb0, fb1);
        else if constexpr (!half_k && bits == 6) m64_dq8_6bits(b0, b1, p0, p1, p2, p3, fb0, fb1);
    }
};

// -------------------------------------------------------------------------------------------------
// Input Hadamard & Split-K Reduce Helpers (arbitrary M = 1..64)
// -------------------------------------------------------------------------------------------------

__global__ void reg_m64_had_in_kernel
(
    const half* __restrict__ A,
    half* __restrict__ A_had,
    const half* __restrict__ suh,
    int size_m,
    int size_k
)
{
    int blocks_k = size_k >> 7;
    int total_warps = size_m * blocks_k;
    int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (w >= total_warps) return;
    int m = w / blocks_k;
    int k0 = (w % blocks_k) << 7;
    int lane = threadIdx.x & 31;
    size_t off = (size_t) m * size_k + k0 + (lane << 2);
    float4 v = m64_load_h4_f4(A + off);
    float4 sc = m64_load_h4_f4(suh + k0 + (lane << 2));
    v.x *= sc.x; v.y *= sc.y; v.z *= sc.z; v.w *= sc.w;
    m64_had128_f4(v, lane);
    m64_store_f4_h4(A_had + off, v);
}

template <bool c_fp32, bool PARTIALS_FP16>
__global__ void reg_m64_reduce_had_out_kernel
(
    const void* __restrict__ partials,
    void* __restrict__ C,
    const half* __restrict__ svh,
    int size_m,
    int size_n,
    int ksplit
)
{
    int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int nb128 = size_n >> 7;
    if (w >= size_m * nb128) return;
    int m = w / nb128;
    int col = (w % nb128) << 7;
    int lane = threadIdx.x & 31;

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int ks = 0; ks < ksplit; ++ks)
    {
        size_t off = ((size_t) ks * size_m + m) * size_n + col + (lane << 2);
        float4 v;
        if constexpr (PARTIALS_FP16) v = m64_load_h4_f4(((const half*) partials) + off);
        else                         v = *(const float4*) (((const float*) partials) + off);
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }

    m64_had128_f4(acc, lane);
    float4 sc = m64_load_h4_f4(svh + col + (lane << 2));
    acc.x *= sc.x; acc.y *= sc.y; acc.z *= sc.z; acc.w *= sc.w;
    if constexpr (c_fp32)
        *(float4*) (((float*) C) + (size_t) m * size_n + col + (lane << 2)) = acc;
    else
        m64_store_f4_h4(((half*) C) + (size_t) m * size_n + col + (lane << 2), acc);
}

// -------------------------------------------------------------------------------------------------
// 1. Multi-M Weight-Reusing Split-K GEMM Kernel (M = 17..64, MTILES in {2, 3, 4}, ZERO spills!)
//    WARPS=8, WNT=1 (TILESIZE_N=128, 256 threads):
//      - Each warp owns 1 16x16 B-tile (FRAGS_N = 2), dequantized ONCE per K-step
//      - Reuses (fb0, fb1) across MTILES in {2, 3, 4} M=16 activation tiles -> 2x/3x/4x weight reuse
//      - Periodic fold_h() every 4 K-chunks (256 K-elements) guarantees zero FP16 overflow
// -------------------------------------------------------------------------------------------------
template <int bits, int MTILES, int MIN_CTA, bool half_k = false, bool PARTIALS_FP16 = false>
__global__ __launch_bounds__(256, MIN_CTA)
void reg_m64_gemm_reuse_kernel
(
    const half* __restrict__ A,
    const uint32_t* __restrict__ B32,
    void* __restrict__ partials,
    int size_m,
    int size_k,
    int size_n,
    int ksplit
)
{
    constexpr int TWORDS = half_k ? (4 * (2 * bits + 1)) : (8 * bits);
    constexpr bool TWO_REG = (TWORDS > 32);
    constexpr int WARPS = 8;
    constexpr int TILESIZE_M = MTILES * 16;
    constexpr int TILESIZE_N = 128;
    constexpr int KSTEP = 4;
    constexpr int A_COLS = 8; // 64 halfs = 8 int4s per row

    __shared__ alignas(16) half sh_a[2][TILESIZE_M * 64]; // 8/12/16 KB for MTILES=2/3/4

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int tile_n = blockIdx.x;
    const int ks_id = blockIdx.y;
    const int n0 = tile_n * TILESIZE_N;
    if (n0 >= size_n) return;

    const int total_k_tiles = size_k >> 4;
    const int k_beg = (total_k_tiles * ks_id) / ksplit;
    const int k_end = (total_k_tiles * (ks_id + 1)) / ksplit;
    if (k_beg >= k_end) return;

    const M64DqMeta<bits, half_k> dq_meta(lane_id);

    const size_t b_k_stride = (size_t) (size_n >> 4) * TWORDS;
    const int warp_nt = tile_n * WARPS + warp_id;
    const uint32_t* bp_base = B32 + (size_t) warp_nt * TWORDS + lane_id;

    auto load_a_chunk = [&] (int k_tile0, int buf)
    {
        int4* dst = (int4*) sh_a[buf];
        constexpr int n_int4 = TILESIZE_M * A_COLS; // 256 / 384 / 512 int4s across 256 threads
        int rem_k = (k_end - k_tile0) << 4;
        #pragma unroll
        for (int idx = tid; idx < n_int4; idx += 256)
        {
            int m = idx >> 3;
            int c = idx & 7;
            int cs = c ^ (m & 7);
            if (m < size_m && (c << 3) < rem_k)
                cp_async(dst + m * A_COLS + cs, (const int4*) (A + (size_t) m * size_k + (k_tile0 << 4)) + c);
            else
                dst[m * A_COLS + cs] = make_int4(0, 0, 0, 0);
        }
        cp_async_fence();
    };

    auto ld_b_tile = [&] (int k_tile, uint32_t& r0, uint32_t& r1)
    {
        const uint32_t* p = bp_base + (size_t) k_tile * b_k_stride;
        if constexpr (TWORDS < 32)
        {
            r0 = (lane_id < TWORDS) ? __ldcs(p) : 0u;
            r1 = 0u;
        }
        else if constexpr (!TWO_REG)
        {
            r0 = __ldcs(p);
            r1 = 0u;
        }
        else
        {
            r0 = __ldcs(p);
            r1 = (lane_id < (TWORDS - 32)) ? __ldcs(p + 32) : 0u;
        }
    };

    const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3);
    const int ld_c0 = (lane_id >> 4);

    FragC frag_c[MTILES][2];
    FragC_h frag_c_h[MTILES][2];
    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt)
    {
        frag_c[mt][0] = {};   frag_c[mt][1] = {};
        frag_c_h[mt][0] = {}; frag_c_h[mt][1] = {};
    }

    auto fold_h = [&] ()
    {
        #pragma unroll
        for (int mt = 0; mt < MTILES; ++mt)
        {
            #pragma unroll
            for (int n = 0; n < 2; ++n)
            {
                float2 f0 = __half22float2(frag_c_h[mt][n][0]);
                float2 f1 = __half22float2(frag_c_h[mt][n][1]);
                frag_c[mt][n][0] += f0.x; frag_c[mt][n][1] += f0.y;
                frag_c[mt][n][2] += f1.x; frag_c[mt][n][3] += f1.y;
                frag_c_h[mt][n] = {};
            }
        }
    };

    load_a_chunk(k_beg, 0);
    uint32_t b0_cur = 0u, b1_cur = 0u, b0_nxt = 0u, b1_nxt = 0u;
    ld_b_tile(k_beg, b0_cur, b1_cur);

    int abuf = 0;
    int chunks_done = 0;
    for (int kc = k_beg; kc < k_end; kc += KSTEP)
    {
        int next_kc = kc + KSTEP;
        if (next_kc < k_end) load_a_chunk(next_kc, abuf ^ 1);
        else cp_async_fence();
        cp_async_wait<1>();
        __syncthreads();

        const int4* cur_a4 = (const int4*) sh_a[abuf];
        int sub_end = (kc + KSTEP < k_end) ? KSTEP : (k_end - kc);

        #pragma unroll
        for (int s = 0; s < KSTEP; ++s)
        {
            if (s >= sub_end) break;
            int k_cur = kc + s;
            if (k_cur + 1 < k_end) ld_b_tile(k_cur + 1, b0_nxt, b1_nxt);

            // Dequantize this 16x16 B-tile ONCE and reuse across all MTILES activation tiles!
            FragB fb0, fb1;
            dq_meta.dq(b0_cur, b1_cur, lane_id, fb0, fb1);

            const int c = (s << 1) + ld_c0;
            const int c_swiz = c ^ (ld_r & 7);

            #pragma unroll
            for (int mt = 0; mt < MTILES; ++mt)
            {
                FragA fa;
                ldsm4(fa, cur_a4 + (mt * 16 + ld_r) * A_COLS + c_swiz);
                ptx_mma_m16n8k16(fa, fb0, frag_c_h[mt][0]);
                ptx_mma_m16n8k16(fa, fb1, frag_c_h[mt][1]);
            }

            if (k_cur + 1 < k_end)
            {
                b0_cur = b0_nxt;
                if constexpr (TWO_REG) b1_cur = b1_nxt;
            }
        }
        __syncthreads();
        abuf ^= 1;
        if ((++chunks_done & 3) == 0) fold_h();
    }
    fold_h();

    const int r0_base = lane_id >> 2;
    const int c0 = (lane_id & 3) << 1;
    const int n_warp_off = n0 + warp_id * 16;

    if constexpr (PARTIALS_FP16)
    {
        half* pbase = ((half*) partials) + (size_t) ks_id * size_m * size_n;
        #pragma unroll
        for (int mt = 0; mt < MTILES; ++mt)
        {
            int r0 = mt * 16 + r0_base;
            int r1 = r0 + 8;
            if (r0 < size_m)
            {
                *(half2*) (pbase + (size_t) r0 * size_n + n_warp_off + 0 + c0) = m64_clamp_f2_h2(frag_c[mt][0][0], frag_c[mt][0][1]);
                *(half2*) (pbase + (size_t) r0 * size_n + n_warp_off + 8 + c0) = m64_clamp_f2_h2(frag_c[mt][1][0], frag_c[mt][1][1]);
            }
            if (r1 < size_m)
            {
                *(half2*) (pbase + (size_t) r1 * size_n + n_warp_off + 0 + c0) = m64_clamp_f2_h2(frag_c[mt][0][2], frag_c[mt][0][3]);
                *(half2*) (pbase + (size_t) r1 * size_n + n_warp_off + 8 + c0) = m64_clamp_f2_h2(frag_c[mt][1][2], frag_c[mt][1][3]);
            }
        }
    }
    else
    {
        float* pbase = ((float*) partials) + (size_t) ks_id * size_m * size_n;
        #pragma unroll
        for (int mt = 0; mt < MTILES; ++mt)
        {
            int r0 = mt * 16 + r0_base;
            int r1 = r0 + 8;
            if (r0 < size_m)
            {
                float* d0 = pbase + (size_t) r0 * size_n + n_warp_off + 0 + c0;
                float* d1 = pbase + (size_t) r0 * size_n + n_warp_off + 8 + c0;
                d0[0] = frag_c[mt][0][0]; d0[1] = frag_c[mt][0][1];
                d1[0] = frag_c[mt][1][0]; d1[1] = frag_c[mt][1][1];
            }
            if (r1 < size_m)
            {
                float* d0 = pbase + (size_t) r1 * size_n + n_warp_off + 0 + c0;
                float* d1 = pbase + (size_t) r1 * size_n + n_warp_off + 8 + c0;
                d0[0] = frag_c[mt][0][2]; d0[1] = frag_c[mt][0][3];
                d1[0] = frag_c[mt][1][2]; d1[1] = frag_c[mt][1][3];
            }
        }
    }
}

// -------------------------------------------------------------------------------------------------
// 2. Multi-M Direct-Epilogue 6-bit (or 4-bit) Wide-N Kernel (lm_head for M = 17..64, ks = 1!)
//    Zero split-K partials! Reuses sh_a (8/12/16 KB >= 8 KB = 16x128 floats) one MTILE at a time!
// -------------------------------------------------------------------------------------------------
template <bool c_fp32, int BITS, int MTILES, int MIN_CTA>
__global__ __launch_bounds__(256, MIN_CTA)
void reg_m64_gemm_wide_direct_kernel
(
    const half* __restrict__ A,
    const uint32_t* __restrict__ B32,
    void* __restrict__ C,
    const half* __restrict__ svh,
    int size_m,
    int size_k,
    int size_n
)
{
    static_assert(BITS == 4 || BITS == 6);
    static_assert(MTILES >= 2 && MTILES <= 4);
    constexpr int TWORDS = 8 * BITS;
    constexpr bool TWO_REG = (TWORDS > 32);
    constexpr int WARPS = 8;
    constexpr int TILESIZE_M = MTILES * 16;
    constexpr int TILESIZE_N = 128;
    constexpr int KSTEP = 4;
    constexpr int A_COLS = 8;

    __shared__ alignas(16) half sh_a[2][TILESIZE_M * 64]; // >= 8192 bytes -> holds 16x128 floats

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int tile_n = blockIdx.x;
    const int n0 = tile_n * TILESIZE_N;
    if (n0 >= size_n) return;

    const int total_k_tiles = size_k >> 4;
    const M64DqMeta<BITS, false> dq_meta(lane_id);
    const size_t b_k_stride = (size_t) (size_n >> 4) * TWORDS;
    const uint32_t* bp_base = B32 + (size_t) (tile_n * WARPS + warp_id) * TWORDS + lane_id;

    auto load_a = [&] (int k0, int buf)
    {
        int4* dst = (int4*) sh_a[buf];
        constexpr int n_int4 = TILESIZE_M * A_COLS;
        int rem_k = (total_k_tiles - k0) << 4;
        #pragma unroll
        for (int idx = tid; idx < n_int4; idx += 256)
        {
            int m = idx >> 3, c = idx & 7, cs = c ^ (m & 7);
            if (m < size_m && (c << 3) < rem_k)
                cp_async(dst + m * A_COLS + cs, (const int4*) (A + (size_t) m * size_k + (k0 << 4)) + c);
            else
                dst[m * A_COLS + cs] = make_int4(0, 0, 0, 0);
        }
        cp_async_fence();
    };

    auto ld_b = [&] (int kt, uint32_t& r0, uint32_t& r1)
    {
        const uint32_t* p = bp_base + (size_t) kt * b_k_stride;
        r0 = __ldcs(p);
        if constexpr (TWO_REG) r1 = (lane_id < (TWORDS - 32)) ? __ldcs(p + 32) : 0u;
        else                   r1 = 0u;
    };

    const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3);
    const int ld_c0 = (lane_id >> 4);

    FragC frag_c[MTILES][2];
    FragC_h frag_c_h[MTILES][2];
    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt)
    {
        frag_c[mt][0] = {};   frag_c[mt][1] = {};
        frag_c_h[mt][0] = {}; frag_c_h[mt][1] = {};
    }

    auto fold_h = [&] ()
    {
        #pragma unroll
        for (int mt = 0; mt < MTILES; ++mt)
        {
            #pragma unroll
            for (int n = 0; n < 2; ++n)
            {
                float2 f0 = __half22float2(frag_c_h[mt][n][0]);
                float2 f1 = __half22float2(frag_c_h[mt][n][1]);
                frag_c[mt][n][0] += f0.x; frag_c[mt][n][1] += f0.y;
                frag_c[mt][n][2] += f1.x; frag_c[mt][n][3] += f1.y;
                frag_c_h[mt][n] = {};
            }
        }
    };

    load_a(0, 0);
    uint32_t b0_c = 0u, b1_c = 0u, b0_n = 0u, b1_n = 0u;
    ld_b(0, b0_c, b1_c);

    int abuf = 0, chunks = 0;
    for (int kc = 0; kc < total_k_tiles; kc += KSTEP)
    {
        if (kc + KSTEP < total_k_tiles) load_a(kc + KSTEP, abuf ^ 1);
        else cp_async_fence();
        cp_async_wait<1>();
        __syncthreads();

        const int4* ca = (const int4*) sh_a[abuf];
        int sub = (kc + KSTEP < total_k_tiles) ? KSTEP : (total_k_tiles - kc);
        #pragma unroll
        for (int s = 0; s < KSTEP; ++s)
        {
            if (s >= sub) break;
            if (kc + s + 1 < total_k_tiles) ld_b(kc + s + 1, b0_n, b1_n);

            FragB fb0, fb1;
            dq_meta.dq(b0_c, b1_c, lane_id, fb0, fb1);
            const int c_swiz = ((s << 1) + ld_c0) ^ (ld_r & 7);

            #pragma unroll
            for (int mt = 0; mt < MTILES; ++mt)
            {
                FragA fa;
                ldsm4(fa, ca + (mt * 16 + ld_r) * A_COLS + c_swiz);
                ptx_mma_m16n8k16(fa, fb0, frag_c_h[mt][0]);
                ptx_mma_m16n8k16(fa, fb1, frag_c_h[mt][1]);
            }
            if (kc + s + 1 < total_k_tiles)
            {
                b0_c = b0_n;
                if constexpr (TWO_REG) b1_c = b1_n;
            }
        }
        __syncthreads();
        abuf ^= 1;
        if ((++chunks & 3) == 0) fold_h();
    }
    fold_h();

    // Direct in-epilogue Hadamard-128 + svh via sh_a (16 rows x 128 floats = 8 KB per mt pass)
    float* sh_f = (float*) sh_a;
    const int r0 = lane_id >> 2;
    const int r1 = r0 + 8;
    const int c0 = (lane_id & 3) << 1;
    const int lc = n0 + (lane_id << 2);
    float4 sc = m64_load_h4_f4(svh + lc);

    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt)
    {
        __syncthreads();
        float* d0 = sh_f + r0 * 128 + warp_id * 16 + c0;
        float* d1 = sh_f + r1 * 128 + warp_id * 16 + c0;
        d0[0] = frag_c[mt][0][0]; d0[1] = frag_c[mt][0][1];
        d0[8] = frag_c[mt][1][0]; d0[9] = frag_c[mt][1][1];
        d1[0] = frag_c[mt][0][2]; d1[1] = frag_c[mt][0][3];
        d1[8] = frag_c[mt][1][2]; d1[9] = frag_c[mt][1][3];
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < 2; ++p)
        {
            int r = p * 8 + warp_id;
            int m = mt * 16 + r;
            if (m < size_m)
            {
                float4 v = *(const float4*) (sh_f + r * 128 + (lane_id << 2));
                m64_had128_f4(v, lane_id);
                v.x *= sc.x; v.y *= sc.y; v.z *= sc.z; v.w *= sc.w;
                if constexpr (c_fp32)
                    *(float4*) (((float*) C) + (size_t) m * size_n + lc) = v;
                else
                    m64_store_f4_h4(((half*) C) + (size_t) m * size_n + lc, v);
            }
        }
    }
}

// -------------------------------------------------------------------------------------------------
// 3. Multi-M Direct-Epilogue Gate+Up Fused MLP Pipeline (M = 17..64, ks=1, ZERO GU partials!)
//    312 CTAs (156 gate + 156 up), 8 warps/CTA, TILESIZE_N=128 -> zero split-K DRAM spill!
// -------------------------------------------------------------------------------------------------
__global__ void reg_m64_mlp_had_in_gu_kernel
(
    const half* __restrict__ x,
    half* __restrict__ guh,
    const half* __restrict__ suh_g,
    const half* __restrict__ suh_u,
    int size_m,
    int hidden_size
)
{
    int blocks_k = hidden_size >> 7;
    int total_warps = size_m * blocks_k;
    int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (w >= total_warps) return;
    int m = w / blocks_k;
    int k0 = (w % blocks_k) << 7;
    int lane = threadIdx.x & 31;
    size_t off = (size_t) m * hidden_size + k0 + (lane << 2);

    float4 xv = m64_load_h4_f4(x + off);
    float4 sg = m64_load_h4_f4(suh_g + k0 + (lane << 2));
    float4 su = m64_load_h4_f4(suh_u + k0 + (lane << 2));

    float4 vg = make_float4(xv.x * sg.x, xv.y * sg.y, xv.z * sg.z, xv.w * sg.w);
    m64_had128_f4(vg, lane);
    m64_store_f4_h4(guh + off, vg);

    float4 vu = make_float4(xv.x * su.x, xv.y * su.y, xv.z * su.z, xv.w * su.w);
    m64_had128_f4(vu, lane);
    m64_store_f4_h4(guh + (size_t) size_m * hidden_size + off, vu);
}

template <int bits_g, bool hk_g, int bits_u, bool hk_u, int MTILES, int MIN_CTA>
__global__ __launch_bounds__(256, MIN_CTA)
void reg_m64_mlp_gemm_gu_ks1_direct_kernel
(
    const half* __restrict__ guh,
    const uint32_t* __restrict__ B_gate,
    const half* __restrict__ svh_gate,
    const uint32_t* __restrict__ B_up,
    const half* __restrict__ svh_up,
    half* __restrict__ gu_out,     // [2, size_m, interm_size] fp16
    int size_m,
    int size_k,
    int size_n
)
{
    static_assert(MTILES >= 2 && MTILES <= 4);
    constexpr int TWORDS_G = hk_g ? (4 * (2 * bits_g + 1)) : (8 * bits_g);
    constexpr int TWORDS_U = hk_u ? (4 * (2 * bits_u + 1)) : (8 * bits_u);
    constexpr int WARPS = 8;
    constexpr int TILESIZE_M = MTILES * 16;
    constexpr int TILESIZE_N = 128;
    constexpr int KSTEP = 4;
    constexpr int A_COLS = 8;

    __shared__ alignas(16) half sh_a[2][TILESIZE_M * 64]; // >= 8 KB

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int tile_n = blockIdx.x;
    const int mat_j = blockIdx.z; // 0 = gate, 1 = up
    const int n0 = tile_n * TILESIZE_N;
    if (n0 >= size_n) return;

    const int total_k_tiles = size_k >> 4;
    const half* A = guh + (size_t) mat_j * size_m * size_k;
    const uint32_t* B32 = (mat_j == 0) ? B_gate : B_up;
    const half* svh = (mat_j == 0) ? svh_gate : svh_up;

    const int twords = (mat_j == 0) ? TWORDS_G : TWORDS_U;
    const size_t b_k_stride = (size_t) (size_n >> 4) * twords;
    const uint32_t* bp_base = B32 + (size_t) (tile_n * WARPS + warp_id) * twords + lane_id;

    const M64DqMeta<bits_g, hk_g> meta_g(lane_id);
    const M64DqMeta<bits_u, hk_u> meta_u(lane_id);

    auto load_a = [&] (int k0, int buf)
    {
        int4* dst = (int4*) sh_a[buf];
        constexpr int n_int4 = TILESIZE_M * A_COLS;
        int rem_k = (total_k_tiles - k0) << 4;
        #pragma unroll
        for (int idx = tid; idx < n_int4; idx += 256)
        {
            int m = idx >> 3, c = idx & 7, cs = c ^ (m & 7);
            if (m < size_m && (c << 3) < rem_k)
                cp_async(dst + m * A_COLS + cs, (const int4*) (A + (size_t) m * size_k + (k0 << 4)) + c);
            else
                dst[m * A_COLS + cs] = make_int4(0, 0, 0, 0);
        }
        cp_async_fence();
    };

    auto ld_b = [&] (int kt) -> uint32_t
    {
        const uint32_t* p = bp_base + (size_t) kt * b_k_stride;
        return (lane_id < twords) ? __ldcs(p) : 0u;
    };

    const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3);
    const int ld_c0 = (lane_id >> 4);

    FragC frag_c[MTILES][2];
    FragC_h frag_c_h[MTILES][2];
    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt)
    {
        frag_c[mt][0] = {};   frag_c[mt][1] = {};
        frag_c_h[mt][0] = {}; frag_c_h[mt][1] = {};
    }

    auto fold_h = [&] ()
    {
        #pragma unroll
        for (int mt = 0; mt < MTILES; ++mt)
        {
            #pragma unroll
            for (int n = 0; n < 2; ++n)
            {
                float2 f0 = __half22float2(frag_c_h[mt][n][0]);
                float2 f1 = __half22float2(frag_c_h[mt][n][1]);
                frag_c[mt][n][0] += f0.x; frag_c[mt][n][1] += f0.y;
                frag_c[mt][n][2] += f1.x; frag_c[mt][n][3] += f1.y;
                frag_c_h[mt][n] = {};
            }
        }
    };

    load_a(0, 0);
    uint32_t b_cur = ld_b(0), b_nxt = 0u;

    int abuf = 0, chunks = 0;
    for (int kc = 0; kc < total_k_tiles; kc += KSTEP)
    {
        if (kc + KSTEP < total_k_tiles) load_a(kc + KSTEP, abuf ^ 1);
        else cp_async_fence();
        cp_async_wait<1>();
        __syncthreads();

        const int4* ca = (const int4*) sh_a[abuf];
        int sub = (kc + KSTEP < total_k_tiles) ? KSTEP : (total_k_tiles - kc);
        #pragma unroll
        for (int s = 0; s < KSTEP; ++s)
        {
            if (s >= sub) break;
            if (kc + s + 1 < total_k_tiles) b_nxt = ld_b(kc + s + 1);

            FragB fb0, fb1;
            if (mat_j == 0) meta_g.dq(b_cur, 0u, lane_id, fb0, fb1);
            else            meta_u.dq(b_cur, 0u, lane_id, fb0, fb1);

            const int c_swiz = ((s << 1) + ld_c0) ^ (ld_r & 7);
            #pragma unroll
            for (int mt = 0; mt < MTILES; ++mt)
            {
                FragA fa;
                ldsm4(fa, ca + (mt * 16 + ld_r) * A_COLS + c_swiz);
                ptx_mma_m16n8k16(fa, fb0, frag_c_h[mt][0]);
                ptx_mma_m16n8k16(fa, fb1, frag_c_h[mt][1]);
            }
            if (kc + s + 1 < total_k_tiles) b_cur = b_nxt;
        }
        __syncthreads();
        abuf ^= 1;
        if ((++chunks & 3) == 0) fold_h();
    }
    fold_h();

    float* sh_f = (float*) sh_a;
    const int r0 = lane_id >> 2;
    const int r1 = r0 + 8;
    const int c0 = (lane_id & 3) << 1;
    const int lc = n0 + (lane_id << 2);
    float4 sc = m64_load_h4_f4(svh + lc);
    half* out_mat = gu_out + (size_t) mat_j * size_m * size_n;

    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt)
    {
        __syncthreads();
        float* d0 = sh_f + r0 * 128 + warp_id * 16 + c0;
        float* d1 = sh_f + r1 * 128 + warp_id * 16 + c0;
        d0[0] = frag_c[mt][0][0]; d0[1] = frag_c[mt][0][1];
        d0[8] = frag_c[mt][1][0]; d0[9] = frag_c[mt][1][1];
        d1[0] = frag_c[mt][0][2]; d1[1] = frag_c[mt][0][3];
        d1[8] = frag_c[mt][1][2]; d1[9] = frag_c[mt][1][3];
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < 2; ++p)
        {
            int r = p * 8 + warp_id;
            int m = mt * 16 + r;
            if (m < size_m)
            {
                float4 v = *(const float4*) (sh_f + r * 128 + (lane_id << 2));
                m64_had128_f4(v, lane_id);
                v.x *= sc.x; v.y *= sc.y; v.z *= sc.z; v.w *= sc.w;
                m64_store_f4_h4(out_mat + (size_t) m * size_n + lc, v);
            }
        }
    }
}

__global__ void reg_m64_mlp_bridge_silu_direct_kernel
(
    const half* __restrict__ gu_fp16,
    const half* __restrict__ suh_d,
    half* __restrict__ down_xh,
    int size_m,
    int interm_size
)
{
    int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int nb128 = interm_size >> 7;
    if (w >= size_m * nb128) return;
    int m = w / nb128;
    int col = (w % nb128) << 7;
    int lane = threadIdx.x & 31;
    int lane_col = col + (lane << 2);

    size_t off = (size_t) m * interm_size + lane_col;
    float4 g = m64_load_h4_f4(gu_fp16 + off);
    float4 u = m64_load_h4_f4(gu_fp16 + (size_t) size_m * interm_size + off);
    float4 sd = m64_load_h4_f4(suh_d + lane_col);

    float4 a;
    a.x = (g.x / (1.0f + __expf(-g.x))) * u.x * sd.x;
    a.y = (g.y / (1.0f + __expf(-g.y))) * u.y * sd.y;
    a.z = (g.z / (1.0f + __expf(-g.z))) * u.z * sd.z;
    a.w = (g.w / (1.0f + __expf(-g.w))) * u.w * sd.w;
    m64_had128_f4(a, lane);
    m64_store_f4_h4(down_xh + off, a);
}

// -------------------------------------------------------------------------------------------------
// 4. Multi-M Weight-Reusing Uniform & Sliced MGEMM (QKVG + K/V for M = 17..64!)
// -------------------------------------------------------------------------------------------------
__global__ void reg_m64_mgemm_had_in_kernel
(
    const half* __restrict__ A,
    half* __restrict__ A_had,
    const half** __restrict__ suh_list,
    int size_m,
    int size_k
)
{
    int j = blockIdx.y;
    const half* suh = suh_list[j];
    half* dst_had = A_had + (size_t) j * size_m * size_k;
    int blocks_k = size_k >> 7;
    int total_warps = size_m * blocks_k;
    int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (w >= total_warps) return;
    int m = w / blocks_k;
    int k0 = (w % blocks_k) << 7;
    int lane = threadIdx.x & 31;
    size_t off = (size_t) m * size_k + k0 + (lane << 2);
    float4 v = m64_load_h4_f4(A + off);
    float4 sc = m64_load_h4_f4(suh + k0 + (lane << 2));
    v.x *= sc.x; v.y *= sc.y; v.z *= sc.z; v.w *= sc.w;
    m64_had128_f4(v, lane);
    m64_store_f4_h4(dst_had + off, v);
}

template <int bits, int MTILES, int MIN_CTA, bool PARTIALS_FP16>
__global__ __launch_bounds__(256, MIN_CTA)
void reg_m64_mgemm_reuse_kernel
(
    const half* __restrict__ A_had,
    const uint16_t** __restrict__ B_list,
    void* __restrict__ partials,
    int size_m,
    int size_k,
    int size_n,
    int ksplit
)
{
    constexpr int TWORDS = 8 * bits;
    constexpr bool TWO_REG = (TWORDS > 32);
    constexpr int WARPS = 8;
    constexpr int TILESIZE_M = MTILES * 16;
    constexpr int TILESIZE_N = 128;
    constexpr int KSTEP = 4;
    constexpr int A_COLS = 8;

    __shared__ alignas(16) half sh_a[2][TILESIZE_M * 64];

    const int tid = threadIdx.x, warp_id = tid >> 5, lane_id = tid & 31;
    const int tile_n = blockIdx.x, ks_id = blockIdx.y, mat_j = blockIdx.z;
    const int n0 = tile_n * TILESIZE_N;
    if (n0 >= size_n) return;

    const int total_k_tiles = size_k >> 4;
    const int k_beg = (total_k_tiles * ks_id) / ksplit;
    const int k_end = (total_k_tiles * (ks_id + 1)) / ksplit;
    if (k_beg >= k_end) return;

    const half* A = A_had + (size_t) mat_j * size_m * size_k;
    const uint32_t* B32 = (const uint32_t*) B_list[mat_j];
    const M64DqMeta<bits, false> dq_meta(lane_id);

    const size_t b_k_stride = (size_t) (size_n >> 4) * TWORDS;
    const uint32_t* bp_base = B32 + (size_t) (tile_n * WARPS + warp_id) * TWORDS + lane_id;

    auto load_a = [&] (int k0, int buf)
    {
        int4* dst = (int4*) sh_a[buf];
        constexpr int n_int4 = TILESIZE_M * A_COLS;
        int rem_k = (k_end - k0) << 4;
        #pragma unroll
        for (int idx = tid; idx < n_int4; idx += 256)
        {
            int m = idx >> 3, c = idx & 7, cs = c ^ (m & 7);
            if (m < size_m && (c << 3) < rem_k)
                cp_async(dst + m * A_COLS + cs, (const int4*) (A + (size_t) m * size_k + (k0 << 4)) + c);
            else
                dst[m * A_COLS + cs] = make_int4(0, 0, 0, 0);
        }
        cp_async_fence();
    };
    auto ld_b = [&] (int kt, uint32_t& r0, uint32_t& r1)
    {
        const uint32_t* p = bp_base + (size_t) kt * b_k_stride;
        if constexpr (TWORDS < 32)   { r0 = (lane_id < TWORDS) ? __ldcs(p) : 0u; r1 = 0u; }
        else if constexpr (!TWO_REG) { r0 = __ldcs(p); r1 = 0u; }
        else                         { r0 = __ldcs(p); r1 = (lane_id < (TWORDS - 32)) ? __ldcs(p + 32) : 0u; }
    };

    const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3), ld_c0 = lane_id >> 4;
    FragC frag_c[MTILES][2];
    FragC_h frag_c_h[MTILES][2];
    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt)
    {
        frag_c[mt][0] = {};   frag_c[mt][1] = {};
        frag_c_h[mt][0] = {}; frag_c_h[mt][1] = {};
    }
    auto fold_h = [&] () {
        #pragma unroll
        for (int mt = 0; mt < MTILES; ++mt) {
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                float2 f0 = __half22float2(frag_c_h[mt][n][0]), f1 = __half22float2(frag_c_h[mt][n][1]);
                frag_c[mt][n][0] += f0.x; frag_c[mt][n][1] += f0.y;
                frag_c[mt][n][2] += f1.x; frag_c[mt][n][3] += f1.y;
                frag_c_h[mt][n] = {};
            }
        }
    };

    load_a(k_beg, 0);
    uint32_t b0_c = 0u, b1_c = 0u, b0_n = 0u, b1_n = 0u;
    ld_b(k_beg, b0_c, b1_c);
    int abuf = 0, chunks = 0;
    for (int kc = k_beg; kc < k_end; kc += KSTEP)
    {
        if (kc + KSTEP < k_end) load_a(kc + KSTEP, abuf ^ 1); else cp_async_fence();
        cp_async_wait<1>(); __syncthreads();
        const int4* ca = (const int4*) sh_a[abuf];
        int sub = (kc + KSTEP < k_end) ? KSTEP : (k_end - kc);
        #pragma unroll
        for (int s = 0; s < KSTEP; ++s)
        {
            if (s >= sub) break;
            if (kc + s + 1 < k_end) ld_b(kc + s + 1, b0_n, b1_n);
            FragB fb0, fb1;
            dq_meta.dq(b0_c, b1_c, lane_id, fb0, fb1);
            const int c_swiz = ((s << 1) + ld_c0) ^ (ld_r & 7);
            #pragma unroll
            for (int mt = 0; mt < MTILES; ++mt)
            {
                FragA fa;
                ldsm4(fa, ca + (mt * 16 + ld_r) * A_COLS + c_swiz);
                ptx_mma_m16n8k16(fa, fb0, frag_c_h[mt][0]);
                ptx_mma_m16n8k16(fa, fb1, frag_c_h[mt][1]);
            }
            if (kc + s + 1 < k_end)
            {
                b0_c = b0_n;
                if constexpr (TWO_REG) b1_c = b1_n;
            }
        }
        __syncthreads();
        abuf ^= 1;
        if ((++chunks & 3) == 0) fold_h();
    }
    fold_h();

    const int r0_base = lane_id >> 2, c0 = (lane_id & 3) << 1;
    const int n_warp_off = n0 + warp_id * 16;
    const size_t slot_off = ((size_t) mat_j * ksplit + ks_id) * size_m * size_n;
    if constexpr (PARTIALS_FP16)
    {
        half* pbase = ((half*) partials) + slot_off;
        #pragma unroll
        for (int mt = 0; mt < MTILES; ++mt) {
            int r0 = mt * 16 + r0_base, r1 = r0 + 8;
            if (r0 < size_m) {
                *(half2*) (pbase + (size_t) r0 * size_n + n_warp_off + 0 + c0) = m64_clamp_f2_h2(frag_c[mt][0][0], frag_c[mt][0][1]);
                *(half2*) (pbase + (size_t) r0 * size_n + n_warp_off + 8 + c0) = m64_clamp_f2_h2(frag_c[mt][1][0], frag_c[mt][1][1]);
            }
            if (r1 < size_m) {
                *(half2*) (pbase + (size_t) r1 * size_n + n_warp_off + 0 + c0) = m64_clamp_f2_h2(frag_c[mt][0][2], frag_c[mt][0][3]);
                *(half2*) (pbase + (size_t) r1 * size_n + n_warp_off + 8 + c0) = m64_clamp_f2_h2(frag_c[mt][1][2], frag_c[mt][1][3]);
            }
        }
    }
    else
    {
        float* pbase = ((float*) partials) + slot_off;
        #pragma unroll
        for (int mt = 0; mt < MTILES; ++mt) {
            int r0 = mt * 16 + r0_base, r1 = r0 + 8;
            if (r0 < size_m) {
                float* d0 = pbase + (size_t) r0 * size_n + n_warp_off + 0 + c0;
                float* d1 = pbase + (size_t) r0 * size_n + n_warp_off + 8 + c0;
                d0[0] = frag_c[mt][0][0]; d0[1] = frag_c[mt][0][1];
                d1[0] = frag_c[mt][1][0]; d1[1] = frag_c[mt][1][1];
            }
            if (r1 < size_m) {
                float* d0 = pbase + (size_t) r1 * size_n + n_warp_off + 0 + c0;
                float* d1 = pbase + (size_t) r1 * size_n + n_warp_off + 8 + c0;
                d0[0] = frag_c[mt][0][2]; d0[1] = frag_c[mt][0][3];
                d1[0] = frag_c[mt][1][2]; d1[1] = frag_c[mt][1][3];
            }
        }
    }
}

template <bool c_fp32, bool PARTIALS_FP16>
__global__ void reg_m64_mgemm_reduce_had_out_kernel
(
    const void* __restrict__ partials,
    void* __restrict__ C,
    const half** __restrict__ svh_list,
    int size_m,
    int size_n,
    int ksplit
)
{
    int mat_j = blockIdx.y;
    const half* svh = svh_list[mat_j];
    size_t mat_off = (size_t) mat_j * ksplit * size_m * size_n;

    int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int nb128 = size_n >> 7;
    if (w >= size_m * nb128) return;
    int m = w / nb128;
    int col = (w % nb128) << 7;
    int lane = threadIdx.x & 31;

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int ks = 0; ks < ksplit; ++ks)
    {
        size_t off = mat_off + ((size_t) ks * size_m + m) * size_n + col + (lane << 2);
        float4 v;
        if constexpr (PARTIALS_FP16) v = m64_load_h4_f4(((const half*) partials) + off);
        else                         v = *(const float4*) (((const float*) partials) + off);
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }

    m64_had128_f4(acc, lane);
    float4 sc = m64_load_h4_f4(svh + col + (lane << 2));
    acc.x *= sc.x; acc.y *= sc.y; acc.z *= sc.z; acc.w *= sc.w;
    if constexpr (c_fp32)
        *(float4*) (((float*) C) + ((size_t) mat_j * size_m + m) * size_n + col + (lane << 2)) = acc;
    else
        m64_store_f4_h4(((half*) C) + ((size_t) mat_j * size_m + m) * size_n + col + (lane << 2), acc);
}

__global__ void reg_m64_mgemm_had_in_sliced_kernel
(
    const half* __restrict__ A,
    half* __restrict__ A_had,
    const half** __restrict__ suh_list,
    int size_m,
    int size_k,
    int num_had_src
)
{
    int blocks_k = size_k >> 7;
    int total_warps = size_m * blocks_k;
    int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (w >= total_warps) return;
    int m = w / blocks_k;
    int k0 = (w % blocks_k) << 7;
    int lane = threadIdx.x & 31;
    size_t off = (size_t) m * size_k + k0 + (lane << 2);
    size_t slab_stride = (size_t) size_m * size_k;
    float4 xv = m64_load_h4_f4(A + off);
    for (int j = 0; j < num_had_src; ++j)
    {
        float4 sc = m64_load_h4_f4(suh_list[j] + k0 + (lane << 2));
        float4 v = make_float4(xv.x * sc.x, xv.y * sc.y, xv.z * sc.z, xv.w * sc.w);
        m64_had128_f4(v, lane);
        m64_store_f4_h4(A_had + (size_t) j * slab_stride + off, v);
    }
}

template <int bits, int MTILES, int MIN_CTA, bool PARTIALS_FP16>
__global__ __launch_bounds__(256, MIN_CTA)
void reg_m64_mgemm_sliced_reuse_kernel
(
    const half* __restrict__ A_had,
    const uint16_t** __restrict__ B_list,
    const int* __restrict__ n_stride_list,
    const int* __restrict__ had_src_list,
    void* __restrict__ partials,
    int size_m,
    int size_k,
    int size_n,
    int ksplit
)
{
    constexpr int TWORDS = 8 * bits;
    constexpr int WARPS = 8;
    constexpr int TILESIZE_M = MTILES * 16;
    constexpr int TILESIZE_N = 128;
    constexpr int KSTEP = 4;
    constexpr int A_COLS = 8;

    __shared__ alignas(16) half sh_a[2][TILESIZE_M * 64];

    const int tid = threadIdx.x, warp_id = tid >> 5, lane_id = tid & 31;
    const int tile_n = blockIdx.x, ks_id = blockIdx.y, slice_j = blockIdx.z;
    const int n0 = tile_n * TILESIZE_N;
    if (n0 >= size_n) return;

    const int total_k_tiles = size_k >> 4;
    const int k_beg = (total_k_tiles * ks_id) / ksplit;
    const int k_end = (total_k_tiles * (ks_id + 1)) / ksplit;
    if (k_beg >= k_end) return;

    const int src = had_src_list[slice_j];
    const half* A = A_had + (size_t) src * size_m * size_k;
    const uint32_t* B32 = (const uint32_t*) B_list[slice_j];
    const int stride_n = n_stride_list[slice_j];
    const M64DqMeta<bits, false> dq_meta(lane_id);

    const size_t b_k_stride = (size_t) (stride_n >> 4) * TWORDS;
    const uint32_t* bp_base = B32 + (size_t) (tile_n * WARPS + warp_id) * TWORDS + lane_id;

    auto load_a = [&] (int k0, int buf)
    {
        int4* dst = (int4*) sh_a[buf];
        constexpr int n_int4 = TILESIZE_M * A_COLS;
        int rem_k = (k_end - k0) << 4;
        #pragma unroll
        for (int idx = tid; idx < n_int4; idx += 256)
        {
            int m = idx >> 3, c = idx & 7, cs = c ^ (m & 7);
            if (m < size_m && (c << 3) < rem_k)
                cp_async(dst + m * A_COLS + cs, (const int4*) (A + (size_t) m * size_k + (k0 << 4)) + c);
            else
                dst[m * A_COLS + cs] = make_int4(0, 0, 0, 0);
        }
        cp_async_fence();
    };
    auto ld_b = [&] (int kt) -> uint32_t
    {
        const uint32_t* p = bp_base + (size_t) kt * b_k_stride;
        return (TWORDS < 32 && lane_id >= TWORDS) ? 0u : __ldcs(p);
    };

    const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3), ld_c0 = lane_id >> 4;
    FragC frag_c[MTILES][2];
    FragC_h frag_c_h[MTILES][2];
    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt)
    {
        frag_c[mt][0] = {};   frag_c[mt][1] = {};
        frag_c_h[mt][0] = {}; frag_c_h[mt][1] = {};
    }
    auto fold_h = [&] () {
        #pragma unroll
        for (int mt = 0; mt < MTILES; ++mt) {
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                float2 f0 = __half22float2(frag_c_h[mt][n][0]), f1 = __half22float2(frag_c_h[mt][n][1]);
                frag_c[mt][n][0] += f0.x; frag_c[mt][n][1] += f0.y;
                frag_c[mt][n][2] += f1.x; frag_c[mt][n][3] += f1.y;
                frag_c_h[mt][n] = {};
            }
        }
    };

    load_a(k_beg, 0);
    uint32_t b_c = ld_b(k_beg), b_n = 0u;
    int abuf = 0, chunks = 0;
    for (int kc = k_beg; kc < k_end; kc += KSTEP)
    {
        if (kc + KSTEP < k_end) load_a(kc + KSTEP, abuf ^ 1); else cp_async_fence();
        cp_async_wait<1>(); __syncthreads();
        const int4* ca = (const int4*) sh_a[abuf];
        int sub = (kc + KSTEP < k_end) ? KSTEP : (k_end - kc);
        #pragma unroll
        for (int s = 0; s < KSTEP; ++s)
        {
            if (s >= sub) break;
            if (kc + s + 1 < k_end) b_n = ld_b(kc + s + 1);
            FragB fb0, fb1;
            dq_meta.dq(b_c, 0u, lane_id, fb0, fb1);
            const int c_swiz = ((s << 1) + ld_c0) ^ (ld_r & 7);
            #pragma unroll
            for (int mt = 0; mt < MTILES; ++mt)
            {
                FragA fa;
                ldsm4(fa, ca + (mt * 16 + ld_r) * A_COLS + c_swiz);
                ptx_mma_m16n8k16(fa, fb0, frag_c_h[mt][0]);
                ptx_mma_m16n8k16(fa, fb1, frag_c_h[mt][1]);
            }
            if (kc + s + 1 < k_end) b_c = b_n;
        }
        __syncthreads();
        abuf ^= 1;
        if ((++chunks & 3) == 0) fold_h();
    }
    fold_h();

    const int r0_base = lane_id >> 2, c0 = (lane_id & 3) << 1;
    const int n_warp_off = n0 + warp_id * 16;
    const size_t slot_off = ((size_t) slice_j * ksplit + ks_id) * size_m * size_n;
    if constexpr (PARTIALS_FP16)
    {
        half* pbase = ((half*) partials) + slot_off;
        #pragma unroll
        for (int mt = 0; mt < MTILES; ++mt) {
            int r0 = mt * 16 + r0_base, r1 = r0 + 8;
            if (r0 < size_m) {
                *(half2*) (pbase + (size_t) r0 * size_n + n_warp_off + 0 + c0) = m64_clamp_f2_h2(frag_c[mt][0][0], frag_c[mt][0][1]);
                *(half2*) (pbase + (size_t) r0 * size_n + n_warp_off + 8 + c0) = m64_clamp_f2_h2(frag_c[mt][1][0], frag_c[mt][1][1]);
            }
            if (r1 < size_m) {
                *(half2*) (pbase + (size_t) r1 * size_n + n_warp_off + 0 + c0) = m64_clamp_f2_h2(frag_c[mt][0][2], frag_c[mt][0][3]);
                *(half2*) (pbase + (size_t) r1 * size_n + n_warp_off + 8 + c0) = m64_clamp_f2_h2(frag_c[mt][1][2], frag_c[mt][1][3]);
            }
        }
    }
    else
    {
        float* pbase = ((float*) partials) + slot_off;
        #pragma unroll
        for (int mt = 0; mt < MTILES; ++mt) {
            int r0 = mt * 16 + r0_base, r1 = r0 + 8;
            if (r0 < size_m) {
                float* d0 = pbase + (size_t) r0 * size_n + n_warp_off + 0 + c0;
                float* d1 = pbase + (size_t) r0 * size_n + n_warp_off + 8 + c0;
                d0[0] = frag_c[mt][0][0]; d0[1] = frag_c[mt][0][1];
                d1[0] = frag_c[mt][1][0]; d1[1] = frag_c[mt][1][1];
            }
            if (r1 < size_m) {
                float* d0 = pbase + (size_t) r1 * size_n + n_warp_off + 0 + c0;
                float* d1 = pbase + (size_t) r1 * size_n + n_warp_off + 8 + c0;
                d0[0] = frag_c[mt][0][2]; d0[1] = frag_c[mt][0][3];
                d1[0] = frag_c[mt][1][2]; d1[1] = frag_c[mt][1][3];
            }
        }
    }
}

template <bool c_fp32, bool PARTIALS_FP16>
__global__ void reg_m64_mgemm_sliced_reduce_had_out_kernel
(
    const void* __restrict__ partials,
    const uintptr_t* __restrict__ c_list,
    const int* __restrict__ n_stride_list,
    const half** __restrict__ svh_list,
    int size_m,
    int size_n,
    int bszm_out,
    int ksplit
)
{
    int nb128 = size_n >> 7;
    int per_slice = size_m * nb128;
    int total_warps = bszm_out * per_slice;
    int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (w >= total_warps) return;
    int slice_j = w / per_slice;
    int rem = w - slice_j * per_slice;
    int m = rem / nb128;
    int col = (rem % nb128) << 7;
    int lane = threadIdx.x & 31;

    size_t slice_off = (size_t) slice_j * ksplit * size_m * size_n;
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int ks = 0; ks < ksplit; ++ks)
    {
        size_t off = slice_off + ((size_t) ks * size_m + m) * size_n + col + (lane << 2);
        float4 p;
        if constexpr (PARTIALS_FP16) p = m64_load_h4_f4(((const half*) partials) + off);
        else                         p = *(const float4*) (((const float*) partials) + off);
        v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
    }

    m64_had128_f4(v, lane);
    float4 sc = m64_load_h4_f4(svh_list[slice_j] + col + (lane << 2));
    v.x *= sc.x; v.y *= sc.y; v.z *= sc.z; v.w *= sc.w;

    int stride_n = n_stride_list[slice_j];
    if constexpr (c_fp32)
        *(float4*) (((float*) c_list[slice_j]) + (size_t) m * stride_n + col + (lane << 2)) = v;
    else
        m64_store_f4_h4(((half*) c_list[slice_j]) + (size_t) m * stride_n + col + (lane << 2), v);
}

// L2-aware & wave-aware ksplit selector for Multi-M (M = 17..64)
static int pick_ksplit_m64(
    int total_nb,
    int total_k_tiles,
    int num_sms,
    int target_blocks,
    size_t elems_per_split,
    int max_ks_cap,
    bool& out_use_fp16)
{
    const int mode = m64_fp16_partials_mode();
    const int max_ks_f32 = (int) (M64_WS_FLOATS / elems_per_split);
    const int max_ks_f16 = (int) (M64_WS_HALFS  / elems_per_split);
    const int max_ks_ws = (mode > 0) ? max_ks_f16 : max_ks_f32;
    const int max_ks_k  = MAX(1, total_k_tiles / 16);
    const int max_ks = MIN(max_ks_cap, MIN(max_ks_ws, max_ks_k));
    if (max_ks < 1) return 0;

    int raw = MAX(1, MIN(max_ks, (target_blocks + total_nb / 2) / total_nb));
    int k_chunks = total_k_tiles >> 2;
    int chosen = raw;
    if (k_chunks > 0)
    {
        int lo = MAX(1, raw - 3);
        int hi = MIN(max_ks, raw + 4);
        int best_ks = -1;
        float best_score = -1e9f;
        for (int ks = lo; ks <= hi; ++ks)
        {
            if ((k_chunks % ks) != 0) continue;
            int blocks = total_nb * ks;
            int waves = (blocks + num_sms - 1) / num_sms;
            float wave_eff = (float) blocks / (float) (waves * num_sms);
            float dist_pen = 0.015f * fabsf((float) blocks - (float) target_blocks) / (float) MAX(target_blocks, 1);
            // Small bonus for keeping FP16 partials inside RTX 3080 5 MB L2
            size_t b_f16 = (size_t) ks * elems_per_split * sizeof(half);
            float l2_bonus = (b_f16 <= RTX3080_L2_BUDGET) ? 0.03f : 0.0f;
            float score = wave_eff + l2_bonus - dist_pen;
            if (score > best_score) { best_score = score; best_ks = ks; }
        }
        if (best_ks > 0) chosen = best_ks;
    }

    size_t fp32_bytes = (size_t) chosen * elems_per_split * sizeof(float);
    if (mode <= 0)
        out_use_fp16 = false;
    else if (mode >= 2)
        out_use_fp16 = true;
    else
        out_use_fp16 = (fp32_bytes > RTX3080_L2_BUDGET) || (fp32_bytes > M64_WS_BYTES);
    return chosen;
}

} // namespace

// =================================================================================================
// Public Launch Wrappers (M = 17..64)
// =================================================================================================

bool exl3_gemm_reg_m64_reuse_enabled()
{
    return reg_m64_reuse_enabled_impl();
}

bool exl3_gemm_reg_m64_reuse_try_launch
(
    const half* A_ptr,
    const uint16_t* B_ptr,
    void* C_ptr,
    const half* suh_ptr,
    half* A_had_ptr,
    const half* svh_ptr,
    int size_m,
    int size_k,
    int size_n,
    int K,
    bool half_k,
    int cb,
    bool c_fp32,
    int device,
    int cc,
    int num_sms,
    cudaStream_t stream,
    Graph* graph
)
{
    if (!reg_m64_reuse_enabled_impl()) return false;
    if (cc != CC_AMPERE || cb != 2) return false;
    if (size_m < 17 || size_m > 64) return false;
    if (!suh_ptr || !A_had_ptr || !svh_ptr) return false;
    if ((size_k & 127) != 0 || (size_n & 127) != 0) return false;

    const int mtiles = (size_m <= 32) ? 2 : ((size_m <= 48) ? 3 : 4);

    // Wide-N direct ks=1 path (lm_head: K=6 or K=4, N >= 32768 -> ZERO partials, ZERO reduce!)
    if (!half_k && (K == 6 || K == 4) && size_n >= 32768)
    {
        int in_warps = size_m * (size_k >> 7);
        reg_m64_had_in_kernel<<<(in_warps + 7) / 8, 256, 0, stream>>>(A_ptr, A_had_ptr, suh_ptr, size_m, size_k);
        if (graph) {
            void* fn = (void*) reg_m64_had_in_kernel;
            graph->record_param(fn, GP_gemm_A, 0);
            graph->record_param(fn, GP_gemm_A_had, 1);
            graph->record_param(fn, GP_gemm_B_suh, 2);
            graph->record_param(fn, GP_end, 0);
        }

        int nb128 = size_n >> 7;
        void* gemm_fn = nullptr;
        #define LAUNCH_WD(FP32, BITS, MT, MC) do { \
            reg_m64_gemm_wide_direct_kernel<FP32, BITS, MT, MC><<<nb128, 256, 0, stream>>>( \
                A_had_ptr, (const uint32_t*) B_ptr, C_ptr, svh_ptr, size_m, size_k, size_n); \
            gemm_fn = (void*) reg_m64_gemm_wide_direct_kernel<FP32, BITS, MT, MC>; \
        } while (0)

        if (K == 6) {
            if (c_fp32) {
                if (mtiles == 2)      LAUNCH_WD(true, 6, 2, 2);
                else if (mtiles == 3) LAUNCH_WD(true, 6, 3, 2);
                else                  LAUNCH_WD(true, 6, 4, 1);
            } else {
                if (mtiles == 2)      LAUNCH_WD(false, 6, 2, 2);
                else if (mtiles == 3) LAUNCH_WD(false, 6, 3, 2);
                else                  LAUNCH_WD(false, 6, 4, 1);
            }
        } else {
            if (c_fp32) {
                if (mtiles == 2)      LAUNCH_WD(true, 4, 2, 3);
                else if (mtiles == 3) LAUNCH_WD(true, 4, 3, 2);
                else                  LAUNCH_WD(true, 4, 4, 2);
            } else {
                if (mtiles == 2)      LAUNCH_WD(false, 4, 2, 3);
                else if (mtiles == 3) LAUNCH_WD(false, 4, 3, 2);
                else                  LAUNCH_WD(false, 4, 4, 2);
            }
        }
        #undef LAUNCH_WD

        if (graph) {
            graph->record_param(gemm_fn, GP_gemm_A_had, 0);
            graph->record_param(gemm_fn, GP_gemm_B_trellis, 1);
            graph->record_param(gemm_fn, GP_gemm_C, 2);
            graph->record_param(gemm_fn, GP_gemm_B_svh, 3);
            graph->record_param(gemm_fn, GP_end, 0);
        }
        return true;
    }

    const bool supported = (!half_k && (K == 3 || K == 4 || K == 5 || K == 6)) || (half_k && K == 3);
    if (!supported) return false;

    const int nb = size_n >> 7; // TILESIZE_N = 128
    const int total_k_tiles = size_k >> 4;
    const int target_blocks = (total_k_tiles >= 768) ? ((50 * num_sms) / 10) : ((40 * num_sms) / 10);
    const int max_ks_cap = (nb <= 16) ? 16 : 13;
    bool p_fp16 = false;
    int ksplit = pick_ksplit_m64(nb, total_k_tiles, num_sms, target_blocks,
                                 (size_t) size_m * size_n, max_ks_cap, p_fp16);
    if (ksplit < 1) return false;

    size_t ws_bytes = (size_t) ksplit * size_m * size_n * (p_fp16 ? sizeof(half) : sizeof(float));
    void* partials = get_m64_ws_bytes(device, ws_bytes);
    if (!partials) return false;

    int in_warps = size_m * (size_k >> 7);
    reg_m64_had_in_kernel<<<(in_warps + 7) / 8, 256, 0, stream>>>(A_ptr, A_had_ptr, suh_ptr, size_m, size_k);
    if (graph) {
        void* fn = (void*) reg_m64_had_in_kernel;
        graph->record_param(fn, GP_gemm_A, 0);
        graph->record_param(fn, GP_gemm_A_had, 1);
        graph->record_param(fn, GP_gemm_B_suh, 2);
        graph->record_param(fn, GP_end, 0);
    }

    dim3 grid(nb, ksplit);
    const uint32_t* B32 = (const uint32_t*) B_ptr;
    void* gemm_fn = nullptr;

    #define LAUNCH_G64(BITS, MT, MC, HK, PF16) do { \
        reg_m64_gemm_reuse_kernel<BITS, MT, MC, HK, PF16><<<grid, 256, 0, stream>>>( \
            A_had_ptr, B32, partials, size_m, size_k, size_n, ksplit); \
        gemm_fn = (void*) reg_m64_gemm_reuse_kernel<BITS, MT, MC, HK, PF16>; \
    } while (0)

    #define DISPATCH_MT(BITS, HK, PF16, MC2, MC3, MC4) do { \
        if (mtiles == 2)      LAUNCH_G64(BITS, 2, MC2, HK, PF16); \
        else if (mtiles == 3) LAUNCH_G64(BITS, 3, MC3, HK, PF16); \
        else                  LAUNCH_G64(BITS, 4, MC4, HK, PF16); \
    } while (0)

    if (p_fp16) {
        if (K == 4 && !half_k)      DISPATCH_MT(4, false, true, 3, 2, 2);
        else if (K == 3 && half_k)  DISPATCH_MT(3, true,  true, 3, 2, 2);
        else if (K == 3 && !half_k) DISPATCH_MT(3, false, true, 3, 2, 2);
        else if (K == 5 && !half_k) DISPATCH_MT(5, false, true, 2, 2, 1);
        else                        DISPATCH_MT(6, false, true, 2, 2, 1);
    } else {
        if (K == 4 && !half_k)      DISPATCH_MT(4, false, false, 3, 2, 2);
        else if (K == 3 && half_k)  DISPATCH_MT(3, true,  false, 3, 2, 2);
        else if (K == 3 && !half_k) DISPATCH_MT(3, false, false, 3, 2, 2);
        else if (K == 5 && !half_k) DISPATCH_MT(5, false, false, 2, 2, 1);
        else                        DISPATCH_MT(6, false, false, 2, 2, 1);
    }
    #undef DISPATCH_MT
    #undef LAUNCH_G64

    if (graph) {
        graph->record_param(gemm_fn, GP_gemm_A_had, 0);
        graph->record_param(gemm_fn, GP_gemm_B_trellis, 1);
        graph->record_param(gemm_fn, GP_end, 0);
    }

    int out_warps = size_m * (size_n >> 7);
    void* red_fn = nullptr;
    if (c_fp32) {
        if (p_fp16) { reg_m64_reduce_had_out_kernel<true, true><<<(out_warps + 7) / 8, 256, 0, stream>>>(partials, C_ptr, svh_ptr, size_m, size_n, ksplit);  red_fn = (void*) reg_m64_reduce_had_out_kernel<true, true>; }
        else        { reg_m64_reduce_had_out_kernel<true, false><<<(out_warps + 7) / 8, 256, 0, stream>>>(partials, C_ptr, svh_ptr, size_m, size_n, ksplit); red_fn = (void*) reg_m64_reduce_had_out_kernel<true, false>; }
    } else {
        if (p_fp16) { reg_m64_reduce_had_out_kernel<false, true><<<(out_warps + 7) / 8, 256, 0, stream>>>(partials, C_ptr, svh_ptr, size_m, size_n, ksplit);  red_fn = (void*) reg_m64_reduce_had_out_kernel<false, true>; }
        else        { reg_m64_reduce_had_out_kernel<false, false><<<(out_warps + 7) / 8, 256, 0, stream>>>(partials, C_ptr, svh_ptr, size_m, size_n, ksplit); red_fn = (void*) reg_m64_reduce_had_out_kernel<false, false>; }
    }
    if (graph) {
        graph->record_param(red_fn, GP_gemm_C, 1);
        graph->record_param(red_fn, GP_gemm_B_svh, 2);
        graph->record_param(red_fn, GP_end, 0);
    }
    return true;
}

bool exl3_mgemm_reg_m64_reuse_try_launch
(
    const half* A_ptr,
    const uint16_t** B_ptr_ptr,
    void* C_ptr,
    const half** suh_ptr_ptr,
    half* A_had_ptr,
    const half** svh_ptr_ptr,
    int size_m,
    int size_k,
    int size_n,
    int bszm_in,
    int bszm_out,
    int K,
    bool half_k,
    int cb,
    bool c_fp32,
    const int* size_n_list_ptr,
    const uintptr_t* c_list_ptr,
    const int* n_stride_list_ptr,
    const int* had_src_list_ptr,
    int num_had_src,
    int n_div,
    int device,
    int cc,
    int num_sms,
    cudaStream_t stream,
    Graph* graph
)
{
    if (!reg_m64_reuse_enabled_impl()) return false;
    if (cc != CC_AMPERE || cb != 2 || half_k) return false;
    if (K != 3 && K != 4 && K != 5 && K != 6) return false;
    if (bszm_in != 1 || size_m < 17 || size_m > 64) return false;
    if (!A_had_ptr || !B_ptr_ptr || !suh_ptr_ptr || !svh_ptr_ptr) return false;
    if ((size_k & 127) != 0 || (size_n & 127) != 0) return false;

    const int mtiles = (size_m <= 32) ? 2 : ((size_m <= 48) ? 3 : 4);
    const bool sliced = (had_src_list_ptr != nullptr);

    if (sliced)
    {
        if (K != 3 && K != 4) return false;
        if (!c_list_ptr || !n_stride_list_ptr || !size_n_list_ptr || n_div != 0) return false;
        if (num_had_src < 1 || num_had_src > 8 || bszm_out < 2 || bszm_out > 64) return false;

        const int nb = size_n >> 7;
        const int total_nb = nb * bszm_out;
        const int total_k_tiles = size_k >> 4;
        bool p_fp16 = false;
        int ksplit = pick_ksplit_m64(total_nb, total_k_tiles, num_sms, (40 * num_sms) / 10,
                                     (size_t) bszm_out * size_m * size_n, 8, p_fp16);
        if (ksplit < 1) return false;

        size_t ws_bytes = (size_t) bszm_out * ksplit * size_m * size_n * (p_fp16 ? sizeof(half) : sizeof(float));
        void* partials = get_m64_ws_bytes(device, ws_bytes);
        if (!partials) return false;

        int in_warps = size_m * (size_k >> 7);
        reg_m64_mgemm_had_in_sliced_kernel<<<(in_warps + 7) / 8, 256, 0, stream>>>(
            A_ptr, A_had_ptr, suh_ptr_ptr, size_m, size_k, num_had_src);
        if (graph) {
            void* fn = (void*) reg_m64_mgemm_had_in_sliced_kernel;
            graph->record_param(fn, GP_mgemm_A, 0);
            graph->record_param(fn, GP_end, 0);
        }

        dim3 grid(nb, ksplit, bszm_out);
        #define LAUNCH_SL(BITS, MT, MC, PF16) \
            reg_m64_mgemm_sliced_reuse_kernel<BITS, MT, MC, PF16><<<grid, 256, 0, stream>>>( \
                A_had_ptr, B_ptr_ptr, n_stride_list_ptr, had_src_list_ptr, partials, size_m, size_k, size_n, ksplit)
        #define DISPATCH_SL(BITS, PF16) do { \
            if (mtiles == 2)      LAUNCH_SL(BITS, 2, 3, PF16); \
            else if (mtiles == 3) LAUNCH_SL(BITS, 3, 2, PF16); \
            else                  LAUNCH_SL(BITS, 4, 2, PF16); \
        } while (0)
        if (p_fp16) {
            if (K == 4) DISPATCH_SL(4, true);
            else        DISPATCH_SL(3, true);
        } else {
            if (K == 4) DISPATCH_SL(4, false);
            else        DISPATCH_SL(3, false);
        }
        #undef DISPATCH_SL
        #undef LAUNCH_SL

        int out_warps = bszm_out * size_m * (size_n >> 7);
        if (c_fp32) {
            if (p_fp16) reg_m64_mgemm_sliced_reduce_had_out_kernel<true, true><<<(out_warps + 7) / 8, 256, 0, stream>>>(partials, c_list_ptr, n_stride_list_ptr, svh_ptr_ptr, size_m, size_n, bszm_out, ksplit);
            else        reg_m64_mgemm_sliced_reduce_had_out_kernel<true, false><<<(out_warps + 7) / 8, 256, 0, stream>>>(partials, c_list_ptr, n_stride_list_ptr, svh_ptr_ptr, size_m, size_n, bszm_out, ksplit);
        } else {
            if (p_fp16) reg_m64_mgemm_sliced_reduce_had_out_kernel<false, true><<<(out_warps + 7) / 8, 256, 0, stream>>>(partials, c_list_ptr, n_stride_list_ptr, svh_ptr_ptr, size_m, size_n, bszm_out, ksplit);
            else        reg_m64_mgemm_sliced_reduce_had_out_kernel<false, false><<<(out_warps + 7) / 8, 256, 0, stream>>>(partials, c_list_ptr, n_stride_list_ptr, svh_ptr_ptr, size_m, size_n, bszm_out, ksplit);
        }
        return true;
    }

    if (size_n_list_ptr || c_list_ptr || n_stride_list_ptr) return false;
    if (bszm_out < 2 || bszm_out > 16) return false;

    const int nb = size_n >> 7;
    const int total_nb = nb * bszm_out;
    const int total_k_tiles = size_k >> 4;
    const int max_ks_cap = (total_nb <= 16) ? 16 : 8;
    bool p_fp16 = false;
    int ksplit = pick_ksplit_m64(total_nb, total_k_tiles, num_sms, (40 * num_sms) / 10,
                                 (size_t) bszm_out * size_m * size_n, max_ks_cap, p_fp16);
    if (ksplit < 1) return false;

    size_t ws_bytes = (size_t) bszm_out * ksplit * size_m * size_n * (p_fp16 ? sizeof(half) : sizeof(float));
    void* partials = get_m64_ws_bytes(device, ws_bytes);
    if (!partials) return false;

    int in_warps = size_m * (size_k >> 7);
    reg_m64_mgemm_had_in_kernel<<<dim3((in_warps + 7) / 8, bszm_out), 256, 0, stream>>>(
        A_ptr, A_had_ptr, suh_ptr_ptr, size_m, size_k);
    if (graph) {
        void* fn = (void*) reg_m64_mgemm_had_in_kernel;
        graph->record_param(fn, GP_mgemm_A, 0);
        graph->record_param(fn, GP_end, 0);
    }

    dim3 grid(nb, ksplit, bszm_out);
    #define LAUNCH_MG64(BITS, MT, MC, PF16) \
        reg_m64_mgemm_reuse_kernel<BITS, MT, MC, PF16><<<grid, 256, 0, stream>>>( \
            A_had_ptr, B_ptr_ptr, partials, size_m, size_k, size_n, ksplit)
    #define DISPATCH_MG64(BITS, PF16, MC2, MC3, MC4) do { \
        if (mtiles == 2)      LAUNCH_MG64(BITS, 2, MC2, PF16); \
        else if (mtiles == 3) LAUNCH_MG64(BITS, 3, MC3, PF16); \
        else                  LAUNCH_MG64(BITS, 4, MC4, PF16); \
    } while (0)

    if (p_fp16) {
        if (K == 4)      DISPATCH_MG64(4, true, 3, 2, 2);
        else if (K == 3) DISPATCH_MG64(3, true, 3, 2, 2);
        else if (K == 5) DISPATCH_MG64(5, true, 2, 2, 1);
        else             DISPATCH_MG64(6, true, 2, 2, 1);
    } else {
        if (K == 4)      DISPATCH_MG64(4, false, 3, 2, 2);
        else if (K == 3) DISPATCH_MG64(3, false, 3, 2, 2);
        else if (K == 5) DISPATCH_MG64(5, false, 2, 2, 1);
        else             DISPATCH_MG64(6, false, 2, 2, 1);
    }
    #undef DISPATCH_MG64
    #undef LAUNCH_MG64

    int out_warps = size_m * (size_n >> 7);
    void* red_fn = nullptr;
    if (c_fp32) {
        if (p_fp16) { reg_m64_mgemm_reduce_had_out_kernel<true, true><<<dim3((out_warps + 7) / 8, bszm_out), 256, 0, stream>>>(partials, C_ptr, svh_ptr_ptr, size_m, size_n, ksplit);  red_fn = (void*) reg_m64_mgemm_reduce_had_out_kernel<true, true>; }
        else        { reg_m64_mgemm_reduce_had_out_kernel<true, false><<<dim3((out_warps + 7) / 8, bszm_out), 256, 0, stream>>>(partials, C_ptr, svh_ptr_ptr, size_m, size_n, ksplit); red_fn = (void*) reg_m64_mgemm_reduce_had_out_kernel<true, false>; }
    } else {
        if (p_fp16) { reg_m64_mgemm_reduce_had_out_kernel<false, true><<<dim3((out_warps + 7) / 8, bszm_out), 256, 0, stream>>>(partials, C_ptr, svh_ptr_ptr, size_m, size_n, ksplit);  red_fn = (void*) reg_m64_mgemm_reduce_had_out_kernel<false, true>; }
        else        { reg_m64_mgemm_reduce_had_out_kernel<false, false><<<dim3((out_warps + 7) / 8, bszm_out), 256, 0, stream>>>(partials, C_ptr, svh_ptr_ptr, size_m, size_n, ksplit); red_fn = (void*) reg_m64_mgemm_reduce_had_out_kernel<false, false>; }
    }
    if (graph) {
        graph->record_param(red_fn, GP_mgemm_C, 1);
        graph->record_param(red_fn, GP_end, 0);
    }
    return true;
}

bool exl3_mlp_reg_m64_reuse_try_launch
(
    const half* x_ptr,
    const uint16_t* B_gate,
    const half* suh_gate,
    const half* svh_gate,
    const uint16_t* B_up,
    const half* suh_up,
    const half* svh_up,
    const uint16_t* B_down,
    const half* suh_down,
    const half* svh_down,
    half* guh_ptr,
    half* gu_fp16_ptr,
    half* down_xh_ptr,
    void* d_ptr,
    int size_m,
    int hidden_size,
    int interm_size,
    int K_gate,
    bool half_k_gate,
    int K_up,
    bool half_k_up,
    int K_down,
    bool half_k_down,
    bool c_fp32,
    int device,
    cudaStream_t stream,
    Graph* graph
)
{
    if (!reg_m64_reuse_enabled_impl()) return false;
    int cc = DevCtx::instance().get_cc(device);
    if (cc != CC_AMPERE || size_m < 17 || size_m > 64) return false;
    if ((hidden_size & 127) != 0 || (interm_size & 127) != 0) return false;
    if (!gu_fp16_ptr) return false;

    const bool gu_44   = (K_gate == 4 && !half_k_gate && K_up == 4 && !half_k_up);
    const bool gu_354  = (K_gate == 3 &&  half_k_gate && K_up == 4 && !half_k_up);
    const bool gu_3535 = (K_gate == 3 &&  half_k_gate && K_up == 3 &&  half_k_up);
    const bool gu_33   = (K_gate == 3 && !half_k_gate && K_up == 3 && !half_k_up);
    const bool d_ok    = (K_down == 4 && !half_k_down) || (K_down == 3 && half_k_down) || (K_down == 3 && !half_k_down);
    if (!(gu_44 || gu_354 || gu_3535 || gu_33) || !d_ok) return false;

    const int mtiles = (size_m <= 32) ? 2 : ((size_m <= 48) ? 3 : 4);
    const int num_sms = DevCtx::instance().get_num_sms(device);

    const int nb_d = hidden_size >> 7;
    const int total_k_d = interm_size >> 4;
    const int target_d = (total_k_d >= 768) ? ((50 * num_sms) / 10) : ((40 * num_sms) / 10);
    bool p_fp16 = false;
    int ks_d = pick_ksplit_m64(nb_d, total_k_d, num_sms, target_d,
                               (size_t) size_m * hidden_size, 13, p_fp16);
    if (ks_d < 1) return false;

    size_t down_ws_bytes = (size_t) ks_d * size_m * hidden_size * (p_fp16 ? sizeof(half) : sizeof(float));
    void* partials = get_m64_ws_bytes(device, down_ws_bytes);
    if (!partials) return false;

    // 1. Input Hadamard for gate & up together (reads x once!)
    int in_warps = size_m * (hidden_size >> 7);
    reg_m64_mlp_had_in_gu_kernel<<<(in_warps + 7) / 8, 256, 0, stream>>>(
        x_ptr, guh_ptr, suh_gate, suh_up, size_m, hidden_size);
    if (graph) {
        void* fn = (void*) reg_m64_mlp_had_in_gu_kernel;
        graph->record_param(fn, GP_gemm_A, 0);
        graph->record_param(fn, GP_end, 0);
    }

    // 2. Weight-Reusing Direct-Epilogue Gate+Up (312 CTAs, ks=1, 0 split-K partials!)
    dim3 grid_gu(interm_size >> 7, 1, 2);
    #define LAUNCH_GU(BG, HG, BU, HU, MT, MC) \
        reg_m64_mlp_gemm_gu_ks1_direct_kernel<BG, HG, BU, HU, MT, MC><<<grid_gu, 256, 0, stream>>>( \
            guh_ptr, (const uint32_t*) B_gate, svh_gate, (const uint32_t*) B_up, svh_up, \
            gu_fp16_ptr, size_m, hidden_size, interm_size)
    #define DISPATCH_GU(BG, HG, BU, HU) do { \
        if (mtiles == 2)      LAUNCH_GU(BG, HG, BU, HU, 2, 3); \
        else if (mtiles == 3) LAUNCH_GU(BG, HG, BU, HU, 3, 2); \
        else                  LAUNCH_GU(BG, HG, BU, HU, 4, 2); \
    } while (0)
    if (gu_44)        DISPATCH_GU(4, false, 4, false);
    else if (gu_354)  DISPATCH_GU(3, true,  4, false);
    else if (gu_3535) DISPATCH_GU(3, true,  3, true);
    else              DISPATCH_GU(3, false, 3, false);
    #undef DISPATCH_GU
    #undef LAUNCH_GU

    // 3. Direct Bridge: SiLU(g)*u * suh_down -> Hadamard-128 -> down_xh
    int mid_warps = size_m * (interm_size >> 7);
    reg_m64_mlp_bridge_silu_direct_kernel<<<(mid_warps + 7) / 8, 256, 0, stream>>>(
        gu_fp16_ptr, suh_down, down_xh_ptr, size_m, interm_size);

    // 4. Weight-Reusing Down GEMM (L2-resident FP16 partials)
    dim3 grid_d(nb_d, ks_d);
    #define LAUNCH_DN(BITS, HK, MT, MC, PF16) \
        reg_m64_gemm_reuse_kernel<BITS, MT, MC, HK, PF16><<<grid_d, 256, 0, stream>>>( \
            down_xh_ptr, (const uint32_t*) B_down, partials, size_m, interm_size, hidden_size, ks_d)
    #define DISPATCH_DN(BITS, HK, PF16) do { \
        if (mtiles == 2)      LAUNCH_DN(BITS, HK, 2, 3, PF16); \
        else if (mtiles == 3) LAUNCH_DN(BITS, HK, 3, 2, PF16); \
        else                  LAUNCH_DN(BITS, HK, 4, 2, PF16); \
    } while (0)
    if (p_fp16) {
        if (K_down == 4)      DISPATCH_DN(4, false, true);
        else if (half_k_down) DISPATCH_DN(3, true,  true);
        else                  DISPATCH_DN(3, false, true);
    } else {
        if (K_down == 4)      DISPATCH_DN(4, false, false);
        else if (half_k_down) DISPATCH_DN(3, true,  false);
        else                  DISPATCH_DN(3, false, false);
    }
    #undef DISPATCH_DN
    #undef LAUNCH_DN

    // 5. Reduce partials + output Hadamard-128 + svh_down -> d
    int out_warps = size_m * (hidden_size >> 7);
    void* red_fn = nullptr;
    if (c_fp32) {
        if (p_fp16) { reg_m64_reduce_had_out_kernel<true, true><<<(out_warps + 7) / 8, 256, 0, stream>>>(partials, d_ptr, svh_down, size_m, hidden_size, ks_d);  red_fn = (void*) reg_m64_reduce_had_out_kernel<true, true>; }
        else        { reg_m64_reduce_had_out_kernel<true, false><<<(out_warps + 7) / 8, 256, 0, stream>>>(partials, d_ptr, svh_down, size_m, hidden_size, ks_d); red_fn = (void*) reg_m64_reduce_had_out_kernel<true, false>; }
    } else {
        if (p_fp16) { reg_m64_reduce_had_out_kernel<false, true><<<(out_warps + 7) / 8, 256, 0, stream>>>(partials, d_ptr, svh_down, size_m, hidden_size, ks_d);  red_fn = (void*) reg_m64_reduce_had_out_kernel<false, true>; }
        else        { reg_m64_reduce_had_out_kernel<false, false><<<(out_warps + 7) / 8, 256, 0, stream>>>(partials, d_ptr, svh_down, size_m, hidden_size, ks_d); red_fn = (void*) reg_m64_reduce_had_out_kernel<false, false>; }
    }
    if (graph) {
        graph->record_param(red_fn, GP_gemm_C, 1);
        graph->record_param(red_fn, GP_end, 0);
    }
    return true;
}

#endif
