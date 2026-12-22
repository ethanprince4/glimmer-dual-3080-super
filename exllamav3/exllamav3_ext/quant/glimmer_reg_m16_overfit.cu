#if !defined(USE_ROCM)

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include "glimmer_reg_m16_overfit.cuh"
#include "exl3_gemm_reg_m16.cuh"
#include "../util.h"
#include "../util.cuh"
#include "../ptx.cuh"
#include "exl3_devctx.cuh"
#include "codebook.cuh"
#include "hadamard_inner.cuh"
#include "../astra86/sol_ptx_l2.cuh"
#include "../astra86/sol_bw_l2_pipe86.cuh"
#include "../astra86/glimmer_mlp_sparse_m16_sol.cuh"
#include "../astra86/dflash2_sol_kernels.cuh"
#include <cstring>

namespace {

static bool overfit_pipe86_linear_enabled()
{
    static const bool enabled = [] {
        const char* p = std::getenv("EXL3_PIPE86_LINEAR");
        return p && p[0] == '1' && !p[1];
    }();
    return enabled;
}

static bool overfit_pipe86_sol_enabled()
{
    static const bool enabled = [] {
        const char* p = std::getenv("EXL3_PIPE86_SOL");
        return p && atoi(p) != 0;
    }();
    return enabled;
}

static bool overfit_dflash2_sol_enabled()
{
    static const bool enabled = [] {
        const char* p = std::getenv("EXL3_DFLASH2_SOL");
        return p && atoi(p) != 0;
    }();
    return enabled;
}

static float overfit_sparse_mlp_thresh()
{
    static const float th = [] {
        const char* p = std::getenv("EXL3_SPARSE_MLP_THRESH");
        return p ? (float)atof(p) : 0.0f;
    }();
    return th;
}

static GlimmerSparseSolGranularity overfit_sparse_mlp_granularity()
{
    static const GlimmerSparseSolGranularity g = [] {
        const char* p = std::getenv("EXL3_SPARSE_MLP_GRANULARITY");
        if (p && (strcmp(p, "h16") == 0 || strcmp(p, "tile16") == 0 || strcmp(p, "1") == 0))
            return GLIMMER_SP_H16_TILE;
        return GLIMMER_SP_H128_BLOCK;
    }();
    return g;
}

static GlimmerSparseSolMetric overfit_sparse_mlp_metric()
{
    static const GlimmerSparseSolMetric m = [] {
        const char* p = std::getenv("EXL3_SPARSE_MLP_METRIC");
        if (p && (strcmp(p, "max") == 0 || strcmp(p, "max_abs") == 0 || strcmp(p, "0") == 0))
            return GLIMMER_SP_METRIC_MAX_ABS;
        return GLIMMER_SP_METRIC_RMS;
    }();
    return m;
}

// H5/H13 explicit dispatch gates:
//   - EXL3_GLIMMER_OVERFIT_MLP=0 cleanly disables overfit MLP/GEMM so EXL3_PIPE86_LINEAR=1 runs.
//   - EXL3_GLIMMER_OVERFIT=1 enables general overfit GEMM/head (and MLP unless EXL3_GLIMMER_OVERFIT_MLP=0).
//   - EXL3_GLIMMER_OVERFIT_HEAD=1|0 independently toggles 6-bit wide-N lm_head overfit.
//   - EXL3_GLIMMER_OVERFIT_DRAFT_MLP=0 (default) skips non-Glimmer/Aktor 3.5-bit draft MLPs
//     so overfit MLP only runs on Glimmer 4/4/4 6656x19968 target MLPs (-0.31ms GPU0 win without
//     the +0.33ms Aktor draft slowdown).
static int _glimmer_overfit_gemm_mode = -1;
static bool glimmer_overfit_gemm_enabled()
{
    if (_glimmer_overfit_gemm_mode < 0)
    {
        const char* ov = std::getenv("EXL3_GLIMMER_OVERFIT");
        if (ov) _glimmer_overfit_gemm_mode = (atoi(ov) != 0) ? 1 : 0;
        else
        {
            const char* mlp = std::getenv("EXL3_GLIMMER_OVERFIT_MLP");
            if (mlp) _glimmer_overfit_gemm_mode = (atoi(mlp) != 0) ? 1 : 0;
            else
            {
                const char* all = std::getenv("EXL3_GLIMMER_OVERFIT_ALL");
                _glimmer_overfit_gemm_mode = (all && atoi(all) != 0) ? 1 : 0;
            }
        }
    }
    return _glimmer_overfit_gemm_mode != 0 && exl3_gemm_reg_m16_enabled();
}

static int _glimmer_overfit_head_mode = -1;
static bool glimmer_overfit_head_enabled()
{
    if (_glimmer_overfit_head_mode < 0)
    {
        const char* h = std::getenv("EXL3_GLIMMER_OVERFIT_HEAD");
        if (h) _glimmer_overfit_head_mode = (atoi(h) != 0) ? 1 : 0;
        else _glimmer_overfit_head_mode = glimmer_overfit_gemm_enabled() ? 1 : 0;
    }
    return _glimmer_overfit_head_mode != 0 && exl3_gemm_reg_m16_enabled();
}

static int _glimmer_overfit_mlp_mode = -1;
static int _glimmer_overfit_mlp_explicit = 0;
static bool glimmer_overfit_mlp_enabled()
{
    if (_glimmer_overfit_mlp_mode < 0)
    {
        const char* e = std::getenv("EXL3_GLIMMER_OVERFIT_MLP");
        if (e)
        {
            _glimmer_overfit_mlp_explicit = 1;
            _glimmer_overfit_mlp_mode = (atoi(e) != 0) ? 1 : 0;
        }
        else
        {
            const char* ov = std::getenv("EXL3_GLIMMER_OVERFIT");
            if (ov) _glimmer_overfit_mlp_mode = (atoi(ov) != 0) ? 1 : 0;
            else
            {
                const char* all = std::getenv("EXL3_GLIMMER_OVERFIT_ALL");
                _glimmer_overfit_mlp_mode = (all && atoi(all) != 0) ? 1 : 0;
            }
        }
    }
    return _glimmer_overfit_mlp_mode != 0 && exl3_gemm_reg_m16_enabled();
}

static int _glimmer_overfit_draft_mlp_mode = -1;
static bool glimmer_overfit_draft_mlp_enabled()
{
    if (_glimmer_overfit_draft_mlp_mode < 0)
    {
        const char* e = std::getenv("EXL3_GLIMMER_OVERFIT_DRAFT_MLP");
        _glimmer_overfit_draft_mlp_mode = (e && atoi(e) != 0) ? 1 : 0;
    }
    return _glimmer_overfit_draft_mlp_mode != 0;
}

static int _fp16_partials_mode = -1;
static int fp16_partials_mode()
{
    if (_fp16_partials_mode < 0)
    {
        const char* e = std::getenv("EXL3_REG_M16_FP16_PARTIALS");
        // Default 1: automatically use FP16 split-K partials when FP32 partials would exceed
        // 4.2 MB (RTX 3080 5 MB L2 budget!). Set 2 to always use FP16 partials, 0 to disable.
        _fp16_partials_mode = e ? atoi(e) : 1;
    }
    return _fp16_partials_mode;
}

static int _mlp_ks1_direct_mode = -1;
static int mlp_ks1_direct_mode()
{
    if (_mlp_ks1_direct_mode < 0)
    {
        const char* e = std::getenv("EXL3_REG_M16_MLP_KS1_DIRECT");
        _mlp_ks1_direct_mode = e ? atoi(e) : 1;
    }
    return _mlp_ks1_direct_mode;
}

static constexpr size_t REG_M16_WS_BYTES  = WORKSPACE_SIZE;                  // 16 MB
static constexpr size_t REG_M16_WS_FLOATS = WORKSPACE_SIZE / sizeof(float);  // 4M floats
static constexpr size_t RTX3080_L2_BUDGET = 4400000ULL;                      // 4.2 MiB safe L2 cap on 5 MiB RTX 3080

static void* get_reg_m16_ws_bytes(int device, size_t need_bytes)
{
    if (need_bytes > REG_M16_WS_BYTES) return nullptr;
    return DevCtx::instance().get_ws(device);
}

// Pure-register 128-element Walsh-Hadamard transform (ZERO SMEM)
__device__ __forceinline__ void reg_had128_f4(float4& v, int lane)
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

__device__ __forceinline__ float4 load_h4_f4(const half* p)
{
    const half2* p2 = (const half2*) p;
    float2 a = __half22float2(p2[0]);
    float2 b = __half22float2(p2[1]);
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ void store_f4_h4(half* p, const float4& v)
{
    half2* p2 = (half2*) p;
    p2[0] = __floats2half2_rn(v.x, v.y);
    p2[1] = __floats2half2_rn(v.z, v.w);
}

// -------------------------------------------------------------------------------------------------
// Warp-shuffle zero-SMEM register dequantizers for ALL Muse-Glimmer & Aktor mul1 (cb=2) bitrates:
//   K = 3, 3.5, 4, 5, 6
// -------------------------------------------------------------------------------------------------

__device__ __forceinline__ void dq8_4bits_reg(uint32_t b_word, int lane_id, FragB& frag0, FragB& frag1)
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

__device__ __forceinline__ void dq8_3bits_reg(uint32_t b_word, int src_a, int src_b, int s0, FragB& frag0, FragB& frag1)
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

__device__ __forceinline__ void dq8_35bits_reg(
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

// NEW: Register-staged warp-shuffle dequant for bits=5 (TWORDS=40, mul1: 2 regs/lane, zero SMEM!)
// Exact match to exl3_dq.cuh::dq8_5bits for Aktor fc (33280x6656), q_proj (6656x4096), o_proj (4096x6656).
__device__ __forceinline__ uint32_t shfl40(uint32_t b0, uint32_t b1, int idx)
{
    uint32_t lo = __shfl_sync(0xffffffffu, b0, idx & 31);
    uint32_t hi = __shfl_sync(0xffffffffu, b1, idx & 7);
    return (idx < 32) ? lo : hi;
}

__device__ __forceinline__ void dq8_5bits_reg(
    uint32_t b0, uint32_t b1, int idx0, int idx1, int idx2, int sh,
    FragB& frag0, FragB& frag1)
{
    uint32_t u0 = shfl40(b0, b1, idx0);
    uint32_t u1 = shfl40(b0, b1, idx1);
    uint32_t u2 = shfl40(b0, b1, idx2);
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

// Register-staged warp-shuffle dequant for bits=6 (TWORDS=48, mul1: 2 regs/lane, zero SMEM!)
__device__ __forceinline__ uint32_t shfl48(uint32_t b0, uint32_t b1, int idx)
{
    uint32_t lo = __shfl_sync(0xffffffffu, b0, idx & 31);
    uint32_t hi = __shfl_sync(0xffffffffu, b1, idx & 15);
    return (idx < 32) ? lo : hi;
}

__device__ __forceinline__ void dq8_6bits_reg(
    uint32_t b0, uint32_t b1, int i0, int i1, int i2, int is_even,
    FragB& frag0, FragB& frag1)
{
    uint32_t u0 = shfl48(b0, b1, i0);
    uint32_t u1 = shfl48(b0, b1, i1);
    uint32_t u2 = shfl48(b0, b1, i2);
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

// Lane-constant precomputed metadata for any (bits, half_k) in {3, 3.5, 4, 5, 6}
template <int bits, bool half_k>
struct RegDqMeta
{
    int p0, p1, p2, p3, p4, p5;

    __device__ __forceinline__ RegDqMeta(int lane_id) : p0(0), p1(0), p2(0), p3(0), p4(0), p5(0)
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
            p0 = idx0;
            p1 = idx1;
            p2 = idx2;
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
        if constexpr (!half_k && bits == 4)      dq8_4bits_reg(b0, lane_id, fb0, fb1);
        else if constexpr (!half_k && bits == 3) dq8_3bits_reg(b0, p0, p1, p2, fb0, fb1);
        else if constexpr (half_k && bits == 3)  dq8_35bits_reg(b0, p0, p1, p2, p3, p4, p5, fb0, fb1);
        else if constexpr (!half_k && bits == 5) dq8_5bits_reg(b0, b1, p0, p1, p2, p3, fb0, fb1);
        else if constexpr (!half_k && bits == 6) dq8_6bits_reg(b0, b1, p0, p1, p2, p3, fb0, fb1);
    }
};

__global__ void reg_m16_ov_had_in_kernel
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
    int off = m * size_k + k0 + (lane << 2);
    float4 v = load_h4_f4(A + off);
    float4 sc = load_h4_f4(suh + k0 + (lane << 2));
    v.x *= sc.x; v.y *= sc.y; v.z *= sc.z; v.w *= sc.w;
    reg_had128_f4(v, lane);
    store_f4_h4(A_had + off, v);
}

// -------------------------------------------------------------------------------------------------
// Generic Split-K Warp-Shuffle GEMM supporting K in {3, 3.5, 4, 5, 6} and FP32 or FP16 Partials!
// -------------------------------------------------------------------------------------------------
template <int bits, int WARPS, int WNT, int MIN_CTA, bool half_k = false, bool PARTIALS_FP16 = false>
__global__ __launch_bounds__(WARPS * 32, MIN_CTA)
void reg_m16_gemm_overfit_kernel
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
    constexpr int TILESIZE_N = WARPS * WNT * 16;
    constexpr int FRAGS_N = WNT * 2;
    constexpr int KSTEP = 4;
    constexpr int A_COLS = KSTEP * 2;
    constexpr int A_SWIZ_MASK = A_COLS - 1;

    __shared__ alignas(16) half sh_a[2][16 * (KSTEP * 16)];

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

    const RegDqMeta<bits, half_k> dq_meta(lane_id);

    const int ntiles_full = size_n >> 4;
    const size_t b_k_stride = (size_t) ntiles_full * TWORDS;
    const int warp_nt0 = tile_n * (WARPS * WNT) + warp_id * WNT;
    const uint32_t* bp_base = B32 + (size_t) warp_nt0 * TWORDS + lane_id;

    auto load_a_chunk = [&] (int k_tile0, int buf)
    {
        int4* dst = (int4*) sh_a[buf];
        constexpr int n_int4 = 16 * A_COLS;
        int rem_k = (k_end - k_tile0) << 4;
        for (int idx = tid; idx < n_int4; idx += WARPS * 32)
        {
            int m = idx >> 3;
            int c = idx & A_SWIZ_MASK;
            int c_swiz = c ^ (m & A_SWIZ_MASK);
            if (m < size_m && (c << 3) < rem_k)
                cp_async(dst + m * A_COLS + c_swiz, (const int4*) (A + m * size_k + (k_tile0 << 4)) + c);
            else
                dst[m * A_COLS + c_swiz] = make_int4(0, 0, 0, 0);
        }
        cp_async_fence();
    };

    const uint64_t ef_pol = sol_bw::l2_evict_first_policy();
    auto ld_b_tile = [&] (int k_tile, uint32_t (&r0)[WNT], uint32_t (&r1)[WNT])
    {
        const uint32_t* p = bp_base + (size_t) k_tile * b_k_stride;
        #pragma unroll
        for (int w = 0; w < WNT; ++w)
        {
            if constexpr (TWORDS < 32)
            {
                r0[w] = (lane_id < TWORDS) ? sol_bw::ldg_ef_256b(p + w * TWORDS, ef_pol) : 0u;
                r1[w] = 0u;
            }
            else if constexpr (!TWO_REG)
            {
                r0[w] = sol_bw::ldg_ef_256b(p + w * TWORDS, ef_pol);
                r1[w] = 0u;
            }
            else
            {
                r0[w] = sol_bw::ldg_ef_256b(p + w * TWORDS, ef_pol);
                r1[w] = (lane_id < (TWORDS - 32)) ? sol_bw::ldg_ef_256b(p + w * TWORDS + 32, ef_pol) : 0u;
            }
        }
    };

    const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3);
    const int ld_c0 = (lane_id >> 4);

    FragC frag_c[FRAGS_N];
    #pragma unroll
    for (int n = 0; n < FRAGS_N; ++n) frag_c[n] = {};
    FragC_h frag_c_h[FRAGS_N];
    #pragma unroll
    for (int n = 0; n < FRAGS_N; ++n) frag_c_h[n] = {};

    auto fold_h = [&] ()
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float2 f0 = __half22float2(frag_c_h[n][0]);
            float2 f1 = __half22float2(frag_c_h[n][1]);
            frag_c[n][0] += f0.x; frag_c[n][1] += f0.y;
            frag_c[n][2] += f1.x; frag_c[n][3] += f1.y;
            frag_c_h[n] = {};
        }
    };

    load_a_chunk(k_beg, 0);
    uint32_t b0_cur[WNT], b1_cur[WNT], b0_nxt[WNT], b1_nxt[WNT];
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

            int c = (s << 1) + ld_c0;
            int c_swiz = c ^ (ld_r & A_SWIZ_MASK);
            FragA fa;
            ldsm4(fa, cur_a4 + ld_r * A_COLS + c_swiz);

            #pragma unroll
            for (int w = 0; w < WNT; ++w)
            {
                FragB fb0, fb1;
                dq_meta.dq(b0_cur[w], b1_cur[w], lane_id, fb0, fb1);
                ptx_mma_m16n8k16(fa, fb0, frag_c_h[2 * w]);
                ptx_mma_m16n8k16(fa, fb1, frag_c_h[2 * w + 1]);
            }
            if (k_cur + 1 < k_end)
            {
                #pragma unroll
                for (int w = 0; w < WNT; ++w)
                {
                    b0_cur[w] = b0_nxt[w];
                    if constexpr (TWO_REG) b1_cur[w] = b1_nxt[w];
                }
            }
        }
        __syncthreads();
        abuf ^= 1;
        chunks_done++;
        if ((chunks_done & 3) == 0) fold_h();
    }
    fold_h();

    const int r0 = lane_id >> 2;
    const int r1 = r0 + 8;
    const int c0 = (lane_id & 3) << 1;
    const int n_warp_off = n0 + warp_id * WNT * 16;

    if constexpr (PARTIALS_FP16)
    {
        half* pbase = ((half*) partials) + (size_t) ks_id * size_m * size_n;
        if (r0 < size_m)
        {
            #pragma unroll
            for (int n = 0; n < FRAGS_N; ++n)
                *(half2*) (pbase + r0 * size_n + n_warp_off + n * 8 + c0) = __floats2half2_rn(frag_c[n][0], frag_c[n][1]);
        }
        if (r1 < size_m)
        {
            #pragma unroll
            for (int n = 0; n < FRAGS_N; ++n)
                *(half2*) (pbase + r1 * size_n + n_warp_off + n * 8 + c0) = __floats2half2_rn(frag_c[n][2], frag_c[n][3]);
        }
    }
    else
    {
        float* pbase = ((float*) partials) + (size_t) ks_id * size_m * size_n;
        if (r0 < size_m)
        {
            #pragma unroll
            for (int n = 0; n < FRAGS_N; ++n)
            {
                float* dst = pbase + r0 * size_n + n_warp_off + n * 8 + c0;
                dst[0] = frag_c[n][0];
                dst[1] = frag_c[n][1];
            }
        }
        if (r1 < size_m)
        {
            #pragma unroll
            for (int n = 0; n < FRAGS_N; ++n)
            {
                float* dst = pbase + r1 * size_n + n_warp_off + n * 8 + c0;
                dst[0] = frag_c[n][2];
                dst[1] = frag_c[n][3];
            }
        }
    }
}

template <bool c_fp32, bool PARTIALS_FP16>
__global__ void reg_m16_reduce_had_out_overfit_kernel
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

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int ks = 0; ks < ksplit; ++ks)
    {
        size_t off = ((size_t) ks * size_m + m) * size_n + col + (lane << 2);
        float4 v;
        if constexpr (PARTIALS_FP16)
            v = load_h4_f4(((const half*) partials) + off);
        else
            v = *(const float4*) (((const float*) partials) + off);
        acc0 += v.x; acc1 += v.y; acc2 += v.z; acc3 += v.w;
    }

    float4 v = make_float4(acc0, acc1, acc2, acc3);
    reg_had128_f4(v, lane);
    float4 sc = load_h4_f4(svh + col + (lane << 2));
    v.x *= sc.x; v.y *= sc.y; v.z *= sc.z; v.w *= sc.w;
    if constexpr (c_fp32)
        *(float4*) (((float*) C) + (size_t) m * size_n + col + (lane << 2)) = v;
    else
        store_f4_h4(((half*) C) + (size_t) m * size_n + col + (lane << 2), v);
}

// -------------------------------------------------------------------------------------------------
// Phase-2A + Phase-2C: L2-Resident W2T4 ks=1 Direct-Epilogue Heterogeneous Gate+Up MLP Kernel!
//   - Eliminates ALL 5.11 MB split-K partials (> 5 MB RTX 3080 L2) -> 532 MB GDDR6X spill saved/step!
//   - Supports BOTH Glimmer (4.0b/4.0b) AND Aktor (3.5b/4.0b) in ONE fused kernel!
//   - 312 CTAs (156 gate + 156 up) on 68 SMs with MIN_CTA=4 -> exact same SM wave balance as W4T4 ks=2,
//     with in-epilogue Hadamard-128 + svh writing only 1.28 MB FP16 (100% L2-resident!).
// -------------------------------------------------------------------------------------------------
__global__ void reg_m16_ov_mlp_had_in_gu_kernel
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
    int off = m * hidden_size + k0 + (lane << 2);

    float4 xv = load_h4_f4(x + off);
    float4 sg = load_h4_f4(suh_g + k0 + (lane << 2));
    float4 su = load_h4_f4(suh_u + k0 + (lane << 2));

    float4 vg = make_float4(xv.x * sg.x, xv.y * sg.y, xv.z * sg.z, xv.w * sg.w);
    reg_had128_f4(vg, lane);
    store_f4_h4(guh + off, vg);

    float4 vu = make_float4(xv.x * su.x, xv.y * su.y, xv.z * su.z, xv.w * su.w);
    reg_had128_f4(vu, lane);
    store_f4_h4(guh + (size_t) size_m * hidden_size + off, vu);
}

template <int bits_g, bool hk_g, int bits_u, bool hk_u>
__global__ __launch_bounds__(64, 4)
void reg_m16_mlp_gemm_gu_ks1_direct_kernel
(
    const half* __restrict__ guh,
    const uint32_t* __restrict__ B_gate,
    const half* __restrict__ svh_gate,
    const uint32_t* __restrict__ B_up,
    const half* __restrict__ svh_up,
    half* __restrict__ gu_out,     // [2, size_m, interm_size] fp16 (1.28 MB -> 100% L2-resident!)
    int size_m,
    int size_k,
    int size_n
)
{
    constexpr int TWORDS_G = hk_g ? (4 * (2 * bits_g + 1)) : (8 * bits_g);
    constexpr int TWORDS_U = hk_u ? (4 * (2 * bits_u + 1)) : (8 * bits_u);
    constexpr int WARPS = 2;
    constexpr int WNT = 4;
    constexpr int TILESIZE_N = 128;
    constexpr int FRAGS_N = 8;
    constexpr int KSTEP = 4;
    constexpr int A_COLS = 8;

    __shared__ alignas(16) half sh_a[2][16 * 64]; // 4 KB SMEM -> 4 CTAs/SM (16 KB/SM)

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
    const int warp_nt0 = tile_n * 8 + warp_id * 4;
    const uint32_t* bp_base = B32 + (size_t) warp_nt0 * twords + lane_id;

    const RegDqMeta<bits_g, hk_g> meta_g(lane_id);
    const RegDqMeta<bits_u, hk_u> meta_u(lane_id);

    auto load_a = [&] (int k_tile0, int buf)
    {
        int4* dst = (int4*) sh_a[buf];
        int rem_k = (total_k_tiles - k_tile0) << 4;
        for (int idx = tid; idx < 128; idx += 64)
        {
            int m = idx >> 3;
            int c = idx & 7;
            int cs = c ^ (m & 7);
            if (m < size_m && (c << 3) < rem_k)
                cp_async(dst + m * A_COLS + cs, (const int4*) (A + m * size_k + (k_tile0 << 4)) + c);
            else
                dst[m * A_COLS + cs] = make_int4(0, 0, 0, 0);
        }
        cp_async_fence();
    };

    const uint64_t ef_pol = sol_bw::l2_evict_first_policy();
    auto ld_b = [&] (int k_tile, uint32_t (&reg)[WNT])
    {
        const uint32_t* p = bp_base + (size_t) k_tile * b_k_stride;
        #pragma unroll
        for (int w = 0; w < WNT; ++w)
            reg[w] = (lane_id < twords) ? sol_bw::ldg_ef_256b(p + w * twords, ef_pol) : 0u;
    };

    const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3);
    const int ld_c0 = (lane_id >> 4);

    FragC frag_c[FRAGS_N];
    #pragma unroll
    for (int n = 0; n < FRAGS_N; ++n) frag_c[n] = {};
    FragC_h frag_c_h[FRAGS_N];
    #pragma unroll
    for (int n = 0; n < FRAGS_N; ++n) frag_c_h[n] = {};

    auto fold_h = [&] ()
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float2 f0 = __half22float2(frag_c_h[n][0]);
            float2 f1 = __half22float2(frag_c_h[n][1]);
            frag_c[n][0] += f0.x; frag_c[n][1] += f0.y;
            frag_c[n][2] += f1.x; frag_c[n][3] += f1.y;
            frag_c_h[n] = {};
        }
    };

    load_a(0, 0);
    uint32_t b_cur[WNT], b_nxt[WNT];
    ld_b(0, b_cur);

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
            if (kc + s + 1 < total_k_tiles) ld_b(kc + s + 1, b_nxt);

            int c = (s << 1) + ld_c0;
            FragA fa;
            ldsm4(fa, ca + ld_r * A_COLS + (c ^ (ld_r & 7)));

            #pragma unroll
            for (int w = 0; w < WNT; ++w)
            {
                FragB fb0, fb1;
                if (mat_j == 0) meta_g.dq(b_cur[w], 0u, lane_id, fb0, fb1);
                else            meta_u.dq(b_cur[w], 0u, lane_id, fb0, fb1);
                ptx_mma_m16n8k16(fa, fb0, frag_c_h[2 * w]);
                ptx_mma_m16n8k16(fa, fb1, frag_c_h[2 * w + 1]);
            }
            if (kc + s + 1 < total_k_tiles)
            {
                #pragma unroll
                for (int w = 0; w < WNT; ++w) b_cur[w] = b_nxt[w];
            }
        }
        __syncthreads();
        abuf ^= 1;
        if ((++chunks & 3) == 0) fold_h();
    }
    fold_h();

    // Direct in-epilogue Hadamard-128 + svh via sh_a (2 passes x 8 rows, ZERO global partials!)
    float* sh_f = (float*) sh_a;
    const int r0 = lane_id >> 2;
    const int c0 = (lane_id & 3) << 1;
    const int lc = n0 + (lane_id << 2);
    float4 sc = load_h4_f4(svh + lc);
    half* out_mat = gu_out + (size_t) mat_j * size_m * size_n;

    for (int pass = 0; pass < 2; ++pass)
    {
        __syncthreads();
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float* dst = sh_f + r0 * 128 + warp_id * 64 + n * 8 + c0;
            dst[0] = (pass == 0) ? frag_c[n][0] : frag_c[n][2];
            dst[1] = (pass == 0) ? frag_c[n][1] : frag_c[n][3];
        }
        __syncthreads();
        #pragma unroll
        for (int r = warp_id; r < 8; r += WARPS)
        {
            int m = pass * 8 + r;
            if (m < size_m)
            {
                float4 v = *(const float4*) (sh_f + r * 128 + (lane_id << 2));
                reg_had128_f4(v, lane_id);
                v.x *= sc.x; v.y *= sc.y; v.z *= sc.z; v.w *= sc.w;
                store_f4_h4(out_mat + (size_t) m * size_n + lc, v);
            }
        }
    }
}

// Companion bridge for ks=1 direct gate+up: reads 1.28 MB L2-hot FP16 gu -> SiLU(g)*u -> suh_d -> had128 -> down_xh
__global__ void reg_m16_mlp_bridge_silu_direct_kernel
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
    float4 g = load_h4_f4(gu_fp16 + off);
    float4 u = load_h4_f4(gu_fp16 + (size_t) size_m * interm_size + off);
    float4 sd = load_h4_f4(suh_d + lane_col);

    float4 a;
    a.x = (g.x / (1.0f + __expf(-g.x))) * u.x * sd.x;
    a.y = (g.y / (1.0f + __expf(-g.y))) * u.y * sd.y;
    a.z = (g.z / (1.0f + __expf(-g.z))) * u.z * sd.z;
    a.w = (g.w / (1.0f + __expf(-g.w))) * u.w * sd.w;
    reg_had128_f4(a, lane);
    store_f4_h4(down_xh + off, a);
}

// -------------------------------------------------------------------------------------------------
// Multi-matrix (mgemm) K=3,4,5,6 + Sliced QKVG with FP16 Partials support!
// -------------------------------------------------------------------------------------------------
__global__ void reg_m16_ov_mgemm_had_in_kernel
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
    float4 v = load_h4_f4(A + m * size_k + k0 + (lane << 2));
    float4 sc = load_h4_f4(suh + k0 + (lane << 2));
    v.x *= sc.x; v.y *= sc.y; v.z *= sc.z; v.w *= sc.w;
    reg_had128_f4(v, lane);
    store_f4_h4(dst_had + m * size_k + k0 + (lane << 2), v);
}

template <int bits, int WARPS, int WNT, int MIN_CTA, bool PARTIALS_FP16>
__global__ __launch_bounds__(WARPS * 32, MIN_CTA)
void reg_m16_mgemm_overfit_kernel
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
    constexpr int TILESIZE_N = WARPS * WNT * 16;
    constexpr int FRAGS_N = WNT * 2;
    constexpr int KSTEP = 4;
    constexpr int A_COLS = 8;

    __shared__ alignas(16) half sh_a[2][16 * 64];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int tile_n = blockIdx.x;
    const int ks_id = blockIdx.y;
    const int mat_j = blockIdx.z;
    const int n0 = tile_n * TILESIZE_N;
    if (n0 >= size_n) return;

    const int total_k_tiles = size_k >> 4;
    const int k_beg = (total_k_tiles * ks_id) / ksplit;
    const int k_end = (total_k_tiles * (ks_id + 1)) / ksplit;
    if (k_beg >= k_end) return;

    const half* A = A_had + (size_t) mat_j * size_m * size_k;
    const uint32_t* B32 = (const uint32_t*) B_list[mat_j];
    const RegDqMeta<bits, false> dq_meta(lane_id);

    const size_t b_k_stride = (size_t) (size_n >> 4) * TWORDS;
    const int warp_nt0 = tile_n * (WARPS * WNT) + warp_id * WNT;
    const uint32_t* bp_base = B32 + (size_t) warp_nt0 * TWORDS + lane_id;

    auto load_a = [&] (int k_tile0, int buf)
    {
        int4* dst = (int4*) sh_a[buf];
        int rem_k = (k_end - k_tile0) << 4;
        for (int idx = tid; idx < 128; idx += WARPS * 32)
        {
            int m = idx >> 3;
            int c = idx & 7;
            int cs = c ^ (m & 7);
            if (m < size_m && (c << 3) < rem_k)
                cp_async(dst + m * A_COLS + cs, (const int4*) (A + m * size_k + (k_tile0 << 4)) + c);
            else
                dst[m * A_COLS + cs] = make_int4(0, 0, 0, 0);
        }
        cp_async_fence();
    };

    auto ld_b = [&] (int k_tile, uint32_t (&r0)[WNT], uint32_t (&r1)[WNT])
    {
        const uint32_t* p = bp_base + (size_t) k_tile * b_k_stride;
        #pragma unroll
        for (int w = 0; w < WNT; ++w)
        {
            if constexpr (TWORDS < 32) { r0[w] = (lane_id < TWORDS) ? __ldcs(p + w * TWORDS) : 0u; r1[w] = 0u; }
            else if constexpr (!TWO_REG) { r0[w] = __ldcs(p + w * TWORDS); r1[w] = 0u; }
            else { r0[w] = __ldcs(p + w * TWORDS); r1[w] = (lane_id < (TWORDS - 32)) ? __ldcs(p + w * TWORDS + 32) : 0u; }
        }
    };

    const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3);
    const int ld_c0 = (lane_id >> 4);

    FragC frag_c[FRAGS_N];
    #pragma unroll
    for (int n = 0; n < FRAGS_N; ++n) frag_c[n] = {};
    FragC_h frag_c_h[FRAGS_N];
    #pragma unroll
    for (int n = 0; n < FRAGS_N; ++n) frag_c_h[n] = {};

    auto fold_h = [&] ()
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float2 f0 = __half22float2(frag_c_h[n][0]);
            float2 f1 = __half22float2(frag_c_h[n][1]);
            frag_c[n][0] += f0.x; frag_c[n][1] += f0.y;
            frag_c[n][2] += f1.x; frag_c[n][3] += f1.y;
            frag_c_h[n] = {};
        }
    };

    load_a(k_beg, 0);
    uint32_t b0_c[WNT], b1_c[WNT], b0_n[WNT], b1_n[WNT];
    ld_b(k_beg, b0_c, b1_c);

    int abuf = 0, chunks = 0;
    for (int kc = k_beg; kc < k_end; kc += KSTEP)
    {
        if (kc + KSTEP < k_end) load_a(kc + KSTEP, abuf ^ 1);
        else cp_async_fence();
        cp_async_wait<1>();
        __syncthreads();

        const int4* ca = (const int4*) sh_a[abuf];
        int sub = (kc + KSTEP < k_end) ? KSTEP : (k_end - kc);
        #pragma unroll
        for (int s = 0; s < KSTEP; ++s)
        {
            if (s >= sub) break;
            if (kc + s + 1 < k_end) ld_b(kc + s + 1, b0_n, b1_n);
            FragA fa;
            ldsm4(fa, ca + ld_r * A_COLS + (((s << 1) + ld_c0) ^ (ld_r & 7)));
            #pragma unroll
            for (int w = 0; w < WNT; ++w)
            {
                FragB fb0, fb1;
                dq_meta.dq(b0_c[w], b1_c[w], lane_id, fb0, fb1);
                ptx_mma_m16n8k16(fa, fb0, frag_c_h[2 * w]);
                ptx_mma_m16n8k16(fa, fb1, frag_c_h[2 * w + 1]);
            }
            if (kc + s + 1 < k_end)
            {
                #pragma unroll
                for (int w = 0; w < WNT; ++w)
                {
                    b0_c[w] = b0_n[w];
                    if constexpr (TWO_REG) b1_c[w] = b1_n[w];
                }
            }
        }
        __syncthreads();
        abuf ^= 1;
        if ((++chunks & 3) == 0) fold_h();
    }
    fold_h();

    const int r0 = lane_id >> 2, r1 = r0 + 8, c0 = (lane_id & 3) << 1;
    const int n_warp_off = n0 + warp_id * WNT * 16;
    const size_t slot_off = ((size_t) mat_j * ksplit + ks_id) * size_m * size_n;
    if constexpr (PARTIALS_FP16)
    {
        half* pbase = ((half*) partials) + slot_off;
        if (r0 < size_m) {
            #pragma unroll
            for (int n = 0; n < FRAGS_N; ++n)
                *(half2*) (pbase + r0 * size_n + n_warp_off + n * 8 + c0) = __floats2half2_rn(frag_c[n][0], frag_c[n][1]);
        }
        if (r1 < size_m) {
            #pragma unroll
            for (int n = 0; n < FRAGS_N; ++n)
                *(half2*) (pbase + r1 * size_n + n_warp_off + n * 8 + c0) = __floats2half2_rn(frag_c[n][2], frag_c[n][3]);
        }
    }
    else
    {
        float* pbase = ((float*) partials) + slot_off;
        if (r0 < size_m) {
            #pragma unroll
            for (int n = 0; n < FRAGS_N; ++n) {
                float* dst = pbase + r0 * size_n + n_warp_off + n * 8 + c0;
                dst[0] = frag_c[n][0]; dst[1] = frag_c[n][1];
            }
        }
        if (r1 < size_m) {
            #pragma unroll
            for (int n = 0; n < FRAGS_N; ++n) {
                float* dst = pbase + r1 * size_n + n_warp_off + n * 8 + c0;
                dst[0] = frag_c[n][2]; dst[1] = frag_c[n][3];
            }
        }
    }
}

template <bool c_fp32, bool PARTIALS_FP16>
__global__ void reg_m16_mgemm_reduce_had_out_overfit_kernel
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
        if constexpr (PARTIALS_FP16) v = load_h4_f4(((const half*) partials) + off);
        else                         v = *(const float4*) (((const float*) partials) + off);
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }

    reg_had128_f4(acc, lane);
    float4 sc = load_h4_f4(svh + col + (lane << 2));
    acc.x *= sc.x; acc.y *= sc.y; acc.z *= sc.z; acc.w *= sc.w;
    if constexpr (c_fp32)
        *(float4*) (((float*) C) + ((size_t) mat_j * size_m + m) * size_n + col + (lane << 2)) = acc;
    else
        store_f4_h4(((half*) C) + ((size_t) mat_j * size_m + m) * size_n + col + (lane << 2), acc);
}

// Sliced QKVG mgemm with FP16 partials option (cuts Glimmer QKVG partials 4.46 MB -> 2.23 MB)
__global__ void reg_m16_ov_mgemm_had_in_sliced_kernel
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
    int off = m * size_k + k0 + (lane << 2);
    size_t slab_stride = (size_t) size_m * size_k;
    float4 xv = load_h4_f4(A + off);
    for (int j = 0; j < num_had_src; ++j)
    {
        float4 sc = load_h4_f4(suh_list[j] + k0 + (lane << 2));
        float4 v = make_float4(xv.x * sc.x, xv.y * sc.y, xv.z * sc.z, xv.w * sc.w);
        reg_had128_f4(v, lane);
        store_f4_h4(A_had + (size_t) j * slab_stride + off, v);
    }
}

template <int bits, int WARPS, int WNT, int MIN_CTA, bool PARTIALS_FP16>
__global__ __launch_bounds__(WARPS * 32, MIN_CTA)
void reg_m16_mgemm_sliced_overfit_kernel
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
    constexpr int TILESIZE_N = WARPS * WNT * 16;
    constexpr int FRAGS_N = WNT * 2;
    constexpr int KSTEP = 4;
    constexpr int A_COLS = 8;

    __shared__ alignas(16) half sh_a[2][16 * 64];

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
    const RegDqMeta<bits, false> dq_meta(lane_id);

    const size_t b_k_stride = (size_t) (stride_n >> 4) * TWORDS;
    const int warp_nt0 = tile_n * (WARPS * WNT) + warp_id * WNT;
    const uint32_t* bp_base = B32 + (size_t) warp_nt0 * TWORDS + lane_id;

    auto load_a = [&] (int k_tile0, int buf)
    {
        int4* dst = (int4*) sh_a[buf];
        int rem_k = (k_end - k_tile0) << 4;
        for (int idx = tid; idx < 128; idx += WARPS * 32)
        {
            int m = idx >> 3, c = idx & 7, cs = c ^ (m & 7);
            if (m < size_m && (c << 3) < rem_k)
                cp_async(dst + m * A_COLS + cs, (const int4*) (A + m * size_k + (k_tile0 << 4)) + c);
            else
                dst[m * A_COLS + cs] = make_int4(0, 0, 0, 0);
        }
        cp_async_fence();
    };
    auto ld_b = [&] (int kt, uint32_t (&reg)[WNT])
    {
        const uint32_t* p = bp_base + (size_t) kt * b_k_stride;
        #pragma unroll
        for (int w = 0; w < WNT; ++w)
            reg[w] = (TWORDS < 32 && lane_id >= TWORDS) ? 0u : __ldcs(p + w * TWORDS);
    };

    const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3), ld_c0 = lane_id >> 4;
    FragC frag_c[FRAGS_N];
    #pragma unroll
    for (int n = 0; n < FRAGS_N; ++n) frag_c[n] = {};
    FragC_h frag_c_h[FRAGS_N];
    #pragma unroll
    for (int n = 0; n < FRAGS_N; ++n) frag_c_h[n] = {};

    auto fold_h = [&] () {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n) {
            float2 f0 = __half22float2(frag_c_h[n][0]), f1 = __half22float2(frag_c_h[n][1]);
            frag_c[n][0] += f0.x; frag_c[n][1] += f0.y; frag_c[n][2] += f1.x; frag_c[n][3] += f1.y;
            frag_c_h[n] = {};
        }
    };

    load_a(k_beg, 0);
    uint32_t b_c[WNT], b_n[WNT];
    ld_b(k_beg, b_c);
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
            if (kc + s + 1 < k_end) ld_b(kc + s + 1, b_n);
            FragA fa;
            ldsm4(fa, ca + ld_r * A_COLS + (((s << 1) + ld_c0) ^ (ld_r & 7)));
            #pragma unroll
            for (int w = 0; w < WNT; ++w)
            {
                FragB fb0, fb1;
                dq_meta.dq(b_c[w], 0u, lane_id, fb0, fb1);
                ptx_mma_m16n8k16(fa, fb0, frag_c_h[2 * w]);
                ptx_mma_m16n8k16(fa, fb1, frag_c_h[2 * w + 1]);
            }
            if (kc + s + 1 < k_end)
            {
                #pragma unroll
                for (int w = 0; w < WNT; ++w) b_c[w] = b_n[w];
            }
        }
        __syncthreads();
        abuf ^= 1;
        if ((++chunks & 3) == 0) fold_h();
    }
    fold_h();

    const int r0 = lane_id >> 2, r1 = r0 + 8, c0 = (lane_id & 3) << 1;
    const int n_warp_off = n0 + warp_id * WNT * 16;
    const size_t slot_off = ((size_t) slice_j * ksplit + ks_id) * size_m * size_n;
    if constexpr (PARTIALS_FP16)
    {
        half* pbase = ((half*) partials) + slot_off;
        if (r0 < size_m) {
            #pragma unroll
            for (int n = 0; n < FRAGS_N; ++n)
                *(half2*) (pbase + r0 * size_n + n_warp_off + n * 8 + c0) = __floats2half2_rn(frag_c[n][0], frag_c[n][1]);
        }
        if (r1 < size_m) {
            #pragma unroll
            for (int n = 0; n < FRAGS_N; ++n)
                *(half2*) (pbase + r1 * size_n + n_warp_off + n * 8 + c0) = __floats2half2_rn(frag_c[n][2], frag_c[n][3]);
        }
    }
    else
    {
        float* pbase = ((float*) partials) + slot_off;
        if (r0 < size_m) {
            #pragma unroll
            for (int n = 0; n < FRAGS_N; ++n) {
                float* dst = pbase + r0 * size_n + n_warp_off + n * 8 + c0;
                dst[0] = frag_c[n][0]; dst[1] = frag_c[n][1];
            }
        }
        if (r1 < size_m) {
            #pragma unroll
            for (int n = 0; n < FRAGS_N; ++n) {
                float* dst = pbase + r1 * size_n + n_warp_off + n * 8 + c0;
                dst[0] = frag_c[n][2]; dst[1] = frag_c[n][3];
            }
        }
    }
}

template <bool c_fp32, bool PARTIALS_FP16>
__global__ void reg_m16_mgemm_sliced_reduce_had_out_overfit_kernel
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
        if constexpr (PARTIALS_FP16) p = load_h4_f4(((const half*) partials) + off);
        else                         p = *(const float4*) (((const float*) partials) + off);
        v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
    }

    reg_had128_f4(v, lane);
    float4 sc = load_h4_f4(svh_list[slice_j] + col + (lane << 2));
    v.x *= sc.x; v.y *= sc.y; v.z *= sc.z; v.w *= sc.w;

    int stride_n = n_stride_list[slice_j];
    if constexpr (c_fp32)
        *(float4*) (((float*) c_list[slice_j]) + m * stride_n + col + (lane << 2)) = v;
    else
        store_f4_h4(((half*) c_list[slice_j]) + m * stride_n + col + (lane << 2), v);
}

// -------------------------------------------------------------------------------------------------
// Phase-2E: Zero-torch.cat 5-Tap DFlash-2 fc Input Hadamard + Fused Reduce->Had128->RMSNorm!
//   Supports BOTH FP32 and FP16 tap inputs directly in registers (matching LinearEXL3 fp16 cast).
// -------------------------------------------------------------------------------------------------
template <bool TAP_FP32>
__global__ void reg_m16_dflash_fc_5tap_had_in_kernel
(
    const void* __restrict__ tap0,
    const void* __restrict__ tap1,
    const void* __restrict__ tap2,
    const void* __restrict__ tap3,
    const void* __restrict__ tap4,
    const half* __restrict__ suh_fc,   // [33280]
    half* __restrict__ fc_xh,          // [size_m, 33280]
    int size_m,
    int hidden_size,                   // 6656
    int tap_row_stride                 // hidden_size (6656)
)
{
    const int blocks_per_tap = hidden_size >> 7; // 52
    const int blocks_total = blocks_per_tap * 5; // 260
    int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (w >= size_m * blocks_total) return;

    int m = w / blocks_total;
    int blk = w - m * blocks_total;
    int tap_idx = blk / blocks_per_tap;
    int local_k0 = (blk - tap_idx * blocks_per_tap) << 7;
    int global_k0 = blk << 7;
    int lane = threadIdx.x & 31;

    const void* src_tap = (tap_idx == 0) ? tap0 :
                          (tap_idx == 1) ? tap1 :
                          (tap_idx == 2) ? tap2 :
                          (tap_idx == 3) ? tap3 : tap4;

    float4 v;
    const size_t tap_off = (size_t) m * tap_row_stride + local_k0 + (lane << 2);
    if constexpr (TAP_FP32)
    {
        float4 f = *reinterpret_cast<const float4*>(static_cast<const float*>(src_tap) + tap_off);
        v = make_float4(
            __half2float(__float2half_rn(f.x)),
            __half2float(__float2half_rn(f.y)),
            __half2float(__float2half_rn(f.z)),
            __half2float(__float2half_rn(f.w)));
    }
    else
    {
        v = load_h4_f4(static_cast<const half*>(src_tap) + tap_off);
    }
    float4 sc = load_h4_f4(suh_fc + global_k0 + (lane << 2));
    v.x *= sc.x; v.y *= sc.y; v.z *= sc.z; v.w *= sc.w;
    reg_had128_f4(v, lane);
    store_f4_h4(fc_xh + (size_t) m * (hidden_size * 5) + global_k0 + (lane << 2), v);
}

// Fused fc Split-K Reduce + Hadamard-128 + svh + hidden_norm (RMSNorm) -> [1, M, 6656] FP16!
// 1 CTA per row m (512 threads = 16 warps; 52 blocks of 128 -> <= 4 blocks/warp held in registers!)
template <typename W_T, bool PARTIALS_FP16>
__global__ __launch_bounds__(512)
void reg_m16_reduce_had_out_rmsnorm_kernel
(
    const void* __restrict__ partials,
    const half* __restrict__ svh,
    const W_T* __restrict__ norm_w,
    half* __restrict__ out,
    int size_m,
    int hidden_size,
    int ksplit,
    float eps
)
{
    const int m = blockIdx.x;
    if (m >= size_m) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb128 = hidden_size >> 7; // 52 for Glimmer/Aktor

    // Statically unrolled 4-slot scalar registers (eliminates live STK=64 / 7 STL/LDL spills!)
    auto load_blk = [&] (int b) -> float4 {
        int col = b << 7;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int ks = 0; ks < ksplit; ++ks)
        {
            size_t off = ((size_t) ks * size_m + m) * hidden_size + col + (lane << 2);
            float4 p;
            if constexpr (PARTIALS_FP16) p = load_h4_f4(((const half*) partials) + off);
            else                         p = *(const float4*) (((const float*) partials) + off);
            acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
        }
        reg_had128_f4(acc, lane);
        float4 sc = load_h4_f4(svh + col + (lane << 2));
        acc.x *= sc.x; acc.y *= sc.y; acc.z *= sc.z; acc.w *= sc.w;
        return acc;
    };
    auto add_sq = [] (float4 a, float s) -> float {
        return fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, s))));
    };
    const int b0 = warp, b1 = warp + 16, b2 = warp + 32, b3 = warp + 48;
    float4 v0 = (b0 < nb128) ? load_blk(b0) : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 v1 = (b1 < nb128) ? load_blk(b1) : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 v2 = (b2 < nb128) ? load_blk(b2) : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 v3 = (b3 < nb128) ? load_blk(b3) : make_float4(0.f, 0.f, 0.f, 0.f);
    float local_sq = 0.0f;
    if (b0 < nb128) local_sq = add_sq(v0, local_sq);
    if (b1 < nb128) local_sq = add_sq(v1, local_sq);
    if (b2 < nb128) local_sq = add_sq(v2, local_sq);
    if (b3 < nb128) local_sq = add_sq(v3, local_sq);

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        local_sq += __shfl_xor_sync(0xffffffffu, local_sq, off);
    __shared__ float s_wsq[16];
    if (lane == 0) s_wsq[warp] = local_sq;
    __syncthreads();
    float tot_sq = (lane < 16) ? s_wsq[lane] : 0.0f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        tot_sq += __shfl_xor_sync(0xffffffffu, tot_sq, off);
    float rmf = rsqrtf(tot_sq / (float) hidden_size + eps);

    auto store_blk = [&] (int b, float4 v) {
        int lc = (b << 7) + (lane << 2);
        float4 w4;
        if constexpr (std::is_same_v<W_T, __nv_bfloat16>)
        {
            const __nv_bfloat162* wp = (const __nv_bfloat162*) (norm_w + lc);
            float2 a = __bfloat1622float2(wp[0]);
            float2 c = __bfloat1622float2(wp[1]);
            w4 = make_float4(a.x, a.y, c.x, c.y);
        }
        else
        {
            w4 = load_h4_f4((const half*) (norm_w + lc));
        }
        v.x *= w4.x * rmf; v.y *= w4.y * rmf; v.z *= w4.z * rmf; v.w *= w4.w * rmf;
        store_f4_h4(out + (size_t) m * hidden_size + lc, v);
    };
    if (b0 < nb128) store_blk(b0, v0);
    if (b1 < nb128) store_blk(b1, v1);
    if (b2 < nb128) store_blk(b2, v2);
    if (b3 < nb128) store_blk(b3, v3);
}

// -------------------------------------------------------------------------------------------------
// Phase-2G: Fused Glimmer 6-bit lm_head Kernels
//   1. reg_m16_gemm_6bit_glimmer_softcap_kernel: fuses svh + pre_scale + softcap in epilogue
//   2. reg_m16_gemm_6bit_glimmer_topk_persistent_kernel<TOP_K>: 136-CTA persistent Top-K (1, 16, 64)
//      with ZERO 6.5 MB logit tensor materialization & ZERO 3.23M tanhf calls!
// -------------------------------------------------------------------------------------------------
template <bool c_fp32, bool APPLY_SOFTCAP>
__global__ __launch_bounds__(128, 2)
void reg_m16_gemm_6bit_glimmer_softcap_kernel
(
    const half* __restrict__ A,
    const uint32_t* __restrict__ B32,
    void* __restrict__ C,
    const half* __restrict__ svh,
    int size_m,
    int size_k,
    int size_n,
    float pre_scale,
    float softcap,
    float inv_cap_scaled  // pre_scale / softcap
)
{
    constexpr int TWORDS = 48;
    constexpr int WARPS = 4;
    constexpr int WNT = 2;
    constexpr int TILESIZE_N = 128;
    constexpr int FRAGS_N = 4;
    __shared__ alignas(16) half sh_a[2][16 * 64];

    const int tid = threadIdx.x, warp_id = tid >> 5, lane_id = tid & 31;
    const int tile_n = blockIdx.x, n0 = tile_n * TILESIZE_N;
    if (n0 >= size_n) return;
    const int total_k_tiles = size_k >> 4;
    const RegDqMeta<6, false> dq_meta(lane_id);

    const size_t b_k_stride = (size_t) (size_n >> 4) * TWORDS;
    const uint32_t* bp_base = B32 + (size_t) (tile_n * 8 + warp_id * 2) * TWORDS + lane_id;

    auto load_a = [&](int k0, int buf) {
        int4* dst = (int4*) sh_a[buf];
        int rem_k = (total_k_tiles - k0) << 4;
        for (int idx = tid; idx < 128; idx += 128) {
            int m = idx >> 3, c = idx & 7, cs = c ^ (m & 7);
            if (m < size_m && (c << 3) < rem_k) cp_async(dst + m * 8 + cs, (const int4*)(A + m * size_k + (k0 << 4)) + c);
            else dst[m * 8 + cs] = make_int4(0, 0, 0, 0);
        }
        cp_async_fence();
    };
    auto ld_b = [&](int kt, uint32_t (&r0)[WNT], uint32_t (&r1)[WNT]) {
        const uint32_t* p = bp_base + (size_t) kt * b_k_stride;
        #pragma unroll
        for (int w = 0; w < WNT; ++w) {
            r0[w] = __ldcs(p + w * TWORDS);
            r1[w] = (lane_id < 16) ? __ldcs(p + w * TWORDS + 32) : 0u;
        }
    };

    const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3), ld_c0 = lane_id >> 4;
    FragC frag_c[FRAGS_N] = {}; FragC_h frag_c_h[FRAGS_N] = {};
    auto fold_h = [&]() {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n) {
            float2 f0 = __half22float2(frag_c_h[n][0]), f1 = __half22float2(frag_c_h[n][1]);
            frag_c[n][0] += f0.x; frag_c[n][1] += f0.y; frag_c[n][2] += f1.x; frag_c[n][3] += f1.y;
            frag_c_h[n] = {};
        }
    };

    load_a(0, 0);
    uint32_t b0_c[WNT], b1_c[WNT], b0_n[WNT], b1_n[WNT];
    ld_b(0, b0_c, b1_c);
    int abuf = 0, chunks = 0;
    for (int kc = 0; kc < total_k_tiles; kc += 4) {
        if (kc + 4 < total_k_tiles) load_a(kc + 4, abuf ^ 1); else cp_async_fence();
        cp_async_wait<1>(); __syncthreads();
        const int4* ca = (const int4*) sh_a[abuf];
        int sub = (kc + 4 < total_k_tiles) ? 4 : (total_k_tiles - kc);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (s >= sub) break;
            if (kc + s + 1 < total_k_tiles) ld_b(kc + s + 1, b0_n, b1_n);
            FragA fa; ldsm4(fa, ca + ld_r * 8 + (((s << 1) + ld_c0) ^ (ld_r & 7)));
            #pragma unroll
            for (int w = 0; w < WNT; ++w) {
                FragB fb0, fb1;
                dq_meta.dq(b0_c[w], b1_c[w], lane_id, fb0, fb1);
                ptx_mma_m16n8k16(fa, fb0, frag_c_h[2 * w]);
                ptx_mma_m16n8k16(fa, fb1, frag_c_h[2 * w + 1]);
            }
            #pragma unroll
            for (int w = 0; w < WNT; ++w) { b0_c[w] = b0_n[w]; b1_c[w] = b1_n[w]; }
        }
        __syncthreads(); abuf ^= 1;
        if ((++chunks & 3) == 0) fold_h();
    }
    fold_h();

    float* sh_f = (float*) sh_a;
    const int r0 = lane_id >> 2, c0 = (lane_id & 3) << 1;
    const int lc = n0 + (lane_id << 2);
    float4 sc = load_h4_f4(svh + lc);
    if constexpr (!APPLY_SOFTCAP)
    {
        sc.x *= pre_scale; sc.y *= pre_scale; sc.z *= pre_scale; sc.w *= pre_scale;
    }

    for (int pass = 0; pass < 2; ++pass) {
        __syncthreads();
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n) {
            float* dst = sh_f + r0 * 128 + warp_id * 32 + n * 8 + c0;
            dst[0] = (pass == 0) ? frag_c[n][0] : frag_c[n][2];
            dst[1] = (pass == 0) ? frag_c[n][1] : frag_c[n][3];
        }
        __syncthreads();
        #pragma unroll
        for (int r = warp_id; r < 8; r += WARPS) {
            int m = pass * 8 + r;
            if (m < size_m) {
                float4 v = *(const float4*)(sh_f + r * 128 + (lane_id << 2));
                reg_had128_f4(v, lane_id);
                v.x *= sc.x; v.y *= sc.y; v.z *= sc.z; v.w *= sc.w;
                if constexpr (APPLY_SOFTCAP)
                {
                    v.x = tanhf(v.x * inv_cap_scaled) * softcap;
                    v.y = tanhf(v.y * inv_cap_scaled) * softcap;
                    v.z = tanhf(v.z * inv_cap_scaled) * softcap;
                    v.w = tanhf(v.w * inv_cap_scaled) * softcap;
                }
                if constexpr (c_fp32)
                    *(float4*) (((float*) C) + (size_t) m * size_n + lc) = v;
                else
                    store_f4_h4(((half*) C) + (size_t) m * size_n + lc, v);
            }
        }
    }
}

__device__ __forceinline__ float glimmer_philox_u01(uint64_t seed, uint32_t row, uint32_t col)
{
    uint64_t z = seed ^ ((uint64_t) row << 32) ^ (uint64_t) col;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    uint32_t u = (uint32_t) (z >> 40);
    return ((float) u + 0.5f) * (1.0f / 16777216.0f);
}

// Warp-parallel min-element maintenance inside a TOP_K buffer in SMEM (TOP_K in {1, 16, 64})
template <int TOP_K>
__device__ __forceinline__ void warp_topk_find_min(
    const float* __restrict__ kv, int lane_id, float& min_v, int& min_pos)
{
    if constexpr (TOP_K == 1)
    {
        min_v = kv[0];
        min_pos = 0;
    }
    else if constexpr (TOP_K == 16)
    {
        float v = (lane_id < 16) ? kv[lane_id] : 1e38f;
        int p = lane_id;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1)
        {
            float ov = __shfl_xor_sync(0xffffffffu, v, off);
            int op = __shfl_xor_sync(0xffffffffu, p, off);
            if (ov < v || (ov == v && op > p)) { v = ov; p = op; }
        }
        min_v = __shfl_sync(0xffffffffu, v, 0);
        min_pos = __shfl_sync(0xffffffffu, p, 0);
    }
    else // TOP_K == 64
    {
        float v0 = kv[lane_id];
        float v1 = kv[lane_id + 32];
        float v = (v1 < v0) ? v1 : v0;
        int p = (v1 < v0) ? (lane_id + 32) : lane_id;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
        {
            float ov = __shfl_xor_sync(0xffffffffu, v, off);
            int op = __shfl_xor_sync(0xffffffffu, p, off);
            if (ov < v || (ov == v && op > p)) { v = ov; p = op; }
        }
        min_v = v;
        min_pos = p;
    }
}

template <int TOP_K, bool GUMBEL_IN_EPILOGUE>
__global__ __launch_bounds__(128, 2)
void reg_m16_gemm_6bit_glimmer_topk_persistent_kernel
(
    const half* __restrict__ A,
    const uint32_t* __restrict__ B32,
    const half* __restrict__ svh,
    float* __restrict__ part_v,    // [size_m, gridDim.x, TOP_K]
    int32_t* __restrict__ part_i,  // [size_m, gridDim.x, TOP_K]
    int size_m,
    int size_k,
    int size_n,
    int vocab_size,
    float pre_scale,               // used when GUMBEL_IN_EPILOGUE and softcap <= 0
    float inv_cap_scaled,          // used only when GUMBEL_IN_EPILOGUE (TOP_K==1, temp>0)
    float softcap,
    float inv_temp,
    uint64_t rng_seed
)
{
    constexpr int TWORDS = 48;
    constexpr int WARPS = 4;
    constexpr int WNT = 2;
    constexpr int TILESIZE_N = 128;
    constexpr int FRAGS_N = 4;

    __shared__ alignas(16) half sh_a[2][16 * 64];         // 4 KB
    __shared__ float s_tk_v[16][TOP_K];       // 64 B (K=1), 1 KB (K=16), 4 KB (K=64)
    __shared__ int32_t s_tk_i[16][TOP_K];     // 64 B (K=1), 1 KB (K=16), 4 KB (K=64)
    __shared__ float s_min_v[16];
    __shared__ int32_t s_min_p[16];

    const int tid = threadIdx.x, warp_id = tid >> 5, lane_id = tid & 31;
    const int nb128 = size_n >> 7;
    const int total_k_tiles = size_k >> 4;
    const RegDqMeta<6, false> dq_meta(lane_id);
    const size_t b_k_stride = (size_t) (size_n >> 4) * TWORDS;
    const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3), ld_c0 = lane_id >> 4;
    const int r0 = lane_id >> 2, c0 = (lane_id & 3) << 1;

    // Initialize persistent per-row Top-K buffers in SMEM
    for (int idx = tid; idx < 16 * TOP_K; idx += 128)
    {
        s_tk_v[idx / TOP_K][idx % TOP_K] = -INFINITY;
        s_tk_i[idx / TOP_K][idx % TOP_K] = -1;
    }
    if (tid < 16) { s_min_v[tid] = -INFINITY; s_min_p[tid] = 0; }
    __syncthreads();

    for (int tile_n = blockIdx.x; tile_n < nb128; tile_n += gridDim.x)
    {
        const int n0 = tile_n * TILESIZE_N;
        const uint32_t* bp_base = B32 + (size_t) (tile_n * 8 + warp_id * 2) * TWORDS + lane_id;

        auto load_a = [&](int k0, int buf) {
            int4* dst = (int4*) sh_a[buf];
            int rem_k = (total_k_tiles - k0) << 4;
            for (int idx = tid; idx < 128; idx += 128) {
                int m = idx >> 3, c = idx & 7, cs = c ^ (m & 7);
                if (m < size_m && (c << 3) < rem_k) cp_async(dst + m * 8 + cs, (const int4*)(A + m * size_k + (k0 << 4)) + c);
                else dst[m * 8 + cs] = make_int4(0, 0, 0, 0);
            }
            cp_async_fence();
        };
        auto ld_b = [&](int kt, uint32_t (&r0_)[WNT], uint32_t (&r1_)[WNT]) {
            const uint32_t* p = bp_base + (size_t) kt * b_k_stride;
            #pragma unroll
            for (int w = 0; w < WNT; ++w) {
                r0_[w] = __ldcs(p + w * TWORDS);
                r1_[w] = (lane_id < 16) ? __ldcs(p + w * TWORDS + 32) : 0u;
            }
        };

        FragC frag_c[FRAGS_N] = {}; FragC_h frag_c_h[FRAGS_N] = {};
        auto fold_h = [&]() {
            #pragma unroll
            for (int n = 0; n < FRAGS_N; ++n) {
                float2 f0 = __half22float2(frag_c_h[n][0]), f1 = __half22float2(frag_c_h[n][1]);
                frag_c[n][0] += f0.x; frag_c[n][1] += f0.y; frag_c[n][2] += f1.x; frag_c[n][3] += f1.y;
                frag_c_h[n] = {};
            }
        };

        load_a(0, 0);
        uint32_t b0_c[WNT], b1_c[WNT], b0_n[WNT], b1_n[WNT];
        ld_b(0, b0_c, b1_c);
        int abuf = 0, chunks = 0;
        for (int kc = 0; kc < total_k_tiles; kc += 4) {
            if (kc + 4 < total_k_tiles) load_a(kc + 4, abuf ^ 1); else cp_async_fence();
            cp_async_wait<1>(); __syncthreads();
            const int4* ca = (const int4*) sh_a[abuf];
            int sub = (kc + 4 < total_k_tiles) ? 4 : (total_k_tiles - kc);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (s >= sub) break;
                if (kc + s + 1 < total_k_tiles) ld_b(kc + s + 1, b0_n, b1_n);
                FragA fa; ldsm4(fa, ca + ld_r * 8 + (((s << 1) + ld_c0) ^ (ld_r & 7)));
                #pragma unroll
                for (int w = 0; w < WNT; ++w) {
                    FragB fb0, fb1;
                    dq_meta.dq(b0_c[w], b1_c[w], lane_id, fb0, fb1);
                    ptx_mma_m16n8k16(fa, fb0, frag_c_h[2 * w]);
                    ptx_mma_m16n8k16(fa, fb1, frag_c_h[2 * w + 1]);
                }
                #pragma unroll
                for (int w = 0; w < WNT; ++w) { b0_c[w] = b0_n[w]; b1_c[w] = b1_n[w]; }
            }
            __syncthreads(); abuf ^= 1;
            if ((++chunks & 3) == 0) fold_h();
        }
        fold_h();

        // Epilogue: Hadamard-128 + svh -> online Top-K update (ZERO global logit write!)
        float* sh_f = (float*) sh_a;
        const int lc = n0 + (lane_id << 2);
        float4 sc = load_h4_f4(svh + lc);

        for (int pass = 0; pass < 2; ++pass)
        {
            __syncthreads();
            #pragma unroll
            for (int n = 0; n < FRAGS_N; ++n)
            {
                float* dst = sh_f + r0 * 128 + warp_id * 32 + n * 8 + c0;
                dst[0] = (pass == 0) ? frag_c[n][0] : frag_c[n][2];
                dst[1] = (pass == 0) ? frag_c[n][1] : frag_c[n][3];
            }
            __syncthreads();
            #pragma unroll
            for (int r = warp_id; r < 8; r += WARPS)
            {
                const int m = pass * 8 + r;
                if (m >= size_m) continue;

                float4 v = *(const float4*) (sh_f + r * 128 + (lane_id << 2));
                reg_had128_f4(v, lane_id);
                float vals[4] = {
                    (lc + 0 < vocab_size) ? (v.x * sc.x) : -INFINITY,
                    (lc + 1 < vocab_size) ? (v.y * sc.y) : -INFINITY,
                    (lc + 2 < vocab_size) ? (v.z * sc.z) : -INFINITY,
                    (lc + 3 < vocab_size) ? (v.w * sc.w) : -INFINITY
                };

                if constexpr (GUMBEL_IN_EPILOGUE)
                {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k)
                    {
                        if (lc + k < vocab_size)
                        {
                            float lv = vals[k];
                            if (softcap > 0.0f) lv = tanhf(lv * inv_cap_scaled) * softcap;
                            else                lv *= pre_scale;
                            float u = glimmer_philox_u01(rng_seed, (uint32_t) m, (uint32_t) (lc + k));
                            vals[k] = lv * inv_temp - __logf(-__logf(u));
                        }
                    }
                }

                if constexpr (TOP_K == 1)
                {
                    float best_v = vals[0];
                    int best_c = lc;
                    #pragma unroll
                    for (int k = 1; k < 4; ++k)
                        if (vals[k] > best_v) { best_v = vals[k]; best_c = lc + k; }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                    {
                        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
                        int oc = __shfl_xor_sync(0xffffffffu, best_c, off);
                        if (ov > best_v || (ov == best_v && oc < best_c)) { best_v = ov; best_c = oc; }
                    }
                    if (lane_id == 0 && (best_v > s_tk_v[m][0] || (best_v == s_tk_v[m][0] && best_c < s_tk_i[m][0])))
                    {
                        s_tk_v[m][0] = best_v;
                        s_tk_i[m][0] = best_c;
                    }
                }
                else
                {
                    // Threshold fast-bypass: >97% of tiles after tile 0 exit in 2 clocks!
                    float cur_min = s_min_v[m];
                    int cur_pos = s_min_p[m];
                    bool any_hit = (vals[0] > cur_min) || (vals[1] > cur_min) ||
                                   (vals[2] > cur_min) || (vals[3] > cur_min);
                    uint32_t mask = __ballot_sync(0xffffffffu, any_hit);
                    while (mask)
                    {
                        int src = __ffs(mask) - 1;
                        mask &= (mask - 1);
                        float b0 = __shfl_sync(0xffffffffu, vals[0], src);
                        float b1 = __shfl_sync(0xffffffffu, vals[1], src);
                        float b2 = __shfl_sync(0xffffffffu, vals[2], src);
                        float b3 = __shfl_sync(0xffffffffu, vals[3], src);
                        int base_c = n0 + (src << 2);
                        float cand[4] = {b0, b1, b2, b3};
                        #pragma unroll
                        for (int k = 0; k < 4; ++k)
                        {
                            if (cand[k] > cur_min)
                            {
                                if (lane_id == 0)
                                {
                                    s_tk_v[m][cur_pos] = cand[k];
                                    s_tk_i[m][cur_pos] = base_c + k;
                                }
                                __syncwarp();
                                warp_topk_find_min<TOP_K>(s_tk_v[m], lane_id, cur_min, cur_pos);
                            }
                        }
                    }
                    if (lane_id == 0) { s_min_v[m] = cur_min; s_min_p[m] = cur_pos; }
                }
            }
        }
        __syncthreads();
    }

    // Write this CTA's final Top-K survivors per row to L2-resident scratch
    for (int m = 0; m < size_m; ++m)
    {
        size_t dst_off = ((size_t) m * gridDim.x + blockIdx.x) * TOP_K;
        for (int k = tid; k < TOP_K; k += 128)
        {
            part_v[dst_off + k] = s_tk_v[m][k];
            part_i[dst_off + k] = s_tk_i[m][k];
        }
    }
}

// Stage-2 Merge for Draft Top-16 (1 block per row m = 15 blocks x 256 threads)
// Merges num_ctas * 16 (~2176) L2-hot candidates -> exact sorted Top-16 (unary, cands)!
__global__ __launch_bounds__(256)
void glimmer_topk16_merge_kernel
(
    const float* __restrict__ part_v,    // [size_m, total_cands]
    const int32_t* __restrict__ part_i,  // [size_m, total_cands]
    float* __restrict__ out_unary,       // [size_m, 16]
    int64_t* __restrict__ out_cands,     // [size_m, 16]
    int total_cands,
    float scale,
    float softcap
)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Each thread scans stride-256 over total_cands (~9 elements/thread) -> keeps top-16 in warp
    // For total_cands <= 4096, max 16 elements/thread fits right in registers!
    constexpr int MAX_E = 16;
    float x[MAX_E];
    int id[MAX_E];
    const float* pv = part_v + (size_t) m * total_cands;
    const int32_t* pi = part_i + (size_t) m * total_cands;

    int cnt = 0;
    for (int j = tid; j < total_cands && cnt < MAX_E; j += 256)
    {
        x[cnt] = pv[j];
        id[cnt] = pi[j];
        cnt++;
    }
    for (int i = cnt; i < MAX_E; ++i) { x[i] = -INFINITY; id[i] = -1; }

    __shared__ float s_wv[8 * 16];
    __shared__ int32_t s_wi[8 * 16];

    // Warp top-16 (exact iterative warp argmax)
    float cur = -INFINITY; int arg = 0;
    #pragma unroll
    for (int i = 0; i < MAX_E; ++i) if (x[i] > cur) { cur = x[i]; arg = i; }

    for (int k = 0; k < 16; ++k)
    {
        float best = cur; int best_lane = lane;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
        {
            float ov = __shfl_xor_sync(0xffffffffu, best, off);
            int ol = __shfl_xor_sync(0xffffffffu, best_lane, off);
            if (ov > best || (ov == best && ol < best_lane)) { best = ov; best_lane = ol; }
        }
        int best_id = -1;
        #pragma unroll
        for (int i = 0; i < MAX_E; ++i) if (i == arg) best_id = id[i];
        best_id = __shfl_sync(0xffffffffu, best_id, best_lane);
        if (lane == 0) { s_wv[warp * 16 + k] = best; s_wi[warp * 16 + k] = best_id; }
        if (lane == best_lane)
        {
            #pragma unroll
            for (int i = 0; i < MAX_E; ++i) if (i == arg) x[i] = -INFINITY;
            cur = -INFINITY; arg = 0;
            #pragma unroll
            for (int i = 0; i < MAX_E; ++i) if (x[i] > cur) { cur = x[i]; arg = i; }
        }
    }
    __syncthreads();

    // Warp 0 merges 8 * 16 = 128 entries (4 per lane) into final 16!
    if (warp == 0)
    {
        float y[4]; int yid[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) { y[i] = s_wv[lane * 4 + i]; yid[i] = s_wi[lane * 4 + i]; }
        float c2 = -INFINITY; int a2 = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) if (y[i] > c2) { c2 = y[i]; a2 = i; }
        for (int k = 0; k < 16; ++k)
        {
            float best = c2; int best_lane = lane;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
            {
                float ov = __shfl_xor_sync(0xffffffffu, best, off);
                int ol = __shfl_xor_sync(0xffffffffu, best_lane, off);
                if (ov > best || (ov == best && ol < best_lane)) { best = ov; best_lane = ol; }
            }
            int best_id = -1;
            #pragma unroll
            for (int i = 0; i < 4; ++i) if (i == a2) best_id = yid[i];
            best_id = __shfl_sync(0xffffffffu, best_id, best_lane);
            if (lane == 0)
            {
                float v = best * scale;
                if (softcap > 0.0f) v = tanhf(v / softcap) * softcap;
                out_unary[(size_t) m * 16 + k] = v;
                out_cands[(size_t) m * 16 + k] = (int64_t) best_id;
            }
            if (lane == best_lane)
            {
                #pragma unroll
                for (int i = 0; i < 4; ++i) if (i == a2) y[i] = -INFINITY;
                c2 = -INFINITY; a2 = 0;
                #pragma unroll
                for (int i = 0; i < 4; ++i) if (y[i] > c2) { c2 = y[i]; a2 = i; }
            }
        }
    }
}

// Stage-2 Merge + Exact Top-K(<=64) + Top-P + Min-P + Temp Sample for Target Verify (16 blocks x 256 threads)
template <int MODE_K> // 1 = greedy/gumbel argmax, 64 = exact Top-K(<=64) + top_p + min_p + temp
__global__ __launch_bounds__(256)
void glimmer_verify_merge_sample_kernel
(
    const float* __restrict__ part_v,    // [size_m, total_cands]
    const int32_t* __restrict__ part_i,  // [size_m, total_cands]
    int64_t* __restrict__ out_ids,       // [size_m]
    int total_cands,
    float pre_scale,
    float softcap,
    float temperature,
    int top_k,
    float top_p,
    float min_p,
    uint64_t rng_seed
)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* pv = part_v + (size_t) m * total_cands;
    const int32_t* pi = part_i + (size_t) m * total_cands;

    if constexpr (MODE_K == 1)
    {
        float bv = -INFINITY;
        int bi = 0;
        for (int j = tid; j < total_cands; j += 256)
        {
            float v = pv[j];
            int idx = pi[j];
            if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
        {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        __shared__ float sv[8];
        __shared__ int si[8];
        if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
        __syncthreads();
        if (warp == 0)
        {
            bv = (lane < 8) ? sv[lane] : -INFINITY;
            bi = (lane < 8) ? si[lane] : 0;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1)
            {
                float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) out_ids[m] = (int64_t) bi;
        }
        return;
    }
    else
    {
        // Exact Top-K (top_k <= 64) selection from <= 8704 L2-hot candidates (<= 34 elems/thread),
        // followed by exact pre_scale + softcap + min_p + top_p nucleus categorical sampling!
        // Each block maintains a 64-entry descending list iteratively via parallel block-max (fast: only K rounds!).
        __shared__ float s_wv[8];
        __shared__ int32_t s_wi[8];
        __shared__ int32_t s_wpos[8];
        __shared__ float s_top_v[64];
        __shared__ int32_t s_top_id[64];
        __shared__ int32_t s_picked_pos[64];

        const int K = (top_k > 0 && top_k <= 64) ? top_k : 64;
        // Cache up to 40 elements per thread in registers (256 * 40 = 10240 >= 136 * 64 = 8704!)
        constexpr int MAX_T = 40;
        float tv[MAX_T];
        int32_t ti[MAX_T];
        int n_local = 0;
        for (int j = tid; j < total_cands && n_local < MAX_T; j += 256)
        {
            tv[n_local] = pv[j];
            ti[n_local] = pi[j];
            n_local++;
        }

        // Maintain per-thread running max for O(1) fast path on non-winning threads
        float cur_max = -INFINITY;
        int cur_arg = -1;
        for (int i = 0; i < n_local; ++i)
        {
            if (tv[i] > cur_max) { cur_max = tv[i]; cur_arg = i; }
        }

        for (int k = 0; k < K; ++k)
        {
            float bv = cur_max;
            int bi = (cur_arg >= 0) ? ti[cur_arg] : -1;
            int btid = tid;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
            {
                float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                int ot = __shfl_xor_sync(0xffffffffu, btid, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; btid = ot; }
            }
            if (lane == 0) { s_wv[warp] = bv; s_wi[warp] = bi; s_wpos[warp] = btid; }
            __syncthreads();
            if (warp == 0)
            {
                float wv = (lane < 8) ? s_wv[lane] : -INFINITY;
                int wi = (lane < 8) ? s_wi[lane] : -1;
                int wt = (lane < 8) ? s_wpos[lane] : -1;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1)
                {
                    float ov = __shfl_xor_sync(0xffffffffu, wv, off);
                    int oi = __shfl_xor_sync(0xffffffffu, wi, off);
                    int ot = __shfl_xor_sync(0xffffffffu, wt, off);
                    if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; wt = ot; }
                }
                if (lane == 0)
                {
                    s_top_v[k] = wv;
                    s_top_id[k] = wi;
                    s_picked_pos[k] = wt;
                }
            }
            __syncthreads();
            if (tid == s_picked_pos[k] && cur_arg >= 0)
            {
                tv[cur_arg] = -INFINITY;
                cur_max = -INFINITY;
                cur_arg = -1;
                for (int i = 0; i < n_local; ++i)
                    if (tv[i] > cur_max) { cur_max = tv[i]; cur_arg = i; }
            }
        }

        // Thread 0 executes exact Glimmer pre_scale + softcap + temp + min_p + top_p sampling over K <= 64 sorted logits!
        if (tid == 0)
        {
            if (temperature <= 1e-6f || K == 1)
            {
                out_ids[m] = (int64_t) s_top_id[0];
                return;
            }
            const float inv_t = 1.0f / temperature;
            const float inv_cap_scaled = (softcap > 0.0f) ? (pre_scale / softcap) : 0.0f;
            float probs[64];
            float max_l = -INFINITY;
            for (int k = 0; k < K; ++k)
            {
                float v = s_top_v[k];
                if (softcap > 0.0f) v = tanhf(v * inv_cap_scaled) * softcap;
                else                v = v * pre_scale;
                v *= inv_t;
                probs[k] = v;
                if (k == 0) max_l = v;
            }
            float sum_p = 0.0f;
            for (int k = 0; k < K; ++k)
            {
                probs[k] = __expf(probs[k] - max_l);
                sum_p += probs[k];
            }
            float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : 0.0f;
            float p_max = probs[0] * inv_sum;
            float min_thresh = min_p * p_max;
            float cum = 0.0f;
            int keep = 0;
            for (int k = 0; k < K; ++k)
            {
                float pk = probs[k] * inv_sum;
                if (k > 0 && min_p > 0.0f && pk < min_thresh) break;
                probs[k] = pk;
                cum += pk;
                keep = k + 1;
                if (top_p < 1.0f && cum >= top_p) break;
            }
            float u = glimmer_philox_u01(rng_seed, (uint32_t) m, 0x9e3779b9u) * cum;
            float acc = 0.0f;
            int chosen = keep - 1;
            for (int k = 0; k < keep; ++k)
            {
                acc += probs[k];
                if (u <= acc) { chosen = k; break; }
            }
            out_ids[m] = (int64_t) s_top_id[chosen];
        }
    }
}

// 68-SM wave-aware ksplit picker (reused from exl3_gemm_reg_m16.cu)
static int pick_ksplit_ov(int total_nb, int total_k_tiles, int num_sms, int target_blocks, int max_ks_ws, int max_ks_cap)
{
    int max_ks_k = MAX(1, total_k_tiles / 16);
    int max_ks = MIN(max_ks_cap, MIN(max_ks_ws, max_ks_k));
    if (max_ks < 1 || max_ks_ws < 1) return 0;
    int raw = MAX(1, MIN(max_ks, (target_blocks + total_nb / 2) / total_nb));
    int k_chunks = total_k_tiles >> 2;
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
            float score = wave_eff - dist_pen;
            if (score > best_score) { best_score = score; best_ks = ks; }
        }
        if (best_ks > 0) return best_ks;
    }
    return raw;
}

static bool should_use_fp16_partials(size_t fp32_bytes)
{
    int mode = fp16_partials_mode();
    if (mode <= 0) return false;
    if (mode >= 2) return true;
    return fp32_bytes > RTX3080_L2_BUDGET;
}

} // namespace

// =================================================================================================
// Public Launch Wrappers
// =================================================================================================

bool exl3_gemm_reg_m16_overfit_try_launch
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
    const bool is_wide_head_k6 = (!half_k && K == 6 && size_n >= 32768);
    if (is_wide_head_k6)
    {
        if (!glimmer_overfit_head_enabled()) return false;
    }
    else
    {
        if (!glimmer_overfit_gemm_enabled() && !overfit_pipe86_sol_enabled() && !overfit_dflash2_sol_enabled()) return false;
        // Yield 4-bit Glimmer O-proj to stock pipe86::output16 only when EXL3_PIPE86_SOL is NOT enabled
        if (!overfit_pipe86_sol_enabled() && overfit_pipe86_linear_enabled() && !half_k && K == 4 && num_sms == 68 &&
            size_m == 16 && size_k == 4096 && size_n == 6656)
            return false;
    }
    if (cc != CC_AMPERE || cb != 2) return false;
    if (size_m < 3 || size_m > 16) return false;
    if (!suh_ptr || !A_had_ptr || !svh_ptr) return false;
    if ((size_k & 127) != 0 || (size_n & 127) != 0) return false;

    // 6-bit wide N (lm_head): direct ks=1 kernel (zero partials)
    if (is_wide_head_k6)
    {
        int in_warps = size_m * (size_k >> 7);
        reg_m16_ov_had_in_kernel<<<(in_warps + 7) / 8, 256, 0, stream>>>(A_ptr, A_had_ptr, suh_ptr, size_m, size_k);
        if (graph) {
            void* fn = (void*) reg_m16_ov_had_in_kernel;
            graph->record_param(fn, GP_gemm_A, 0);
            graph->record_param(fn, GP_gemm_A_had, 1);
            graph->record_param(fn, GP_gemm_B_suh, 2);
            graph->record_param(fn, GP_end, 0);
        }
        int nb128 = size_n >> 7;
        void* gemm_fn = nullptr;
        if (c_fp32) {
            reg_m16_gemm_6bit_glimmer_softcap_kernel<true, false><<<nb128, 128, 0, stream>>>(
                A_had_ptr, (const uint32_t*) B_ptr, C_ptr, svh_ptr, size_m, size_k, size_n, 1.0f, 0.0f, 0.0f);
            gemm_fn = (void*) reg_m16_gemm_6bit_glimmer_softcap_kernel<true, false>;
        } else {
            reg_m16_gemm_6bit_glimmer_softcap_kernel<false, false><<<nb128, 128, 0, stream>>>(
                A_had_ptr, (const uint32_t*) B_ptr, C_ptr, svh_ptr, size_m, size_k, size_n, 1.0f, 0.0f, 0.0f);
            gemm_fn = (void*) reg_m16_gemm_6bit_glimmer_softcap_kernel<false, false>;
        }
        if (graph) {
            graph->record_param(gemm_fn, GP_gemm_A_had, 0);
            graph->record_param(gemm_fn, GP_gemm_B_trellis, 1);
            graph->record_param(gemm_fn, GP_gemm_C, 2);
            graph->record_param(gemm_fn, GP_gemm_B_svh, 3);
            graph->record_param(gemm_fn, GP_end, 0);
        }
        return true;
    }

    // VN2-SOL: 8-warp FP16-partial + L2::evict_first fastpaths for Glimmer O-proj (K=4) & Aktor K=5 (fc/q/o)
    if (num_sms == 68 && size_m == 16 && !half_k)
    {
        const bool o4_sol = overfit_pipe86_sol_enabled() && K == 4 && size_k == 4096 && size_n == 6656;
        const bool fc5_sol = overfit_dflash2_sol_enabled() && K == 5 && size_k == 33280 && size_n == 6656;
        const bool q5_sol  = overfit_dflash2_sol_enabled() && K == 5 && size_k == 6656 && size_n == 4096;
        const bool o5_sol  = overfit_dflash2_sol_enabled() && K == 5 && size_k == 4096 && size_n == 6656;
        if (o4_sol || fc5_sol || q5_sol || o5_sol)
        {
            const int ks_sol = (fc5_sol || q5_sol) ? 13 : 8;
            half* part_h = static_cast<half*>(get_reg_m16_ws_bytes(device, (size_t)ks_sol * 16 * size_n * sizeof(half)));
            if (part_h)
            {
                int in_w = 16 * (size_k >> 7);
                reg_m16_ov_had_in_kernel<<<(in_w + 7) / 8, 256, 0, stream>>>(A_ptr, A_had_ptr, suh_ptr, 16, size_k);
                if (graph) {
                    void* fn = (void*) reg_m16_ov_had_in_kernel;
                    graph->record_param(fn, GP_gemm_A, 0);
                    graph->record_param(fn, GP_gemm_A_had, 1);
                    graph->record_param(fn, GP_gemm_B_suh, 2);
                    graph->record_param(fn, GP_end, 0);
                }
                void* gemm_fn = nullptr;
                if (o4_sol)       gemm_fn = astra86::pipe_sol::output16_fp16(A_had_ptr, (const uint32_t*)B_ptr, part_h, stream);
                else if (fc5_sol) gemm_fn = dflash2_sol::fc16_k5_fp16(A_had_ptr, (const uint32_t*)B_ptr, part_h, stream);
                else if (q5_sol)  gemm_fn = dflash2_sol::q16_k5_fp16(A_had_ptr, (const uint32_t*)B_ptr, part_h, stream);
                else              gemm_fn = dflash2_sol::o16_k5_fp16(A_had_ptr, (const uint32_t*)B_ptr, part_h, stream);
                if (graph) {
                    graph->record_param(gemm_fn, GP_gemm_A_had, 0);
                    graph->record_param(gemm_fn, GP_gemm_B_trellis, 1);
                    graph->record_param(gemm_fn, GP_end, 0);
                }
                void* red_fn = astra86::pipe_sol::reduce_had_out_fp16(part_h, C_ptr, svh_ptr, 16, size_n, ks_sol, c_fp32, stream);
                if (graph) {
                    graph->record_param(red_fn, GP_gemm_C, 1);
                    graph->record_param(red_fn, GP_gemm_B_svh, 2);
                    graph->record_param(red_fn, GP_end, 0);
                }
                return true;
            }
        }
    }

    if (!glimmer_overfit_gemm_enabled()) return false;
    // Complete Glimmer + Aktor rate coverage: K in {3, 3.5, 4, 5, 6}!
    const bool supported = (!half_k && (K == 3 || K == 4 || K == 5 || K == 6)) || (half_k && K == 3);
    if (!supported) return false;

    const bool two_reg = (!half_k && (K == 5 || K == 6));
    const bool use_w4t4 = (!two_reg && size_n >= 20480 && (size_n & 255) == 0);
    const int tilesize_n = use_w4t4 ? 256 : 128;
    // For K=5,6 (two-reg B staging): W4T2 (4 warps x 2 tiles = 128 cols, MIN_CTA=2) keeps reg pressure low!
    const int warps = (use_w4t4 || two_reg) ? 4 : 2;
    const int nb = size_n / tilesize_n;
    const int total_k_tiles = size_k >> 4;

    const int target_blocks = use_w4t4 ? ((38 * num_sms) / 10)
                            : (total_k_tiles >= 768 ? ((75 * num_sms) / 10) : (5 * num_sms));
    int max_ks_ws = (int) (REG_M16_WS_FLOATS / ((size_t) size_m * size_n));
    const int max_ks_cap = (nb <= 16) ? 26 : 16;
    int ksplit = pick_ksplit_ov(nb, total_k_tiles, num_sms, target_blocks, max_ks_ws, max_ks_cap);
    if (ksplit < 1) return false;

    const size_t fp32_bytes = (size_t) ksplit * size_m * size_n * sizeof(float);
    const bool p_fp16 = should_use_fp16_partials(fp32_bytes);
    void* partials = get_reg_m16_ws_bytes(device, p_fp16 ? (fp32_bytes >> 1) : fp32_bytes);
    if (!partials) return false;

    int in_warps = size_m * (size_k >> 7);
    reg_m16_ov_had_in_kernel<<<(in_warps + 7) / 8, 256, 0, stream>>>(A_ptr, A_had_ptr, suh_ptr, size_m, size_k);
    if (graph) {
        void* fn = (void*) reg_m16_ov_had_in_kernel;
        graph->record_param(fn, GP_gemm_A, 0);
        graph->record_param(fn, GP_gemm_A_had, 1);
        graph->record_param(fn, GP_gemm_B_suh, 2);
        graph->record_param(fn, GP_end, 0);
    }

    const uint32_t* B32 = (const uint32_t*) B_ptr;
    dim3 grid(nb, ksplit);
    int threads = warps * 32;
    void* gemm_fn = nullptr;

    #define LAUNCH_G(BITS, W, T, MC, HK, PF16) do { \
        reg_m16_gemm_overfit_kernel<BITS, W, T, MC, HK, PF16><<<grid, threads, 0, stream>>>( \
            A_had_ptr, B32, partials, size_m, size_k, size_n, ksplit); \
        gemm_fn = (void*) reg_m16_gemm_overfit_kernel<BITS, W, T, MC, HK, PF16>; \
    } while (0)

    if (p_fp16)
    {
        if (K == 4 && !half_k)      { if (use_w4t4) LAUNCH_G(4, 4, 4, 2, false, true);  else LAUNCH_G(4, 2, 4, 4, false, true);  }
        else if (K == 3 && half_k)  { if (use_w4t4) LAUNCH_G(3, 4, 4, 2, true,  true);  else LAUNCH_G(3, 2, 4, 4, true,  true);  }
        else if (K == 3 && !half_k) { if (use_w4t4) LAUNCH_G(3, 4, 4, 2, false, true);  else LAUNCH_G(3, 2, 4, 4, false, true);  }
        else if (K == 5 && !half_k) { LAUNCH_G(5, 4, 2, 2, false, true); }
        else                        { LAUNCH_G(6, 4, 2, 2, false, true); }
    }
    else
    {
        if (K == 4 && !half_k)      { if (use_w4t4) LAUNCH_G(4, 4, 4, 2, false, false); else LAUNCH_G(4, 2, 4, 4, false, false); }
        else if (K == 3 && half_k)  { if (use_w4t4) LAUNCH_G(3, 4, 4, 2, true,  false); else LAUNCH_G(3, 2, 4, 4, true,  false); }
        else if (K == 3 && !half_k) { if (use_w4t4) LAUNCH_G(3, 4, 4, 2, false, false); else LAUNCH_G(3, 2, 4, 4, false, false); }
        else if (K == 5 && !half_k) { LAUNCH_G(5, 4, 2, 2, false, false); }
        else                        { LAUNCH_G(6, 4, 2, 2, false, false); }
    }
    #undef LAUNCH_G

    if (graph) {
        graph->record_param(gemm_fn, GP_gemm_A_had, 0);
        graph->record_param(gemm_fn, GP_gemm_B_trellis, 1);
        graph->record_param(gemm_fn, GP_end, 0);
    }

    int out_warps = size_m * (size_n >> 7);
    void* red_fn = nullptr;
    if (c_fp32) {
        if (p_fp16) { reg_m16_reduce_had_out_overfit_kernel<true, true><<<(out_warps + 7) / 8, 256, 0, stream>>>(partials, C_ptr, svh_ptr, size_m, size_n, ksplit);  red_fn = (void*) reg_m16_reduce_had_out_overfit_kernel<true, true>; }
        else        { reg_m16_reduce_had_out_overfit_kernel<true, false><<<(out_warps + 7) / 8, 256, 0, stream>>>(partials, C_ptr, svh_ptr, size_m, size_n, ksplit); red_fn = (void*) reg_m16_reduce_had_out_overfit_kernel<true, false>; }
    } else {
        if (p_fp16) { reg_m16_reduce_had_out_overfit_kernel<false, true><<<(out_warps + 7) / 8, 256, 0, stream>>>(partials, C_ptr, svh_ptr, size_m, size_n, ksplit);  red_fn = (void*) reg_m16_reduce_had_out_overfit_kernel<false, true>; }
        else        { reg_m16_reduce_had_out_overfit_kernel<false, false><<<(out_warps + 7) / 8, 256, 0, stream>>>(partials, C_ptr, svh_ptr, size_m, size_n, ksplit); red_fn = (void*) reg_m16_reduce_had_out_overfit_kernel<false, false>; }
    }
    if (graph) {
        graph->record_param(red_fn, GP_gemm_C, 1);
        graph->record_param(red_fn, GP_gemm_B_svh, 2);
        graph->record_param(red_fn, GP_end, 0);
    }
    return true;
}

bool exl3_mgemm_reg_m16_overfit_try_launch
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
    if (!glimmer_overfit_gemm_enabled()) return false;
    if (cc != CC_AMPERE || cb != 2 || half_k) return false;
    if (K != 3 && K != 4 && K != 5 && K != 6) return false;
    if (bszm_in != 1 || size_m < 3 || size_m > 16) return false;
    if (!A_had_ptr || !B_ptr_ptr || !suh_ptr_ptr || !svh_ptr_ptr) return false;
    if ((size_k & 127) != 0 || (size_n & 127) != 0) return false;

    const bool sliced = (had_src_list_ptr != nullptr);
    if (sliced)
    {
        if (K != 3 && K != 4) return false;
        if (!c_list_ptr || !n_stride_list_ptr || !size_n_list_ptr || n_div != 0) return false;
        if (num_had_src < 1 || num_had_src > 8 || bszm_out < 2 || bszm_out > 64) return false;

        const int nb = size_n / 128;
        const int total_nb = nb * bszm_out;
        const int total_k_tiles = size_k >> 4;
        int max_ks_ws = (int) (REG_M16_WS_FLOATS / ((size_t) bszm_out * size_m * size_n));
        int ksplit = pick_ksplit_ov(total_nb, total_k_tiles, num_sms, (66 * num_sms) / 10, max_ks_ws, 16);
        if (ksplit < 1) return false;

        const size_t fp32_bytes = (size_t) bszm_out * ksplit * size_m * size_n * sizeof(float);
        const bool p_fp16 = should_use_fp16_partials(fp32_bytes);
        void* partials = get_reg_m16_ws_bytes(device, p_fp16 ? (fp32_bytes >> 1) : fp32_bytes);
        if (!partials) return false;

        int in_warps = size_m * (size_k >> 7);
        reg_m16_ov_mgemm_had_in_sliced_kernel<<<(in_warps + 7) / 8, 256, 0, stream>>>(
            A_ptr, A_had_ptr, suh_ptr_ptr, size_m, size_k, num_had_src);
        if (graph) {
            void* fn = (void*) reg_m16_ov_mgemm_had_in_sliced_kernel;
            graph->record_param(fn, GP_mgemm_A, 0);
            graph->record_param(fn, GP_end, 0);
        }

        dim3 grid(nb, ksplit, bszm_out);
        if (p_fp16) {
            if (K == 4) reg_m16_mgemm_sliced_overfit_kernel<4, 2, 4, 4, true><<<grid, 64, 0, stream>>>(A_had_ptr, B_ptr_ptr, n_stride_list_ptr, had_src_list_ptr, partials, size_m, size_k, size_n, ksplit);
            else        reg_m16_mgemm_sliced_overfit_kernel<3, 2, 4, 4, true><<<grid, 64, 0, stream>>>(A_had_ptr, B_ptr_ptr, n_stride_list_ptr, had_src_list_ptr, partials, size_m, size_k, size_n, ksplit);
        } else {
            if (K == 4) reg_m16_mgemm_sliced_overfit_kernel<4, 2, 4, 4, false><<<grid, 64, 0, stream>>>(A_had_ptr, B_ptr_ptr, n_stride_list_ptr, had_src_list_ptr, partials, size_m, size_k, size_n, ksplit);
            else        reg_m16_mgemm_sliced_overfit_kernel<3, 2, 4, 4, false><<<grid, 64, 0, stream>>>(A_had_ptr, B_ptr_ptr, n_stride_list_ptr, had_src_list_ptr, partials, size_m, size_k, size_n, ksplit);
        }

        int out_warps = bszm_out * size_m * (size_n >> 7);
        if (c_fp32) {
            if (p_fp16) reg_m16_mgemm_sliced_reduce_had_out_overfit_kernel<true, true><<<(out_warps + 7) / 8, 256, 0, stream>>>(partials, c_list_ptr, n_stride_list_ptr, svh_ptr_ptr, size_m, size_n, bszm_out, ksplit);
            else        reg_m16_mgemm_sliced_reduce_had_out_overfit_kernel<true, false><<<(out_warps + 7) / 8, 256, 0, stream>>>(partials, c_list_ptr, n_stride_list_ptr, svh_ptr_ptr, size_m, size_n, bszm_out, ksplit);
        } else {
            if (p_fp16) reg_m16_mgemm_sliced_reduce_had_out_overfit_kernel<false, true><<<(out_warps + 7) / 8, 256, 0, stream>>>(partials, c_list_ptr, n_stride_list_ptr, svh_ptr_ptr, size_m, size_n, bszm_out, ksplit);
            else        reg_m16_mgemm_sliced_reduce_had_out_overfit_kernel<false, false><<<(out_warps + 7) / 8, 256, 0, stream>>>(partials, c_list_ptr, n_stride_list_ptr, svh_ptr_ptr, size_m, size_n, bszm_out, ksplit);
        }
        return true;
    }

    if (size_n_list_ptr || c_list_ptr || n_stride_list_ptr) return false;
    // Allow up to bszm_out = 16 so ALL 5 Aktor layers' K+V (10 matrices x 6656x1024 @ 6-bit) run in ONE launch!
    if (bszm_out < 2 || bszm_out > 16) return false;

    const bool two_reg = (K == 5 || K == 6);
    const int total_n = size_n * bszm_out;
    const bool use_w4t4 = (!two_reg && total_n >= 20480 && (size_n & 255) == 0);
    const int tilesize_n = use_w4t4 ? 256 : 128;
    const int warps = (use_w4t4 || two_reg) ? 4 : 2;
    const int nb = size_n / tilesize_n;
    const int total_nb = nb * bszm_out;
    const int total_k_tiles = size_k >> 4;

    const int target_blocks = use_w4t4 ? ((38 * num_sms) / 10) : (5 * num_sms);
    int max_ks_ws = (int) (REG_M16_WS_FLOATS / ((size_t) bszm_out * size_m * size_n));
    // Lift ks cap to 26 for narrow paired Aktor K/V mgemm (bszm_out=2, N=1024, K=6 -> 416 CTAs, 87.4% SM fill!)
    const int max_ks_cap = (total_nb <= 16) ? 26 : 16;
    int ksplit = pick_ksplit_ov(total_nb, total_k_tiles, num_sms, target_blocks, max_ks_ws, max_ks_cap);
    if (ksplit < 1) return false;

    const size_t fp32_bytes = (size_t) bszm_out * ksplit * size_m * size_n * sizeof(float);
    const bool p_fp16 = should_use_fp16_partials(fp32_bytes);
    void* partials = get_reg_m16_ws_bytes(device, p_fp16 ? (fp32_bytes >> 1) : fp32_bytes);
    if (!partials) return false;

    int in_warps = size_m * (size_k >> 7);
    reg_m16_ov_mgemm_had_in_kernel<<<dim3((in_warps + 7) / 8, bszm_out), 256, 0, stream>>>(
        A_ptr, A_had_ptr, suh_ptr_ptr, size_m, size_k);
    if (graph) {
        void* fn = (void*) reg_m16_ov_mgemm_had_in_kernel;
        graph->record_param(fn, GP_mgemm_A, 0);
        graph->record_param(fn, GP_end, 0);
    }

    dim3 grid(nb, ksplit, bszm_out);
    int threads = warps * 32;
    #define LAUNCH_MG(BITS, W, T, MC, PF16) \
        reg_m16_mgemm_overfit_kernel<BITS, W, T, MC, PF16><<<grid, threads, 0, stream>>>( \
            A_had_ptr, B_ptr_ptr, partials, size_m, size_k, size_n, ksplit)
    if (p_fp16) {
        if (K == 4)      { if (use_w4t4) LAUNCH_MG(4, 4, 4, 2, true);  else LAUNCH_MG(4, 2, 4, 4, true);  }
        else if (K == 3) { if (use_w4t4) LAUNCH_MG(3, 4, 4, 2, true);  else LAUNCH_MG(3, 2, 4, 4, true);  }
        else if (K == 5) { LAUNCH_MG(5, 4, 2, 2, true); }
        else             { LAUNCH_MG(6, 4, 2, 2, true); }
    } else {
        if (K == 4)      { if (use_w4t4) LAUNCH_MG(4, 4, 4, 2, false); else LAUNCH_MG(4, 2, 4, 4, false); }
        else if (K == 3) { if (use_w4t4) LAUNCH_MG(3, 4, 4, 2, false); else LAUNCH_MG(3, 2, 4, 4, false); }
        else if (K == 5) { LAUNCH_MG(5, 4, 2, 2, false); }
        else             { LAUNCH_MG(6, 4, 2, 2, false); }
    }
    #undef LAUNCH_MG

    int out_warps = size_m * (size_n >> 7);
    void* red_fn = nullptr;
    if (c_fp32) {
        if (p_fp16) { reg_m16_mgemm_reduce_had_out_overfit_kernel<true, true><<<dim3((out_warps + 7) / 8, bszm_out), 256, 0, stream>>>(partials, C_ptr, svh_ptr_ptr, size_m, size_n, ksplit);  red_fn = (void*) reg_m16_mgemm_reduce_had_out_overfit_kernel<true, true>; }
        else        { reg_m16_mgemm_reduce_had_out_overfit_kernel<true, false><<<dim3((out_warps + 7) / 8, bszm_out), 256, 0, stream>>>(partials, C_ptr, svh_ptr_ptr, size_m, size_n, ksplit); red_fn = (void*) reg_m16_mgemm_reduce_had_out_overfit_kernel<true, false>; }
    } else {
        if (p_fp16) { reg_m16_mgemm_reduce_had_out_overfit_kernel<false, true><<<dim3((out_warps + 7) / 8, bszm_out), 256, 0, stream>>>(partials, C_ptr, svh_ptr_ptr, size_m, size_n, ksplit);  red_fn = (void*) reg_m16_mgemm_reduce_had_out_overfit_kernel<false, true>; }
        else        { reg_m16_mgemm_reduce_had_out_overfit_kernel<false, false><<<dim3((out_warps + 7) / 8, bszm_out), 256, 0, stream>>>(partials, C_ptr, svh_ptr_ptr, size_m, size_n, ksplit); red_fn = (void*) reg_m16_mgemm_reduce_had_out_overfit_kernel<false, false>; }
    }
    if (graph) {
        graph->record_param(red_fn, GP_mgemm_C, 1);
        graph->record_param(red_fn, GP_end, 0);
    }
    return true;
}

bool exl3_mlp_reg_m16_overfit_try_launch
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
    if (!glimmer_overfit_mlp_enabled() && !overfit_pipe86_sol_enabled() &&
        !overfit_dflash2_sol_enabled() && overfit_sparse_mlp_thresh() <= 0.0f) return false;
    int cc = DevCtx::instance().get_cc(device);
    if (cc != CC_AMPERE || size_m < 3 || size_m > 16) return false;
    if ((hidden_size & 127) != 0 || (interm_size & 127) != 0) return false;
    if (!gu_fp16_ptr || !mlp_ks1_direct_mode()) return false;

    // H5: Glimmer target MLPs are 4/4/4 6656x19968; Aktor draft MLPs are 3.5/4/3.5 (or non-19968).
    // Default EXL3_GLIMMER_OVERFIT_DRAFT_MLP=0 skips draft MLPs so Aktor avoids +0.33ms overhead.
    const bool is_glimmer_target_mlp =
        (hidden_size == 6656 && interm_size == 19968 &&
         K_gate == 4 && !half_k_gate && K_up == 4 && !half_k_up && K_down == 4 && !half_k_down);
    if (!is_glimmer_target_mlp && !glimmer_overfit_draft_mlp_enabled() && !overfit_dflash2_sol_enabled()) return false;
    const int dev_sms = DevCtx::instance().get_num_sms(device);
    // VN2 Upgrade 2: 8-warp Pipe86-SOL SwiGLU Sparse MLP (H128 live/permuted or H16 permuted)
    const float sp_thresh = overfit_sparse_mlp_thresh();
    if (is_glimmer_target_mlp && sp_thresh > 0.0f && dev_sms == 68)
    {
        GlimmerSparseMlpSolConfig scfg{};
        scfg.size_m        = size_m;
        scfg.hidden_size   = hidden_size;
        scfg.interm_size   = interm_size;
        scfg.ks_down       = 13;
        scfg.threshold     = sp_thresh;
        scfg.granularity   = overfit_sparse_mlp_granularity();
        scfg.metric        = overfit_sparse_mlp_metric();
        scfg.out_fp32      = c_fp32;
        scfg.partials_fp16 = true;
        void* ws_sp = get_reg_m16_ws_bytes(device, glimmer_sparse_mlp_sol_workspace_bytes(scfg));
        if (ws_sp && glimmer_mlp_sparse_m16_sol_launch(
                x_ptr, B_gate, suh_gate, svh_gate, B_up, suh_up, svh_up, B_down, suh_down, svh_down,
                guh_ptr, gu_fp16_ptr, down_xh_ptr, ws_sp, d_ptr, scfg, stream) == cudaSuccess)
        {
            if (graph) {
                graph->record_param(glimmer_sparse_mlp_sol_had_in_fn(), GP_gemm_A, 0);
                graph->record_param(glimmer_sparse_mlp_sol_had_in_fn(), GP_end, 0);
                graph->record_param(glimmer_sparse_mlp_sol_reduce_fn(c_fp32, true), GP_gemm_C, 1);
                graph->record_param(glimmer_sparse_mlp_sol_reduce_fn(c_fp32, true), GP_end, 0);
            }
            return true;
        }
    }
    // VN2 Upgrade 1: 8-warp Pipe86-SOL Dense K=4 Target MLP (FP16 partials 2.55/2.77 MB < 5 MB L2 + LDG.E.EF.LTC256B!)
    if (is_glimmer_target_mlp && size_m == 16 && overfit_pipe86_sol_enabled() && dev_sms == 68)
    {
        half* ws_h = static_cast<half*>(get_reg_m16_ws_bytes(device, (size_t)13 * 16 * 6656 * sizeof(half)));
        if (ws_h)
        {
            int in_w = 16 * (6656 >> 7);
            reg_m16_ov_mlp_had_in_gu_kernel<<<(in_w + 7) / 8, 256, 0, stream>>>(x_ptr, guh_ptr, suh_gate, suh_up, 16, 6656);
            if (graph) {
                void* fn = (void*) reg_m16_ov_mlp_had_in_gu_kernel;
                graph->record_param(fn, GP_gemm_A, 0);
                graph->record_param(fn, GP_end, 0);
            }
            astra86::pipe_sol::gu16_fp16(guh_ptr, (const uint32_t*)B_gate, (const uint32_t*)B_up, ws_h, stream);
            astra86::pipe_sol::bridge_silu_fp16_ks2(ws_h, svh_gate, svh_up, suh_down, down_xh_ptr, 16, 19968, stream);
            astra86::pipe_sol::down16_fp16(down_xh_ptr, (const uint32_t*)B_down, ws_h, stream);
            void* red_fn = astra86::pipe_sol::reduce_had_out_fp16(ws_h, d_ptr, svh_down, 16, 6656, 13, c_fp32, stream);
            if (graph) {
                graph->record_param(red_fn, GP_gemm_C, 1);
                graph->record_param(red_fn, GP_end, 0);
            }
            return true;
        }
    }
    // VN2 Upgrade 3: 8-warp Pipe86-SOL Aktor Draft MLP (3.5b gate + 4.0b up + 3.5b down -> 7 KB SASS, 32w/SM!)
    const bool is_aktor_draft_mlp =
        (hidden_size == 6656 && interm_size == 19968 &&
         K_gate == 3 && half_k_gate && K_up == 4 && !half_k_up && K_down == 3 && half_k_down);
    if (is_aktor_draft_mlp && size_m == 16 && overfit_dflash2_sol_enabled() && dev_sms == 68)
    {
        half* ws_h = static_cast<half*>(get_reg_m16_ws_bytes(device, (size_t)13 * 16 * 6656 * sizeof(half)));
        if (ws_h)
        {
            int in_w = 16 * (6656 >> 7);
            reg_m16_ov_mlp_had_in_gu_kernel<<<(in_w + 7) / 8, 256, 0, stream>>>(x_ptr, guh_ptr, suh_gate, suh_up, 16, 6656);
            if (graph) {
                void* fn = (void*) reg_m16_ov_mlp_had_in_gu_kernel;
                graph->record_param(fn, GP_gemm_A, 0);
                graph->record_param(fn, GP_end, 0);
            }
            dflash2_sol::gate16_k35_fp16(guh_ptr, (const uint32_t*)B_gate, ws_h, stream);
            astra86::pipe_sol::up16_k4_fp16(guh_ptr + 16 * 6656, (const uint32_t*)B_up, ws_h + 2 * 16 * 19968, stream);
            astra86::pipe_sol::bridge_silu_fp16_ks2(ws_h, svh_gate, svh_up, suh_down, down_xh_ptr, 16, 19968, stream);
            dflash2_sol::down16_k35_fp16(down_xh_ptr, (const uint32_t*)B_down, ws_h, stream);
            void* red_fn = astra86::pipe_sol::reduce_had_out_fp16(ws_h, d_ptr, svh_down, 16, 6656, 13, c_fp32, stream);
            if (graph) {
                graph->record_param(red_fn, GP_gemm_C, 1);
                graph->record_param(red_fn, GP_end, 0);
            }
            return true;
        }
    }
    if (!glimmer_overfit_mlp_enabled()) return false;
    if (!is_glimmer_target_mlp && !glimmer_overfit_draft_mlp_enabled()) return false;
    // When EXL3_PIPE86_LINEAR=1 and EXL3_GLIMMER_OVERFIT_MLP was not explicitly forced to 1,
    // yield M=16 68-SM Glimmer K4 MLPs to pipe86::gu16/down16.
    if (is_glimmer_target_mlp && size_m == 16 && overfit_pipe86_linear_enabled() &&
        !_glimmer_overfit_mlp_explicit && dev_sms == 68)
        return false;

    // Supported combinations: Glimmer (4/4/4), Aktor (3.5/4/3.5), plus (3/3/3) and (3.5/3.5/3.5)
    const bool gu_44  = (K_gate == 4 && !half_k_gate && K_up == 4 && !half_k_up);
    const bool gu_354 = (K_gate == 3 &&  half_k_gate && K_up == 4 && !half_k_up);
    const bool gu_3535= (K_gate == 3 &&  half_k_gate && K_up == 3 &&  half_k_up);
    const bool gu_33  = (K_gate == 3 && !half_k_gate && K_up == 3 && !half_k_up);
    const bool d_ok   = (K_down == 4 && !half_k_down) || (K_down == 3 && half_k_down) || (K_down == 3 && !half_k_down);
    if (!(gu_44 || gu_354 || gu_3535 || gu_33) || !d_ok) return false;

    int num_sms = DevCtx::instance().get_num_sms(device);

    // Down stage: W2T4 (TILESIZE_N=128) with FP16 partials (2.77 MB < 5 MB RTX 3080 L2 @ ks=13, 99.4% wave eff!)
    const int nb_d = hidden_size / 128;
    const int total_k_d = interm_size >> 4;
    int max_ks_d_ws = (int) (REG_M16_WS_FLOATS / ((size_t) size_m * hidden_size));
    int target_d = (total_k_d >= 768) ? ((75 * num_sms) / 10) : (5 * num_sms);
    int ks_d = pick_ksplit_ov(nb_d, total_k_d, num_sms, target_d, max_ks_d_ws, 16);
    if (ks_d < 1) return false;

    const size_t down_fp32_bytes = (size_t) ks_d * size_m * hidden_size * sizeof(float);
    const bool p_fp16 = should_use_fp16_partials(down_fp32_bytes);
    void* partials = get_reg_m16_ws_bytes(device, p_fp16 ? (down_fp32_bytes >> 1) : down_fp32_bytes);
    if (!partials) return false;

    // 1. Input Hadamard for gate & up together (reads x once!)
    int in_warps = size_m * (hidden_size >> 7);
    reg_m16_ov_mlp_had_in_gu_kernel<<<(in_warps + 7) / 8, 256, 0, stream>>>(
        x_ptr, guh_ptr, suh_gate, suh_up, size_m, hidden_size);
    if (graph) {
        void* fn = (void*) reg_m16_ov_mlp_had_in_gu_kernel;
        graph->record_param(fn, GP_gemm_A, 0);
        graph->record_param(fn, GP_end, 0);
    }

    // 2. W2T4 ks=1 Direct-Epilogue Gate+Up (312 CTAs, 0 split-K partials -> 1.28 MB L2-resident gu_fp16!)
    dim3 grid_gu(interm_size / 128, 1, 2);
    if (gu_44)
        reg_m16_mlp_gemm_gu_ks1_direct_kernel<4, false, 4, false><<<grid_gu, 64, 0, stream>>>(
            guh_ptr, (const uint32_t*) B_gate, svh_gate, (const uint32_t*) B_up, svh_up, gu_fp16_ptr, size_m, hidden_size, interm_size);
    else if (gu_354)
        reg_m16_mlp_gemm_gu_ks1_direct_kernel<3, true, 4, false><<<grid_gu, 64, 0, stream>>>(
            guh_ptr, (const uint32_t*) B_gate, svh_gate, (const uint32_t*) B_up, svh_up, gu_fp16_ptr, size_m, hidden_size, interm_size);
    else if (gu_3535)
        reg_m16_mlp_gemm_gu_ks1_direct_kernel<3, true, 3, true><<<grid_gu, 64, 0, stream>>>(
            guh_ptr, (const uint32_t*) B_gate, svh_gate, (const uint32_t*) B_up, svh_up, gu_fp16_ptr, size_m, hidden_size, interm_size);
    else
        reg_m16_mlp_gemm_gu_ks1_direct_kernel<3, false, 3, false><<<grid_gu, 64, 0, stream>>>(
            guh_ptr, (const uint32_t*) B_gate, svh_gate, (const uint32_t*) B_up, svh_up, gu_fp16_ptr, size_m, hidden_size, interm_size);

    // 3. L2-hot Direct Bridge: SiLU(g)*u * suh_down -> Hadamard-128 -> down_xh
    int mid_warps = size_m * (interm_size >> 7);
    reg_m16_mlp_bridge_silu_direct_kernel<<<(mid_warps + 7) / 8, 256, 0, stream>>>(
        gu_fp16_ptr, suh_down, down_xh_ptr, size_m, interm_size);

    // 4. Down GEMM (ks=13 -> 676 blocks, 2.77 MB L2-resident FP16 partials!)
    dim3 grid_d(nb_d, ks_d);
    if (p_fp16) {
        if (K_down == 4)      reg_m16_gemm_overfit_kernel<4, 2, 4, 4, false, true><<<grid_d, 64, 0, stream>>>(down_xh_ptr, (const uint32_t*) B_down, partials, size_m, interm_size, hidden_size, ks_d);
        else if (half_k_down) reg_m16_gemm_overfit_kernel<3, 2, 4, 4, true,  true><<<grid_d, 64, 0, stream>>>(down_xh_ptr, (const uint32_t*) B_down, partials, size_m, interm_size, hidden_size, ks_d);
        else                  reg_m16_gemm_overfit_kernel<3, 2, 4, 4, false, true><<<grid_d, 64, 0, stream>>>(down_xh_ptr, (const uint32_t*) B_down, partials, size_m, interm_size, hidden_size, ks_d);
    } else {
        if (K_down == 4)      reg_m16_gemm_overfit_kernel<4, 2, 4, 4, false, false><<<grid_d, 64, 0, stream>>>(down_xh_ptr, (const uint32_t*) B_down, partials, size_m, interm_size, hidden_size, ks_d);
        else if (half_k_down) reg_m16_gemm_overfit_kernel<3, 2, 4, 4, true,  false><<<grid_d, 64, 0, stream>>>(down_xh_ptr, (const uint32_t*) B_down, partials, size_m, interm_size, hidden_size, ks_d);
        else                  reg_m16_gemm_overfit_kernel<3, 2, 4, 4, false, false><<<grid_d, 64, 0, stream>>>(down_xh_ptr, (const uint32_t*) B_down, partials, size_m, interm_size, hidden_size, ks_d);
    }

    // 5. Reduce partials + output Hadamard-128 + svh_down -> d
    int out_warps = size_m * (hidden_size >> 7);
    void* red_fn = nullptr;
    if (c_fp32) {
        if (p_fp16) { reg_m16_reduce_had_out_overfit_kernel<true, true><<<(out_warps + 7) / 8, 256, 0, stream>>>(partials, d_ptr, svh_down, size_m, hidden_size, ks_d);  red_fn = (void*) reg_m16_reduce_had_out_overfit_kernel<true, true>; }
        else        { reg_m16_reduce_had_out_overfit_kernel<true, false><<<(out_warps + 7) / 8, 256, 0, stream>>>(partials, d_ptr, svh_down, size_m, hidden_size, ks_d); red_fn = (void*) reg_m16_reduce_had_out_overfit_kernel<true, false>; }
    } else {
        if (p_fp16) { reg_m16_reduce_had_out_overfit_kernel<false, true><<<(out_warps + 7) / 8, 256, 0, stream>>>(partials, d_ptr, svh_down, size_m, hidden_size, ks_d);  red_fn = (void*) reg_m16_reduce_had_out_overfit_kernel<false, true>; }
        else        { reg_m16_reduce_had_out_overfit_kernel<false, false><<<(out_warps + 7) / 8, 256, 0, stream>>>(partials, d_ptr, svh_down, size_m, hidden_size, ks_d); red_fn = (void*) reg_m16_reduce_had_out_overfit_kernel<false, false>; }
    }
    if (graph) {
        graph->record_param(red_fn, GP_gemm_C, 1);
        graph->record_param(red_fn, GP_end, 0);
    }
    return true;
}

void glimmer_dflash2_fc_5tap_rmsnorm
(
    const at::Tensor& tap0,
    const at::Tensor& tap1,
    const at::Tensor& tap2,
    const at::Tensor& tap3,
    const at::Tensor& tap4,
    const at::Tensor& fc_trellis,
    const at::Tensor& fc_suh,
    const at::Tensor& fc_svh,
    const at::Tensor& norm_weight,
    at::Tensor& fc_xh_scratch,
    at::Tensor& out_hidden,
    float norm_eps
)
{
    const c10::cuda::CUDAGuard guard(tap0.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int size_m = (int) tap0.size(1);
    const int hidden_size = (int) tap0.size(2);  // 6656
    const int size_k = hidden_size * 5;          // 33280
    const int device = tap0.device().index();
    const int num_sms = DevCtx::instance().get_num_sms(device);

    TORCH_CHECK(size_m >= 1 && size_m <= 16, "glimmer_dflash2_fc_5tap_rmsnorm: M must be 1..16");
    TORCH_CHECK(hidden_size % 128 == 0 && hidden_size <= 8192, "glimmer_dflash2_fc_5tap_rmsnorm: invalid hidden_size");
    TORCH_CHECK(fc_trellis.size(2) == 80, "glimmer_dflash2_fc_5tap_rmsnorm: expects 5-bit Aktor fc trellis (size(2)==80)");

    // 1. Direct 5-tap input Hadamard (ZERO torch.cat; supports BOTH FP32 and FP16 taps!)
    const bool taps_fp32 = (tap0.dtype() == at::kFloat);
    TORCH_CHECK(taps_fp32 || tap0.dtype() == at::kHalf,
                "glimmer_dflash2_fc_5tap_rmsnorm: taps must be fp16 or fp32");
    TORCH_CHECK(tap1.dtype() == tap0.dtype() && tap2.dtype() == tap0.dtype() &&
                tap3.dtype() == tap0.dtype() && tap4.dtype() == tap0.dtype(),
                "glimmer_dflash2_fc_5tap_rmsnorm: all 5 taps must share dtype");
    int in_warps = size_m * (size_k >> 7);
    if (taps_fp32)
    {
        reg_m16_dflash_fc_5tap_had_in_kernel<true><<<(in_warps + 7) / 8, 256, 0, stream>>>(
            tap0.data_ptr(), tap1.data_ptr(), tap2.data_ptr(), tap3.data_ptr(), tap4.data_ptr(),
            (const half*) fc_suh.data_ptr(), (half*) fc_xh_scratch.data_ptr(),
            size_m, hidden_size, (int) tap0.stride(1));
    }
    else
    {
        reg_m16_dflash_fc_5tap_had_in_kernel<false><<<(in_warps + 7) / 8, 256, 0, stream>>>(
            tap0.data_ptr(), tap1.data_ptr(), tap2.data_ptr(), tap3.data_ptr(), tap4.data_ptr(),
            (const half*) fc_suh.data_ptr(), (half*) fc_xh_scratch.data_ptr(),
            size_m, hidden_size, (int) tap0.stride(1));
    }

    // 2. 5-bit register-staged GEMM (W4T2: 52 x 13 = 676 blocks on 68 SMs = 99.4% wave fill!)
    const int nb = hidden_size / 128; // 52
    const int total_k_tiles = size_k >> 4; // 2080 (k_chunks = 520 = 40 * 13)
    int max_ks_ws = (int) (REG_M16_WS_FLOATS / ((size_t) size_m * hidden_size));
    int ksplit = pick_ksplit_ov(nb, total_k_tiles, num_sms, (75 * num_sms) / 10, max_ks_ws, 16);
    const size_t fp32_bytes = (size_t) ksplit * size_m * hidden_size * sizeof(float);
    const bool p_fp16 = should_use_fp16_partials(fp32_bytes);
    void* partials = get_reg_m16_ws_bytes(device, p_fp16 ? (fp32_bytes >> 1) : fp32_bytes);
    TORCH_CHECK(partials != nullptr, "glimmer_dflash2_fc_5tap_rmsnorm: DevCtx workspace overflow");

    dim3 grid(nb, ksplit);
    if (p_fp16)
        reg_m16_gemm_overfit_kernel<5, 4, 2, 2, false, true><<<grid, 128, 0, stream>>>(
            (const half*) fc_xh_scratch.data_ptr(), (const uint32_t*) fc_trellis.data_ptr(),
            partials, size_m, size_k, hidden_size, ksplit);
    else
        reg_m16_gemm_overfit_kernel<5, 4, 2, 2, false, false><<<grid, 128, 0, stream>>>(
            (const half*) fc_xh_scratch.data_ptr(), (const uint32_t*) fc_trellis.data_ptr(),
            partials, size_m, size_k, hidden_size, ksplit);

    // 3. Fused reduce + Hadamard-128 + svh + hidden_norm -> out_hidden [1, M, 6656] FP16!
    if (norm_weight.dtype() == at::kBFloat16)
    {
        if (p_fp16)
            reg_m16_reduce_had_out_rmsnorm_kernel<__nv_bfloat16, true><<<size_m, 512, 0, stream>>>(
                partials, (const half*) fc_svh.data_ptr(), (const __nv_bfloat16*) norm_weight.data_ptr(),
                (half*) out_hidden.data_ptr(), size_m, hidden_size, ksplit, norm_eps);
        else
            reg_m16_reduce_had_out_rmsnorm_kernel<__nv_bfloat16, false><<<size_m, 512, 0, stream>>>(
                partials, (const half*) fc_svh.data_ptr(), (const __nv_bfloat16*) norm_weight.data_ptr(),
                (half*) out_hidden.data_ptr(), size_m, hidden_size, ksplit, norm_eps);
    }
    else
    {
        if (p_fp16)
            reg_m16_reduce_had_out_rmsnorm_kernel<half, true><<<size_m, 512, 0, stream>>>(
                partials, (const half*) fc_svh.data_ptr(), (const half*) norm_weight.data_ptr(),
                (half*) out_hidden.data_ptr(), size_m, hidden_size, ksplit, norm_eps);
        else
            reg_m16_reduce_had_out_rmsnorm_kernel<half, false><<<size_m, 512, 0, stream>>>(
                partials, (const half*) fc_svh.data_ptr(), (const half*) norm_weight.data_ptr(),
                (half*) out_hidden.data_ptr(), size_m, hidden_size, ksplit, norm_eps);
    }
    cuda_check(cudaPeekAtLastError());
}

void glimmer_lm_head_6bit_softcap
(
    const at::Tensor& x_norm,
    const at::Tensor& trellis,
    const at::Tensor& suh,
    const at::Tensor& svh,
    at::Tensor& x_had,
    at::Tensor& logits_out,
    float pre_scale,
    float softcap
)
{
    const c10::cuda::CUDAGuard guard(x_norm.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int size_m = (int) (x_norm.numel() / x_norm.size(-1));
    const int size_k = (int) x_norm.size(-1);
    const int size_n = (int) trellis.size(1) * 16;
    TORCH_CHECK(size_m >= 1 && size_m <= 16 && trellis.size(2) == 96, "glimmer_lm_head_6bit_softcap: expects 6-bit trellis and M<=16");

    int in_warps = size_m * (size_k >> 7);
    reg_m16_ov_had_in_kernel<<<(in_warps + 7) / 8, 256, 0, stream>>>(
        (const half*) x_norm.data_ptr(), (half*) x_had.data_ptr(), (const half*) suh.data_ptr(), size_m, size_k);

    const int nb128 = size_n >> 7;
    const bool fp32 = (logits_out.dtype() == at::kFloat);
    const bool do_cap = (softcap > 0.0f);
    const float inv_cap_scaled = do_cap ? (pre_scale / softcap) : 0.0f;

    if (fp32) {
        if (do_cap) reg_m16_gemm_6bit_glimmer_softcap_kernel<true, true><<<nb128, 128, 0, stream>>>((const half*) x_had.data_ptr(), (const uint32_t*) trellis.data_ptr(), logits_out.data_ptr(), (const half*) svh.data_ptr(), size_m, size_k, size_n, pre_scale, softcap, inv_cap_scaled);
        else        reg_m16_gemm_6bit_glimmer_softcap_kernel<true, false><<<nb128, 128, 0, stream>>>((const half*) x_had.data_ptr(), (const uint32_t*) trellis.data_ptr(), logits_out.data_ptr(), (const half*) svh.data_ptr(), size_m, size_k, size_n, pre_scale, 0.0f, 0.0f);
    } else {
        if (do_cap) reg_m16_gemm_6bit_glimmer_softcap_kernel<false, true><<<nb128, 128, 0, stream>>>((const half*) x_had.data_ptr(), (const uint32_t*) trellis.data_ptr(), logits_out.data_ptr(), (const half*) svh.data_ptr(), size_m, size_k, size_n, pre_scale, softcap, inv_cap_scaled);
        else        reg_m16_gemm_6bit_glimmer_softcap_kernel<false, false><<<nb128, 128, 0, stream>>>((const half*) x_had.data_ptr(), (const uint32_t*) trellis.data_ptr(), logits_out.data_ptr(), (const half*) svh.data_ptr(), size_m, size_k, size_n, pre_scale, 0.0f, 0.0f);
    }
    cuda_check(cudaPeekAtLastError());
}

void glimmer_lm_head_6bit_draft_topk16
(
    const at::Tensor& x_norm,
    const at::Tensor& trellis,
    const at::Tensor& suh,
    const at::Tensor& svh,
    at::Tensor& x_had,
    at::Tensor& out_unary,
    at::Tensor& out_cands,
    int64_t vocab_size,
    float scale,
    float softcap
)
{
    const c10::cuda::CUDAGuard guard(x_norm.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int size_m = (int) (x_norm.numel() / x_norm.size(-1));
    const int size_k = (int) x_norm.size(-1);
    const int size_n = (int) trellis.size(1) * 16;
    const int device = x_norm.device().index();
    const int num_sms = DevCtx::instance().get_num_sms(device);
    const int nb128 = size_n >> 7;
    const int grid_ctas = MIN(MIN(nb128, 2 * num_sms), 136); // 136 persistent CTAs on RTX 3080 (safe upper cap)!

    TORCH_CHECK(size_m >= 1 && size_m <= 16 && trellis.size(2) == 96, "glimmer_lm_head_6bit_draft_topk16: expects 6-bit trellis and M<=16");

    int in_warps = size_m * (size_k >> 7);
    reg_m16_ov_had_in_kernel<<<(in_warps + 7) / 8, 256, 0, stream>>>(
        (const half*) x_norm.data_ptr(), (half*) x_had.data_ptr(), (const half*) suh.data_ptr(), size_m, size_k);

    const int total_cands = grid_ctas * 16; // <= 2176
    const size_t part_elems = (size_t) size_m * total_cands;
    float* part_v = (float*) get_reg_m16_ws_bytes(device, part_elems * (sizeof(float) + sizeof(int32_t)));
    TORCH_CHECK(part_v != nullptr, "glimmer_lm_head_6bit_draft_topk16: DevCtx workspace overflow");
    int32_t* part_i = (int32_t*) (part_v + part_elems);

    reg_m16_gemm_6bit_glimmer_topk_persistent_kernel<16, false><<<grid_ctas, 128, 0, stream>>>(
        (const half*) x_had.data_ptr(), (const uint32_t*) trellis.data_ptr(), (const half*) svh.data_ptr(),
        part_v, part_i, size_m, size_k, size_n, (int) vocab_size, 1.0f, 0.0f, 0.0f, 1.0f, 0ULL);

    glimmer_topk16_merge_kernel<<<size_m, 256, 0, stream>>>(
        part_v, part_i, (float*) out_unary.data_ptr(), (int64_t*) out_cands.data_ptr(),
        total_cands, scale, softcap);
    cuda_check(cudaPeekAtLastError());
}

void glimmer_lm_head_6bit_verify_sample
(
    const at::Tensor& x_norm,
    const at::Tensor& trellis,
    const at::Tensor& suh,
    const at::Tensor& svh,
    at::Tensor& x_had,
    at::Tensor& out_ids,
    int64_t vocab_size,
    float pre_scale,
    float softcap,
    float temperature,
    int top_k,
    float top_p,
    float min_p,
    uint64_t rng_seed
)
{
    const c10::cuda::CUDAGuard guard(x_norm.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int size_m = (int) (x_norm.numel() / x_norm.size(-1));
    const int size_k = (int) x_norm.size(-1);
    const int size_n = (int) trellis.size(1) * 16;
    const int device = x_norm.device().index();
    const int num_sms = DevCtx::instance().get_num_sms(device);
    const int nb128 = size_n >> 7;
    const int grid_ctas = MIN(MIN(nb128, 2 * num_sms), 136); // <= 136 CTAs so 136*64=8704 <= 256*40!

    TORCH_CHECK(size_m >= 1 && size_m <= 16 && trellis.size(2) == 96, "glimmer_lm_head_6bit_verify_sample: expects 6-bit trellis and M<=16");

    int in_warps = size_m * (size_k >> 7);
    reg_m16_ov_had_in_kernel<<<(in_warps + 7) / 8, 256, 0, stream>>>(
        (const half*) x_norm.data_ptr(), (half*) x_had.data_ptr(), (const half*) suh.data_ptr(), size_m, size_k);

    const bool greedy = (temperature <= 1e-6f || top_k == 1);
    const bool pure_gumbel = (!greedy && top_k <= 0 && top_p >= 1.0f && min_p <= 0.0f);

    if (greedy || pure_gumbel)
    {
        const size_t part_elems = (size_t) size_m * grid_ctas;
        float* part_v = (float*) get_reg_m16_ws_bytes(device, part_elems * (sizeof(float) + sizeof(int32_t)));
        TORCH_CHECK(part_v != nullptr, "glimmer_lm_head_6bit_verify_sample: DevCtx workspace overflow");
        int32_t* part_i = (int32_t*) (part_v + part_elems);
        const float inv_cap_scaled = (softcap > 0.0f) ? (pre_scale / softcap) : 0.0f;
        const float inv_t = greedy ? 1.0f : (1.0f / temperature);

        if (pure_gumbel)
            reg_m16_gemm_6bit_glimmer_topk_persistent_kernel<1, true><<<grid_ctas, 128, 0, stream>>>(
                (const half*) x_had.data_ptr(), (const uint32_t*) trellis.data_ptr(), (const half*) svh.data_ptr(),
                part_v, part_i, size_m, size_k, size_n, (int) vocab_size, pre_scale, inv_cap_scaled, softcap, inv_t, rng_seed);
        else
            reg_m16_gemm_6bit_glimmer_topk_persistent_kernel<1, false><<<grid_ctas, 128, 0, stream>>>(
                (const half*) x_had.data_ptr(), (const uint32_t*) trellis.data_ptr(), (const half*) svh.data_ptr(),
                part_v, part_i, size_m, size_k, size_n, (int) vocab_size, pre_scale, 0.0f, 0.0f, 1.0f, 0ULL);

        glimmer_verify_merge_sample_kernel<1><<<size_m, 256, 0, stream>>>(
            part_v, part_i, (int64_t*) out_ids.data_ptr(), grid_ctas,
            pre_scale, softcap, temperature, 1, 1.0f, 0.0f, rng_seed);
    }
    else
    {
        TORCH_CHECK(top_k >= 2 && top_k <= 64, "glimmer_lm_head_6bit_verify_sample: fused Top-K verify supports top_k in [2..64]");
        const int total_cands = grid_ctas * 64; // <= 8704
        const size_t part_elems = (size_t) size_m * total_cands;
        float* part_v = (float*) get_reg_m16_ws_bytes(device, part_elems * (sizeof(float) + sizeof(int32_t)));
        TORCH_CHECK(part_v != nullptr, "glimmer_lm_head_6bit_verify_sample: DevCtx workspace overflow");
        int32_t* part_i = (int32_t*) (part_v + part_elems);

        reg_m16_gemm_6bit_glimmer_topk_persistent_kernel<64, false><<<grid_ctas, 128, 0, stream>>>(
            (const half*) x_had.data_ptr(), (const uint32_t*) trellis.data_ptr(), (const half*) svh.data_ptr(),
            part_v, part_i, size_m, size_k, size_n, (int) vocab_size, pre_scale, 0.0f, 0.0f, 1.0f, 0ULL);

        glimmer_verify_merge_sample_kernel<64><<<size_m, 256, 0, stream>>>(
            part_v, part_i, (int64_t*) out_ids.data_ptr(), total_cands,
            pre_scale, softcap, temperature, top_k, top_p, min_p, rng_seed);
    }
    cuda_check(cudaPeekAtLastError());
}

#endif
