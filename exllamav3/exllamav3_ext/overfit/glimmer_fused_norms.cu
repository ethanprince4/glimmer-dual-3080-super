#if !defined(USE_ROCM)

#include "glimmer_fused_norms.cuh"
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <ATen/cuda/CUDAContext.h>
#include <cmath>
#include "../util.h"
#include "../util.cuh"
#include "../quant/exl3_devctx.cuh"

using bfloat16 = __nv_bfloat16;
using bfloat162 = __nv_bfloat162;

namespace {

// =================================================================================================
// Shared device helpers (128-bit load/store & warp/block reductions)
// =================================================================================================

__device__ __forceinline__ float clamp_f16(float v)
{
    return fminf(fmaxf(v, -65504.0f), 65504.0f);
}

template <typename T> __device__ __forceinline__ float to_f(T v) { return (float) v; }
template <> __device__ __forceinline__ float to_f(half v) { return __half2float(v); }
template <> __device__ __forceinline__ float to_f(bfloat16 v) { return __bfloat162float(v); }

__device__ __forceinline__ void load8_half(const half* __restrict__ ptr, float (&out)[8], bool do_clamp)
{
    int4 raw = *reinterpret_cast<const int4*>(ptr);
    const half2* h2 = reinterpret_cast<const half2*>(&raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        float2 f = __half22float2(h2[i]);
        if (do_clamp)
        {
            f.x = clamp_f16(f.x);
            f.y = clamp_f16(f.y);
        }
        out[2 * i + 0] = f.x;
        out[2 * i + 1] = f.y;
    }
}

__device__ __forceinline__ void load8_bf16(const bfloat16* __restrict__ ptr, float (&out)[8])
{
    int4 raw = *reinterpret_cast<const int4*>(ptr);
    const bfloat162* b2 = reinterpret_cast<const bfloat162*>(&raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        float2 f = __bfloat1622float2(b2[i]);
        out[2 * i + 0] = f.x;
        out[2 * i + 1] = f.y;
    }
}

__device__ __forceinline__ void load8_float(const float* __restrict__ ptr, float (&out)[8])
{
    float4 a = *reinterpret_cast<const float4*>(ptr);
    float4 b = *reinterpret_cast<const float4*>(ptr + 4);
    out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
    out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
}

__device__ __forceinline__ void store8_half(half* __restrict__ ptr, const float (&in)[8], bool do_clamp)
{
    int4 raw;
    half2* h2 = reinterpret_cast<half2*>(&raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        float a = do_clamp ? clamp_f16(in[2 * i + 0]) : in[2 * i + 0];
        float b = do_clamp ? clamp_f16(in[2 * i + 1]) : in[2 * i + 1];
        h2[i] = __floats2half2_rn(a, b);
    }
    *reinterpret_cast<int4*>(ptr) = raw;
}

__device__ __forceinline__ void store8_float(float* __restrict__ ptr, const float (&in)[8])
{
    float4 a = make_float4(in[0], in[1], in[2], in[3]);
    float4 b = make_float4(in[4], in[5], in[6], in[7]);
    *reinterpret_cast<float4*>(ptr) = a;
    *reinterpret_cast<float4*>(ptr + 4) = b;
}

template <typename TW>
__device__ __forceinline__ void load8_weight(const TW* __restrict__ ptr, float (&w)[8], float bias)
{
    if constexpr (std::is_same_v<TW, bfloat16>)
        load8_bf16(ptr, w);
    else
        load8_half(ptr, w, false);
    if (bias != 0.0f)
    {
        #pragma unroll
        for (int i = 0; i < 8; ++i) w[i] += bias;
    }
}

__device__ __forceinline__ float warp_reduce_sum(float v)
{
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}

// Block reduction for up to 32 warps (e.g., 26 warps = 832 threads for dim=6656)
template <int NUM_WARPS>
__device__ __forceinline__ float block_reduce_sum(float v, float* __restrict__ s_warp)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) s_warp[warp] = v;
    __syncthreads();
    float out = (lane < NUM_WARPS) ? s_warp[lane] : 0.0f;
    out = warp_reduce_sum(out);
    // Broadcast warp-0 result across block via s_warp[0] if needed, or every warp computes the exact same sum!
    // Every warp has lanes 0..NUM_WARPS-1 reading s_warp[lane], so ALL warps get the identical exact sum!
    return out;
}

// =================================================================================================
// 1. Muse-Glimmer-1.5 Sandwich Post-Norm + Residual Add + Optional Tap Export + Pre-Norm
//
//    Overfit specialization for hidden_size = 6656:
//      832 threads = 26 warps * 32 lanes * 8 elements = 6656 (100% exact fit, ZERO boundary checks!)
//      Single register-resident pass:
//        - Loads y[row] once (128-bit int4 for fp16, 2x float4 for fp32)
//        - Post-norm RMS reduction in registers
//        - Loads w_post[8] + x[row][8], computes x += y * (w_post + bias_post) * rmf_post
//        - Stores updated x[row][8] (fp32)
//        - Optionally stores clamped FP16 tap_out[row][8] (eliminates 5x clamp+cast launches!)
//        - If w_pre != nullptr: pre-norm RMS reduction on updated x in registers -> loads w_pre[8]
//          -> stores y_next[row][8] (fp16)
//      Eliminates 104 RMSNorm launches + 10 tap-clamp launches + 44.3 MB FP32 residual re-reads!
// =================================================================================================

template <typename TY, typename TW, bool HAS_PRE, bool HAS_TAP>
__global__ __launch_bounds__(832, 1)
void glimmer_sandwich_6656_kernel
(
    const TY* __restrict__ y,
    float* __restrict__ x_resid,
    const TW* __restrict__ w_post,
    const TW* __restrict__ w_pre,
    half* __restrict__ y_next,
    half* __restrict__ tap_out,
    const float eps_post,
    const float bias_post,
    const float eps_pre,
    const float bias_pre
)
{
    constexpr int DIM = 6656;
    constexpr int NUM_WARPS = 26;
    __shared__ float s_warp[32];

    const int row = blockIdx.x;
    const int col8 = threadIdx.x * 8;
    const int64_t off = (int64_t) row * DIM + col8;

    // Step 1: Load y and compute post-norm RMS
    float yv[8];
    if constexpr (std::is_same_v<TY, half>)
        load8_half(y + off, yv, true);
    else
        load8_float(y + off, yv);

    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sq = fmaf(yv[i], yv[i], sq);
    float sum_post = block_reduce_sum<NUM_WARPS>(sq, s_warp);
    const float rmf_post = rsqrtf(sum_post * (1.0f / (float) DIM) + eps_post);

    // Step 2: Apply post-norm weight + accumulate into FP32 residual x
    float wp[8], xv[8];
    load8_weight<TW>(w_post + col8, wp, bias_post);
    load8_float(x_resid + off, xv);

    float sq_pre = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        float updated = fmaf(yv[i] * wp[i], rmf_post, xv[i]);
        xv[i] = updated;
        if constexpr (HAS_PRE)
            sq_pre = fmaf(updated, updated, sq_pre);
    }

    // Store updated FP32 residual
    store8_float(x_resid + off, xv);

    // Optional DFlash-2 tap export (clamped FP16) directly from registers
    if constexpr (HAS_TAP)
    {
        store8_half(tap_out + off, xv, true);
    }

    // Step 3: Optional fused pre-norm -> FP16 y_next
    if constexpr (HAS_PRE)
    {
        __syncthreads(); // ensure s_warp is free before second block reduction
        float sum_pre = block_reduce_sum<NUM_WARPS>(sq_pre, s_warp);
        const float rmf_pre = rsqrtf(sum_pre * (1.0f / (float) DIM) + eps_pre);

        float wn[8], outv[8];
        load8_weight<TW>(w_pre + col8, wn, bias_pre);
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            outv[i] = xv[i] * wn[i] * rmf_pre;
        store8_half(y_next + off, outv, false);
    }
}

// Generic fallback for any dim % 4 == 0 (up to arbitrary dim)
template <typename TY, typename TW, bool HAS_PRE, bool HAS_TAP>
__global__ __launch_bounds__(1024, 1)
void glimmer_sandwich_generic_kernel
(
    const TY* __restrict__ y,
    float* __restrict__ x_resid,
    const TW* __restrict__ w_post,
    const TW* __restrict__ w_pre,
    half* __restrict__ y_next,
    half* __restrict__ tap_out,
    const int dim,
    const float eps_post,
    const float bias_post,
    const float eps_pre,
    const float bias_pre
)
{
    __shared__ float s_warp[32];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t row_off = (int64_t) row * dim;

    float sq_post = 0.0f;
    for (int c = tid; c < dim; c += 1024)
    {
        float v = to_f(y[row_off + c]);
        if constexpr (std::is_same_v<TY, half>) v = clamp_f16(v);
        sq_post = fmaf(v, v, sq_post);
    }
    float sum_post = block_reduce_sum<32>(sq_post, s_warp);
    const float rmf_post = rsqrtf(sum_post / (float) dim + eps_post);

    float sq_pre = 0.0f;
    for (int c = tid; c < dim; c += 1024)
    {
        float v = to_f(y[row_off + c]);
        if constexpr (std::is_same_v<TY, half>) v = clamp_f16(v);
        float wp = to_f(w_post[c]) + bias_post;
        float updated = fmaf(v * wp, rmf_post, x_resid[row_off + c]);
        x_resid[row_off + c] = updated;
        if constexpr (HAS_TAP)
            tap_out[row_off + c] = __float2half_rn(clamp_f16(updated));
        if constexpr (HAS_PRE)
            sq_pre = fmaf(updated, updated, sq_pre);
    }

    if constexpr (HAS_PRE)
    {
        __syncthreads();
        float sum_pre = block_reduce_sum<32>(sq_pre, s_warp);
        const float rmf_pre = rsqrtf(sum_pre / (float) dim + eps_pre);
        for (int c = tid; c < dim; c += 1024)
        {
            float wn = to_f(w_pre[c]) + bias_pre;
            y_next[row_off + c] = __float2half_rn(x_resid[row_off + c] * wn * rmf_pre);
        }
    }
}

// =================================================================================================
// 2. Vectorized 128-bit DFlash-2 DynConv Prepare (taps = 2, group_size = 16, hidden % 8 == 0)
//    For Aktor-Assistant (hidden = 6656, seqlen = 16):
//      832 thread-groups of 8 channels -> 4 CTAs/row * 16 rows = 64 CTAs on 68 SMs (94% fill!)
//      Zero integer division (g = idx8 >> 1), 100% 128-bit int4 loads/stores!
// =================================================================================================

template <typename TB>
__global__ __launch_bounds__(256, 4)
void glimmer_dflash2_dynconv_prepare_vec_kernel
(
    const half* __restrict__ x,
    const half* __restrict__ dyn,
    const TB* __restrict__ base,
    half* __restrict__ out,
    const int seqlen,
    const int hidden,
    const int64_t ds_b,
    const int64_t ds_t,
    const int64_t ds_k,
    const int64_t ds_g
)
{
    const int idx8 = blockIdx.x * 256 + threadIdx.x;
    const int c8 = idx8 * 8;
    if (c8 >= hidden) return;
    const int t = blockIdx.y;
    const int b = blockIdx.z;
    const int g = idx8 >> 1; // exact c / 16 since each thread owns 8 contiguous channels

    const half* dyn_bt = dyn + b * ds_b + t * ds_t + g * ds_g;
    const int64_t row_off = ((int64_t) b * seqlen + t) * hidden + c8;

    float d0 = __half2float(dyn_bt[0]);
    float b0[8], x0[8], acc[8];
    load8_weight<TB>(base + c8, b0, d0);
    load8_half(x + row_off, x0, false);

    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = b0[i] * x0[i];

    if (t >= 1)
    {
        float d1 = __half2float(dyn_bt[ds_k]);
        float b1[8], x1[8];
        load8_weight<TB>(base + hidden + c8, b1, d1);
        load8_half(x + row_off - hidden, x1, false);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(b1[i], x1[i], acc[i]);
    }

    store8_half(out + row_off, acc, false);
}

// =================================================================================================
// 3. Fused DFlash-2 DynConv Finish + FP32 Residual Add + Optional Next RMSNorm
//    Overfitted for Aktor-Assistant hidden = 6656 (832 threads = 26 warps, 8 elems/thread,
//    taps = 2, group_size = 16). Eliminates 10 RMSNorm launches + 8.5 MB FP32 round-trip/step!
// =================================================================================================

template <typename TY, typename TB, typename TW, bool HAS_NORM>
__global__ __launch_bounds__(832, 1)
void glimmer_dflash2_finish_rmsnorm_6656_kernel
(
    const TY* __restrict__ y,
    const half* __restrict__ dyn,
    const TB* __restrict__ base,
    float* __restrict__ x_resid,
    const TW* __restrict__ w_next,
    half* __restrict__ y_next,
    const int seqlen,
    const int64_t ds_b,
    const int64_t ds_t,
    const int64_t ds_k,
    const int64_t ds_g,
    const float eps_next,
    const float bias_next
)
{
    constexpr int DIM = 6656;
    constexpr int NUM_WARPS = 26;
    __shared__ float s_warp[32];

    const int row = blockIdx.x;
    const int b = row / seqlen;
    const int t = row - b * seqlen;
    const int idx8 = threadIdx.x;
    const int c8 = idx8 * 8;
    const int g = idx8 >> 1; // c / 16

    const int64_t off = (int64_t) row * DIM + c8;
    const half* dyn_bt = dyn + b * ds_b + t * ds_t + g * ds_g;

    float d0 = __half2float(dyn_bt[0]);
    float b0[8], y0[8], xv[8];
    load8_weight<TB>(base + c8, b0, d0);
    if constexpr (std::is_same_v<TY, half>)
        load8_half(y + off, y0, false);
    else
        load8_float(y + off, y0);
    load8_float(x_resid + off, xv);

    #pragma unroll
    for (int i = 0; i < 8; ++i) xv[i] = fmaf(b0[i], y0[i], xv[i]);

    if (t >= 1)
    {
        float d1 = __half2float(dyn_bt[ds_k]);
        float b1[8], y1[8];
        load8_weight<TB>(base + DIM + c8, b1, d1);
        if constexpr (std::is_same_v<TY, half>)
            load8_half(y + off - DIM, y1, false);
        else
            load8_float(y + off - DIM, y1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) xv[i] = fmaf(b1[i], y1[i], xv[i]);
    }

    store8_float(x_resid + off, xv);

    if constexpr (HAS_NORM)
    {
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) sq = fmaf(xv[i], xv[i], sq);
        float sum = block_reduce_sum<NUM_WARPS>(sq, s_warp);
        const float rmf = rsqrtf(sum * (1.0f / (float) DIM) + eps_next);

        float wn[8], outv[8];
        load8_weight<TW>(w_next + c8, wn, bias_next);
        #pragma unroll
        for (int i = 0; i < 8; ++i) outv[i] = xv[i] * wn[i] * rmf;
        store8_half(y_next + off, outv, false);
    }
}

// =================================================================================================
// 4. Glimmer-1.5 SWA-2048 Fused Unweighted QK-Norm + NeoX RoPE + Direct K/V Cache Write
//
//    Zero SMEM! 1 warp (32 lanes) per head, 4 warps/CTA = 128 threads/CTA:
//      Lane l holds elements [l, l+32, l+64, l+96] of head_dim=128:
//        - Pair A: (l,    l+64) -> inv_freq[l]
//        - Pair B: (l+32, l+96) -> inv_freq[l+32]
//      Total warps per token = n_q + 2*n_kv = 32 + 2 + 2 = 36 warps (Q: 0..31, K: 32..33, V: 34..35)
//      For q_len = 16: 576 warps = 144 CTAs across 68 SMs (~2.1 waves, ~4 us total!).
//      Eliminates ALL 39 Triton k_update launches!
// =================================================================================================

__global__ __launch_bounds__(128, 4)
void glimmer_rope_qknorm_swa_write_kernel
(
    half* __restrict__ q,                     // [bsz, q_len, n_q, 128]
    half* __restrict__ k,                     // [bsz, q_len, n_kv, 128]
    const half* __restrict__ v,               // [bsz, q_len, n_kv, 128]
    half* __restrict__ k_cache,               // paged or ring
    half* __restrict__ v_cache,               // paged or ring
    const float* __restrict__ inv_freq,       // [64]
    const int32_t* __restrict__ cache_seqlens,// [bsz]
    const int32_t* __restrict__ block_table,  // [bsz, max_pages] or nullptr
    const int32_t* __restrict__ positions,    // [bsz] or nullptr
    const int32_t* __restrict__ position_ids, // [bsz, q_len] or nullptr
    const int bsz,
    const int q_len,
    const int n_q,
    const int n_kv,
    const int position,
    const int page_size,
    const int max_pages,
    const int kv_ring_stride_tok,             // tokens per batch slot if block_table == nullptr
    const float norm_eps,
    const float attn_factor
)
{
    const int heads_total = n_q + 2 * n_kv;
    const int warp_global = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total_warps = bsz * q_len * heads_total;
    if (warp_global >= total_warps) return;

    const int h_idx = warp_global % heads_total;
    const int bt = warp_global / heads_total;
    const int b = bt / q_len;
    const int qt = bt - b * q_len;

    // V copy warp (no norm, no RoPE — direct write into v_cache)
    if (h_idx >= n_q + n_kv)
    {
        const int kvh = h_idx - n_q - n_kv;
        const int cache_pos = cache_seqlens[b] + qt;
        int64_t phys_tok;
        if (block_table != nullptr)
        {
            const int pg = block_table[b * max_pages + (cache_pos / page_size)];
            phys_tok = (int64_t) pg * page_size + (cache_pos % page_size);
        }
        else
        {
            phys_tok = (int64_t) b * kv_ring_stride_tok + cache_pos;
        }
        const half* v_src = v + ((int64_t) bt * n_kv + kvh) * 128;
        half* v_dst = v_cache + (phys_tok * n_kv + kvh) * 128;
        // 32 lanes * half2 * 2 = 128 halfs = 256 bytes coalesced!
        const half2* vs2 = reinterpret_cast<const half2*>(v_src);
        half2* vd2 = reinterpret_cast<half2*>(v_dst);
        vd2[lane]      = vs2[lane];
        vd2[lane + 32] = vs2[lane + 32];
        return;
    }

    // Q or K warp: unweighted RMSNorm + NeoX RoPE (+ K cache write)
    const bool is_q = (h_idx < n_q);
    const int head_local = is_q ? h_idx : (h_idx - n_q);
    half* ptr = is_q
        ? (q + ((int64_t) bt * n_q + head_local) * 128)
        : (k + ((int64_t) bt * n_kv + head_local) * 128);

    float v0 = __half2float(ptr[lane]);
    float v1 = __half2float(ptr[lane + 32]);
    float v2 = __half2float(ptr[lane + 64]);
    float v3 = __half2float(ptr[lane + 96]);

    // Unweighted RMSNorm (exact fp16 intermediate round matching rope.cu)
    float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    float sum = warp_reduce_sum(sq);
    float rmf = rsqrtf(sum * (1.0f / 128.0f) + norm_eps);
    v0 = __half2float(__float2half_rn(v0 * rmf));
    v1 = __half2float(__float2half_rn(v1 * rmf));
    v2 = __half2float(__float2half_rn(v2 * rmf));
    v3 = __half2float(__float2half_rn(v3 * rmf));

    // Position for RoPE
    int pos = qt + position;
    if (positions != nullptr)
        pos = qt + positions[b];
    else if (position_ids != nullptr)
        pos = position_ids[bt];
    float pf = __int2float_rn(pos);

    float s0, c0, s1, c1;
    sincos_accurate(inv_freq[lane] * pf, &s0, &c0);
    sincos_accurate(inv_freq[lane + 32] * pf, &s1, &c1);
    s0 *= attn_factor; c0 *= attn_factor;
    s1 *= attn_factor; c1 *= attn_factor;

    half o0 = __float2half_rn(v0 * c0 - v2 * s0);
    half o2 = __float2half_rn(v2 * c0 + v0 * s0);
    half o1 = __float2half_rn(v1 * c1 - v3 * s1);
    half o3 = __float2half_rn(v3 * c1 + v1 * s1);

    ptr[lane]      = o0;
    ptr[lane + 32] = o1;
    ptr[lane + 64] = o2;
    ptr[lane + 96] = o3;

    if (!is_q)
    {
        const int cache_pos = cache_seqlens[b] + qt;
        int64_t phys_tok;
        if (block_table != nullptr)
        {
            const int pg = block_table[b * max_pages + (cache_pos / page_size)];
            phys_tok = (int64_t) pg * page_size + (cache_pos % page_size);
        }
        else
        {
            phys_tok = (int64_t) b * kv_ring_stride_tok + cache_pos;
        }
        half* k_dst = k_cache + (phys_tok * n_kv + head_local) * 128;
        k_dst[lane]      = o0;
        k_dst[lane + 32] = o1;
        k_dst[lane + 64] = o2;
        k_dst[lane + 96] = o3;
    }
}

// =================================================================================================
// 5. Glimmer-1.5 Global NoPE Single-Launch Unweighted Q + K RMSNorm (head_dim = 128)
//    1 warp per head, 4 warps/CTA, zero SMEM, zero dummy weights (-13 launches/step!)
// =================================================================================================

__global__ __launch_bounds__(128, 4)
void glimmer_nope_qknorm_kernel
(
    half* __restrict__ q,
    half* __restrict__ k,
    const int n_tok,
    const int n_q,
    const int n_kv,
    const float norm_eps
)
{
    const int heads_total = n_q + n_kv;
    const int warp_global = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (warp_global >= n_tok * heads_total) return;

    const int h_idx = warp_global % heads_total;
    const int bt = warp_global / heads_total;
    half2* ptr2 = (h_idx < n_q)
        ? reinterpret_cast<half2*>(q + ((int64_t) bt * n_q + h_idx) * 128)
        : reinterpret_cast<half2*>(k + ((int64_t) bt * n_kv + (h_idx - n_q)) * 128);

    float2 a = __half22float2(ptr2[lane]);
    float2 b = __half22float2(ptr2[lane + 32]);
    float sq = a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y;
    float sum = warp_reduce_sum(sq);
    float rmf = rsqrtf(sum * (1.0f / 128.0f) + norm_eps);

    ptr2[lane]      = __floats2half2_rn(a.x * rmf, a.y * rmf);
    ptr2[lane + 32] = __floats2half2_rn(b.x * rmf, b.y * rmf);
}

// =================================================================================================
// 6. Aktor-Assistant Single-Launch All-5-Layer Weighted K-Norm + NeoX RoPE + SWA Ring Write
//    Reads 10-matrix K=6 mgemm output kv_all [10, seqlen, 8, 128] fp16:
//      slot 2*L   = K of layer L
//      slot 2*L+1 = V of layer L
//    Writes directly into all 5 layers' k_state / v_state rings at ring_write_pos[0] + t!
// =================================================================================================

template <typename TW>
__global__ __launch_bounds__(128, 4)
void glimmer_dflash2_kv_rope_ring_write_all5_kernel
(
    const half* __restrict__ kv_all,          // [10, seqlen, 8, 128]
    const int64_t* __restrict__ k_norm_ptrs,  // [5] -> TW[128]
    const int64_t* __restrict__ k_ring_ptrs,  // [5] -> half[ring_size, 8, 128]
    const int64_t* __restrict__ v_ring_ptrs,  // [5] -> half[ring_size, 8, 128]
    const float* __restrict__ inv_freq,       // [64]
    const int32_t* __restrict__ cache_seqlens,// [1] RoPE start pos
    const int32_t* __restrict__ ring_write_pos,// [1] ring offset start
    const int seqlen,
    const float norm_eps,
    const float norm_bias,
    const float attn_factor
)
{
    constexpr int NUM_LAYERS = 5;
    constexpr int N_KV = 8;
    // 2 warps per (layer, t, kvh): parity 0 = K (norm + rope + write), parity 1 = V (write)
    const int warp_global = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total_warps = NUM_LAYERS * seqlen * N_KV * 2;
    if (warp_global >= total_warps) return;

    const int is_v = warp_global & 1;
    const int rem0 = warp_global >> 1;
    const int kvh  = rem0 & 7;
    const int rem1 = rem0 >> 3;
    const int t    = rem1 % seqlen;
    const int L    = rem1 / seqlen;

    const int ring_pos = ring_write_pos[0] + t;
    const int64_t slot_stride = (int64_t) seqlen * N_KV * 128;

    if (is_v)
    {
        const half* v_src = kv_all + (2 * L + 1) * slot_stride + ((int64_t) t * N_KV + kvh) * 128;
        half* v_dst = reinterpret_cast<half*>((uintptr_t) v_ring_ptrs[L]) + ((int64_t) ring_pos * N_KV + kvh) * 128;
        const half2* vs2 = reinterpret_cast<const half2*>(v_src);
        half2* vd2 = reinterpret_cast<half2*>(v_dst);
        vd2[lane]      = vs2[lane];
        vd2[lane + 32] = vs2[lane + 32];
        return;
    }

    const half* k_src = kv_all + (2 * L) * slot_stride + ((int64_t) t * N_KV + kvh) * 128;
    const TW* nw = reinterpret_cast<const TW*>((uintptr_t) k_norm_ptrs[L]);
    half* k_dst = reinterpret_cast<half*>((uintptr_t) k_ring_ptrs[L]) + ((int64_t) ring_pos * N_KV + kvh) * 128;

    float v0 = __half2float(k_src[lane]);
    float v1 = __half2float(k_src[lane + 32]);
    float v2 = __half2float(k_src[lane + 64]);
    float v3 = __half2float(k_src[lane + 96]);

    float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    float sum = warp_reduce_sum(sq);
    float rmf = rsqrtf(sum * (1.0f / 128.0f) + norm_eps);

    if (nw != nullptr)
    {
        v0 = __half2float(__float2half_rn(v0 * rmf * (to_f(nw[lane])      + norm_bias)));
        v1 = __half2float(__float2half_rn(v1 * rmf * (to_f(nw[lane + 32]) + norm_bias)));
        v2 = __half2float(__float2half_rn(v2 * rmf * (to_f(nw[lane + 64]) + norm_bias)));
        v3 = __half2float(__float2half_rn(v3 * rmf * (to_f(nw[lane + 96]) + norm_bias)));
    }
    else
    {
        v0 = __half2float(__float2half_rn(v0 * rmf));
        v1 = __half2float(__float2half_rn(v1 * rmf));
        v2 = __half2float(__float2half_rn(v2 * rmf));
        v3 = __half2float(__float2half_rn(v3 * rmf));
    }

    float pf = __int2float_rn(cache_seqlens[0] + t);
    float s0, c0, s1, c1;
    sincos_accurate(inv_freq[lane] * pf, &s0, &c0);
    sincos_accurate(inv_freq[lane + 32] * pf, &s1, &c1);
    s0 *= attn_factor; c0 *= attn_factor;
    s1 *= attn_factor; c1 *= attn_factor;

    k_dst[lane]      = __float2half_rn(v0 * c0 - v2 * s0);
    k_dst[lane + 64] = __float2half_rn(v2 * c0 + v0 * s0);
    k_dst[lane + 32] = __float2half_rn(v1 * c1 - v3 * s1);
    k_dst[lane + 96] = __float2half_rn(v3 * c1 + v1 * s1);
}

// =================================================================================================
// 7. 128-bit Vectorized PCIe Codebook Gather Tree-16 Selector (rank = 256 -> 1 int4/lane!)
//    Reduces PCIe host-RAM codebook read TLPs by 8x under EXL3_DFLASH2_HOST_CB=1.
// =================================================================================================

template <typename TG, typename TC, int TREE_N>
__global__ __launch_bounds__(256)
void glimmer_dflash2_selector_tree_int4_kernel
(
    const float* __restrict__ unary,
    const int64_t* __restrict__ cands,
    const TG* __restrict__ gate,
    const TC* __restrict__ pred_cb,
    const TC* __restrict__ succ_cb,
    const int64_t* __restrict__ anchor,
    const float inv_temp,
    const bool force_spine,
    const int64_t* __restrict__ hint_tokens,
    const int hint_len,
    const int hint_match_len,
    int64_t* __restrict__ out_ids,
    int32_t* __restrict__ out_parent,
    int32_t* __restrict__ out_depth,
    int32_t* __restrict__ out_tree_meta,
    const int rows,
    const int k,
    const int rank
)
{
    extern __shared__ float smem[];
    float* a_g = smem;               // [rank]
    float* scores = smem + rank;     // [k]

    __shared__ int64_t node_tok[TREE_N];
    __shared__ int32_t node_par[TREE_N];
    __shared__ int32_t node_dep[TREE_N];
    __shared__ uint32_t node_mask[TREE_N];
    __shared__ float node_prob[TREE_N];

    constexpr int FMAX = 512;
    __shared__ float f_prob[FMAX];
    __shared__ int16_t f_par[FMAX];
    __shared__ int16_t f_dep[FMAX];
    __shared__ int64_t f_tok[FMAX];
    __shared__ int f_count;
    __shared__ int spine_best_fc;

    __shared__ int hint_cur;
    __shared__ int hint_depth;
    __shared__ int graft_budget;

    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const bool can_vec8 = ((rank & 7) == 0);

    if (t == 0)
    {
        node_tok[0] = anchor[0];
        node_par[0] = -1;
        node_dep[0] = 0;
        node_mask[0] = 1u;
        node_prob[0] = 1.0f;
        f_count = 0;
        hint_cur = 0;
        hint_depth = 0;
        int gb = 0;
        if (hint_tokens != nullptr && hint_len > 0 && hint_match_len >= 3)
        {
            gb = (hint_match_len >= 6) ? 8 : ((hint_match_len >= 4) ? 5 : 4);
            if (gb > hint_len) gb = hint_len;
            if (gb > rows) gb = rows;
            if (gb > TREE_N - 4) gb = TREE_N - 4;
        }
        graft_budget = gb;
    }
    __syncthreads();

    for (int exp_idx = 0; exp_idx < TREE_N - 1; ++exp_idx)
    {
        const int d = node_dep[exp_idx];
        if (t == 0) spine_best_fc = -1;
        if (d < rows)
        {
            const int64_t pred = node_tok[exp_idx];
            const TC* a_row = pred_cb + pred * rank;
            const TG* g_row = gate + (int64_t) d * rank;

            // Vectorized 128-bit PCIe load of predecessor codebook row:
            // For rank=256: 32 threads (warp 0) load 32 x int4 = 512 bytes in ONE coalesced PCIe burst!
            if (can_vec8 && (((uintptr_t) a_row & 15) == 0))
            {
                const int rank8 = rank >> 3;
                for (int r8 = t; r8 < rank8; r8 += 256)
                {
                    float av[8];
                    if constexpr (std::is_same_v<TC, bfloat16>)
                        load8_bf16(a_row + r8 * 8, av);
                    else
                        load8_half(a_row + r8 * 8, av, false);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j)
                        a_g[r8 * 8 + j] = av[j] * to_f(g_row[r8 * 8 + j]);
                }
            }
            else
            {
                for (int r = t; r < rank; r += 256)
                    a_g[r] = to_f(a_row[r]) * to_f(g_row[r]);
            }
            __syncthreads();

            const int64_t* c_row = cands + (int64_t) d * k;
            const float* u_row = unary + (int64_t) d * k;
            const int rank8 = rank >> 3;
            for (int c = warp; c < k; c += 8)
            {
                const TC* b_row = succ_cb + c_row[c] * rank;
                float dot = 0.0f;
                if (can_vec8 && (((uintptr_t) b_row & 15) == 0))
                {
                    // For rank=256: rank8=32 -> EACH lane executes exactly ONE 128-bit int4 PCIe load!
                    for (int r8 = lane; r8 < rank8; r8 += 32)
                    {
                        float bv[8];
                        if constexpr (std::is_same_v<TC, bfloat16>)
                            load8_bf16(b_row + r8 * 8, bv);
                        else
                            load8_half(b_row + r8 * 8, bv, false);
                        const float* ag_p = a_g + r8 * 8;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j)
                            dot = fmaf(ag_p[j], bv[j], dot);
                    }
                }
                else
                {
                    for (int r = lane; r < rank; r += 32)
                        dot = fmaf(a_g[r], to_f(b_row[r]), dot);
                }
                dot = warp_reduce_sum(dot);
                if (lane == 0) scores[c] = u_row[c] + dot;
            }
            __syncthreads();

            if (t == 0)
            {
                int top_c = 0;
                float max_s = scores[0];
                for (int c = 1; c < k; ++c)
                    if (scores[c] > max_s) { max_s = scores[c]; top_c = c; }
                float sum_e = 0.0f;
                for (int c = 0; c < k; ++c)
                {
                    scores[c] = __expf((scores[c] - max_s) * inv_temp);
                    sum_e += scores[c];
                }
                float inv_sum = (sum_e > 0.0f) ? (node_prob[exp_idx] / sum_e) : 0.0f;
                int fc = f_count;
                for (int c = 0; c < k; ++c)
                {
                    if (fc < FMAX)
                    {
                        if (c == top_c) spine_best_fc = fc;
                        f_prob[fc] = scores[c] * inv_sum;
                        f_par[fc] = (int16_t) exp_idx;
                        f_dep[fc] = (int16_t) (d + 1);
                        f_tok[fc] = c_row[c];
                        fc++;
                    }
                }
                f_count = fc;
            }
        }
        __syncthreads();

        if (t == 0)
        {
            const int n_new = exp_idx + 1;
            while (graft_budget > 0 && hint_depth < hint_len && node_dep[hint_cur] < rows)
            {
                int64_t htok = hint_tokens[hint_depth];
                int found = -1;
                for (int j = 1; j < n_new; ++j)
                {
                    if (node_par[j] == hint_cur && node_tok[j] == htok) { found = j; break; }
                }
                if (found >= 0) { hint_cur = found; hint_depth++; }
                else break;
            }

            int rem_hint = (graft_budget > 0 && hint_depth < hint_len && node_dep[hint_cur] < rows)
                ? (hint_len - hint_depth) : 0;
            int max_dep_rem = rows - node_dep[hint_cur];
            if (rem_hint > max_dep_rem) rem_hint = max_dep_rem;
            int rem_graft = (rem_hint < graft_budget) ? rem_hint : graft_budget;
            int slots_left = TREE_N - n_new;

            if (rem_graft > 0 && slots_left <= rem_graft)
            {
                int par = hint_cur;
                int dep = node_dep[par] + 1;
                int64_t htok = hint_tokens[hint_depth];
                node_tok[n_new] = htok;
                node_par[n_new] = par;
                node_dep[n_new] = dep;
                node_mask[n_new] = node_mask[par] | (1u << n_new);
                node_prob[n_new] = 0.0f;
                hint_cur = n_new;
                hint_depth++;
                graft_budget--;
            }
            else
            {
                int best = -1;
                float best_p = -1.0f;
                if (force_spine && exp_idx < rows && spine_best_fc >= 0)
                {
                    best = spine_best_fc;
                    best_p = f_prob[best];
                }
                else
                {
                    const int fc = f_count;
                    for (int i = 0; i < fc; ++i)
                    {
                        float p = f_prob[i];
                        if (p <= best_p) continue;
                        int par = f_par[i];
                        int64_t tok = f_tok[i];
                        bool dup = false;
                        for (int j = 1; j < n_new; ++j)
                        {
                            if (node_par[j] == par && node_tok[j] == tok) { dup = true; break; }
                        }
                        if (dup) { f_prob[i] = -1.0f; continue; }
                        best_p = p;
                        best = i;
                    }
                }
                if (best >= 0)
                {
                    int par = f_par[best];
                    int dep = f_dep[best];
                    node_tok[n_new] = f_tok[best];
                    node_par[n_new] = par;
                    node_dep[n_new] = dep;
                    node_mask[n_new] = node_mask[par] | (1u << n_new);
                    node_prob[n_new] = best_p;
                    f_prob[best] = -1.0f;
                }
                else
                {
                    node_tok[n_new] = node_tok[0];
                    node_par[n_new] = 0;
                    node_dep[n_new] = 1;
                    node_mask[n_new] = 1u | (1u << n_new);
                    node_prob[n_new] = 0.0f;
                }
            }
        }
        __syncthreads();
    }

    if (t < TREE_N)
    {
        out_ids[t] = node_tok[t];
        out_parent[t] = node_par[t];
        out_depth[t] = node_dep[t];
        out_tree_meta[t] = (int32_t) node_mask[t];
        out_tree_meta[TREE_N + t] = node_dep[t];
    }
}

// =================================================================================================
// 8. 256-CTA Split-V 128-bit Vectorized Verify Sampler (replaces 16-CTA batched_verify_sample)
//    Splits vocab_size = 202,048 into 16 chunks per row -> 16 * 16 = 256 CTAs (100% 68-SM fill!)
//    Uses 128-bit int4/float4 loads for BOTH greedy AND Gumbel-max!
// =================================================================================================

__device__ __forceinline__ float philox_u01_v2(uint64_t seed, uint32_t row, uint32_t col)
{
    uint64_t z = seed ^ ((uint64_t) row << 32) ^ (uint64_t) col;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    uint32_t u = (uint32_t) (z >> 40);
    return ((float) u + 0.5f) * (1.0f / 16777216.0f);
}

static constexpr int VERIFY_SPLITS = 16;

template <typename T, bool USE_GUMBEL>
__global__ __launch_bounds__(256, 4)
void glimmer_verify_splitv_stage1_kernel
(
    const T* __restrict__ logits,
    const int64_t row_stride,
    const int vocab_size,
    const float inv_temp,
    const uint64_t rng_seed,
    float* __restrict__ part_v,
    int32_t* __restrict__ part_i
)
{
    const int split = blockIdx.x;
    const int row   = blockIdx.y;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;

    const T* ptr = logits + (int64_t) row * row_stride;
    // Align chunk boundaries to 8 elements for 128-bit int4 half / 2x float4 loads
    const int chunk8 = ((vocab_size + 7) / 8 + VERIFY_SPLITS - 1) / VERIFY_SPLITS;
    const int c_beg = split * chunk8 * 8;
    const int c_end = min(vocab_size, c_beg + chunk8 * 8);

    float best_v = -INFINITY;
    int best_i = 0;

    if (c_beg < c_end)
    {
        const int vec_end = c_end & ~7;
        const bool aligned = (((uintptr_t)(ptr + c_beg) & 15) == 0);

        if constexpr (std::is_same_v<T, half>)
        {
            if (aligned)
            {
                const int4* p4 = reinterpret_cast<const int4*>(ptr + c_beg);
                const int n_vec = (vec_end - c_beg) >> 3;
                for (int i = tid; i < n_vec; i += 256)
                {
                    int4 raw = p4[i];
                    const half2* h2 = reinterpret_cast<const half2*>(&raw);
                    const int base = c_beg + (i << 3);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k)
                    {
                        float2 f = __half22float2(h2[k]);
                        int i0 = base + 2 * k;
                        int i1 = i0 + 1;
                        float v0 = f.x;
                        float v1 = f.y;
                        if constexpr (USE_GUMBEL)
                        {
                            v0 = v0 * inv_temp - __logf(-__logf(philox_u01_v2(rng_seed, (uint32_t) row, (uint32_t) i0)));
                            v1 = v1 * inv_temp - __logf(-__logf(philox_u01_v2(rng_seed, (uint32_t) row, (uint32_t) i1)));
                        }
                        if (v0 > best_v) { best_v = v0; best_i = i0; }
                        if (v1 > best_v) { best_v = v1; best_i = i1; }
                    }
                }
                for (int idx = vec_end + tid; idx < c_end; idx += 256)
                {
                    float v = __half2float(ptr[idx]);
                    if constexpr (USE_GUMBEL)
                        v = v * inv_temp - __logf(-__logf(philox_u01_v2(rng_seed, (uint32_t) row, (uint32_t) idx)));
                    if (v > best_v) { best_v = v; best_i = idx; }
                }
            }
            else
            {
                for (int idx = c_beg + tid; idx < c_end; idx += 256)
                {
                    float v = __half2float(ptr[idx]);
                    if constexpr (USE_GUMBEL)
                        v = v * inv_temp - __logf(-__logf(philox_u01_v2(rng_seed, (uint32_t) row, (uint32_t) idx)));
                    if (v > best_v) { best_v = v; best_i = idx; }
                }
            }
        }
        else // float
        {
            if (aligned)
            {
                const float4* p4 = reinterpret_cast<const float4*>(ptr + c_beg);
                const int n_vec = (vec_end - c_beg) >> 2;
                for (int i = tid; i < n_vec; i += 256)
                {
                    float4 raw = p4[i];
                    const int base = c_beg + (i << 2);
                    float vals[4] = {raw.x, raw.y, raw.z, raw.w};
                    #pragma unroll
                    for (int k = 0; k < 4; ++k)
                    {
                        float v = vals[k];
                        int idx = base + k;
                        if constexpr (USE_GUMBEL)
                            v = v * inv_temp - __logf(-__logf(philox_u01_v2(rng_seed, (uint32_t) row, (uint32_t) idx)));
                        if (v > best_v) { best_v = v; best_i = idx; }
                    }
                }
                for (int idx = vec_end + tid; idx < c_end; idx += 256)
                {
                    float v = ptr[idx];
                    if constexpr (USE_GUMBEL)
                        v = v * inv_temp - __logf(-__logf(philox_u01_v2(rng_seed, (uint32_t) row, (uint32_t) idx)));
                    if (v > best_v) { best_v = v; best_i = idx; }
                }
            }
            else
            {
                for (int idx = c_beg + tid; idx < c_end; idx += 256)
                {
                    float v = ptr[idx];
                    if constexpr (USE_GUMBEL)
                        v = v * inv_temp - __logf(-__logf(philox_u01_v2(rng_seed, (uint32_t) row, (uint32_t) idx)));
                    if (v > best_v) { best_v = v; best_i = idx; }
                }
            }
        }
    }

    // Warp reduce
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        int oi   = __shfl_xor_sync(0xffffffffu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) { s_v[warp] = best_v; s_i[warp] = best_i; }
    __syncthreads();

    if (warp == 0)
    {
        best_v = (lane < 8) ? s_v[lane] : -INFINITY;
        best_i = (lane < 8) ? s_i[lane] : 0;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1)
        {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
            int oi   = __shfl_xor_sync(0xffffffffu, best_i, offset);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0)
        {
            part_v[row * VERIFY_SPLITS + split] = best_v;
            part_i[row * VERIFY_SPLITS + split] = best_i;
        }
    }
}

__global__ __launch_bounds__(32)
void glimmer_verify_splitv_stage2_kernel
(
    const float* __restrict__ part_v,
    const int32_t* __restrict__ part_i,
    int64_t* __restrict__ out_ids
)
{
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    float v = (lane < VERIFY_SPLITS) ? part_v[row * VERIFY_SPLITS + lane] : -INFINITY;
    int32_t idx = (lane < VERIFY_SPLITS) ? part_i[row * VERIFY_SPLITS + lane] : 0;

    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1)
    {
        float ov = __shfl_xor_sync(0xffffffffu, v, offset);
        int32_t oi = __shfl_xor_sync(0xffffffffu, idx, offset);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    if (lane == 0) out_ids[row] = (int64_t) idx;
}

} // anonymous namespace

// =================================================================================================
// Host Entry Points
// =================================================================================================

void glimmer_sandwich_post_pre_norm
(
    const at::Tensor& y,
    at::Tensor& x_resid,
    const at::Tensor& w_post,
    const c10::optional<at::Tensor>& w_pre,
    const c10::optional<at::Tensor>& y_next,
    const c10::optional<at::Tensor>& tap_out,
    float eps_post,
    float bias_post,
    float eps_pre,
    float bias_pre
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x_resid.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(y.is_contiguous() && x_resid.is_contiguous() && w_post.is_contiguous(),
                "glimmer_sandwich_post_pre_norm: y, x_resid, w_post must be contiguous");
    TORCH_CHECK(x_resid.dtype() == at::kFloat, "glimmer_sandwich_post_pre_norm: x_resid must be fp32");
    TORCH_CHECK(y.dtype() == at::kHalf || y.dtype() == at::kFloat,
                "glimmer_sandwich_post_pre_norm: y must be fp16 or fp32");
    TORCH_CHECK(w_post.dtype() == at::kBFloat16 || w_post.dtype() == at::kHalf,
                "glimmer_sandwich_post_pre_norm: w_post must be bf16 or fp16");

    const int dim = (int) x_resid.size(-1);
    const int rows = (int) (x_resid.numel() / dim);
    TORCH_CHECK(y.numel() == x_resid.numel() && w_post.numel() == dim,
                "glimmer_sandwich_post_pre_norm: shape mismatch");
    if (!rows) return;

    const bool has_pre = w_pre.has_value();
    const bool has_tap = tap_out.has_value();
    if (has_pre)
    {
        TORCH_CHECK(y_next.has_value() && y_next.value().is_contiguous() && y_next.value().dtype() == at::kHalf,
                    "glimmer_sandwich_post_pre_norm: y_next must be contiguous fp16 when w_pre is given");
        TORCH_CHECK(w_pre.value().dtype() == w_post.dtype() && w_pre.value().is_contiguous() && w_pre.value().numel() == dim,
                    "glimmer_sandwich_post_pre_norm: w_pre dtype/shape mismatch");
        TORCH_CHECK(y_next.value().numel() == x_resid.numel(),
                    "glimmer_sandwich_post_pre_norm: y_next size mismatch");
    }
    if (has_tap)
    {
        TORCH_CHECK(tap_out.value().is_contiguous() && tap_out.value().dtype() == at::kHalf &&
                    tap_out.value().numel() == x_resid.numel(),
                    "glimmer_sandwich_post_pre_norm: tap_out must be contiguous fp16 matching x_resid");
    }

    const void* w_pre_ptr = has_pre ? w_pre.value().data_ptr() : nullptr;
    half* y_next_ptr = has_pre ? (half*) y_next.value().data_ptr() : nullptr;
    half* tap_ptr = has_tap ? (half*) tap_out.value().data_ptr() : nullptr;

    const bool use_6656 = (dim == 6656)
        && (((uintptr_t) y.data_ptr() & 15) == 0)
        && (((uintptr_t) x_resid.data_ptr() & 15) == 0)
        && (((uintptr_t) w_post.data_ptr() & 15) == 0)
        && (!has_pre || ((((uintptr_t) w_pre_ptr & 15) == 0) && (((uintptr_t) y_next_ptr & 15) == 0)))
        && (!has_tap || (((uintptr_t) tap_ptr & 15) == 0));

    #define LAUNCH_SW(TY, TW, HP, HT) \
        if (use_6656) { \
            glimmer_sandwich_6656_kernel<TY, TW, HP, HT><<<rows, 832, 0, stream>>>( \
                (const TY*) y.data_ptr(), (float*) x_resid.data_ptr(), \
                (const TW*) w_post.data_ptr(), (const TW*) w_pre_ptr, \
                y_next_ptr, tap_ptr, eps_post, bias_post, eps_pre, bias_pre); \
        } else { \
            glimmer_sandwich_generic_kernel<TY, TW, HP, HT><<<rows, 1024, 0, stream>>>( \
                (const TY*) y.data_ptr(), (float*) x_resid.data_ptr(), \
                (const TW*) w_post.data_ptr(), (const TW*) w_pre_ptr, \
                y_next_ptr, tap_ptr, dim, eps_post, bias_post, eps_pre, bias_pre); \
        }

    #define DISPATCH_FLAGS(TY, TW) \
        if (has_pre && has_tap)       { LAUNCH_SW(TY, TW, true,  true ) } \
        else if (has_pre && !has_tap) { LAUNCH_SW(TY, TW, true,  false) } \
        else if (!has_pre && has_tap) { LAUNCH_SW(TY, TW, false, true ) } \
        else                          { LAUNCH_SW(TY, TW, false, false) }

    #define DISPATCH_TW(TY) \
        if (w_post.dtype() == at::kBFloat16) { DISPATCH_FLAGS(TY, bfloat16) } \
        else                                 { DISPATCH_FLAGS(TY, half) }

    if (y.dtype() == at::kHalf) { DISPATCH_TW(half) }
    else                        { DISPATCH_TW(float) }

    #undef DISPATCH_TW
    #undef DISPATCH_FLAGS
    #undef LAUNCH_SW
    cuda_check(cudaPeekAtLastError());
}

void glimmer_dflash2_dynconv_prepare_vec
(
    const at::Tensor& x,
    const at::Tensor& dyn,
    const at::Tensor& base,
    at::Tensor& out
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(x.dim() == 3 && dyn.dim() == 4 && base.dim() == 2 && out.dim() == 3,
                "glimmer_dflash2_dynconv_prepare_vec: invalid dims");
    TORCH_CHECK(x.is_contiguous() && out.is_contiguous() && base.is_contiguous(),
                "glimmer_dflash2_dynconv_prepare_vec: x, out, base must be contiguous");
    TORCH_CHECK(x.dtype() == at::kHalf && out.dtype() == at::kHalf && dyn.dtype() == at::kHalf,
                "glimmer_dflash2_dynconv_prepare_vec: x, dyn, out must be fp16");
    TORCH_CHECK(base.dtype() == at::kBFloat16 || base.dtype() == at::kHalf,
                "glimmer_dflash2_dynconv_prepare_vec: base must be bf16 or fp16");

    const int bsz = (int) x.size(0);
    const int seqlen = (int) x.size(1);
    const int hidden = (int) x.size(2);
    TORCH_CHECK(base.size(0) == 2 && base.size(1) == hidden && (hidden % 16) == 0,
                "glimmer_dflash2_dynconv_prepare_vec: requires taps=2 and hidden%16==0");
    TORCH_CHECK(dyn.size(0) == bsz && dyn.size(1) == seqlen && dyn.size(2) == 2 && dyn.size(3) == hidden / 16,
                "glimmer_dflash2_dynconv_prepare_vec: dyn shape mismatch");
    if (!bsz || !seqlen) return;

    dim3 grid(CEIL_DIVIDE(hidden / 8, 256), seqlen, bsz);
    if (base.dtype() == at::kBFloat16)
    {
        glimmer_dflash2_dynconv_prepare_vec_kernel<bfloat16><<<grid, 256, 0, stream>>>(
            (const half*) x.data_ptr(), (const half*) dyn.data_ptr(),
            (const bfloat16*) base.data_ptr(), (half*) out.data_ptr(),
            seqlen, hidden, dyn.stride(0), dyn.stride(1), dyn.stride(2), dyn.stride(3));
    }
    else
    {
        glimmer_dflash2_dynconv_prepare_vec_kernel<half><<<grid, 256, 0, stream>>>(
            (const half*) x.data_ptr(), (const half*) dyn.data_ptr(),
            (const half*) base.data_ptr(), (half*) out.data_ptr(),
            seqlen, hidden, dyn.stride(0), dyn.stride(1), dyn.stride(2), dyn.stride(3));
    }
    cuda_check(cudaPeekAtLastError());
}

void glimmer_dflash2_dynconv_finish_rmsnorm
(
    const at::Tensor& y,
    const at::Tensor& dyn,
    const at::Tensor& base,
    at::Tensor& x_resid,
    const c10::optional<at::Tensor>& w_next,
    const c10::optional<at::Tensor>& y_next,
    float eps_next,
    float bias_next
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x_resid.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(y.dim() == 3 && dyn.dim() == 4 && base.dim() == 2 && x_resid.dim() == 3,
                "glimmer_dflash2_dynconv_finish_rmsnorm: invalid dims");
    TORCH_CHECK(y.is_contiguous() && base.is_contiguous() && x_resid.is_contiguous(),
                "glimmer_dflash2_dynconv_finish_rmsnorm: y, base, x_resid must be contiguous");
    TORCH_CHECK(x_resid.dtype() == at::kFloat && dyn.dtype() == at::kHalf,
                "glimmer_dflash2_dynconv_finish_rmsnorm: x_resid must be fp32, dyn fp16");
    TORCH_CHECK(y.size(2) == 6656 && base.size(0) == 2 && base.size(1) == 6656,
                "glimmer_dflash2_dynconv_finish_rmsnorm: overfitted for hidden=6656, taps=2, group=16");

    const int bsz = (int) y.size(0);
    const int seqlen = (int) y.size(1);
    const int rows = bsz * seqlen;
    if (!rows) return;

    const bool has_norm = w_next.has_value();
    const void* wn_ptr = has_norm ? w_next.value().data_ptr() : nullptr;
    half* yn_ptr = has_norm ? (half*) y_next.value().data_ptr() : nullptr;
    const bool wn_bf16 = has_norm ? (w_next.value().dtype() == at::kBFloat16) : true;
    if (has_norm)
    {
        TORCH_CHECK(y_next.has_value() && y_next.value().is_contiguous() && y_next.value().dtype() == at::kHalf,
                    "glimmer_dflash2_dynconv_finish_rmsnorm: y_next must be contiguous fp16");
        TORCH_CHECK(w_next.value().is_contiguous() && w_next.value().numel() == 6656,
                    "glimmer_dflash2_dynconv_finish_rmsnorm: w_next must be contiguous [6656]");
    }

    #define LAUNCH_FN(TY, TB, TW, HN) \
        glimmer_dflash2_finish_rmsnorm_6656_kernel<TY, TB, TW, HN><<<rows, 832, 0, stream>>>( \
            (const TY*) y.data_ptr(), (const half*) dyn.data_ptr(), (const TB*) base.data_ptr(), \
            (float*) x_resid.data_ptr(), (const TW*) wn_ptr, yn_ptr, \
            seqlen, dyn.stride(0), dyn.stride(1), dyn.stride(2), dyn.stride(3), eps_next, bias_next);

    #define DISPATCH_NORM(TY, TB) \
        if (has_norm) { \
            if (wn_bf16) { LAUNCH_FN(TY, TB, bfloat16, true) } \
            else         { LAUNCH_FN(TY, TB, half,     true) } \
        } else { \
            LAUNCH_FN(TY, TB, bfloat16, false) \
        }

    #define DISPATCH_TB(TY) \
        if (base.dtype() == at::kBFloat16) { DISPATCH_NORM(TY, bfloat16) } \
        else                               { DISPATCH_NORM(TY, half) }

    if (y.dtype() == at::kHalf) { DISPATCH_TB(half) }
    else                        { DISPATCH_TB(float) }

    #undef DISPATCH_TB
    #undef DISPATCH_NORM
    #undef LAUNCH_FN
    cuda_check(cudaPeekAtLastError());
}

void glimmer_rope_qknorm_swa_write
(
    at::Tensor& q,
    at::Tensor& k,
    const at::Tensor& v,
    at::Tensor& k_cache,
    at::Tensor& v_cache,
    const at::Tensor& inv_freq,
    const at::Tensor& cache_seqlens,
    const c10::optional<at::Tensor>& block_table,
    const c10::optional<at::Tensor>& positions,
    const c10::optional<at::Tensor>& position_ids,
    int64_t position,
    int64_t page_size,
    float norm_eps,
    float attn_factor
)
{
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "glimmer_rope_qknorm_swa_write: Q/K/V must be 4D");
    TORCH_CHECK(q.size(3) == 128 && k.size(3) == 128 && v.size(3) == 128, "glimmer_rope_qknorm_swa_write: head_dim must be 128");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(), "glimmer_rope_qknorm_swa_write: Q/K/V contiguous");

    const int bsz = (int) q.size(0);
    const int q_len = (int) q.size(1);
    const int n_q = (int) q.size(2);
    const int n_kv = (int) k.size(2);
    const int total_warps = bsz * q_len * (n_q + 2 * n_kv);
    if (!total_warps) return;

    const int32_t* bt_ptr = block_table.has_value() ? (const int32_t*) block_table.value().data_ptr() : nullptr;
    const int max_pages = block_table.has_value() ? (int) block_table.value().size(1) : 0;
    const int kv_ring_stride_tok = block_table.has_value() ? 0 : (int) k_cache.size(1);

    const int32_t* pos_ptr = positions.has_value() ? (const int32_t*) positions.value().data_ptr() : nullptr;
    const int32_t* pids_ptr = position_ids.has_value() ? (const int32_t*) position_ids.value().data_ptr() : nullptr;

    const int blocks = CEIL_DIVIDE(total_warps, 4);
    glimmer_rope_qknorm_swa_write_kernel<<<blocks, 128, 0, stream>>>(
        (half*) q.data_ptr(), (half*) k.data_ptr(), (const half*) v.data_ptr(),
        (half*) k_cache.data_ptr(), (half*) v_cache.data_ptr(),
        (const float*) inv_freq.data_ptr(), (const int32_t*) cache_seqlens.data_ptr(),
        bt_ptr, pos_ptr, pids_ptr,
        bsz, q_len, n_q, n_kv, (int) position, (int) page_size, max_pages, kv_ring_stride_tok,
        norm_eps, attn_factor
    );
    cuda_check(cudaPeekAtLastError());
}

void glimmer_nope_qknorm
(
    at::Tensor& q,
    at::Tensor& k,
    float norm_eps
)
{
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && q.size(3) == 128 && k.size(3) == 128,
                "glimmer_nope_qknorm: Q/K must be 4D with head_dim=128");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && q.dtype() == at::kHalf && k.dtype() == at::kHalf,
                "glimmer_nope_qknorm: Q/K must be contiguous fp16");

    const int n_tok = (int) (q.size(0) * q.size(1));
    const int n_q = (int) q.size(2);
    const int n_kv = (int) k.size(2);
    const int total_warps = n_tok * (n_q + n_kv);
    if (!total_warps) return;

    const int blocks = CEIL_DIVIDE(total_warps, 4);
    glimmer_nope_qknorm_kernel<<<blocks, 128, 0, stream>>>(
        (half*) q.data_ptr(), (half*) k.data_ptr(), n_tok, n_q, n_kv, norm_eps
    );
    cuda_check(cudaPeekAtLastError());
}

void glimmer_dflash2_kv_rope_ring_write_all5
(
    const at::Tensor& kv_all,
    const at::Tensor& k_norm_ptrs,
    const at::Tensor& k_ring_ptrs,
    const at::Tensor& v_ring_ptrs,
    const at::Tensor& inv_freq,
    const at::Tensor& cache_seqlens,
    const at::Tensor& ring_write_pos,
    bool norm_is_bf16,
    float norm_eps,
    float norm_constant_bias,
    float attn_factor
)
{
    const at::cuda::OptionalCUDAGuard device_guard(kv_all.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(kv_all.is_contiguous() && kv_all.dtype() == at::kHalf && kv_all.size(0) == 10,
                "glimmer_dflash2_kv_rope_ring_write_all5: kv_all must be contiguous fp16 [10, seqlen, ...]");
    const int seqlen = (int) kv_all.size(1);
    TORCH_CHECK(kv_all.numel() == (int64_t) 10 * seqlen * 8 * 128,
                "glimmer_dflash2_kv_rope_ring_write_all5: kv_all numel mismatch (expected 10*seqlen*1024)");
    if (!seqlen) return;

    const int total_warps = 5 * seqlen * 8 * 2;
    const int blocks = CEIL_DIVIDE(total_warps, 4);
    if (norm_is_bf16)
    {
        glimmer_dflash2_kv_rope_ring_write_all5_kernel<bfloat16><<<blocks, 128, 0, stream>>>(
            (const half*) kv_all.data_ptr(),
            (const int64_t*) k_norm_ptrs.data_ptr(),
            (const int64_t*) k_ring_ptrs.data_ptr(),
            (const int64_t*) v_ring_ptrs.data_ptr(),
            (const float*) inv_freq.data_ptr(),
            (const int32_t*) cache_seqlens.data_ptr(),
            (const int32_t*) ring_write_pos.data_ptr(),
            seqlen, norm_eps, norm_constant_bias, attn_factor
        );
    }
    else
    {
        glimmer_dflash2_kv_rope_ring_write_all5_kernel<half><<<blocks, 128, 0, stream>>>(
            (const half*) kv_all.data_ptr(),
            (const int64_t*) k_norm_ptrs.data_ptr(),
            (const int64_t*) k_ring_ptrs.data_ptr(),
            (const int64_t*) v_ring_ptrs.data_ptr(),
            (const float*) inv_freq.data_ptr(),
            (const int32_t*) cache_seqlens.data_ptr(),
            (const int32_t*) ring_write_pos.data_ptr(),
            seqlen, norm_eps, norm_constant_bias, attn_factor
        );
    }
    cuda_check(cudaPeekAtLastError());
}

void glimmer_dflash2_selector_tree_int4
(
    const at::Tensor& unary,
    const at::Tensor& cands,
    const at::Tensor& gate,
    const at::Tensor& pred_cb,
    const at::Tensor& succ_cb,
    const at::Tensor& anchor,
    double temp_scale,
    int64_t tree_size,
    bool force_spine,
    at::Tensor& out_ids,
    at::Tensor& out_parent,
    at::Tensor& out_depth,
    at::Tensor& out_tree_meta,
    const c10::optional<at::Tensor>& hint_tokens,
    int64_t hint_match_len
)
{
    const at::cuda::OptionalCUDAGuard device_guard(unary.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(unary.dim() == 3 && unary.size(0) == 1, "glimmer_dflash2_selector_tree_int4: bsz must be 1");
    TORCH_CHECK(tree_size == 16, "glimmer_dflash2_selector_tree_int4: tree_size must be 16");
    const int rows = (int) unary.size(1);
    const int k    = (int) unary.size(2);
    const int rank = (int) gate.size(2);
    TORCH_CHECK(k >= 1 && k <= 32, "glimmer_dflash2_selector_tree_int4: k must be 1..32");

    const int64_t* hint_ptr = nullptr;
    int hint_len = 0;
    if (hint_tokens.has_value() && hint_tokens.value().numel() > 0 && hint_match_len >= 3)
    {
        hint_ptr = (const int64_t*) hint_tokens.value().data_ptr();
        hint_len = (int) hint_tokens.value().numel();
    }

    const float inv_temp = (temp_scale > 1e-6) ? (float)(1.0 / temp_scale) : 1.0f;
    const size_t smem = (rank + k) * sizeof(float);

    #define LAUNCH_SEL(TG, TC) \
        glimmer_dflash2_selector_tree_int4_kernel<TG, TC, 16><<<1, 256, smem, stream>>>( \
            (const float*) unary.data_ptr(), (const int64_t*) cands.data_ptr(), (const TG*) gate.data_ptr(), \
            (const TC*) pred_cb.data_ptr(), (const TC*) succ_cb.data_ptr(), (const int64_t*) anchor.data_ptr(), \
            inv_temp, force_spine, hint_ptr, hint_len, (int) hint_match_len, \
            (int64_t*) out_ids.data_ptr(), (int32_t*) out_parent.data_ptr(), \
            (int32_t*) out_depth.data_ptr(), (int32_t*) out_tree_meta.data_ptr(), \
            rows, k, rank);

    TORCH_CHECK(gate.dtype() == at::kHalf || gate.dtype() == at::kFloat,
                "glimmer_dflash2_selector_tree_int4: gate must be fp16 or fp32");
    TORCH_CHECK(pred_cb.dtype() == succ_cb.dtype() &&
                (pred_cb.dtype() == at::kHalf || pred_cb.dtype() == at::kBFloat16),
                "glimmer_dflash2_selector_tree_int4: codebooks must be matching fp16 or bf16");
    if (gate.dtype() == at::kHalf) { if (pred_cb.dtype() == at::kHalf) { LAUNCH_SEL(half, half) } else { LAUNCH_SEL(half, bfloat16) } }
    else                           { if (pred_cb.dtype() == at::kHalf) { LAUNCH_SEL(float, half) } else { LAUNCH_SEL(float, bfloat16) } }
    #undef LAUNCH_SEL
    cuda_check(cudaPeekAtLastError());
}

void glimmer_batched_verify_sample_splitv
(
    const at::Tensor& logits,
    int64_t vocab_size,
    double temperature,
    uint64_t rng_seed,
    at::Tensor& out_ids
)
{
    const at::cuda::OptionalCUDAGuard device_guard(logits.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(logits.dim() == 2 || logits.dim() == 3, "glimmer_batched_verify_sample_splitv: logits 2D/3D");
    TORCH_CHECK(logits.stride(-1) == 1, "glimmer_batched_verify_sample_splitv: last dim contiguous");
    TORCH_CHECK(out_ids.dtype() == at::kLong && out_ids.is_contiguous(), "glimmer_batched_verify_sample_splitv: out_ids int64");

    const int num_rows = (int) (logits.numel() / logits.size(-1));
    const int64_t row_stride = logits.stride(-2);
    const int vlim = (int) ((vocab_size > 0 && vocab_size <= logits.size(-1)) ? vocab_size : logits.size(-1));
    if (!num_rows) return;

    const int dev = logits.device().index();
    float* pv = nullptr;
    int32_t* pi = nullptr;
    at::Tensor tmp_v, tmp_i;

    const size_t pv_bytes = ((size_t) num_rows * VERIFY_SPLITS * sizeof(float) + 255) & ~(size_t)255;
    const size_t pi_bytes = ((size_t) num_rows * VERIFY_SPLITS * sizeof(int32_t) + 255) & ~(size_t)255;
    if (dev >= 0 && (pv_bytes + pi_bytes) <= WORKSPACE_SIZE)
    {
        uint8_t* ws = (uint8_t*) DevCtx::instance().get_ws(dev);
        if (ws != nullptr)
        {
            pv = reinterpret_cast<float*>(ws);
            pi = reinterpret_cast<int32_t*>(ws + pv_bytes);
        }
    }
    if (pv == nullptr)
    {
        tmp_v = at::empty({num_rows, VERIFY_SPLITS}, logits.options().dtype(at::kFloat));
        tmp_i = at::empty({num_rows, VERIFY_SPLITS}, logits.options().dtype(at::kInt));
        pv = (float*) tmp_v.data_ptr();
        pi = (int32_t*) tmp_i.data_ptr();
    }

    const bool use_gumbel = temperature > 1e-6;
    const float inv_temp = use_gumbel ? (float)(1.0 / temperature) : 1.0f;
    dim3 grid1(VERIFY_SPLITS, num_rows, 1);

    if (logits.dtype() == at::kHalf)
    {
        if (use_gumbel)
            glimmer_verify_splitv_stage1_kernel<half, true><<<grid1, 256, 0, stream>>>(
                (const half*) logits.data_ptr(), row_stride, vlim, inv_temp, rng_seed, pv, pi);
        else
            glimmer_verify_splitv_stage1_kernel<half, false><<<grid1, 256, 0, stream>>>(
                (const half*) logits.data_ptr(), row_stride, vlim, inv_temp, rng_seed, pv, pi);
    }
    else
    {
        TORCH_CHECK(logits.dtype() == at::kFloat, "glimmer_batched_verify_sample_splitv: fp16 or fp32");
        if (use_gumbel)
            glimmer_verify_splitv_stage1_kernel<float, true><<<grid1, 256, 0, stream>>>(
                (const float*) logits.data_ptr(), row_stride, vlim, inv_temp, rng_seed, pv, pi);
        else
            glimmer_verify_splitv_stage1_kernel<float, false><<<grid1, 256, 0, stream>>>(
                (const float*) logits.data_ptr(), row_stride, vlim, inv_temp, rng_seed, pv, pi);
    }
    glimmer_verify_splitv_stage2_kernel<<<num_rows, 32, 0, stream>>>(pv, pi, (int64_t*) out_ids.data_ptr());
    cuda_check(cudaPeekAtLastError());
}

#endif
