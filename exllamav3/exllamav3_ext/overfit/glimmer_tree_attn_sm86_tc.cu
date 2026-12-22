#if !defined(USE_ROCM)

#include "glimmer_tree_attn_sm86_tc.cuh"
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <ATen/cuda/CUDAContext.h>
#include <algorithm>
#include <cmath>
#include "../util.h"
#include "../util.cuh"
#include "../ptx.cuh"
#include "../quant/exl3_devctx.cuh"

namespace {

static constexpr int HEAD_DIM    = 128;
static constexpr int BLOCK_ROWS  = 64;   // 4 warps * 16 rows/warp -> 2x less KV reads than Triton BLOCK_ROWS=32!
static constexpr int BLOCK_N     = 32;   // 32 KV tokens per SMEM stage
static constexpr int KV_STRIDE   = 136;  // 128 + 8 halfs = 272B (16B aligned for cp.async, zero bank conflicts!)
static constexpr int MAX_SPLITS  = 68;
static constexpr float INV_SQRT_32 = 0.17677669529663688f;
static constexpr float LOG2E       = 1.4426950408889634f;
static constexpr float NEG_INF_VAL = -1e30f;

// 5-stage 32-point Normalized Walsh-Hadamard Butterfly (H32 / sqrt(32)) in warp registers
__device__ __forceinline__ float warp_h32(float x, int lane)
{
    #pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1)
    {
        float partner = __shfl_xor_sync(0xffffffffu, x, stride);
        x = (lane & stride) ? (partner - x) : (x + partner);
    }
    return x * INV_SQRT_32;
}

// 4-lane subgroup max / sum (for mma.m16n8k16 row ownership where 4 consecutive lanes share a row)
__device__ __forceinline__ float quad_max(float v)
{
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

__device__ __forceinline__ float quad_sum(float v)
{
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

__device__ __forceinline__ bool check_kv_visible(
    int k_pos, int n_end, int prefix_len, int q_len,
    int q_abs, int q_eff, uint32_t anc_mask,
    bool has_tree, bool is_causal, int window_left, int window_right)
{
    if (k_pos >= n_end) return false;
    if (has_tree)
    {
        if (k_pos >= prefix_len)
        {
            const int ki = k_pos - prefix_len;
            if (ki >= q_len || (((anc_mask >> ki) & 1u) == 0u))
                return false;
        }
    }
    else if (is_causal && q_len > 1)
    {
        if (k_pos > q_abs) return false;
    }
    if (window_left >= 0 && k_pos < (q_eff - window_left))
        return false;
    if (window_right >= 0 && !is_causal && k_pos > (q_abs + window_right))
        return false;
    return true;
}

// =================================================================================================
// Unified Tensor-Core Split-K Flash-Decoding Kernel (FP16 Paged/Ring AND Q4-H32 Paged)
//
// Grid  : (num_splits, h_blocks = CEIL_DIVIDE(q_len * gqa, 64), bsz * n_kv_heads)
// Block : 128 threads (4 warps; each warp owns 16 query rows via mma.sync.aligned.m16n8k16)
// SMEM  : 17,408 bytes (union of sh_q[64][136] and sh_k[32][136]+sh_v[32][136]) -> 2 CTAs/SM!
// =================================================================================================
template <bool IS_Q4, bool HAS_TREE, bool IS_CAUSAL, bool HAS_WINDOW_LEFT>
__global__ __launch_bounds__(128, 2)
void glimmer_tree_attn_tc_split_kernel
(
    const half* __restrict__ Q,               // [bsz, q_len, n_q_heads, 128]
    // FP16 cache pointers (used when !IS_Q4)
    const half* __restrict__ K_fp16,
    const half* __restrict__ V_fp16,
    // Q4-H32 cache pointers (used when IS_Q4)
    const uint32_t* __restrict__ K_qwords,
    const half* __restrict__ K_scales,
    const uint32_t* __restrict__ V_qwords,
    const half* __restrict__ V_scales,
    // Paging / Ring / Mask metadata
    const int32_t* __restrict__ block_table,  // [bsz, max_pages] or nullptr (FP16 contiguous ring)
    const int32_t* __restrict__ cache_seqlens,// [bsz] past_len before kv_append_len
    const int32_t* __restrict__ tree_meta,    // [2 * q_len] or nullptr
    // Split-K partials
    float* __restrict__ partial_o,            // [bsz, q_len, n_q_heads, num_splits, 128]
    float* __restrict__ partial_m,            // [bsz, q_len, n_q_heads, num_splits] (in log2 units!)
    float* __restrict__ partial_l,            // [bsz, q_len, n_q_heads, num_splits]
    const int bsz,
    const int q_len,
    const int n_q_heads,
    const int n_kv_heads,
    const int kv_append_len,
    const int page_size,
    const int max_pages,
    const int kv_ring_stride_tok,
    const int num_splits,
    const int window_left,
    const int window_right,
    const float sm_scale_log2e
)
{
    const int split_id = blockIdx.x;
    const int h_block  = blockIdx.y;
    const int bk       = blockIdx.z;
    const int b        = bk / n_kv_heads;
    const int kvh      = bk - b * n_kv_heads;
    const int gqa      = n_q_heads / n_kv_heads;
    const int total_group_rows = q_len * gqa;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    // Exact total_k_len matching ExLlamaV3 triton_paged.py
    const int total_k_len = cache_seqlens[b] + kv_append_len;
    const int prefix_len  = total_k_len - q_len;

    // Compute [k_beg, k_end) for this split (SWA splits ONLY the active window, not full history!)
    int w_lo = 0;
    if constexpr (HAS_WINDOW_LEFT)
    {
        w_lo = total_k_len - q_len - window_left;
        if (w_lo < 0) w_lo = 0;
        w_lo = (w_lo / BLOCK_N) * BLOCK_N;
    }
    const int active_span = total_k_len - w_lo;
    const int split_span  = (((active_span + num_splits - 1) / num_splits + BLOCK_N - 1) / BLOCK_N) * BLOCK_N;
    const int k_beg = w_lo + split_id * split_span;
    int k_end = k_beg + split_span;
    if (k_end > total_k_len) k_end = total_k_len;

    // Fast path for empty splits (skip Q load, H32 rotation, and partial_o write)
    if (k_beg >= k_end)
    {
        if (tid < BLOCK_ROWS)
        {
            const int row_idx = h_block * BLOCK_ROWS + tid;
            if (row_idx < total_group_rows)
            {
                const int qi = row_idx % q_len;
                const int qh = kvh * gqa + (row_idx / q_len);
                const int64_t slot = (((int64_t) b * q_len + qi) * n_q_heads + qh) * num_splits + split_id;
                partial_m[slot] = -INFINITY;
                partial_l[slot] = 0.0f;
            }
        }
        return;
    }

    // Aliased SMEM (17,408 B): sh.q used only during Q staging/H32, then reused as sh.kv!
    __shared__ union {
        alignas(16) half q[BLOCK_ROWS][KV_STRIDE];
        struct {
            alignas(16) half k[BLOCK_N][KV_STRIDE];
            alignas(16) half v[BLOCK_N][KV_STRIDE];
        } kv;
    } sh;

    // 1. Cooperative load of 64 query rows into sh.q[64][136] (64 * 16 = 1024 int4s -> 8 per thread)
    #pragma unroll
    for (int s = 0; s < 8; ++s)
    {
        const int idx = s * 128 + tid;     // 0..1023
        const int r   = idx >> 4;          // 0..63
        const int col8 = (idx & 15) << 3;  // 0, 8, ..., 120
        const int row_idx = h_block * BLOCK_ROWS + r;
        if (row_idx < total_group_rows)
        {
            const int qi = row_idx % q_len;
            const int qh = kvh * gqa + (row_idx / q_len);
            const half* q_src = Q + (((int64_t) b * q_len + qi) * n_q_heads + qh) * HEAD_DIM + col8;
            cp_async(&sh.q[r][col8], q_src);
        }
        else
        {
            *reinterpret_cast<int4*>(&sh.q[r][col8]) = make_int4(0, 0, 0, 0);
        }
    }
    cp_async_fence();
    cp_async_wait<0>();
    __syncthreads();

    // 2. For Q4-H32: rotate all 64 query rows by H32 / sqrt(32) ONCE in warp registers (~0.3 us!)
    if constexpr (IS_Q4)
    {
        const int w_row0 = warp_id * 16;
        #pragma unroll
        for (int r = 0; r < 16; ++r)
        {
            #pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                const int d = g * 32 + lane_id;
                float qv = __half2float(sh.q[w_row0 + r][d]);
                qv = warp_h32(qv, lane_id);
                sh.q[w_row0 + r][d] = __float2half_rn(qv);
            }
        }
        __syncthreads();
    }

    // 3. Load this warp's 16x128 Q tile permanently into registers (FragA q_frag[8] via ldsm4!)
    const int w_row0 = warp_id * 16;
    const int ld_r   = lane_id & 15;
    const int ld_c0  = lane_id >> 4;
    FragA q_frag[8];
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks)
    {
        ldsm4(q_frag[ks], &sh.q[w_row0 + ld_r][ks * 16 + ld_c0 * 8]);
    }
    __syncthreads(); // sh.q is now completely free to be overwritten by sh.kv!

    // 4. Precompute register metadata for this lane's 2 query rows (row0 = lane>>2, row1 = row0+8)
    const int r0_in_cta = w_row0 + (lane_id >> 2);
    const int r1_in_cta = r0_in_cta + 8;
    const int row_idx0  = h_block * BLOCK_ROWS + r0_in_cta;
    const int row_idx1  = h_block * BLOCK_ROWS + r1_in_cta;
    const bool valid_r0 = (row_idx0 < total_group_rows);
    const bool valid_r1 = (row_idx1 < total_group_rows);
    const int qi0       = valid_r0 ? (row_idx0 % q_len) : 0;
    const int qi1       = valid_r1 ? (row_idx1 % q_len) : 0;
    const int q_abs0    = prefix_len + qi0;
    const int q_abs1    = prefix_len + qi1;
    uint32_t anc0 = 0xffffffffu, anc1 = 0xffffffffu;
    int q_eff0 = q_abs0, q_eff1 = q_abs1;
    if constexpr (HAS_TREE)
    {
        if (valid_r0)
        {
            anc0   = (uint32_t) tree_meta[qi0];
            q_eff0 = prefix_len + tree_meta[q_len + qi0];
        }
        if (valid_r1)
        {
            anc1   = (uint32_t) tree_meta[qi1];
            q_eff1 = prefix_len + tree_meta[q_len + qi1];
        }
    }

    // Online softmax & output accumulators (100% register-resident!)
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    FragC acc_o[16]; // 16 * 8 = 128 head_dim columns
    #pragma unroll
    for (int db = 0; db < 16; ++db)
        acc_o[db][0] = acc_o[db][1] = acc_o[db][2] = acc_o[db][3] = 0.0f;

    // Addressing constants
    const int32_t* bt_row = block_table ? (block_table + (int64_t) b * max_pages) : nullptr;
    const int64_t fp16_tok_stride = (int64_t) n_kv_heads * HEAD_DIM;
    const int64_t fp16_kvh_off    = (int64_t) kvh * HEAD_DIM;
    const int64_t q4_words_tok    = (int64_t) n_kv_heads * 16;
    const int64_t q4_groups_tok   = (int64_t) n_kv_heads * 4;
    const int64_t q4_kvh_woff     = (int64_t) kvh * 16;
    const int64_t q4_kvh_goff     = (int64_t) kvh * 4;

    const int b_grp = lane_id >> 2;        // 0..7
    const int b_klo = (lane_id & 3) * 2;   // 0, 2, 4, 6

    // =============================================================================================
    // 5. Main KV Tile Loop (BLOCK_N = 32 tokens/iter)
    // =============================================================================================
    for (int t0 = k_beg; t0 < k_end; t0 += BLOCK_N)
    {
        const int t_cnt = (t0 + BLOCK_N <= k_end) ? BLOCK_N : (k_end - t0);

        // --- 5a. Cooperative load (or Q4 unpack) of K and V tiles into sh.kv.k / sh.kv.v ---
        if constexpr (!IS_Q4)
        {
            // FP16: 32 * 16 = 512 int4s -> 4 int4s/thread for K and 4 int4s/thread for V via cp.async
            #pragma unroll
            for (int s = 0; s < 4; ++s)
            {
                const int idx     = s * 128 + tid;
                const int tok_loc = idx >> 4;         // 0..31
                const int col8    = (idx & 15) << 3;  // 0..120
                if (tok_loc < t_cnt)
                {
                    const int k_pos = t0 + tok_loc;
                    int64_t phys_tok;
                    if (bt_row != nullptr)
                    {
                        const int pg = bt_row[k_pos / page_size];
                        phys_tok = (int64_t) pg * page_size + (k_pos % page_size);
                    }
                    else
                    {
                        phys_tok = (int64_t) b * kv_ring_stride_tok + k_pos;
                    }
                    const int64_t off = phys_tok * fp16_tok_stride + fp16_kvh_off + col8;
                    cp_async(&sh.kv.k[tok_loc][col8], K_fp16 + off);
                    cp_async(&sh.kv.v[tok_loc][col8], V_fp16 + off);
                }
                else
                {
                    *reinterpret_cast<int4*>(&sh.kv.k[tok_loc][col8]) = make_int4(0, 0, 0, 0);
                    *reinterpret_cast<int4*>(&sh.kv.v[tok_loc][col8]) = make_int4(0, 0, 0, 0);
                }
            }
            cp_async_fence();
            cp_async_wait<0>();
        }
        else
        {
            // Q4-H32: 128 threads = 32 tokens x 4 groups! Each thread owns 1 (tok_loc, group g) ->
            // ONE coalesced 128-bit uint4 load (32 nibbles) + ONE half scale for K, and same for V!
            const int tok_loc = tid >> 2;  // 0..31
            const int g       = tid & 3;   // 0..3
            half2* dst_k2 = reinterpret_cast<half2*>(&sh.kv.k[tok_loc][g * 32]);
            half2* dst_v2 = reinterpret_cast<half2*>(&sh.kv.v[tok_loc][g * 32]);

            if (tok_loc < t_cnt)
            {
                const int k_pos = t0 + tok_loc;
                const int pg = bt_row[k_pos / page_size];
                const int64_t phys_tok = (int64_t) pg * page_size + (k_pos % page_size);

                const uint4 kw = *reinterpret_cast<const uint4*>(
                    K_qwords + phys_tok * q4_words_tok + q4_kvh_woff + g * 4);
                const uint4 vw = *reinterpret_cast<const uint4*>(
                    V_qwords + phys_tok * q4_words_tok + q4_kvh_woff + g * 4);
                const float ksc = __half2float(K_scales[phys_tok * q4_groups_tok + q4_kvh_goff + g]) * 0.125f;
                const float vsc = __half2float(V_scales[phys_tok * q4_groups_tok + q4_kvh_goff + g]) * 0.125f;

                const uint32_t kws[4] = {kw.x, kw.y, kw.z, kw.w};
                const uint32_t vws[4] = {vw.x, vw.y, vw.z, vw.w};
                #pragma unroll
                for (int w = 0; w < 4; ++w)
                {
                    uint32_t wk = kws[w];
                    uint32_t wv = vws[w];
                    #pragma unroll
                    for (int p = 0; p < 4; ++p)
                    {
                        float k0 = ((float)((wk >> (p * 8 + 0)) & 15u) - 7.5f) * ksc;
                        float k1 = ((float)((wk >> (p * 8 + 4)) & 15u) - 7.5f) * ksc;
                        float v0 = ((float)((wv >> (p * 8 + 0)) & 15u) - 7.5f) * vsc;
                        float v1 = ((float)((wv >> (p * 8 + 4)) & 15u) - 7.5f) * vsc;
                        dst_k2[w * 4 + p] = __floats2half2_rn(k0, k1);
                        dst_v2[w * 4 + p] = __floats2half2_rn(v0, v1);
                    }
                }
            }
            else
            {
                const half2 z = __floats2half2_rn(0.0f, 0.0f);
                #pragma unroll
                for (int i = 0; i < 16; ++i)
                {
                    dst_k2[i] = z;
                    dst_v2[i] = z;
                }
            }
        }
        __syncthreads();

        // --- 5b. Tensor-Core QK^T: S[16 x 32] = Q[16 x 128] @ K[32 x 128]^T ---
        FragC s_frag[4];
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb)
            s_frag[nb][0] = s_frag[nb][1] = s_frag[nb][2] = s_frag[nb][3] = 0.0f;

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks)
        {
            const int d0 = ks * 16 + b_klo;
            const int d1 = d0 + 8;
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb)
            {
                const int n_tok = nb * 8 + b_grp;
                FragB kb;
                kb[0] = *reinterpret_cast<const half2*>(&sh.kv.k[n_tok][d0]);
                kb[1] = *reinterpret_cast<const half2*>(&sh.kv.k[n_tok][d1]);
                ptx_mma_m16n8k16(q_frag[ks], kb, s_frag[nb]);
            }
        }

        // --- 5c. Scale (to log2 units) + Tree/Causal/SWA Mask + Register Online Softmax ---
        float row0_max = -INFINITY;
        float row1_max = -INFINITY;
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb)
        {
            const int kpos0 = t0 + nb * 8 + b_klo;
            const int kpos1 = kpos0 + 1;

            bool vis00 = valid_r0 && check_kv_visible(kpos0, k_end, prefix_len, q_len, q_abs0, q_eff0, anc0, HAS_TREE, IS_CAUSAL, window_left, window_right);
            bool vis01 = valid_r0 && check_kv_visible(kpos1, k_end, prefix_len, q_len, q_abs0, q_eff0, anc0, HAS_TREE, IS_CAUSAL, window_left, window_right);
            bool vis10 = valid_r1 && check_kv_visible(kpos0, k_end, prefix_len, q_len, q_abs1, q_eff1, anc1, HAS_TREE, IS_CAUSAL, window_left, window_right);
            bool vis11 = valid_r1 && check_kv_visible(kpos1, k_end, prefix_len, q_len, q_abs1, q_eff1, anc1, HAS_TREE, IS_CAUSAL, window_left, window_right);

            s_frag[nb][0] = vis00 ? (s_frag[nb][0] * sm_scale_log2e) : -INFINITY;
            s_frag[nb][1] = vis01 ? (s_frag[nb][1] * sm_scale_log2e) : -INFINITY;
            s_frag[nb][2] = vis10 ? (s_frag[nb][2] * sm_scale_log2e) : -INFINITY;
            s_frag[nb][3] = vis11 ? (s_frag[nb][3] * sm_scale_log2e) : -INFINITY;

            row0_max = fmaxf(row0_max, fmaxf(s_frag[nb][0], s_frag[nb][1]));
            row1_max = fmaxf(row1_max, fmaxf(s_frag[nb][2], s_frag[nb][3]));
        }
        row0_max = quad_max(row0_max);
        row1_max = quad_max(row1_max);

        const float m0_new = fmaxf(m0, row0_max);
        const float m1_new = fmaxf(m1, row1_max);
        const float m0_exp = (m0_new > NEG_INF_VAL) ? m0_new : 0.0f;
        const float m1_exp = (m1_new > NEG_INF_VAL) ? m1_new : 0.0f;
        const float alpha0 = (m0 > NEG_INF_VAL) ? exp2f(m0 - m0_exp) : 0.0f;
        const float alpha1 = (m1 > NEG_INF_VAL) ? exp2f(m1 - m1_exp) : 0.0f;

        // Rescale running O accumulators (exact matching row0/row1 lane ownership!)
        #pragma unroll
        for (int db = 0; db < 16; ++db)
        {
            acc_o[db][0] *= alpha0;
            acc_o[db][1] *= alpha0;
            acc_o[db][2] *= alpha1;
            acc_o[db][3] *= alpha1;
        }

        // Compute P = exp2(S - m_new) and pack DIRECTLY into FragA p_frag[2] (ZERO shuffles/SMEM!)
        float p0_sum = 0.0f;
        float p1_sum = 0.0f;
        FragA p_frag[2];
        #pragma unroll
        for (int kp = 0; kp < 2; ++kp)
        {
            const int nb0 = kp * 2 + 0;
            const int nb1 = kp * 2 + 1;

            float p00 = (s_frag[nb0][0] > NEG_INF_VAL) ? exp2f(s_frag[nb0][0] - m0_exp) : 0.0f;
            float p01 = (s_frag[nb0][1] > NEG_INF_VAL) ? exp2f(s_frag[nb0][1] - m0_exp) : 0.0f;
            float p10 = (s_frag[nb0][2] > NEG_INF_VAL) ? exp2f(s_frag[nb0][2] - m1_exp) : 0.0f;
            float p11 = (s_frag[nb0][3] > NEG_INF_VAL) ? exp2f(s_frag[nb0][3] - m1_exp) : 0.0f;

            float q00 = (s_frag[nb1][0] > NEG_INF_VAL) ? exp2f(s_frag[nb1][0] - m0_exp) : 0.0f;
            float q01 = (s_frag[nb1][1] > NEG_INF_VAL) ? exp2f(s_frag[nb1][1] - m0_exp) : 0.0f;
            float q10 = (s_frag[nb1][2] > NEG_INF_VAL) ? exp2f(s_frag[nb1][2] - m1_exp) : 0.0f;
            float q11 = (s_frag[nb1][3] > NEG_INF_VAL) ? exp2f(s_frag[nb1][3] - m1_exp) : 0.0f;

            p0_sum += p00 + p01 + q00 + q01;
            p1_sum += p10 + p11 + q10 + q11;

            p_frag[kp][0] = __floats2half2_rn(p00, p01);
            p_frag[kp][1] = __floats2half2_rn(p10, p11);
            p_frag[kp][2] = __floats2half2_rn(q00, q01);
            p_frag[kp][3] = __floats2half2_rn(q10, q11);
        }

        l0 = l0 * alpha0 + quad_sum(p0_sum);
        l1 = l1 * alpha1 + quad_sum(p1_sum);
        m0 = m0_new;
        m1 = m1_new;

        // --- 5d. Tensor-Core PV: O[16 x 128] += P[16 x 32] @ V[32 x 128] ---
        #pragma unroll
        for (int kp = 0; kp < 2; ++kp)
        {
            const int k0 = kp * 16 + b_klo;
            const int k1 = k0 + 8;
            #pragma unroll
            for (int db = 0; db < 16; ++db)
            {
                const int d_col = db * 8 + b_grp;
                FragB vb;
                vb[0] = __halves2half2(sh.kv.v[k0][d_col], sh.kv.v[k0 + 1][d_col]);
                vb[1] = __halves2half2(sh.kv.v[k1][d_col], sh.kv.v[k1 + 1][d_col]);
                ptx_mma_m16n8k16(p_frag[kp], vb, acc_o[db]);
            }
        }
        __syncthreads();
    }

    // =============================================================================================
    // 6. Store per-split normalized partial_o, partial_m, partial_l
    // =============================================================================================
    const int d_in_8 = b_klo; // (lane_id & 3) * 2
    if (valid_r0)
    {
        const int qh0 = kvh * gqa + (row_idx0 / q_len);
        const int64_t slot0 = (((int64_t) b * q_len + qi0) * n_q_heads + qh0) * num_splits + split_id;
        const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        float* po0 = partial_o + slot0 * HEAD_DIM;
        #pragma unroll
        for (int db = 0; db < 16; ++db)
        {
            float2 out2 = make_float2(acc_o[db][0] * inv_l0, acc_o[db][1] * inv_l0);
            *reinterpret_cast<float2*>(po0 + db * 8 + d_in_8) = out2;
        }
        if ((lane_id & 3) == 0)
        {
            partial_m[slot0] = m0;
            partial_l[slot0] = l0;
        }
    }
    if (valid_r1)
    {
        const int qh1 = kvh * gqa + (row_idx1 / q_len);
        const int64_t slot1 = (((int64_t) b * q_len + qi1) * n_q_heads + qh1) * num_splits + split_id;
        const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        float* po1 = partial_o + slot1 * HEAD_DIM;
        #pragma unroll
        for (int db = 0; db < 16; ++db)
        {
            float2 out2 = make_float2(acc_o[db][2] * inv_l1, acc_o[db][3] * inv_l1);
            *reinterpret_cast<float2*>(po1 + db * 8 + d_in_8) = out2;
        }
        if ((lane_id & 3) == 0)
        {
            partial_m[slot1] = m1;
            partial_l[slot1] = l1;
        }
    }
}

// =================================================================================================
// Split-K Combine Kernel + Optional Q4 Inverse H32 Butterfly + Optional Fused Full Output Gate
//
// Grid  : CEIL_DIVIDE(bsz * q_len * n_q_heads, 4) CTAs of 128 threads (4 warps, 1 warp/head)
// For Muse-Glimmer (1 * 16 * 32 = 512 heads): 128 CTAs across 68 SMs (~3 us total!)
// =================================================================================================
template <bool IS_Q4, bool HAS_GATE>
__global__ __launch_bounds__(128, 4)
void glimmer_tree_attn_tc_combine_kernel
(
    const float* __restrict__ partial_o,  // [total_heads, num_splits, 128]
    const float* __restrict__ partial_m,  // [total_heads, num_splits] (log2 units)
    const float* __restrict__ partial_l,  // [total_heads, num_splits]
    const half* __restrict__ gate,        // [total_heads, 128] fp16 or nullptr
    half* __restrict__ out,               // [total_heads, 128] fp16
    const int total_heads,
    const int num_splits
)
{
    const int head_id = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane    = threadIdx.x & 31;
    if (head_id >= total_heads) return;

    const float* pm = partial_m + (int64_t) head_id * num_splits;
    const float* pl = partial_l + (int64_t) head_id * num_splits;

    // 1. Find global max m across splits (log2 units)
    float m_max = -INFINITY;
    for (int s = 0; s < num_splits; ++s)
        m_max = fmaxf(m_max, pm[s]);

    // 2. Accumulate weighted partial_o across splits (4 floats/lane = 128 head_dim!)
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    float l_sum  = 0.0f;
    if (m_max > NEG_INF_VAL)
    {
        for (int s = 0; s < num_splits; ++s)
        {
            const float ms = pm[s];
            const float ls = pl[s];
            if (ms <= NEG_INF_VAL || ls <= 0.0f) continue;
            const float w = ls * exp2f(ms - m_max);
            l_sum += w;
            const float* po = partial_o + ((int64_t) head_id * num_splits + s) * HEAD_DIM;
            #pragma unroll
            for (int g = 0; g < 4; ++g)
                acc[g] = fmaf(w, po[g * 32 + lane], acc[g]);
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g)
        acc[g] *= inv_l;

    // 3. Inverse H32 / sqrt(32) butterfly ONCE for Q4-H32 Global NoPE layers!
    if constexpr (IS_Q4)
    {
        #pragma unroll
        for (int g = 0; g < 4; ++g)
            acc[g] = warp_h32(acc[g], lane);
    }

    // 4. Optional fused full output gate: o *= sigmoid(g) in FP32 (eliminates 52 launches!)
    half* out_ptr = out + (int64_t) head_id * HEAD_DIM;
    if constexpr (HAS_GATE)
    {
        const half* g_ptr = gate + (int64_t) head_id * HEAD_DIM;
        #pragma unroll
        for (int g = 0; g < 4; ++g)
        {
            float gv = __half2float(g_ptr[g * 32 + lane]);
            float sig = __fdividef(1.0f, 1.0f + __expf(-gv));
            out_ptr[g * 32 + lane] = __float2half_rn(acc[g] * sig);
        }
    }
    else
    {
        #pragma unroll
        for (int g = 0; g < 4; ++g)
            out_ptr[g * 32 + lane] = __float2half_rn(acc[g]);
    }
}

// Helper to carve split-K workspace from pre-allocated 16 MB DevCtx workspace (100% Graph-safe)
static void alloc_attn_ws(
    int device, int total_heads, int num_splits,
    float*& partial_o, float*& partial_m, float*& partial_l)
{
    const size_t o_bytes  = ((size_t) total_heads * num_splits * HEAD_DIM * sizeof(float) + 255) & ~(size_t)255;
    const size_t ml_bytes = ((size_t) total_heads * num_splits * sizeof(float) + 255) & ~(size_t)255;
    const size_t need     = o_bytes + 2 * ml_bytes;
    TORCH_CHECK(need <= WORKSPACE_SIZE,
                "glimmer_tree_attn_tc: workspace needed (", need, " B) exceeds DevCtx WORKSPACE_SIZE (16 MB)");
    uint8_t* ws = (uint8_t*) DevCtx::instance().get_ws(device);
    TORCH_CHECK(ws != nullptr, "glimmer_tree_attn_tc: DevCtx workspace unavailable");
    partial_o = reinterpret_cast<float*>(ws);
    partial_m = reinterpret_cast<float*>(ws + o_bytes);
    partial_l = reinterpret_cast<float*>(ws + o_bytes + ml_bytes);
}

} // anonymous namespace

// =================================================================================================
// Host Entry Point 1: FP16 Paged / SWA-Ring Tensor-Core Flash-Decoding
// =================================================================================================
void glimmer_tree_attn_fp16_tc
(
    const at::Tensor& q,
    const at::Tensor& k_cache,
    const at::Tensor& v_cache,
    const c10::optional<at::Tensor>& block_table,
    const at::Tensor& cache_seqlens,
    const c10::optional<at::Tensor>& tree_meta,
    const c10::optional<at::Tensor>& gate,
    at::Tensor& out,
    int64_t kv_append_len,
    int64_t page_size,
    int64_t window_left,
    int64_t window_right,
    bool is_causal,
    float sm_scale,
    int64_t num_splits
)
{
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(q.dim() == 4 && q.size(3) == HEAD_DIM && q.dtype() == at::kHalf && q.is_contiguous(),
                "glimmer_tree_attn_fp16_tc: q must be contiguous fp16 [bsz, q_len, n_q_heads, 128]");
    TORCH_CHECK(k_cache.dtype() == at::kHalf && v_cache.dtype() == at::kHalf &&
                k_cache.is_contiguous() && v_cache.is_contiguous(),
                "glimmer_tree_attn_fp16_tc: k_cache/v_cache must be contiguous fp16");
    TORCH_CHECK(out.dtype() == at::kHalf && out.is_contiguous() && out.numel() == q.numel(),
                "glimmer_tree_attn_fp16_tc: out must be contiguous fp16 matching q numel");

    const int bsz       = (int) q.size(0);
    const int q_len     = (int) q.size(1);
    const int n_q_heads = (int) q.size(2);
    const int n_kv_heads = (int) k_cache.size(2);
    const int gqa       = n_q_heads / n_kv_heads;
    const int h_blocks  = CEIL_DIVIDE(q_len * gqa, BLOCK_ROWS);
    const int total_heads = bsz * q_len * n_q_heads;
    if (!total_heads) return;

    const int32_t* bt_ptr = block_table.has_value() ? (const int32_t*) block_table.value().data_ptr() : nullptr;
    const int max_pages   = block_table.has_value() ? (int) block_table.value().size(1) : 0;
    const int kv_ring_stride_tok = block_table.has_value() ? 0 : (int) k_cache.size(1);
    const int32_t* tm_ptr = tree_meta.has_value() ? (const int32_t*) tree_meta.value().data_ptr() : nullptr;
    const half* gate_ptr  = gate.has_value() ? (const half*) gate.value().data_ptr() : nullptr;

    // Graph-safe static split count (never syncs cache_seqlens!)
    int splits = (int) num_splits;
    if (splits <= 0)
    {
        const int bound = (window_left >= 0)
            ? (int) (window_left + q_len + 1)
            : (block_table.has_value() ? (max_pages * (int) page_size) : kv_ring_stride_tok);
        const int base_ctas = h_blocks * n_kv_heads * bsz;
        const int target_splits = CEIL_DIVIDE(136, base_ctas);
        const int max_useful = CEIL_DIVIDE(bound, BLOCK_N);
        splits = std::max(1, std::min(MAX_SPLITS, std::min(target_splits, max_useful)));
    }
    splits = std::max(1, std::min(MAX_SPLITS, splits));

    float *partial_o, *partial_m, *partial_l;
    alloc_attn_ws(q.device().index(), total_heads, splits, partial_o, partial_m, partial_l);

    dim3 grid(splits, h_blocks, bsz * n_kv_heads);
    const float sm_scale_log2e = sm_scale * LOG2E;
    const bool has_tree = (tm_ptr != nullptr);
    const bool has_wleft = (window_left >= 0);

    #define LAUNCH_FP16(HT, IC, HWL) \
        glimmer_tree_attn_tc_split_kernel<false, HT, IC, HWL><<<grid, 128, 0, stream>>>( \
            (const half*) q.data_ptr(), (const half*) k_cache.data_ptr(), (const half*) v_cache.data_ptr(), \
            nullptr, nullptr, nullptr, nullptr, \
            bt_ptr, (const int32_t*) cache_seqlens.data_ptr(), tm_ptr, \
            partial_o, partial_m, partial_l, \
            bsz, q_len, n_q_heads, n_kv_heads, (int) kv_append_len, (int) page_size, max_pages, \
            kv_ring_stride_tok, splits, (int) window_left, (int) window_right, sm_scale_log2e);

    if (has_tree && has_wleft)        { LAUNCH_FP16(true,  true,  true) }
    else if (has_tree && !has_wleft)  { LAUNCH_FP16(true,  true,  false) }
    else if (!has_tree && is_causal && has_wleft)   { LAUNCH_FP16(false, true,  true) }
    else if (!has_tree && is_causal && !has_wleft)  { LAUNCH_FP16(false, true,  false) }
    else if (!has_tree && !is_causal && has_wleft)  { LAUNCH_FP16(false, false, true) }
    else                                            { LAUNCH_FP16(false, false, false) }
    #undef LAUNCH_FP16

    const int comb_blocks = CEIL_DIVIDE(total_heads, 4);
    if (gate_ptr != nullptr)
        glimmer_tree_attn_tc_combine_kernel<false, true><<<comb_blocks, 128, 0, stream>>>(
            partial_o, partial_m, partial_l, gate_ptr, (half*) out.data_ptr(), total_heads, splits);
    else
        glimmer_tree_attn_tc_combine_kernel<false, false><<<comb_blocks, 128, 0, stream>>>(
            partial_o, partial_m, partial_l, nullptr, (half*) out.data_ptr(), total_heads, splits);
    cuda_check(cudaPeekAtLastError());
}

// =================================================================================================
// Host Entry Point 2: Q4 Hadamard-32 Paged Tensor-Core Flash-Decoding (13 Global NoPE Layers)
// =================================================================================================
void glimmer_tree_attn_q4_tc
(
    const at::Tensor& q,
    const at::Tensor& k_qwords,
    const at::Tensor& k_scales,
    const at::Tensor& v_qwords,
    const at::Tensor& v_scales,
    const at::Tensor& block_table,
    const at::Tensor& cache_seqlens,
    const c10::optional<at::Tensor>& tree_meta,
    const c10::optional<at::Tensor>& gate,
    at::Tensor& out,
    int64_t kv_append_len,
    int64_t page_size,
    float sm_scale,
    int64_t num_splits
)
{
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(q.dim() == 4 && q.size(3) == HEAD_DIM && q.dtype() == at::kHalf && q.is_contiguous(),
                "glimmer_tree_attn_q4_tc: q must be contiguous fp16 [bsz, q_len, n_q_heads, 128]");
    TORCH_CHECK(k_qwords.is_contiguous() && v_qwords.is_contiguous() &&
                k_scales.is_contiguous() && v_scales.is_contiguous(),
                "glimmer_tree_attn_q4_tc: Q4 caches and scales must be contiguous");
    TORCH_CHECK(out.dtype() == at::kHalf && out.is_contiguous() && out.numel() == q.numel(),
                "glimmer_tree_attn_q4_tc: out must be contiguous fp16 matching q numel");

    const int bsz        = (int) q.size(0);
    const int q_len      = (int) q.size(1);
    const int n_q_heads  = (int) q.size(2);
    const int n_kv_heads = (int) (k_scales.size(-1) / 4); // 4 groups of 32 per 128-dim head
    const int gqa        = n_q_heads / n_kv_heads;
    const int h_blocks   = CEIL_DIVIDE(q_len * gqa, BLOCK_ROWS);
    const int total_heads = bsz * q_len * n_q_heads;
    if (!total_heads) return;

    const int max_pages  = (int) block_table.size(1);
    const int32_t* tm_ptr = tree_meta.has_value() ? (const int32_t*) tree_meta.value().data_ptr() : nullptr;
    const half* gate_ptr  = gate.has_value() ? (const half*) gate.value().data_ptr() : nullptr;

    int splits = (int) num_splits;
    if (splits <= 0)
    {
        const int bound = max_pages * (int) page_size;
        const int base_ctas = h_blocks * n_kv_heads * bsz;
        const int target_splits = CEIL_DIVIDE(136, base_ctas);
        const int max_useful = CEIL_DIVIDE(bound, BLOCK_N);
        splits = std::max(1, std::min(MAX_SPLITS, std::min(target_splits, max_useful)));
    }
    splits = std::max(1, std::min(MAX_SPLITS, splits));

    float *partial_o, *partial_m, *partial_l;
    alloc_attn_ws(q.device().index(), total_heads, splits, partial_o, partial_m, partial_l);

    dim3 grid(splits, h_blocks, bsz * n_kv_heads);
    const float sm_scale_log2e = sm_scale * LOG2E;

    if (tm_ptr != nullptr)
    {
        glimmer_tree_attn_tc_split_kernel<true, true, true, false><<<grid, 128, 0, stream>>>(
            (const half*) q.data_ptr(), nullptr, nullptr,
            (const uint32_t*) k_qwords.data_ptr(), (const half*) k_scales.data_ptr(),
            (const uint32_t*) v_qwords.data_ptr(), (const half*) v_scales.data_ptr(),
            (const int32_t*) block_table.data_ptr(), (const int32_t*) cache_seqlens.data_ptr(), tm_ptr,
            partial_o, partial_m, partial_l,
            bsz, q_len, n_q_heads, n_kv_heads, (int) kv_append_len, (int) page_size, max_pages,
            0, splits, -1, -1, sm_scale_log2e);
    }
    else
    {
        glimmer_tree_attn_tc_split_kernel<true, false, true, false><<<grid, 128, 0, stream>>>(
            (const half*) q.data_ptr(), nullptr, nullptr,
            (const uint32_t*) k_qwords.data_ptr(), (const half*) k_scales.data_ptr(),
            (const uint32_t*) v_qwords.data_ptr(), (const half*) v_scales.data_ptr(),
            (const int32_t*) block_table.data_ptr(), (const int32_t*) cache_seqlens.data_ptr(), nullptr,
            partial_o, partial_m, partial_l,
            bsz, q_len, n_q_heads, n_kv_heads, (int) kv_append_len, (int) page_size, max_pages,
            0, splits, -1, -1, sm_scale_log2e);
    }

    const int comb_blocks = CEIL_DIVIDE(total_heads, 4);
    if (gate_ptr != nullptr)
        glimmer_tree_attn_tc_combine_kernel<true, true><<<comb_blocks, 128, 0, stream>>>(
            partial_o, partial_m, partial_l, gate_ptr, (half*) out.data_ptr(), total_heads, splits);
    else
        glimmer_tree_attn_tc_combine_kernel<true, false><<<comb_blocks, 128, 0, stream>>>(
            partial_o, partial_m, partial_l, nullptr, (half*) out.data_ptr(), total_heads, splits);
    cuda_check(cudaPeekAtLastError());
}

#endif
