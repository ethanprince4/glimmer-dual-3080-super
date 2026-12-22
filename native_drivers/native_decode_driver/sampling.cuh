/*
MIT License

Copyright (c) 2025 Turboderp

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
#pragma once
// ExLlamaV3 1.7.5 generator/sampling_fused.cu, device portion only.
// The caller provides one RNG seed per speculative node, not one seed per batch.
#include <cuda_fp16.h>
#include <curand_kernel.h>
#include <climits>
#include <limits>
#define FUSED_SAMPLER_MAX_BLOCKS 128

// Histogram buffer geometry for mode 3 (top-K/top-P): per row, a coarse and a refinement
// histogram (u64 mass[BUCKETS] + u32 count[BUCKETS] each) plus a control block
#define FUSED_SAMPLER_HIST_BUCKETS 1024
#define FUSED_SAMPLER_HIST_STRIDE (2 * FUSED_SAMPLER_HIST_BUCKETS * 12 + 64)

// Filter flag bits for mode 3
#define FUSED_SAMPLER_F_TOPK 1
#define FUSED_SAMPLER_F_TOPP 2
#define FUSED_SAMPLER_F_MINP 4
struct ValIdx
{
    float val;
    int idx;
};
__device__ inline float warp_reduce_max_f(float v)
{
    for (int offset = 32 >> 1; offset > 0; offset >>= 1)
    {
        float other_v = __shfl_down_sync(0xffffffff, v, offset);
        v = fmaxf(v, other_v);
    }
    return v;
}
// Fused terminal sampling step for collapsed sampler stacks. Computes, in one pass over the
// logits, the equivalent of the temperature/min-P/Gumbel pipelines without materializing a
// softmax:
//
//   p_i >= min_p * p_max                    <=>  l_i >= M + ln(min_p),  M = max(l)
//   softmax(l)^(1/T) renormalized           <=>  softmax(l / T)
//   categorical sample from softmax(l / T)  ==   argmax(l_i / T + g_i), g_i ~ Gumbel(0, 1)
//
// Modes:
//   0: greedy argmax (temperature/min-P have no effect on the winner)
//   1: Gumbel sample of softmax(l / T)
//   2: Gumbel sample of softmax(l / T) restricted to { i : l_i >= M + minp_log }, where
//      minp_log = ln(min_p) if min-P precedes temperature in the stack, T * ln(min_p) if it
//      follows it
//
// The Gumbel noise stream matches gumbel_noise_f16/f32/log (Philox keyed on (random, index)),
// so a collapsed stack picks the same token as the uncollapsed reference for the same rand_u32,
// up to float rounding at exact ties. The optional additive logit mask (half, one row or bsz
// rows) replaces the logits + logit_mask add on the Python side; indices at or beyond the mask
// width count as masked out, matching the -inf padding semantics of the eager path.

namespace
{

constexpr float FS_NEG_INF = -std::numeric_limits<float>::infinity();

#define FS_THREADS 256

inline __device__ float fs_gumbel(float x)
{
    x = fminf(x, 0.99999994f);  // Largest float32 < 1.0
    return -__logf(fmaxf(-__logf(fmaxf(x, 1e-20)), 1e-20));
}

inline __device__ float fs_to_float(half x) { return __half2float(x); }
inline __device__ float fs_to_float(float x) { return x; }

// Apply the optional additive half mask or packed bitmask (bit clear = token masked out) to one
// logit. At most one of row_mask/row_bits is non-null.
inline __device__ float fs_mask(float x, const half* row_mask, const uint32_t* row_bits, int i)
{
    if (row_mask)
        x += fs_to_float(row_mask[i]);
    else if (row_bits && !((row_bits[i >> 5] >> (i & 31)) & 1))
        x = FS_NEG_INF;
    return x;
}

// Argmax reduction preferring the lowest index among equal values, so the block/grid split
// cannot change which of two tied logits wins (and greedy mode matches a sequential scan)

inline __device__ void fs_amax_first(ValIdx& a, float val, int idx)
{
    if (val > a.val || (val == a.val && idx < a.idx))
    {
        a.val = val;
        a.idx = idx;
    }
}

inline __device__ float fs_block_reduce_max(float v)
{
    __shared__ float shared[FS_THREADS / 32];

    int lane_id = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;

    v = warp_reduce_max_f(v);

    if (lane_id == 0) shared[warp_id] = v;
    __syncthreads();

    if (warp_id == 0)
    {
        v = lane_id < FS_THREADS / 32 ? shared[lane_id] : FS_NEG_INF;
        v = warp_reduce_max_f(v);
    }
    return v;
}

inline __device__ ValIdx fs_warp_reduce_argmax_first(ValIdx v)
{
    for (int offset = 32 >> 1; offset > 0; offset >>= 1)
    {
        float other_val = __shfl_down_sync(0xffffffff, v.val, offset);
        int other_idx = __shfl_down_sync(0xffffffff, v.idx, offset);
        fs_amax_first(v, other_val, other_idx);
    }
    return v;
}

inline __device__ ValIdx fs_block_reduce_argmax_first(ValIdx v)
{
    __shared__ ValIdx shared[FS_THREADS / 32];

    int lane_id = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;

    v = fs_warp_reduce_argmax_first(v);

    if (lane_id == 0) shared[warp_id] = v;
    __syncthreads();

    if (warp_id == 0)
    {
        v = lane_id < FS_THREADS / 32 ? shared[lane_id] : ValIdx{ FS_NEG_INF, INT_MAX };
        v = fs_warp_reduce_argmax_first(v);
    }
    return v;
}

// Pass 1 (mode 2 only): per-block partial max of the (masked) logits

template <typename T>
__global__ __launch_bounds__(FS_THREADS)
void fs_partial_max_kernel
(
    const T* __restrict__ logits,               // (bsz, dim)
    const half* __restrict__ mask,              // (1 or bsz, >= size) or nullptr
    const uint32_t* __restrict__ bits,          // (1 or bsz, bits_words) or nullptr
    float* __restrict__ ws_max,                 // (bsz, num_blocks)
    const int dim,
    const int size,
    const int num_blocks,
    const bool mask_per_row,
    const int bits_words
)
{
    int row = blockIdx.y;
    const T* row_logits = logits + (size_t) row * dim;
    const half* row_mask = mask ? mask + (mask_per_row ? (size_t) row * dim : 0) : nullptr;
    const uint32_t* row_bits = bits ? bits + (mask_per_row ? (size_t) row * bits_words : 0) : nullptr;

    float m = FS_NEG_INF;
    for (int i = blockIdx.x * FS_THREADS + threadIdx.x; i < size; i += num_blocks * FS_THREADS)
    {
        float x = fs_to_float(row_logits[i]);
        x = fs_mask(x, row_mask, row_bits, i);
        m = fmaxf(m, x);
    }
    m = fs_block_reduce_max(m);
    if (threadIdx.x == 0)
        ws_max[row * num_blocks + blockIdx.x] = m;
}

// Mode 3 (top-K/top-P): histogram select. The logits are bucketed by depth below the max in
// filter-temperature units over FS_HIST_RANGE nats (everything deeper has relative probability
// < e^-FS_HIST_RANGE and is clamped into the last bucket). Mass is accumulated as 2^40
// fixed-point exp((l - M) / T_filter) in u64, so atomic accumulation order cannot change the
// result (deterministic) and the summation error (<= 0.5 per element against a >= 2^40 total)
// is far below fp32 cumsum error.
//
// All the truncations keep top segments of the same ordering, so the composite kept set is
// { i : bin(l_i) <= bound } for one lexicographic (bucket, sub-bucket) bound. The select
// runs in rounds: the coarse histogram
// locates the boundary bucket for the binding criterion, a refinement pass re-histograms just
// that bucket into 1024 sub-buckets (FS_HIST_RANGE / 1024^2 = 1/32768 nat, finer than fp16
// ULP at practical logit magnitudes, so exact for fp16 logits), and the next select round
// resolves the exact threshold. Top-K refines first, because top-P's target is p times the
// mass of the top-K-truncated set; the exact target then locates the top-P crossing either
// inside the already-refined bucket or in an earlier bucket, which gets its own refinement
// round. For top-P the crossing sub-bucket is kept, matching the eager rule that the token
// crossing the cumulative sum is included. Its tokens are ties (exact for fp16 logits, within
// a sub-bucket otherwise), of which the sort-order truncation would keep only the
// k = ceil(remaining mass / per-token mass) that the cumulative sum passes through; the bin is
// kept whole but its tokens get ln(k / n) added to the sampling objective, so the bin as a
// whole weighs as much as k of its tokens and the sample picks uniformly among the ties (a
// crossing among many ties then cannot widen the kept set by more than one token's weight). For top-K the tokens tied at the exact cutoff are all
// kept, except that a cutoff inside the clamped tail drops the tail.

#define FS_HIST_RANGE 32.0f
#define FS_MASS_SCALE 1099511627776.0f  // 2^40
#define FS_NB FUSED_SAMPLER_HIST_BUCKETS

// Refinement status in the per-row control block
#define FS_ST_DONE 0        // ctrl->keep_b/keep_s are final
#define FS_ST_REFINE_K 1    // refinement of the top-K boundary bucket pending
#define FS_ST_REFINE_P 2    // refinement of the top-P crossing bucket pending

struct FSCtrl
{
    float m;                // global (masked) max logit
    unsigned int status;
    unsigned int ref_bucket;// coarse bucket to refine / being consumed
    unsigned int k_rem;     // top-K: kept slots remaining within the refined bucket
    unsigned int keep_b;    // kept-set bound: lexicographically (bucket, sub-bucket) <=
    unsigned int keep_s;    //   (keep_b, keep_s), evaluated with the exact binning expression
    unsigned long long target;  // top-P: fixed-point mass target over the kept set
    unsigned int part_b;    // top-P crossing bin kept in part (part_b = FS_NB if none): its
    unsigned int part_s;    //   tokens' sampling objective gets part_bias = ln(k / n) added
    float part_bias;
};

inline __device__ unsigned long long* fs_hist_mass(uint8_t* hist, int row, int level)
{
    return (unsigned long long*) (hist + (size_t) row * FUSED_SAMPLER_HIST_STRIDE + level * FS_NB * 12);
}
inline __device__ unsigned int* fs_hist_count(uint8_t* hist, int row, int level)
{
    return (unsigned int*) (fs_hist_mass(hist, row, level) + FS_NB);
}
inline __device__ FSCtrl* fs_hist_ctrl(uint8_t* hist, int row)
{
    return (FSCtrl*) (hist + (size_t) row * FUSED_SAMPLER_HIST_STRIDE + 2 * FS_NB * 12);
}
// Element bin under the shared binning expression; every kernel (histogram, refinement,
// argmax) uses this same fp32 arithmetic, so the partition is bit-identical everywhere and no
// threshold is ever reconstructed from bucket-edge arithmetic
inline __device__ void fs_bin(float x, float m, float bucket_scale, int& b, int& s)
{
    float db = (m - x) * bucket_scale;
    b = min((int) db, FS_NB - 1);
    s = min(max((int) ((db - (float) b) * (float) FS_NB), 0), FS_NB - 1);
}

// Coarse pass: bin all (masked, min-P-filtered) elements by depth below the max

template <typename T>
__global__ __launch_bounds__(FS_THREADS)
void fs_histogram_kernel
(
    const T* __restrict__ logits,               // (bsz, dim)
    const half* __restrict__ mask,              // (1 or bsz, >= size) or nullptr
    const uint32_t* __restrict__ bits,          // (1 or bsz, bits_words) or nullptr
    const float* __restrict__ ws_max,           // (bsz, num_blocks) partial maxes
    uint8_t* __restrict__ hist,                 // FUSED_SAMPLER_HIST_STRIDE per row, zeroed
    const int dim,
    const int size,
    const int num_blocks,
    const bool mask_per_row,
    const int bits_words,
    const int filters,
    const float minp_log,
    const float inv_temp_filter
)
{
    int row = blockIdx.y;
    const T* row_logits = logits + (size_t) row * dim;
    const half* row_mask = mask ? mask + (mask_per_row ? (size_t) row * dim : 0) : nullptr;
    const uint32_t* row_bits = bits ? bits + (mask_per_row ? (size_t) row * bits_words : 0) : nullptr;

    float m = FS_NEG_INF;
    for (int j = threadIdx.x; j < num_blocks; j += FS_THREADS)
        m = fmaxf(m, ws_max[row * num_blocks + j]);
    m = fs_block_reduce_max(m);
    __shared__ float sh_m;
    if (threadIdx.x == 0)
    {
        sh_m = m;
        if (blockIdx.x == 0)
            fs_hist_ctrl(hist, row)->m = m;
    }

    __shared__ unsigned int sh_cnt[FS_NB];
    __shared__ unsigned long long sh_mass[FS_NB];
    for (int b = threadIdx.x; b < FS_NB; b += FS_THREADS)
    {
        sh_cnt[b] = 0;
        sh_mass[b] = 0;
    }
    __syncthreads();

    m = sh_m;
    float minp_threshold = (filters & FUSED_SAMPLER_F_MINP) ? m + minp_log : FS_NEG_INF;
    float bucket_scale = (float) FS_NB / FS_HIST_RANGE * inv_temp_filter;

    for (int i = blockIdx.x * FS_THREADS + threadIdx.x; i < size; i += num_blocks * FS_THREADS)
    {
        float x = fs_to_float(row_logits[i]);
        x = fs_mask(x, row_mask, row_bits, i);
        if (x < minp_threshold || x == FS_NEG_INF) continue;
        int b, s;
        fs_bin(x, m, bucket_scale, b, s);
        float w = __expf((x - m) * inv_temp_filter);
        atomicAdd(&sh_cnt[b], 1u);
        atomicAdd(&sh_mass[b], (unsigned long long) (w * FS_MASS_SCALE + 0.5f));
    }
    __syncthreads();

    unsigned long long* g_mass = fs_hist_mass(hist, row, 0);
    unsigned int* g_cnt = fs_hist_count(hist, row, 0);
    for (int b = threadIdx.x; b < FS_NB; b += FS_THREADS)
    {
        if (sh_cnt[b]) atomicAdd(&g_cnt[b], sh_cnt[b]);
        if (sh_mass[b]) atomicAdd(&g_mass[b], sh_mass[b]);
    }
}

// Refinement pass: re-bin the elements of ctrl->ref_bucket into 1024 sub-buckets. Elements are
// assigned to coarse buckets with the exact same expression as the coarse pass, so the
// partition is identical.

template <typename T>
__global__ __launch_bounds__(FS_THREADS)
void fs_histogram_refine_kernel
(
    const T* __restrict__ logits,
    const half* __restrict__ mask,
    const uint32_t* __restrict__ bits,
    uint8_t* __restrict__ hist,
    const int dim,
    const int size,
    const int num_blocks,
    const bool mask_per_row,
    const int bits_words,
    const int filters,
    const float minp_log,
    const float inv_temp_filter
)
{
    int row = blockIdx.y;
    FSCtrl* ctrl = fs_hist_ctrl(hist, row);
    if (ctrl->status == FS_ST_DONE) return;
    int ref_bucket = ctrl->ref_bucket;
    float m = ctrl->m;

    const T* row_logits = logits + (size_t) row * dim;
    const half* row_mask = mask ? mask + (mask_per_row ? (size_t) row * dim : 0) : nullptr;
    const uint32_t* row_bits = bits ? bits + (mask_per_row ? (size_t) row * bits_words : 0) : nullptr;

    __shared__ unsigned int sh_cnt[FS_NB];
    __shared__ unsigned long long sh_mass[FS_NB];
    for (int b = threadIdx.x; b < FS_NB; b += FS_THREADS)
    {
        sh_cnt[b] = 0;
        sh_mass[b] = 0;
    }
    __syncthreads();

    float minp_threshold = (filters & FUSED_SAMPLER_F_MINP) ? m + minp_log : FS_NEG_INF;
    float bucket_scale = (float) FS_NB / FS_HIST_RANGE * inv_temp_filter;

    for (int i = blockIdx.x * FS_THREADS + threadIdx.x; i < size; i += num_blocks * FS_THREADS)
    {
        float x = fs_to_float(row_logits[i]);
        x = fs_mask(x, row_mask, row_bits, i);
        if (x < minp_threshold || x == FS_NEG_INF) continue;
        int b, s;
        fs_bin(x, m, bucket_scale, b, s);
        if (b != ref_bucket) continue;
        float w = __expf((x - m) * inv_temp_filter);
        atomicAdd(&sh_cnt[s], 1u);
        atomicAdd(&sh_mass[s], (unsigned long long) (w * FS_MASS_SCALE + 0.5f));
    }
    __syncthreads();

    unsigned long long* g_mass = fs_hist_mass(hist, row, 1);
    unsigned int* g_cnt = fs_hist_count(hist, row, 1);
    for (int b = threadIdx.x; b < FS_NB; b += FS_THREADS)
    {
        if (sh_cnt[b]) atomicAdd(&g_cnt[b], sh_cnt[b]);
        if (sh_mass[b]) atomicAdd(&g_mass[b], sh_mass[b]);
    }
}

// Select rounds. One block per row; phase 0 consumes the coarse histogram, phase 1 consumes a
// refinement (and may schedule the top-P refinement round). Inclusive scans use a sequential
// per-thread slice plus a Hillis-Steele scan of the per-thread totals.

inline __device__ void fs_scan_1024
(
    const unsigned int* __restrict__ g_cnt,
    const unsigned long long* __restrict__ g_mass,
    unsigned int* sh_c,                         // FS_THREADS
    unsigned long long* sh_ms,                  // FS_THREADS
    unsigned int* cum_c,                        // FS_NB
    unsigned long long* cum_m                   // FS_NB
)
{
    constexpr int PER_THREAD = FS_NB / FS_THREADS;
    int t = threadIdx.x;

    unsigned int lc[PER_THREAD];
    unsigned long long lm[PER_THREAD];
    unsigned int csum = 0;
    unsigned long long msum = 0;
    #pragma unroll
    for (int j = 0; j < PER_THREAD; ++j)
    {
        csum += g_cnt[t * PER_THREAD + j];
        msum += g_mass[t * PER_THREAD + j];
        lc[j] = csum;
        lm[j] = msum;
    }
    sh_c[t] = csum;
    sh_ms[t] = msum;
    __syncthreads();
    for (int offset = 1; offset < FS_THREADS; offset <<= 1)
    {
        unsigned int c = t >= offset ? sh_c[t - offset] : 0;
        unsigned long long ms = t >= offset ? sh_ms[t - offset] : 0;
        __syncthreads();
        sh_c[t] += c;
        sh_ms[t] += ms;
        __syncthreads();
    }
    unsigned int c_prefix = t > 0 ? sh_c[t - 1] : 0;
    unsigned long long m_prefix = t > 0 ? sh_ms[t - 1] : 0;
    #pragma unroll
    for (int j = 0; j < PER_THREAD; ++j)
    {
        cum_c[t * PER_THREAD + j] = lc[j] + c_prefix;
        cum_m[t * PER_THREAD + j] = lm[j] + m_prefix;
    }
    __syncthreads();
}

// First cumulative-mass position strictly exceeding target (FS_NB if none): the crossing
// bucket
inline __device__ int fs_find_crossing
(
    const unsigned long long* cum_m,
    unsigned long long target,
    int limit,
    int* sh_res
)
{
    constexpr int PER_THREAD = FS_NB / FS_THREADS;
    int t = threadIdx.x;
    if (t == 0) *sh_res = limit;
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < PER_THREAD; ++j)
    {
        int b = t * PER_THREAD + j;
        if (b >= limit) continue;
        unsigned long long prev = b > 0 ? cum_m[b - 1] : 0;
        if (prev <= target && cum_m[b] > target)
            atomicMin(sh_res, b);
    }
    __syncthreads();
    return *sh_res;
}

__global__ __launch_bounds__(FS_THREADS)
void fs_select_kernel
(
    uint8_t* __restrict__ hist,
    const int phase,                            // 0: coarse, 1: consume refinement
    const int filters,
    const int top_k,
    const float top_p,
    const float minp_log,
    const float inv_temp_filter
)
{
    constexpr int PER_THREAD = FS_NB / FS_THREADS;
    int row = blockIdx.x;
    int t = threadIdx.x;
    FSCtrl* ctrl = fs_hist_ctrl(hist, row);
    if (phase == 1 && ctrl->status == FS_ST_DONE) return;

    __shared__ unsigned int sh_c[FS_THREADS];
    __shared__ unsigned long long sh_ms[FS_THREADS];
    __shared__ unsigned int cum_c[FS_NB];
    __shared__ unsigned long long cum_m[FS_NB];
    __shared__ int sh_res;

    // Tighten the kept-set bound (thread 0 only)
    auto bound_min = [&](unsigned int b, unsigned int s)
    {
        if (b < ctrl->keep_b || (b == ctrl->keep_b && s < ctrl->keep_s))
        {
            ctrl->keep_b = b;
            ctrl->keep_s = s;
        }
    };
    // Bound from a dropped crossing bin (b, s): keep everything lexicographically before it
    auto bound_drop_crossing = [&](int b, int s)
    {
        if (s > 0)      bound_min(b, s - 1);
        else if (b > 0) bound_min(b - 1, FS_NB - 1);
        else            bound_min(0, 0);  // the top token is always kept (with its exact ties)
    };
    // Bound from an included top-P crossing bin (b, s) holding n tied tokens of total mass
    // `mass`, with `rem` of the target still to cover at its start: keep the bin, weighted down
    // to the k = ceil(rem / (mass / n)) tokens the sort-order cumulative sum passes through. A
    // target met exactly at the bin's start (rem = 0) needs none of it
    auto bound_include_crossing = [&](int b, int s, unsigned int n, unsigned long long mass,
                                      unsigned long long rem)
    {
        if (rem == 0)
        {
            bound_drop_crossing(b, s);
            return;
        }
        bound_min(b, s);
        double k = ceil((double) rem * (double) n / (double) mass);
        k = fmin(fmax(k, 1.0), (double) n);
        if (k < (double) n)
        {
            ctrl->part_b = b;
            ctrl->part_s = s;
            ctrl->part_bias = (float) log(k / (double) n);
        }
    };

    if (phase == 0)
    {
        if (t == 0)
        {
            ctrl->keep_b = FS_NB - 1;
            ctrl->keep_s = FS_NB - 1;
            ctrl->part_b = FS_NB;
            ctrl->part_s = 0;
            ctrl->part_bias = 0.0f;
        }
        fs_scan_1024(fs_hist_count(hist, row, 0), fs_hist_mass(hist, row, 0), sh_c, sh_ms, cum_c, cum_m);
        unsigned long long total = cum_m[FS_NB - 1];

        // Top-K boundary bucket. A crossing in the last bucket is refined like any other: the
        // refinement separates the bucket's in-range elements, and the clamped tail lands in its
        // last sub-bucket, which the refined select drops
        int b_k = FS_NB;
        if (filters & FUSED_SAMPLER_F_TOPK)
        {
            if (t == 0) sh_res = FS_NB;
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < PER_THREAD; ++j)
            {
                int b = t * PER_THREAD + j;
                unsigned int prev = b > 0 ? cum_c[b - 1] : 0;
                if (prev < (unsigned int) top_k && cum_c[b] >= (unsigned int) top_k)
                    atomicMin(&sh_res, b);
            }
            __syncthreads();
            b_k = sh_res;
        }
        if (b_k < FS_NB)
        {
            // Refine the top-K bucket first; top-P needs the exact truncated mass
            if (t == 0)
            {
                ctrl->ref_bucket = b_k;
                ctrl->k_rem = (unsigned int) top_k - (b_k > 0 ? cum_c[b_k - 1] : 0);
                ctrl->status = FS_ST_REFINE_K;
            }
            return;
        }

        // Top-K absent or non-binding: the top-P target over the full mass is already exact
        if (filters & FUSED_SAMPLER_F_TOPP)
        {
            unsigned long long target = (unsigned long long) ((double) top_p * (double) total);
            int b_p = fs_find_crossing(cum_m, target, FS_NB, &sh_res);
            if (b_p >= FS_NB - 1)
            {
                // Crossing in the clamped tail bucket (or none): drop at most that bucket, whose
                // tokens are not ties and weigh next to nothing
                if (t == 0)
                {
                    if (b_p == FS_NB - 1) bound_drop_crossing(FS_NB - 1, 0);
                    ctrl->status = FS_ST_DONE;
                }
                return;
            }
            if (t == 0)
            {
                ctrl->ref_bucket = b_p;
                ctrl->target = target - (b_p > 0 ? cum_m[b_p - 1] : 0);
                ctrl->status = FS_ST_REFINE_P;
            }
            return;
        }

        if (t == 0) ctrl->status = FS_ST_DONE;
        return;
    }

    // Phase 1: consume a refinement round
    int status = ctrl->status;
    int rb = ctrl->ref_bucket;

    if (status == FS_ST_REFINE_K)
    {
        fs_scan_1024(fs_hist_count(hist, row, 1), fs_hist_mass(hist, row, 1), sh_c, sh_ms, cum_c, cum_m);

        // Exact top-K cutoff: first sub-bucket where the count within the bucket reaches
        // k_rem; ties at the cutoff value share its sub-bucket and are all kept
        unsigned int k_rem = ctrl->k_rem;
        if (t == 0) sh_res = FS_NB - 1;
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < PER_THREAD; ++j)
        {
            int b = t * PER_THREAD + j;
            unsigned int prev = b > 0 ? cum_c[b - 1] : 0;
            if (prev < k_rem && cum_c[b] >= k_rem)
                atomicMin(&sh_res, b);
        }
        __syncthreads();
        int s_k = sh_res;

        // A cutoff inside the clamped tail (the last sub-bucket of the last bucket: everything
        // FS_HIST_RANGE nats or more below the max) drops the tail rather than keeping all of it.
        // Those tokens have relative weight below e^-FS_HIST_RANGE at the filter temperature, and
        // ordering them would take another pass, so the kept set then holds fewer than k tokens
        bool drop_tail = rb == FS_NB - 1 && s_k == FS_NB - 1;
        unsigned long long kept_mass_rb = drop_tail ? (s_k > 0 ? cum_m[s_k - 1] : 0) : cum_m[s_k];
        if (t == 0)
        {
            if (drop_tail) bound_drop_crossing(rb, s_k);
            else bound_min(rb, s_k);
        }

        if (!(filters & FUSED_SAMPLER_F_TOPP))
        {
            if (t == 0) ctrl->status = FS_ST_DONE;
            return;
        }

        // Exact top-P target over the top-K-truncated set
        fs_scan_1024(fs_hist_count(hist, row, 0), fs_hist_mass(hist, row, 0), sh_c, sh_ms, cum_c, cum_m);
        unsigned long long below = rb > 0 ? cum_m[rb - 1] : 0;
        unsigned long long z1 = below + kept_mass_rb;
        unsigned long long target = (unsigned long long) ((double) top_p * (double) z1);

        int b_p = fs_find_crossing(cum_m, target, rb + 1, &sh_res);
        if (b_p >= rb)
        {
            // Crossing lands in the already-refined bucket (target < z1 <= cum_m[rb]), so
            // resolve it against the level-1 histogram. Serial search by thread 0: 1024
            // sub-buckets, only runs in this corner case
            if (t == 0)
            {
                unsigned long long sub_target = target - below;
                const unsigned long long* g_mass1 = fs_hist_mass(hist, row, 1);
                const unsigned int* g_cnt1 = fs_hist_count(hist, row, 1);
                unsigned long long prev = 0, acc = 0;
                int s_p = FS_NB;
                for (int s = 0; s < FS_NB; ++s)
                {
                    acc += g_mass1[s];
                    if (prev <= sub_target && acc > sub_target) { s_p = s; break; }
                    prev = acc;
                }
                if (s_p < FS_NB)
                    bound_include_crossing(rb, s_p, g_cnt1[s_p], g_mass1[s_p], sub_target - prev);
                ctrl->status = FS_ST_DONE;
            }
            return;
        }

        // Crossing in an earlier bucket: schedule the top-P refinement round
        if (t == 0)
        {
            ctrl->ref_bucket = b_p;
            ctrl->target = target - (b_p > 0 ? cum_m[b_p - 1] : 0);
            ctrl->status = FS_ST_REFINE_P;
        }
        // Zero the sub-histogram for the next refinement pass
        __syncthreads();
        unsigned long long* g_mass1 = fs_hist_mass(hist, row, 1);
        unsigned int* g_cnt1 = fs_hist_count(hist, row, 1);
        for (int b = t; b < FS_NB; b += FS_THREADS)
        {
            g_mass1[b] = 0;
            g_cnt1[b] = 0;
        }
        return;
    }

    if (status == FS_ST_REFINE_P)
    {
        fs_scan_1024(fs_hist_count(hist, row, 1), fs_hist_mass(hist, row, 1), sh_c, sh_ms, cum_c, cum_m);
        unsigned long long sub_target = ctrl->target;
        int s_p = fs_find_crossing(cum_m, sub_target, FS_NB, &sh_res);
        if (t == 0)
        {
            if (s_p < FS_NB)
            {
                unsigned long long prev_m = s_p > 0 ? cum_m[s_p - 1] : 0;
                unsigned int prev_c = s_p > 0 ? cum_c[s_p - 1] : 0;
                bound_include_crossing(rb, s_p, cum_c[s_p] - prev_c, cum_m[s_p] - prev_m, sub_target - prev_m);
            }
            ctrl->status = FS_ST_DONE;
        }
        return;
    }
}

// Pass 2: per-block partial argmax of the sampling objective. Mode 2 first recovers the global
// max from the pass 1 partials (each block redundantly reduces num_blocks values, which is far
// cheaper than a separate kernel launch); mode 3 reads the threshold selected from the
// histogram instead

template <typename T, int MODE>
__global__ __launch_bounds__(FS_THREADS)
void fs_partial_argmax_kernel
(
    const T* __restrict__ logits,               // (bsz, dim)
    const half* __restrict__ mask,              // (1 or bsz, >= size) or nullptr
    const uint32_t* __restrict__ bits,          // (1 or bsz, bits_words) or nullptr
    const float* __restrict__ ws_max,           // (bsz, num_blocks), mode 2 only
    ValIdx* __restrict__ ws_vi,                 // (bsz, num_blocks)
    const uint8_t* __restrict__ hist,           // mode 3 only (selected kept-set bound)
    const int dim,
    const int size,
    const int num_blocks,
    const bool mask_per_row,
    const int bits_words,
    const float inv_temp,
    const float minp_log,
    const int filters,
    const float inv_temp_filter,
    const uint32_t* row_seeds, const int* consumed
)
{
    int row = blockIdx.y;
    const T* row_logits = logits + (size_t) row * dim;
    const half* row_mask = mask ? mask + (mask_per_row ? (size_t) row * dim : 0) : nullptr;
    const uint32_t* row_bits = bits ? bits + (mask_per_row ? (size_t) row * bits_words : 0) : nullptr;

    float threshold = FS_NEG_INF;
    if constexpr (MODE == 2)
    {
        float m = FS_NEG_INF;
        for (int j = threadIdx.x; j < num_blocks; j += FS_THREADS)
            m = fmaxf(m, ws_max[row * num_blocks + j]);
        m = fs_block_reduce_max(m);
        __shared__ float sh_m;
        if (threadIdx.x == 0) sh_m = m;
        __syncthreads();
        threshold = sh_m + minp_log;
    }

    // Mode 3 keeps elements by their (bucket, sub-bucket) bin, evaluated with the exact
    // expression the histogram passes used, so the kept set matches the select bit-exactly
    float fs3_m = 0.0f, fs3_scale = 0.0f, fs3_pbias = 0.0f;
    unsigned int fs3_kb = 0, fs3_ks = 0, fs3_pb = FS_NB, fs3_ps = 0;
    if constexpr (MODE == 3)
    {
        const FSCtrl* ctrl = fs_hist_ctrl((uint8_t*) hist, row);
        fs3_m = ctrl->m;
        fs3_kb = ctrl->keep_b;
        fs3_ks = ctrl->keep_s;
        fs3_pb = ctrl->part_b;
        fs3_ps = ctrl->part_s;
        fs3_pbias = ctrl->part_bias;
        fs3_scale = (float) FS_NB / FS_HIST_RANGE * inv_temp_filter;
        if (filters & FUSED_SAMPLER_F_MINP)
            threshold = fs3_m + minp_log;
    }

    ValIdx best = { FS_NEG_INF, INT_MAX };
    for (int i = blockIdx.x * FS_THREADS + threadIdx.x; i < size; i += num_blocks * FS_THREADS)
    {
        float x = fs_to_float(row_logits[i]);
        x = fs_mask(x, row_mask, row_bits, i);

        float v;
        if constexpr (MODE == 0)
        {
            v = x;
        }
        else
        {
            if (MODE >= 2 && x < threshold) continue;
            float bias = 0.0f;
            if (MODE == 3)
            {
                int b = 0, s = 0;
                if (x != fs3_m)
                {
                    if (x == FS_NEG_INF) continue;
                    fs_bin(x, fs3_m, fs3_scale, b, s);
                    if ((unsigned int) b > fs3_kb ||
                        ((unsigned int) b == fs3_kb && (unsigned int) s > fs3_ks)) continue;
                }
                if ((unsigned int) b == fs3_pb && (unsigned int) s == fs3_ps) bias = fs3_pbias;
            }
            // Same noise stream as the gumbel_noise_* kernels: Philox keyed on (random, flat
            // index over the batch), independent per element, so skipped elements don't shift
            // anyone else's noise
            curandStatePhilox4_32_10_t rng;
            curand_init(row_seeds[*consumed + row], (uint64_t)i, 0, &rng);
            v = x * inv_temp + fs_gumbel(curand_uniform(&rng)) + bias;
        }
        fs_amax_first(best, v, i);
    }

    best = fs_block_reduce_argmax_first(best);
    if (threadIdx.x == 0)
        ws_vi[row * num_blocks + blockIdx.x] = best;
}

// Pass 3: reduce the per-block winners to one token index per row

__global__ __launch_bounds__(FUSED_SAMPLER_MAX_BLOCKS)
void fs_finalize_kernel
(
    const ValIdx* __restrict__ ws_vi,           // (bsz, num_blocks)
    uint64_t* __restrict__ out,                 // (bsz, 1)
    const int num_blocks
)
{
    int row = blockIdx.x;

    ValIdx v = threadIdx.x < num_blocks ?
        ws_vi[row * num_blocks + threadIdx.x] :
        ValIdx{ FS_NEG_INF, INT_MAX };

    __shared__ ValIdx shared[FUSED_SAMPLER_MAX_BLOCKS / 32];
    int lane_id = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;
    v = fs_warp_reduce_argmax_first(v);
    if (lane_id == 0) shared[warp_id] = v;
    __syncthreads();
    if (warp_id == 0)
    {
        v = lane_id < FUSED_SAMPLER_MAX_BLOCKS / 32 ? shared[lane_id] : ValIdx{ FS_NEG_INF, INT_MAX };
        v = fs_warp_reduce_argmax_first(v);
        if (lane_id == 0)
            out[row] = v.idx == INT_MAX ? 0 : (uint64_t) v.idx;
    }
}

}  // namespace
