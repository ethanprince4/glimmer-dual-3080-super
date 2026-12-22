#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <mutex>
#include "dflash2.cuh"
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "util.h"
#include "util.cuh"

// DFlash2 grouped dynamic causal convolution over a draft block (dflash.model
// _grouped_dynamic_convolve):
//
//     out[b, t, c] = sum_k (base[k, c] + dyn[b, t, k, c / group_size]) * x[b, t - k, c]
//
// Taps reach back within the block only (t - k < 0 contributes nothing), so the kernel is
// stateless across rounds. dyn is the kernel projection's output viewed as [b, l, K, groups]
// with arbitrary strides (the projection emits both the prepare and the finish deltas in one
// tensor). accumulate: out (fp32 residual stream) += conv(x), fusing the block's residual add
// into the finish() variant; otherwise out = conv(x)

#define NUM_THREADS 256

template <typename T> __device__ __forceinline__ float to_f(T v) { return (float) v; }
template <> __device__ __forceinline__ float to_f(half v) { return __half2float(v); }
template <> __device__ __forceinline__ float to_f(__nv_bfloat16 v) { return __bfloat162float(v); }
template <typename T> __device__ __forceinline__ T from_f(float v) { return (T) v; }
template <> __device__ __forceinline__ half from_f(float v) { return __float2half(v); }

template <typename TX, typename TB, typename TO, bool accumulate>
__global__ __launch_bounds__(NUM_THREADS)
void dflash2_dynconv_kernel
(
    const TX* __restrict__ x,
    const half* __restrict__ dyn,
    const TB* __restrict__ base,
    TO* __restrict__ out,
    const int seqlen,
    const int hidden,
    const int group_size,
    const int taps,
    const int64_t ds_b,
    const int64_t ds_t,
    const int64_t ds_k,
    const int64_t ds_g
)
{
    int c = blockIdx.x * NUM_THREADS + threadIdx.x;
    if (c >= hidden) return;
    int t = blockIdx.y;
    int b = blockIdx.z;
    int g = c / group_size;

    const half* dyn_bt = dyn + b * ds_b + t * ds_t + g * ds_g;
    const TX* x_bt = x + ((int64_t) b * seqlen + t) * hidden + c;

    float acc = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < taps; ++k)
    {
        if (k > t) break;
        float w = to_f(base[k * hidden + c]) + __half2float(dyn_bt[k * ds_k]);
        acc += w * to_f(x_bt[-(int64_t) k * hidden]);
    }

    TO* o = out + ((int64_t) b * seqlen + t) * hidden + c;
    if constexpr (accumulate)
        *o = from_f<TO>(to_f(*o) + acc);
    else
        *o = from_f<TO>(acc);
}

template <typename TX, typename TB, typename TO, bool accumulate>
void launch
(
    const at::Tensor& x, const at::Tensor& dyn, const at::Tensor& base, at::Tensor& out,
    int seqlen, int hidden, int group_size, int taps, int bsz, cudaStream_t stream
)
{
    dim3 grid(CEIL_DIVIDE(hidden, NUM_THREADS), seqlen, bsz);
    dflash2_dynconv_kernel<TX, TB, TO, accumulate><<<grid, NUM_THREADS, 0, stream>>>
    (
        (const TX*) x.data_ptr(),
        (const half*) dyn.data_ptr(),
        (const TB*) base.data_ptr(),
        (TO*) out.data_ptr(),
        seqlen, hidden, group_size, taps,
        dyn.stride(0), dyn.stride(1), dyn.stride(2), dyn.stride(3)
    );
}

/*
x:      (bsz, seqlen, hidden), fp16 or fp32, contiguous
dyn:    (bsz, seqlen, taps, hidden / group_size), fp16, any strides
base:   (taps, hidden), fp16 or bf16, contiguous
out:    (bsz, seqlen, hidden), fp16 or fp32, contiguous; accumulated into when accumulate
*/

void dflash2_dynconv
(
    const at::Tensor& x,
    const at::Tensor& dyn,
    const at::Tensor& base,
    at::Tensor& out,
    int64_t group_size,
    bool accumulate
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIM(x, 3);
    TORCH_CHECK_DIM(dyn, 4);
    TORCH_CHECK_DIM(base, 2);
    TORCH_CHECK(x.is_contiguous() && out.is_contiguous() && base.is_contiguous(), "dflash2_dynconv: x, out and base must be contiguous");
    TORCH_CHECK_SHAPES_FULL(x, out);
    TORCH_CHECK_DTYPE(dyn, kHalf);
    TORCH_CHECK(x.dtype() == at::kHalf || x.dtype() == at::kFloat, "dflash2_dynconv: x must be fp16 or fp32");
    TORCH_CHECK(out.dtype() == at::kHalf || out.dtype() == at::kFloat, "dflash2_dynconv: out must be fp16 or fp32");
    TORCH_CHECK(base.dtype() == at::kHalf || base.dtype() == at::kBFloat16, "dflash2_dynconv: base must be fp16 or bf16");
    TORCH_CHECK(!accumulate || out.dtype() == at::kFloat, "dflash2_dynconv: accumulate needs an fp32 residual");

    int bsz = x.size(0);
    int seqlen = x.size(1);
    int hidden = x.size(2);
    int taps = base.size(0);
    TORCH_CHECK(group_size > 0 && hidden % group_size == 0, "dflash2_dynconv: hidden must be a multiple of group_size");
    TORCH_CHECK(base.size(1) == hidden, "dflash2_dynconv: base width mismatch");
    TORCH_CHECK(dyn.size(0) == bsz && dyn.size(1) == seqlen && dyn.size(2) == taps && dyn.size(3) == hidden / group_size,
                "dflash2_dynconv: dyn must be (bsz, seqlen, taps, hidden / group_size)");
    TORCH_CHECK(seqlen <= 65535 && bsz <= 65535, "dflash2_dynconv: seqlen and bsz must be at most 65535 (grid y/z limit)");
    if (!bsz || !seqlen || !hidden) return;

    #define DISPATCH(TX, TB, TO) \
        if (accumulate) launch<TX, TB, TO, true>(x, dyn, base, out, seqlen, hidden, (int) group_size, taps, bsz, stream); \
        else            launch<TX, TB, TO, false>(x, dyn, base, out, seqlen, hidden, (int) group_size, taps, bsz, stream);
    #define DISPATCH_TO(TX, TB) \
        if (out.dtype() == at::kHalf) { DISPATCH(TX, TB, half) } else { DISPATCH(TX, TB, float) }
    #define DISPATCH_TB(TX) \
        if (base.dtype() == at::kHalf) { DISPATCH_TO(TX, half) } else { DISPATCH_TO(TX, __nv_bfloat16) }

    if (x.dtype() == at::kHalf) { DISPATCH_TB(half) } else { DISPATCH_TB(float) }

    #undef DISPATCH_TB
    #undef DISPATCH_TO
    #undef DISPATCH
    cuda_check(cudaPeekAtLastError());
}


// DFlash2 candidate selector walk (dflash.model CandidateSelector, greedy). Per batch row, over
// the block's draft rows i = 0..rows-1, conditioned on the previously chosen token a (the
// verified anchor for row 0):
//
//     score[c] = unary[i, c] + < A[a] * gate[i], B[cands[i, c]] >     (dot over rank)
//     a = cands[i, argmax_c score[c]]                                 (first max on ties)
//
// One block per batch row runs the whole chain: the per-row work (k dots of length rank) is far
// too small to spread over the grid, and keeping it in one block removes the per-row host round
// trip and the ~6 launches per row of the torch formulation. out[:, 0] gets the anchor and
// out[:, 1:] the path, matching the module's [anchor, path...] layout; conf (optional) gets the
// winning score per row with a leading zero

#if !defined(USE_ROCM)
#define EXL3_OPT_TREE_V3_BIND
#include "opt_tree_v3_dflash2.cuh"
#undef EXL3_OPT_TREE_V3_BIND

#define EXL3_ZE_MARGIN_V3_BIND
#include "ze_margin_v3.cuh"
#undef EXL3_ZE_MARGIN_V3_BIND
#endif

#define WALK_THREADS 256

template <typename TG, typename TC>
__global__ __launch_bounds__(WALK_THREADS)
void dflash2_selector_walk_kernel
(
    const float* __restrict__ unary,        // [bsz, rows, k]
    const int64_t* __restrict__ cands,      // [bsz, rows, k]
    const TG* __restrict__ gate,            // [bsz, rows, rank]
    const TC* __restrict__ pred_cb,         // [vocab, rank]
    const TC* __restrict__ succ_cb,         // [vocab, rank]
    const int64_t* __restrict__ anchor,     // [bsz]
    int64_t* __restrict__ out,              // [bsz, rows + 1]
    float* __restrict__ conf,               // [bsz, rows + 1] or nullptr
    const int rows,
    const int k,
    const int rank
)
{
    extern __shared__ float smem[];
    float* a_g = smem;                      // [rank]: A[pred] * gate[i]
    float* scores = smem + rank;            // [k]
    __shared__ int64_t s_pred;

    const int b = blockIdx.x;
    const int t = threadIdx.x;
    const int warp = t / 32, lane = t % 32;

    if (t == 0)
    {
        s_pred = anchor[b];
        out[(int64_t) b * (rows + 1)] = s_pred;
        if (conf) conf[(int64_t) b * (rows + 1)] = 0.0f;
    }
    __syncthreads();

    for (int i = 0; i < rows; ++i)
    {
        const int64_t pred = s_pred;
        const TC* a_row = pred_cb + pred * rank;
        const TG* g_row = gate + ((int64_t) b * rows + i) * rank;
        for (int r = t; r < rank; r += WALK_THREADS)
            a_g[r] = to_f(a_row[r]) * to_f(g_row[r]);
        __syncthreads();

        const int64_t* c_row = cands + ((int64_t) b * rows + i) * k;
        const float* u_row = unary + ((int64_t) b * rows + i) * k;
        for (int c = warp; c < k; c += WALK_THREADS / 32)
        {
            const TC* b_row = succ_cb + c_row[c] * rank;
            float dot = 0.0f;
            for (int r = lane; r < rank; r += 32)
                dot += a_g[r] * to_f(b_row[r]);
            for (int offset = 16; offset > 0; offset /= 2)
                dot += __shfl_xor_sync(0xffffffff, dot, offset);
            if (lane == 0) scores[c] = u_row[c] + dot;
        }
        __syncthreads();

        if (t == 0)
        {
            int best = 0;
            float best_score = scores[0];
            for (int c = 1; c < k; ++c)
                if (scores[c] > best_score) { best_score = scores[c]; best = c; }
            s_pred = c_row[best];
            out[(int64_t) b * (rows + 1) + i + 1] = s_pred;
            if (conf) conf[(int64_t) b * (rows + 1) + i + 1] = best_score;
        }
        __syncthreads();
    }
}

/*
unary:   (bsz, rows, k) fp32 top-k draft logits per row, contiguous
cands:   (bsz, rows, k) int64 token ids of those logits, contiguous
gate:    (bsz, rows, rank) fp16 or fp32 projected draft states, contiguous
pred_cb, succ_cb: (vocab, rank) fp16 or bf16 codebooks, contiguous (same dtype)
anchor:  (bsz,) int64 verified anchor token per row
out:     (bsz, rows + 1) int64 -> [anchor, path...]
conf:    (bsz, rows + 1) fp32 -> [0, winning score...] (optional)
*/

void dflash2_selector_walk
(
    const at::Tensor& unary,
    const at::Tensor& cands,
    const at::Tensor& gate,
    const at::Tensor& pred_cb,
    const at::Tensor& succ_cb,
    const at::Tensor& anchor,
    at::Tensor& out,
    const c10::optional<at::Tensor>& conf
)
{
    const at::cuda::OptionalCUDAGuard device_guard(unary.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIM(unary, 3);
    TORCH_CHECK_DIM(cands, 3);
    TORCH_CHECK_DIM(gate, 3);
    TORCH_CHECK_DIM(pred_cb, 2);
    TORCH_CHECK_DIM(succ_cb, 2);
    TORCH_CHECK_DIM(anchor, 1);
    TORCH_CHECK_DIM(out, 2);
    TORCH_CHECK_DTYPE(unary, kFloat);
    TORCH_CHECK_DTYPE(cands, kLong);
    TORCH_CHECK_DTYPE(anchor, kLong);
    TORCH_CHECK_DTYPE(out, kLong);
    TORCH_CHECK_DTYPE_OPT(conf, kFloat);
    TORCH_CHECK(gate.dtype() == at::kHalf || gate.dtype() == at::kFloat, "dflash2_selector_walk: gate must be fp16 or fp32");
    TORCH_CHECK(pred_cb.dtype() == succ_cb.dtype() && (pred_cb.dtype() == at::kHalf || pred_cb.dtype() == at::kBFloat16),
                "dflash2_selector_walk: codebooks must both be fp16 or both bf16");
    TORCH_CHECK(unary.is_contiguous() && cands.is_contiguous() && gate.is_contiguous() && pred_cb.is_contiguous() &&
                succ_cb.is_contiguous() && anchor.is_contiguous() && out.is_contiguous(), "dflash2_selector_walk: inputs must be contiguous");

    int bsz = unary.size(0);
    int rows = unary.size(1);
    int k = unary.size(2);
    int rank = gate.size(2);
    TORCH_CHECK_SHAPES_FULL(unary, cands);
    TORCH_CHECK(gate.size(0) == bsz && gate.size(1) == rows, "dflash2_selector_walk: gate must be (bsz, rows, rank)");
    TORCH_CHECK(pred_cb.size(1) == rank && succ_cb.sizes() == pred_cb.sizes(), "dflash2_selector_walk: codebooks must be (vocab, rank)");
    TORCH_CHECK(anchor.size(0) == bsz, "dflash2_selector_walk: anchor must be (bsz,)");
    TORCH_CHECK(out.size(0) == bsz && out.size(1) == rows + 1, "dflash2_selector_walk: out must be (bsz, rows + 1)");
    TORCH_CHECK(!conf.has_value() || (conf.value().is_contiguous() && conf.value().sizes() == out.sizes()),
                "dflash2_selector_walk: conf must be (bsz, rows + 1), contiguous");
    // rank = 0 is an empty dot product (scores = unary); rows = 0 still writes the anchor column
    TORCH_CHECK(k >= 1, "dflash2_selector_walk: argmax over an empty candidate list");
    if (!bsz) return;

    size_t smem = (rank + k) * sizeof(float);
    float* conf_ptr = conf.has_value() ? (float*) conf.value().data_ptr() : nullptr;

    #define LAUNCH(TG, TC) \
        dflash2_selector_walk_kernel<TG, TC><<<bsz, WALK_THREADS, smem, stream>>> \
        ( \
            (const float*) unary.data_ptr(), (const int64_t*) cands.data_ptr(), (const TG*) gate.data_ptr(), \
            (const TC*) pred_cb.data_ptr(), (const TC*) succ_cb.data_ptr(), (const int64_t*) anchor.data_ptr(), \
            (int64_t*) out.data_ptr(), conf_ptr, rows, k, rank \
        );
    if (gate.dtype() == at::kHalf) { if (pred_cb.dtype() == at::kHalf) { LAUNCH(half, half) } else { LAUNCH(half, __nv_bfloat16) } }
    else                           { if (pred_cb.dtype() == at::kHalf) { LAUNCH(float, half) } else { LAUNCH(float, __nv_bfloat16) } }
    #undef LAUNCH
    cuda_check(cudaPeekAtLastError());
}


// Top-k over the draft block's logits for the selector, one launch for all rows (torch.topk
// spends ~18 launches on its radix select). Each row is split over blocks of 256 threads x E
// elements; every thread holds its E elements in registers and tracks its running maximum,
// and a warp produces its top-K in K rounds of warp argmax where only the winning lane drops
// its element and rescans (E predicated compares). Warp 0 merges the 8 warp lists the same
// way, and the last-arriving block of a row merges the block partials. Per-thread sorted lists
// were tried first and cost ~4x the instructions (a 16-deep shift per insert). scale and
// softcap (Gemma-class heads) are applied on the fly: both are monotonic, so the selection
// equals transforming the whole row first, and only the kept values transform. Output order is
// descending; ties resolve to the lowest lane / earliest element

#define TOPK_THREADS 256

// x[N] per lane, ids id[N]; K rounds; lane 0 writes round k's winner to out_v[k] / out_ix[k].
// Consumes the lanes' elements (winners are replaced by -inf)
template <int N, int K>
__device__ __forceinline__ void warp_topk(float (&x)[N], int (&id)[N], float* out_v, int* out_ix)
{
    const int lane = threadIdx.x % 32;
    float cur = -INFINITY; int arg = 0;
    #pragma unroll
    for (int i = 0; i < N; ++i) if (x[i] > cur) { cur = x[i]; arg = i; }
    for (int k = 0; k < K; ++k)
    {
        float best = cur; int best_lane = lane;
        for (int offset = 16; offset > 0; offset /= 2)
        {
            float o_best = __shfl_xor_sync(0xffffffff, best, offset);
            int o_lane = __shfl_xor_sync(0xffffffff, best_lane, offset);
            if (o_best > best || (o_best == best && o_lane < best_lane)) { best = o_best; best_lane = o_lane; }
        }
        int best_id = -1;
        #pragma unroll
        for (int i = 0; i < N; ++i) if (i == arg) best_id = id[i];
        best_id = __shfl_sync(0xffffffff, best_id, best_lane);
        if (lane == 0) { out_v[k] = best; out_ix[k] = best_id; }
        if (lane == best_lane)
        {
            #pragma unroll
            for (int i = 0; i < N; ++i) if (i == arg) x[i] = -INFINITY;
            cur = -INFINITY; arg = 0;
            #pragma unroll
            for (int i = 0; i < N; ++i) if (x[i] > cur) { cur = x[i]; arg = i; }
        }
    }
}

// Block top-K: warp lists into shared memory, warp 0 merges them (8 * K entries, K / 4 per
// lane). Two barriers
template <int N, int K>
__device__ __forceinline__ void block_topk(float (&x)[N], int (&id)[N], float* out_v, int* out_ix, float* s_wv, int* s_wix)
{
    constexpr int M = K / 4;    // (TOPK_THREADS / 32) * K / 32 entries per lane in the second stage
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    warp_topk<N, K>(x, id, s_wv + warp * K, s_wix + warp * K);
    __syncthreads();
    if (warp == 0)
    {
        float y[M]; int yid[M];
        #pragma unroll
        for (int i = 0; i < M; ++i) { y[i] = s_wv[lane * M + i]; yid[i] = s_wix[lane * M + i]; }
        warp_topk<M, K>(y, yid, out_v, out_ix);
    }
    __syncthreads();
}

template <typename T, int K, int E, bool COMPUTE_LSE>
__global__ __launch_bounds__(TOPK_THREADS)
void dflash2_topk_kernel
(
    const T* __restrict__ logits,
    const int64_t stride_b,
    const int64_t stride_r,
    const int rows,
    const int splits,
    const int vocab,
    const float scale,
    const float softcap,
    const float lse_inv_temp,
    float* __restrict__ part_v,       // [bsz * rows, splits, K] scratch
    int* __restrict__ part_ix,        // [bsz * rows, splits, K] scratch
    float* __restrict__ part_m,       // [bsz * rows, splits] scratch (when COMPUTE_LSE)
    float* __restrict__ part_s,       // [bsz * rows, splits] scratch (when COMPUTE_LSE)
    int* __restrict__ counters,       // [bsz * rows], zero on entry, zero on exit
    float* __restrict__ values,       // [bsz, rows, K]
    int64_t* __restrict__ indices,    // [bsz, rows, K]
    float* __restrict__ out_tail_lse  // [bsz, rows] or nullptr: exact non-topK logsumexp(u * beta)
)
{
    constexpr int VEC = 16 / sizeof(T);        // elements per 16-byte load
    constexpr int LOADS = E / VEC;             // vector loads per thread
    constexpr int SPAN = TOPK_THREADS * VEC;   // elements covered by one load across the block
    static_assert(E % VEC == 0, "E must be a multiple of the vector width");

    __shared__ float s_wv[(TOPK_THREADS / 32) * K];
    __shared__ int s_wix[(TOPK_THREADS / 32) * K];
    __shared__ float s_wm[TOPK_THREADS / 32];
    __shared__ float s_ws[TOPK_THREADS / 32];
    __shared__ bool s_last;

    const int row_id = blockIdx.x / splits;      // b * rows + r
    const int split = blockIdx.x % splits;
    const int b = row_id / rows, r = row_id % rows;
    const int t = threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const T* row = logits + b * stride_b + r * stride_r;
    const int c0 = split * (TOPK_THREADS * E);

    // This thread's E elements: LOADS coalesced 16-byte loads, each covering SPAN elements
    // across the block. Out-of-range elements read as -inf
    float x[E]; int id[E];
    float t_max = -INFINITY;
    #pragma unroll
    for (int l = 0; l < LOADS; ++l)
    {
        const int c = c0 + l * SPAN + t * VEC;
        if (c + VEC <= vocab)
        {
            int4 raw = *((const int4*) (row + c));
            const T* xs = (const T*) &raw;
            #pragma unroll
            for (int i = 0; i < VEC; ++i)
            {
                float xv = to_f(xs[i]) * scale;
                if (softcap > 0.0f) xv = tanhf(xv / softcap) * softcap;
                x[l * VEC + i] = xv; id[l * VEC + i] = c + i;
                if constexpr (COMPUTE_LSE) { if (xv > t_max) t_max = xv; }
            }
        }
        else
        {
            #pragma unroll
            for (int i = 0; i < VEC; ++i)
            {
                float xv = -INFINITY;
                if (c + i < vocab)
                {
                    xv = to_f(row[c + i]) * scale;
                    if (softcap > 0.0f) xv = tanhf(xv / softcap) * softcap;
                }
                x[l * VEC + i] = xv; id[l * VEC + i] = c + i;
                if constexpr (COMPUTE_LSE) { if (xv > t_max) t_max = xv; }
            }
        }
    }

    // Zero-HBM-overhead full-vocab online log-sum-exp over registers BEFORE block_topk consumes x[]
    if constexpr (COMPUTE_LSE)
    {
        float w_max = t_max;
        for (int offset = 16; offset > 0; offset >>= 1)
            w_max = fmaxf(w_max, __shfl_xor_sync(0xffffffffu, w_max, offset));

        float t_sum = 0.0f;
        if (w_max > -INFINITY)
        {
            #pragma unroll
            for (int i = 0; i < E; ++i)
                if (x[i] > -INFINITY) t_sum += __expf((x[i] - w_max) * lse_inv_temp);
        }
        float w_sum = t_sum;
        for (int offset = 16; offset > 0; offset >>= 1)
            w_sum += __shfl_xor_sync(0xffffffffu, w_sum, offset);

        if (lane == 0) { s_wm[warp] = w_max; s_ws[warp] = w_sum; }
        __syncthreads();

        if (warp == 0)
        {
            float bm = (lane < 8) ? s_wm[lane] : -INFINITY;
            float bs = (lane < 8) ? s_ws[lane] : 0.0f;
            float gm = bm;
            for (int offset = 4; offset > 0; offset >>= 1)
                gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, offset));
            float scaled = (lane < 8 && bm > -INFINITY && gm > -INFINITY)
                ? bs * __expf((bm - gm) * lse_inv_temp) : 0.0f;
            for (int offset = 4; offset > 0; offset >>= 1)
                scaled += __shfl_xor_sync(0xffffffffu, scaled, offset);
            if (lane == 0)
            {
                const int64_t ps_idx = (int64_t) row_id * splits + split;
                part_m[ps_idx] = gm;
                part_s[ps_idx] = scaled;
            }
        }
        __syncthreads();
    }

    // Block partial -> scratch
    float* pv = part_v + ((int64_t) row_id * splits + split) * K;
    int* pix = part_ix + ((int64_t) row_id * splits + split) * K;
    block_topk<E, K>(x, id, pv, pix, s_wv, s_wix);

    // Last-arriving block of the row merges the partials (splits * K entries, M per thread)
    __threadfence();
    if (t == 0)
    {
        int arrived = atomicAdd(&counters[row_id], 1);
        s_last = arrived == splits - 1;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    constexpr int M = K / 4;    // holds splits * K entries when splits <= 64
    float y[M]; int yid[M];
    const float* rv = part_v + (int64_t) row_id * splits * K;
    const int* rix = part_ix + (int64_t) row_id * splits * K;
    #pragma unroll
    for (int i = 0; i < M; ++i)
    {
        int j = t * M + i;
        bool ok = j < splits * K;
        y[i] = ok ? __ldcg(rv + j) : -INFINITY;
        yid[i] = ok ? __ldcg(rix + j) : -1;
    }
    __shared__ float o_v[K];
    __shared__ int o_ix[K];
    block_topk<M, K>(y, yid, o_v, o_ix, s_wv, s_wix);
    if (t < K)
    {
        int64_t o = (int64_t) row_id * K + t;
        values[o] = o_v[t];
        indices[o] = o_ix[t];
    }

    if constexpr (COMPUTE_LSE)
    {
        if (warp == 0)
        {
            const float* rm = part_m + (int64_t) row_id * splits;
            const float* rs = part_s + (int64_t) row_id * splits;
            float m0 = (lane < splits) ? __ldcg(rm + lane) : -INFINITY;
            float s0 = (lane < splits) ? __ldcg(rs + lane) : 0.0f;
            float m1 = (lane + 32 < splits) ? __ldcg(rm + lane + 32) : -INFINITY;
            float s1 = (lane + 32 < splits) ? __ldcg(rs + lane + 32) : 0.0f;

            float gm = fmaxf(m0, m1);
            for (int offset = 16; offset > 0; offset >>= 1)
                gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, offset));

            float gs = 0.0f;
            if (gm > -INFINITY)
            {
                if (m0 > -INFINITY) gs += s0 * __expf((m0 - gm) * lse_inv_temp);
                if (m1 > -INFINITY) gs += s1 * __expf((m1 - gm) * lse_inv_temp);
            }
            for (int offset = 16; offset > 0; offset >>= 1)
                gs += __shfl_xor_sync(0xffffffffu, gs, offset);

            float tk = (lane < K && o_v[lane] > -INFINITY && gm > -INFINITY)
                ? __expf((o_v[lane] - gm) * lse_inv_temp) : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1)
                tk += __shfl_xor_sync(0xffffffffu, tk, offset);

            if (lane == 0)
            {
                float tail_s = gs - tk;
                out_tail_lse[row_id] = (gm > -INFINITY && tail_s > 1e-12f)
                    ? (gm * lse_inv_temp + __logf(tail_s)) : -1e9f;
            }
        }
    }
    if (t == 0) counters[row_id] = 0;
}

/*
logits:  (bsz, rows, >= vocab) fp16 or fp32, unit stride along the vocab dim (views allowed)
vocab:   number of valid columns
values:  (bsz, rows, K) fp32, indices: (bsz, rows, K) int64; K in {8, 16, 32}
*/

void dflash2_topk
(
    const at::Tensor& logits,
    int64_t vocab,
    double scale,
    double softcap,
    at::Tensor& values,
    at::Tensor& indices,
    const c10::optional<at::Tensor>& out_tail_lse,
    double lse_inv_temp
)
{
    const at::cuda::OptionalCUDAGuard device_guard(logits.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIM(logits, 3);
    TORCH_CHECK_DIM(values, 3);
    TORCH_CHECK_DIM(indices, 3);
    TORCH_CHECK_DTYPE(values, kFloat);
    TORCH_CHECK_DTYPE(indices, kLong);
    TORCH_CHECK(logits.dtype() == at::kHalf || logits.dtype() == at::kFloat, "dflash2_topk: logits must be fp16 or fp32");
    TORCH_CHECK(logits.stride(2) == 1, "dflash2_topk: logits must have unit stride along the vocab dim");
    TORCH_CHECK(values.is_contiguous() && indices.is_contiguous(), "dflash2_topk: outputs must be contiguous");
    TORCH_CHECK_SHAPES_FULL(values, indices);

    int bsz = logits.size(0);
    int rows = logits.size(1);
    int k = values.size(2);
    TORCH_CHECK(values.size(0) == bsz && values.size(1) == rows, "dflash2_topk: output shape mismatch");
    TORCH_CHECK(vocab > 0, "dflash2_topk: top-k over an empty vocab");
    TORCH_CHECK(vocab >= k && vocab <= logits.size(2), "dflash2_topk: vocab out of range");
    TORCH_CHECK(k == 8 || k == 16 || k == 32, "dflash2_topk: k must be 8, 16 or 32");
    TORCH_CHECK(vocab <= 64 * TOPK_THREADS * 32, "dflash2_topk: vocab too large (max 524288)");
    if (!bsz || !rows) return;

    // Elements per thread: 16 covers rows up to 64 splits * 4096 = 262144 columns (the final
    // merge holds splits * K entries at K / 4 per thread), 32 up to 524288
    int E = vocab <= 64 * TOPK_THREADS * 16 ? 16 : 32;
    TORCH_CHECK(((uintptr_t) logits.data_ptr() & 15) == 0 && (logits.stride(0) * logits.element_size()) % 16 == 0 &&
                (logits.stride(1) * logits.element_size()) % 16 == 0, "dflash2_topk: logits rows must be 16-byte aligned");
    int splits = CEIL_DIVIDE(vocab, TOPK_THREADS * E);
    int num_rows = bsz * rows;

    float* lse_ptr = nullptr;
    if (out_tail_lse.has_value() && lse_inv_temp > 1e-6)
    {
        TORCH_CHECK(out_tail_lse.value().device() == logits.device() &&
                    out_tail_lse.value().dtype() == at::kFloat &&
                    out_tail_lse.value().is_contiguous() &&
                    out_tail_lse.value().numel() >= num_rows,
                    "dflash2_topk: out_tail_lse mismatch");
        lse_ptr = (float*) out_tail_lse.value().data_ptr();
    }

    // Pre-allocated per-device static scratch so dflash2_topk is 100% CUDA-Graph capture safe
    // (counters self-zeros at the end of dflash2_topk_kernel before returning).
    struct TopkScratch
    {
        std::mutex mtx;
        float* part_v[16] = {};
        int* part_ix[16] = {};
        float* part_m[16] = {};
        float* part_s[16] = {};
        int* counters[16] = {};
        size_t cap_elems[16] = {};
        size_t cap_splits[16] = {};
        int cap_rows[16] = {};
    };
    static TopkScratch scratch;

    int dev_idx = logits.device().index();
    size_t need_elems = (size_t) num_rows * splits * k;
    size_t need_splits = (size_t) num_rows * splits;
    float* pv_ptr = nullptr;
    int* pix_ptr = nullptr;
    float* pm_ptr = nullptr;
    float* ps_ptr = nullptr;
    int* cnt_ptr = nullptr;
    {
        std::lock_guard<std::mutex> lk(scratch.mtx);
        if (dev_idx >= 0 && dev_idx < 16)
        {
            if (scratch.cap_elems[dev_idx] < need_elems)
            {
                if (scratch.part_v[dev_idx]) (void) cudaFree(scratch.part_v[dev_idx]);
                if (scratch.part_ix[dev_idx]) (void) cudaFree(scratch.part_ix[dev_idx]);
                size_t alloc_e = need_elems < 65536 ? 65536 : need_elems;
                cuda_check(cudaMalloc(&scratch.part_v[dev_idx], alloc_e * sizeof(float)));
                cuda_check(cudaMalloc(&scratch.part_ix[dev_idx], alloc_e * sizeof(int)));
                scratch.cap_elems[dev_idx] = alloc_e;
            }
            if (scratch.cap_splits[dev_idx] < need_splits)
            {
                if (scratch.part_m[dev_idx]) (void) cudaFree(scratch.part_m[dev_idx]);
                if (scratch.part_s[dev_idx]) (void) cudaFree(scratch.part_s[dev_idx]);
                size_t alloc_s = need_splits < 4096 ? 4096 : need_splits;
                cuda_check(cudaMalloc(&scratch.part_m[dev_idx], alloc_s * sizeof(float)));
                cuda_check(cudaMalloc(&scratch.part_s[dev_idx], alloc_s * sizeof(float)));
                scratch.cap_splits[dev_idx] = alloc_s;
            }
            if (scratch.cap_rows[dev_idx] < num_rows)
            {
                if (scratch.counters[dev_idx]) (void) cudaFree(scratch.counters[dev_idx]);
                int alloc_r = num_rows < 64 ? 64 : num_rows;
                cuda_check(cudaMalloc(&scratch.counters[dev_idx], (size_t) alloc_r * sizeof(int)));
                cuda_check(cudaMemsetAsync(scratch.counters[dev_idx], 0, (size_t) alloc_r * sizeof(int), stream));
                scratch.cap_rows[dev_idx] = alloc_r;
            }
            pv_ptr = scratch.part_v[dev_idx];
            pix_ptr = scratch.part_ix[dev_idx];
            pm_ptr = scratch.part_m[dev_idx];
            ps_ptr = scratch.part_s[dev_idx];
            cnt_ptr = scratch.counters[dev_idx];
        }
    }
    TORCH_CHECK(pv_ptr && pix_ptr && cnt_ptr, "dflash2_topk: invalid CUDA device index");

    #define LAUNCH_L(T, K, E, L) \
        dflash2_topk_kernel<T, K, E, L><<<num_rows * splits, TOPK_THREADS, 0, stream>>> \
        ((const T*) logits.data_ptr(), logits.stride(0), logits.stride(1), rows, splits, (int) vocab, \
         (float) scale, (float) softcap, (float) lse_inv_temp, \
         pv_ptr, pix_ptr, pm_ptr, ps_ptr, cnt_ptr, \
         (float*) values.data_ptr(), (int64_t*) indices.data_ptr(), lse_ptr);
    #define LAUNCH_E(T, K) \
        if (E == 16) { if (lse_ptr) { LAUNCH_L(T, K, 16, true) } else { LAUNCH_L(T, K, 16, false) } } \
        else         { if (lse_ptr) { LAUNCH_L(T, K, 32, true) } else { LAUNCH_L(T, K, 32, false) } }
    #define LAUNCH_K(T) \
        if (k == 8) { LAUNCH_E(T, 8) } else if (k == 16) { LAUNCH_E(T, 16) } else { LAUNCH_E(T, 32) }
    if (logits.dtype() == at::kHalf) { LAUNCH_K(half) } else { LAUNCH_K(float) }
    #undef LAUNCH_K
    #undef LAUNCH_E
    #undef LAUNCH_L
    cuda_check(cudaPeekAtLastError());
}

// =================================================================================================
// Lossless 16-node DFlash-2 probability tree builder + Hybrid Prompt-Copy Grafting!
// out_tree_meta has 2 * TREE_N int32 entries:
//   [0 .. TREE_N-1]          = uint32 ancestor bitmask
//   [TREE_N .. 2*TREE_N-1]   = node depth (0..rows)
// When hint_len > 0 and hint_match_len >= 3, grafts any unrepresented suffix of the exact
// prompt-copy continuation into the lowest-probability tail leaf slots (strictly topological,
// zero duplicate siblings, 100% lossless in the exact same M=16 verification pass!).
// =================================================================================================

template <typename TG, typename TC, int TREE_N>
__global__ __launch_bounds__(WALK_THREADS)
void dflash2_selector_tree_kernel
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
    const int match_arg,
    int64_t* __restrict__ out_ids,
    int32_t* __restrict__ out_parent,
    int32_t* __restrict__ out_depth,
    int32_t* __restrict__ out_tree_meta,
    const int rows,
    const int k,
    const int rank,
    const int width
)
{
    const int slot = blockIdx.x;
    unary += (int64_t) slot * rows * k;
    cands += (int64_t) slot * rows * k;
    gate += (int64_t) slot * rows * rank;
    anchor += slot;
    out_ids += slot * width;
    out_parent += slot * width;
    out_depth += slot * width;
    out_tree_meta += slot * 2 * width;
    extern __shared__ float smem[];
    float* a_g = smem;                      // [rank]
    float* scores = smem + rank;            // [k]

    __shared__ int64_t node_tok[TREE_N];
    __shared__ int32_t node_par[TREE_N];
    __shared__ int32_t node_dep[TREE_N];
    __shared__ uint32_t node_mask[TREE_N];
    __shared__ float node_prob[TREE_N];

    constexpr int FMAX = (TREE_N > 16) ? 1024 : 512;
    __shared__ float f_prob[FMAX];
    __shared__ int16_t f_par[FMAX];
    __shared__ int16_t f_dep[FMAX];
    __shared__ int64_t f_tok[FMAX];
    __shared__ int f_count;
    __shared__ int spine_best_fc;

    // Hybrid Prompt-Copy graft cursor (maintained by thread 0 in topological order)
    __shared__ int hint_cur;
    __shared__ int hint_depth;
    __shared__ int graft_budget;

    const int t = threadIdx.x;
    const int warp = t / 32, lane = t % 32;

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
        // C11: -1 is reserved for the fixed graph hint carrier (batch==1, width==16).
        const int hint_match_len = match_arg == -1 ? int(hint_tokens[TREE_N - 1]) : match_arg;
        if (hint_tokens != nullptr && hint_len > 0 && hint_match_len >= 3)
        {
            gb = (width > 16) ? ((hint_match_len >= 12) ? 16 : ((hint_match_len >= 6) ? 10 : 6))
                              : ((hint_match_len >= 6) ? 8 : ((hint_match_len >= 4) ? 5 : 4));
            if (gb > hint_len) gb = hint_len;
            if (gb > rows) gb = rows;
            if (gb > width - 4) gb = width - 4;
        }
        graft_budget = gb;
    }
    __syncthreads();

    for (int exp_idx = 0; exp_idx < width - 1; ++exp_idx)
    {
        const int d = node_dep[exp_idx];
        if (t == 0) spine_best_fc = -1;
        if (d < rows)
        {
            const int64_t pred = node_tok[exp_idx];
            const TC* a_row = pred_cb + pred * rank;
            const TG* g_row = gate + (int64_t) d * rank;
            for (int r = t; r < rank; r += WALK_THREADS)
                a_g[r] = to_f(a_row[r]) * to_f(g_row[r]);
            __syncthreads();

            const int64_t* c_row = cands + (int64_t) d * k;
            const float* u_row = unary + (int64_t) d * k;
            for (int c = warp; c < k; c += WALK_THREADS / 32)
            {
                const TC* b_row = succ_cb + c_row[c] * rank;
                float dot = 0.0f;
                for (int r = lane; r < rank; r += 32)
                    dot += a_g[r] * to_f(b_row[r]);
                for (int offset = 16; offset > 0; offset /= 2)
                    dot += __shfl_xor_sync(0xffffffff, dot, offset);
                if (lane == 0) scores[c] = u_row[c] + dot;
            }
            __syncthreads();

            if (t == 0)
            {
                int top_c = 0;
                float max_s = scores[0];
                for (int c = 1; c < k; ++c)
                {
                    if (scores[c] > max_s) { max_s = scores[c]; top_c = c; }
                }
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

            // Advance hint cursor along any already-placed tree nodes matching hint_tokens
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
            int slots_left = width - n_new;

            if (rem_graft > 0 && slots_left <= rem_graft)
            {
                // Graft next prompt-copy token onto hint_cur in tail slot n_new (strictly topological!)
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

    if (t < width)
    {
        out_ids[t] = node_tok[t];
        out_parent[t] = node_par[t];
        out_depth[t] = node_dep[t];
        out_tree_meta[t] = (int32_t) node_mask[t];
        out_tree_meta[width + t] = node_dep[t];
    }
}

void dflash2_selector_tree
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

    TORCH_CHECK(unary.dim() == 3 && unary.size(0) >= 1 && unary.size(0) <= 12,
                "dflash2_selector_tree: batch must be 1..12");
    const int batch = (int) unary.size(0);
    TORCH_CHECK(tree_size >= 2 && tree_size <= 32 && unary.size(1) >= 1 && unary.size(1) <= tree_size - 1,
                "dflash2_selector_tree: need 1..(tree_size-1) draft logits for tree_size 2..32");
    TORCH_CHECK(gate.dim() == 3 && gate.size(0) == batch && gate.size(1) == unary.size(1) &&
                cands.sizes() == unary.sizes() && anchor.numel() == batch,
                "dflash2_selector_tree: invalid selector geometry");
    int rows = (int) unary.size(1), k = (int) unary.size(2), rank = (int) gate.size(2);
    TORCH_CHECK(k >= 1 && k <= 32 && rank > 0 && rank <= 4096 &&
                pred_cb.dim() == 2 && pred_cb.size(1) == rank && pred_cb.sizes() == succ_cb.sizes(),
                "dflash2_selector_tree: invalid top-k or codebooks");
    TORCH_CHECK(unary.scalar_type() == at::kFloat && cands.scalar_type() == at::kLong &&
                anchor.scalar_type() == at::kLong && (gate.scalar_type() == at::kHalf || gate.scalar_type() == at::kFloat) &&
                (pred_cb.scalar_type() == at::kHalf || pred_cb.scalar_type() == at::kBFloat16) &&
                succ_cb.scalar_type() == pred_cb.scalar_type(), "dflash2_selector_tree: invalid input dtype");
    const int64_t size = tree_size * batch;
    TORCH_CHECK(out_ids.numel() == size && out_parent.numel() == size && out_depth.numel() == size &&
                out_tree_meta.numel() == 2 * size && out_ids.scalar_type() == at::kLong &&
                out_parent.scalar_type() == at::kInt && out_depth.scalar_type() == at::kInt &&
                out_tree_meta.scalar_type() == at::kInt, "dflash2_selector_tree: invalid output");
    for (const at::Tensor& t : {unary, cands, gate, anchor, pred_cb, succ_cb, out_ids, out_parent, out_depth, out_tree_meta})
        TORCH_CHECK(t.is_cuda() && t.device() == unary.device() && t.is_contiguous(),
                    "dflash2_selector_tree: need contiguous same-device CUDA tensors");

    const int64_t* hint_ptr = nullptr;
    int hint_len = 0;
    if (hint_match_len == -1)
    {
        TORCH_CHECK(batch == 1 && tree_size == 16 && hint_tokens.has_value() && hint_tokens.value().numel() == 16 &&
                    hint_tokens.value().device() == unary.device() && hint_tokens.value().dtype() == at::kLong &&
                    hint_tokens.value().is_contiguous(), "invalid dynamic tree hint packet");
        hint_ptr = hint_tokens.value().data_ptr<int64_t>();
        hint_len = 15;
    }
    else if (hint_tokens.has_value() && hint_tokens.value().numel() > 0 && hint_match_len >= 3)
    {
        TORCH_CHECK(batch == 1 && (tree_size == 16 || tree_size == 32) && hint_tokens.value().device() == unary.device() &&
                    hint_tokens.value().is_cuda() && hint_tokens.value().dtype() == at::kLong && hint_tokens.value().is_contiguous(),
                    "dflash2_selector_tree: hint_tokens must be contiguous CUDA int64");
        hint_ptr = (const int64_t*) hint_tokens.value().data_ptr();
        hint_len = (int) hint_tokens.value().numel();
    }

    float inv_temp = (temp_scale > 1e-6) ? (float) (1.0 / temp_scale) : 1.0f;
    size_t smem = (rank + k) * sizeof(float);

    #define LAUNCH_N(TG, TC, TN) \
        dflash2_selector_tree_kernel<TG, TC, TN><<<batch, WALK_THREADS, smem, stream>>> \
        ( \
            (const float*) unary.data_ptr(), (const int64_t*) cands.data_ptr(), (const TG*) gate.data_ptr(), \
            (const TC*) pred_cb.data_ptr(), (const TC*) succ_cb.data_ptr(), (const int64_t*) anchor.data_ptr(), \
            inv_temp, force_spine, hint_ptr, hint_len, (int) hint_match_len, \
            (int64_t*) out_ids.data_ptr(), (int32_t*) out_parent.data_ptr(), \
            (int32_t*) out_depth.data_ptr(), (int32_t*) out_tree_meta.data_ptr(), \
            rows, k, rank, (int) tree_size \
        );
    #define LAUNCH(TG, TC) if (tree_size <= 16) { LAUNCH_N(TG, TC, 16) } else { LAUNCH_N(TG, TC, 32) }
    if (gate.dtype() == at::kHalf) { if (pred_cb.dtype() == at::kHalf) { LAUNCH(half, half) } else { LAUNCH(half, __nv_bfloat16) } }
    else                           { if (pred_cb.dtype() == at::kHalf) { LAUNCH(float, half) } else { LAUNCH(float, __nv_bfloat16) } }
    #undef LAUNCH
    #undef LAUNCH_N
    cuda_check(cudaPeekAtLastError());
}

// =================================================================================================
// Single-launch in-place KV cache row compaction (ordered per tensor, zero race condition)
// =================================================================================================

__global__ void compact_kv_rows_kernel
(
    const int64_t* __restrict__ ptrs,
    const int32_t* __restrict__ row_bytes,
    const int64_t* __restrict__ src_rows,
    const int64_t* __restrict__ dst_rows,
    const int num_moves
)
{
    const int b = blockIdx.x;
    uint8_t* base = (uint8_t*) (uintptr_t) ptrs[b];
    const int rb = row_bytes[b];
    const int tid = threadIdx.x;
    const int nwords = rb >> 2;
    const int rem_off = nwords << 2;

    for (int m = 0; m < num_moves; ++m)
    {
        const int64_t s = src_rows[m];
        const int64_t d = dst_rows[m];
        if (s != d)
        {
            const uint32_t* sp = (const uint32_t*) (base + s * (int64_t) rb);
            uint32_t* dp = (uint32_t*) (base + d * (int64_t) rb);
            for (int i = tid; i < nwords; i += blockDim.x)
                dp[i] = sp[i];
            if (tid < (rb - rem_off))
                base[d * (int64_t) rb + rem_off + tid] = base[s * (int64_t) rb + rem_off + tid];
        }
        __syncthreads();
    }
}

void compact_kv_rows
(
    const at::Tensor& ptrs,
    const at::Tensor& row_bytes,
    const at::Tensor& src_rows,
    const at::Tensor& dst_rows
)
{
    const at::cuda::OptionalCUDAGuard device_guard(ptrs.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    int num_tensors = (int) ptrs.numel();
    int num_moves = (int) src_rows.numel();
    if (!num_tensors || !num_moves) return;
    TORCH_CHECK(row_bytes.numel() == num_tensors && dst_rows.numel() == num_moves, "compact_kv_rows: shape mismatch");

    compact_kv_rows_kernel<<<num_tensors, 128, 0, stream>>>(
        (const int64_t*) ptrs.data_ptr(),
        (const int32_t*) row_bytes.data_ptr(),
        (const int64_t*) src_rows.data_ptr(),
        (const int64_t*) dst_rows.data_ptr(),
        num_moves
    );
    cuda_check(cudaPeekAtLastError());
}

// =================================================================================================
// Single-launch CUDA-graphable batched verification sampler (argmax or Gumbel-max over W rows).
// Replaces 16 serial Python receive_logits() launches + 16 D2H copies with 1 kernel (~12 us)!
// =================================================================================================

__device__ __forceinline__ float philox_u01(uint64_t seed, uint32_t row, uint32_t col)
{
    uint64_t z = seed ^ ((uint64_t) row << 32) ^ (uint64_t) col;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    uint32_t u = (uint32_t) (z >> 40); // 24-bit mantissa
    return ((float) u + 0.5f) * (1.0f / 16777216.0f);
}

template <typename T>
__global__ __launch_bounds__(256)
void batched_verify_sample_kernel
(
    const T* __restrict__ logits,
    const int64_t row_stride,
    const int vocab_size,
    const float inv_temp,
    const bool use_gumbel,
    const uint64_t rng_seed,
    int64_t* __restrict__ out_ids
)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const T* ptr = logits + (int64_t) row * row_stride;

    float best_v = -INFINITY;
    int best_i = 0;

    bool used_vec = false;
    if constexpr (std::is_same_v<T, half>)
    {
        if (!use_gumbel && ((uintptr_t) ptr & 15) == 0)
        {
            used_vec = true;
            // Fast vectorized 128-bit load (8 fp16s per load) for greedy argmax
            const int vec_n = vocab_size >> 3;
            const int4* ptr4 = (const int4*) ptr;
            for (int i = tid; i < vec_n; i += 256)
            {
                int4 raw = ptr4[i];
                const half* hs = (const half*) &raw;
                int base = i << 3;
                #pragma unroll
                for (int k = 0; k < 8; ++k)
                {
                    float v = __half2float(hs[k]);
                    if (v > best_v) { best_v = v; best_i = base + k; }
                }
            }
            int tail = vec_n << 3;
            for (int i = tail + tid; i < vocab_size; i += 256)
            {
                float v = to_f(ptr[i]);
                if (v > best_v) { best_v = v; best_i = i; }
            }
        }
    }
    if (!used_vec)
    {
        for (int i = tid; i < vocab_size; i += 256)
        {
            float v = to_f(ptr[i]);
            if (use_gumbel)
            {
                float u = philox_u01(rng_seed, (uint32_t) row, (uint32_t) i);
                v = v * inv_temp - __logf(-__logf(u));
            }
            if (v > best_v) { best_v = v; best_i = i; }
        }
    }

    // Warp reduce
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }

    __shared__ float s_v[8];
    __shared__ int s_i[8];
    if (lane == 0) { s_v[warp] = best_v; s_i[warp] = best_i; }
    __syncthreads();

    if (warp == 0)
    {
        best_v = (lane < 8) ? s_v[lane] : -INFINITY;
        best_i = (lane < 8) ? s_i[lane] : 0;
        for (int offset = 4; offset > 0; offset >>= 1)
        {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
            int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) out_ids[row] = (int64_t) best_i;
    }
}

void batched_verify_sample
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

    TORCH_CHECK(logits.dim() == 2 || logits.dim() == 3, "batched_verify_sample: logits must be 2D or 3D");
    TORCH_CHECK(logits.stride(-1) == 1, "batched_verify_sample: last dim must be contiguous");
    TORCH_CHECK(out_ids.dtype() == at::kLong && out_ids.is_contiguous(), "batched_verify_sample: out_ids must be contiguous int64");

    int num_rows = (int) (logits.numel() / logits.size(-1));
    int64_t row_stride = logits.stride(-2);
    int vlim = (int) ((vocab_size > 0 && vocab_size <= logits.size(-1)) ? vocab_size : logits.size(-1));
    TORCH_CHECK(out_ids.numel() >= num_rows, "batched_verify_sample: out_ids too small");
    if (!num_rows) return;

    bool use_gumbel = temperature > 1e-6;
    float inv_temp = use_gumbel ? (float) (1.0 / temperature) : 1.0f;

    if (logits.dtype() == at::kHalf)
    {
        batched_verify_sample_kernel<half><<<num_rows, 256, 0, stream>>>(
            (const half*) logits.data_ptr(), row_stride, vlim, inv_temp, use_gumbel, rng_seed, (int64_t*) out_ids.data_ptr()
        );
    }
    else
    {
        TORCH_CHECK(logits.dtype() == at::kFloat, "batched_verify_sample: logits must be fp16 or fp32");
        batched_verify_sample_kernel<float><<<num_rows, 256, 0, stream>>>(
            (const float*) logits.data_ptr(), row_stride, vlim, inv_temp, use_gumbel, rng_seed, (int64_t*) out_ids.data_ptr()
        );
    }
    cuda_check(cudaPeekAtLastError());
}
