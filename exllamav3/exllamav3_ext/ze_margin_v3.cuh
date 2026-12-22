// =================================================================================================
// Frontier 1: Zero-Entropy Sampler-Matched Margin Scoring (`ze_margin_v3.cu`)
// Standalone CUDA source; also included as `ze_margin_v3.cuh` by ExLlamaV3 `dflash2.cu`
// with `#define EXL3_ZE_MARGIN_V3_BIND`, layering cleanly ON TOP of `stage3_opt_tree`.
//
// Lossless stochastic breakthrough (T > 0, e.g., DefaultSampler T=0.8/min_p=0.08 and
// server ComboSampler T=1.0/top_p=0.95/top_k=64):
//   1. Bit-exact Random123/cuRAND Philox-4x32-10 draw preview matching
//      `exllamav3_ext/generator/sampling_fused.cu:39-43,786-788` (subsequence = token ID,
//      key = (depth_seed, 0), offset = 0, no cuRAND state, zero RNG advancement).
//   2. Parallel single-CTA precompute across 240 threads (`15 depths x 16 candidates`) into
//      960 B SMEM (~30 ns) fused directly inside the single-launch `<<<1, 256, smem>>>`
//      OPT-Tree V3 builder (0 extra kernel launches, 0 spills, 100% CUDA-Graph capture safe).
//   3. Exact sampler-matched Gumbel-Max margin posterior:
//        z_target = (score - hi) * ze_logit_scale
//        v        = z_target * ze_inv_temp + g_token     (g_token = -log(-log(u_token)))
//        sigma    = ze_uncertainty + ze_drift * d
//        main     = softmax16(v / sigma      over matched min_p / top_k / top_p support)
//        alt      = softmax16(v / max(1, sigma) over untruncated top-16 support)
//        q_ze     = max(1e-35, (1 - fallback) * main + fallback * alt)
//   4. Operates strictly on proposal branch scores; NEVER touches target verifier logits or
//      target RNG state. Preserves ForkOPT, BayesSAM (gated on unperturbed draft probs),
//      exact `tail_lse`, stop-token slot exclusion (`END=200001`, `EOT=200008`), and
//      `trace[16, 34]` export for censored online EWMA calibration.
// =================================================================================================

#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace ze_margin_v3 {

using i64 = long long;
using i32 = int;
using u32 = unsigned int;
using u8 = unsigned char;
static_assert(sizeof(i64) == 8 && sizeof(i32) == 4 && sizeof(u32) == 4 && sizeof(u8) == 1,
              "fixed-width type assumptions");

constexpr int K = 16;
constexpr int D = 15;
constexpr int N = D + 1;
constexpr int A = 8;
constexpr int S = K + A;
constexpr int THREADS = 256;
constexpr unsigned FULL = 0xffffffffu;
constexpr unsigned K_MASK = 0x0000ffffu;

// Exact cuRAND Philox / uniform constants (`curand_philox4x32_x.h`, `curand_globals.h`)
constexpr u32 PHILOX_M0 = 0xD2511F53u;
constexpr u32 PHILOX_M1 = 0xCD9E8D57u;
constexpr u32 PHILOX_W0 = 0x9E3779B9u;
constexpr u32 PHILOX_W1 = 0xBB67AE85u;
constexpr float CURAND_2POW32_INV_F = 2.3283064e-10f;        // bit-exact 0x2f800000 == 2^-32
constexpr float CURAND_2POW32_HALF_F = 2.3283064e-10f * 0.5f; // bit-exact 0x2f000000 == 2^-33

// ForkOPT calibrated constants (matching `opt_tree_v3_dflash2.cu`)
constexpr float OFF_UNARY_W    = 0.72f;
constexpr float OFF_PAIR_W     = 1.32f;
constexpr float GAMMA_OFF_BASE = 0.28f;
constexpr float GAMMA_OFF_STEP = 0.72f;
constexpr float BIGRAM_SLOPE   = 0.85f;
constexpr float BIGRAM_CENTER  = 3.80f;

template <typename T> __device__ __forceinline__ float ze_to_f(T v) { return float(v); }
template <> __device__ __forceinline__ float ze_to_f(half v) { return __half2float(v); }
template <> __device__ __forceinline__ float ze_to_f(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T> __device__ __forceinline__ T from_f(float v) { return T(v); }
template <> __device__ __forceinline__ half from_f(float v) { return __float2half(v); }
template <> __device__ __forceinline__ __nv_bfloat16 from_f(float v) { return __float2bfloat16(v); }

// Bit-exact first 32-bit word of `curand_init(seed, token, 0, &rng); curand(&rng);`
// Matches `curand_Philox4x32_10({0, 0, token, 0}, {seed, 0}).x` in `curand_philox4x32_x.h`.
__device__ __forceinline__ u32 philox4x32_10_first(u32 seed, u32 token)
{
    u32 x = 0u, y = 0u, z = token, w = 0u;
    u32 kx = seed, ky = 0u;
    #pragma unroll
    for (int r = 0; r < 10; ++r)
    {
        const u32 hi0 = __umulhi(PHILOX_M0, x);
        const u32 lo0 = PHILOX_M0 * x;
        const u32 hi1 = __umulhi(PHILOX_M1, z);
        const u32 lo1 = PHILOX_M1 * z;
        x = hi1 ^ y ^ kx;
        y = lo1;
        z = hi0 ^ w ^ ky;
        w = lo0;
        kx += PHILOX_W0;
        ky += PHILOX_W1;
    }
    return x;
}

// Bit-exact `curand_uniform(&rng)` from `curand_uniform.h:74`
__device__ __forceinline__ float philox_uniform(u32 seed, u32 token)
{
    const u32 word = philox4x32_10_first(seed, token);
    return fmaf(__uint2float_rn(word), CURAND_2POW32_INV_F, CURAND_2POW32_HALF_F);
}

// Bit-exact exponential draw E = -log(u) matching `sampling_fused.cu:39-43` clamps
__device__ __forceinline__ float exp_token(u32 seed, u32 token)
{
    const float u = fminf(philox_uniform(seed, token), 0.99999994f);
    return fmaxf(-__logf(fmaxf(u, 1e-20f)), 1e-20f);
}

// Bit-exact `fs_gumbel(curand_uniform(&rng))` from `sampling_fused.cu:39-43,786-788`
__device__ __forceinline__ float gumbel_token(u32 seed, u32 token)
{
    return -__logf(exp_token(seed, token));
}

// Standalone preview kernel (1 CTA x 256 threads) for parity tests or modular staging.
// Writes E = -log(U) into `out_exp` and g = -log(E) into `out_gumbel` (either may be nullptr).
extern "C" __global__ __launch_bounds__(THREADS)
void depth_races_kernel
(
    const u32* __restrict__ depth_seeds,   // [rows]
    const i64* __restrict__ cands,         // [rows, K]
    const int rows,
    const int vocab,
    float* __restrict__ out_exp,           // [rows, K] or nullptr
    float* __restrict__ out_gumbel         // [rows, K] or nullptr
)
{
    const int i = threadIdx.x;
    if (i < rows * K)
    {
        const int d = i / K;
        const i64 cid = cands[i];
        float e = 1.0f;
        float g = 0.0f;
        if (cid >= 0 && cid < vocab)
        {
            e = exp_token(depth_seeds[d], (u32)cid);
            g = -__logf(e);
        }
        if (out_exp != nullptr) out_exp[i] = e;
        if (out_gumbel != nullptr) out_gumbel[i] = g;
    }
}

// Deterministic warp-wide argmax over live frontier edges: max mass, then lowest edge index.
__device__ __forceinline__ int choose(float mass, int edge)
{
#if __CUDA_ARCH__ >= 800
    const unsigned key = (mass < 0.0f) ? 0u : (__float_as_uint(mass) + 1u);
    const unsigned best = __reduce_max_sync(FULL, key);
    if (best == 0u) return -1;
    return __reduce_min_sync(FULL, (key == best) ? edge : 0x7fffffff);
#else
    #pragma unroll
    for (int h = 16; h > 0; h >>= 1)
    {
        const float m = __shfl_xor_sync(FULL, mass, h);
        const int e = __shfl_xor_sync(FULL, edge, h);
        if (m > mass || (m == mass && e < edge)) { edge = e; mass = m; }
    }
    return (mass < 0.0f) ? -1 : edge;
#endif
}

// Warp-0 16-lane softmax over lanes 0..15 (lanes 16..31 pass active=false / -1e30f; all 32 lanes sync).
__device__ __forceinline__ float softmax16_warp(float val, bool active)
{
    const float v = active ? val : -1e30f;
    float hi = v;
    #pragma unroll
    for (int h = 8; h > 0; h >>= 1)
        hi = fmaxf(hi, __shfl_xor_sync(FULL, hi, h, 16));
    const float w = (active && hi > -1e20f) ? __expf(v - hi) : 0.0f;
    float sum = w;
    #pragma unroll
    for (int h = 8; h > 0; h >>= 1)
        sum += __shfl_xor_sync(FULL, sum, h, 16);
    return (active && sum > 0.0f) ? (w / sum) : 0.0f;
}

template <typename TG, typename TC>
__global__ __launch_bounds__(THREADS)
void ze_opt_tree_v3_kernel
(
    const float* __restrict__ unary,       // [rows, K]
    const i64* __restrict__ cands,         // [rows, K]
    const TG* __restrict__ gate,           // [rows, rank]
    const TC* __restrict__ pred_cb,        // [vocab, rank]
    const TC* __restrict__ succ_cb,        // [vocab, rank]
    const i64* __restrict__ anchor,        // [1]
    const float* __restrict__ tail_lse,    // [rows] or nullptr
    const float tail_lse_inv_temp,         // exact lse_inv_temp passed to dflash2_topk (0 if unused)
    const i32* __restrict__ trails,        // [A, N] or nullptr (col 0 = Q10 odds, cols 1..15 = ids)
    const u32 trail_flags,                 // bits [0..7]=sam_mask, bits [8..15]=grammar_mask
    const u32* __restrict__ ze_seeds,      // [rows] previewed depth seeds (or nullptr -> blind V3)
    const float ze_logit_scale,            // maps draft (score - hi) to centered target-logit units
    const float ze_inv_temp,               // 1.0f / T_job (target sampler inv_temp)
    const float ze_minp_log,               // target minp_log (<= 0 when active, -1e30f when inactive)
    const int ze_top_k,                    // target top_k (0 when inactive)
    const float ze_top_p,                  // target top_p (1.0f when inactive)
    const float ze_inv_temp_filter,        // target filter inv_temp (1/T if temp_first else 1.0)
    const float ze_uncertainty,            // sigma_0 (e.g. 0.53 at T=0.8)
    const float ze_drift,                  // per-depth sigma drift (e.g. 0.06 at T=0.8)
    const float ze_fallback,               // untruncated hedge weight (e.g. 0.13)
    const int vocab,
    const int rows,
    const int rank,
    const int cache_slots,                 // 1 or 2
    const float inv_temp,                  // 1.0f / T_eff (blind draft calibration)
    const float alpha,                     // depth decay in (0.5, 1.0]
    const i64 stop_tok0,                   // e.g. 200001 (END) or -1
    const i64 stop_tok1,                   // e.g. 200008 (EOT) or -1
    const bool force_spine,
    const bool enable_fork_opt,
    const bool enable_bayes_sam,
    i64* __restrict__ out_ids,             // [N]
    i32* __restrict__ out_parent,          // [N]
    i32* __restrict__ out_depth,           // [N]
    i32* __restrict__ out_meta,            // [2 * N]
    float* __restrict__ out_trace          // [N, 2*K + 2] or nullptr
)
{
    extern __shared__ float smem[];
    float* a_g = smem;                                       // [rank]
    float* scores = a_g + rank;                              // [K]
    float* pair_dots = scores + K;                           // [K]
    TC* bcache = reinterpret_cast<TC*>(pair_dots + K);       // [cache_slots * K * rank]

    __shared__ float ze_gumbel[D * K];                       // 960 B: precomputed Gumbel draws

    __shared__ float mass[D * 32];
    __shared__ float raw[D * 32];
    __shared__ i32 dest[D * 32];
    __shared__ u32 matches[D * 32];
    __shared__ u8 f_on_spine[D * 32];
    __shared__ u8 f_fdist[D * 32];

    __shared__ i64 node_tok[N];
    __shared__ i32 node_par[N];
    __shared__ i32 node_dep[N];
    __shared__ u32 node_mask[N];
    __shared__ u32 live[N];
    __shared__ float reach[N];
    __shared__ float decay[N];
    __shared__ u8 node_on_spine[N];
    __shared__ u8 node_fdist[N];

    __shared__ float trail_wd0[A];
    __shared__ float trail_wcont[A];
    __shared__ float trail_sdec[A];

    __shared__ i32 cached_d[2];
    __shared__ i32 cache_lru;
    __shared__ float s_u_max;

    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const bool ze_on = (ze_seeds != nullptr) && (ze_inv_temp > 0.0f) && (ze_uncertainty > 0.0f);

    // Parallel one-shot Philox-4x32-10 Gumbel precompute across 240 threads (~30 ns, 0 spills)
    if (ze_on && t < rows * K)
    {
        const int d_pre = t / K;
        const i64 cid_pre = cands[t];
        ze_gumbel[t] = (cid_pre >= 0 && cid_pre < vocab)
            ? gumbel_token(ze_seeds[d_pre], (u32)cid_pre)
            : 0.0f;
    }

    if (t < N)
        decay[t] = powf(alpha, float(t));

    if (t == 0)
    {
        node_tok[0] = anchor[0];
        node_par[0] = -1;
        node_dep[0] = 0;
        node_mask[0] = 1u;
        reach[0] = 1.0f;
        node_on_spine[0] = 1;
        node_fdist[0] = 0;
        cached_d[0] = -1;
        cached_d[1] = -1;
        cache_lru = 0;

        u32 init_live = 0u;
        for (int h = 0; h < A; ++h)
        {
            int q0 = (trails != nullptr) ? trails[h * N] : 0;
            float wf = (q0 > 0) ? (float(q0) * (1.0f / 1024.0f)) : 0.0f;
            trail_wd0[h] = wf;
            trail_wcont[h] = wf;
            trail_sdec[h] = 1.0f;
            if (q0 > 0) init_live |= (1u << h);
        }
        live[0] = init_live;
        if (out_trace != nullptr) out_trace[2 * K] = 1.0f;
    }
    __syncthreads();

    #pragma unroll 1
    for (int p = 0; p < D; ++p)
    {
        const int d = node_dep[p];
        const i64 pred = node_tok[p];
        const bool pred_stop = (p > 0) && ((pred == stop_tok0) || (pred == stop_tok1));
        const bool can_expand = (d < rows) && (d < D) && (pred >= 0) && (pred < vocab) && !pred_stop;

        if (can_expand)
        {
            const TC* a_row = pred_cb + pred * rank;
            const TG* g_row = gate + (i64)d * rank;
            for (int r = t; r < rank; r += THREADS)
                a_g[r] = ze_to_f(a_row[r]) * ze_to_f(g_row[r]);

            const i64* c_row = cands + (i64)d * K;
            const float* u_row = unary + (i64)d * K;

            if (t == 0)
            {
                float um = -1e30f;
                for (int c = 0; c < K; ++c)
                {
                    const i64 cid = c_row[c];
                    if (cid >= 0 && cid < vocab && u_row[c] > um) um = u_row[c];
                }
                s_u_max = um;
            }

            // 2-slot LRU SMEM cache for succ_cb[cands[d, 0..K-1]] in native TC (fp16/bf16)
            int slot = -1;
            if (cached_d[0] == d) slot = 0;
            else if (cache_slots > 1 && cached_d[1] == d) slot = 1;

            if (slot < 0)
            {
                slot = (cache_slots > 1) ? cache_lru : 0;
                TC* dst_base = bcache + (size_t)slot * K * rank;
                for (int c = warp; c < K; c += THREADS / 32)
                {
                    const i64 cid = c_row[c];
                    TC* dst = dst_base + c * rank;
                    if (cid >= 0 && cid < vocab)
                    {
                        const TC* b_row = succ_cb + cid * rank;
                        for (int r = lane; r < rank; r += 32)
                            dst[r] = b_row[r];
                    }
                    else
                    {
                        for (int r = lane; r < rank; r += 32)
                            dst[r] = from_f<TC>(0.0f);
                    }
                }
                __syncthreads();
                if (t == 0)
                {
                    cached_d[slot] = d;
                    if (cache_slots > 1) cache_lru = 1 - slot;
                }
                __syncthreads();
            }
            else
            {
                if (t == 0 && cache_slots > 1) cache_lru = 1 - slot;
                __syncthreads();
            }

            const bool par_sp = (node_on_spine[p] != 0);
            const float u_max = s_u_max;
            const TC* cache_base = bcache + (size_t)slot * K * rank;

            for (int c = warp; c < K; c += THREADS / 32)
            {
                const i64 cid = c_row[c];
                float dot = 0.0f;
                if (cid >= 0 && cid < vocab)
                {
                    const TC* b_row = cache_base + c * rank;
                    for (int r = lane; r < rank; r += 32)
                        dot = fmaf(a_g[r], ze_to_f(b_row[r]), dot);
                }
                #pragma unroll
                for (int h = 16; h > 0; h >>= 1)
                    dot += __shfl_xor_sync(FULL, dot, h);
                if (lane == 0)
                {
                    pair_dots[c] = dot;
                    if (cid >= 0 && cid < vocab)
                    {
                        scores[c] = (par_sp || !enable_fork_opt)
                            ? (u_row[c] + dot)
                            : (u_max + OFF_UNARY_W * (u_row[c] - u_max) + OFF_PAIR_W * dot);
                    }
                    else
                    {
                        scores[c] = -1e30f;
                    }
                }
            }
            __syncthreads();
        }

        // Warp 0 performs exact draft softmax + optional ZE-Margin posterior + BayesSAM +
        // ForkOPT mixture + best-first pop
        if (warp == 0)
        {
            const int x = lane;
            const int e = p * 32 + x;
            int top_c = K;

            if (can_expand)
            {
                const i64* c_row = cands + (i64)d * K;
                const i64 cid = (x < K) ? c_row[x] : -1;
                const bool c_valid = (x < K) && (cid >= 0) && (cid < vocab);
                const float sc = c_valid ? scores[x] : -1e30f;

                float hi = sc;
                top_c = c_valid ? x : K;
                #pragma unroll
                for (int h = 16; h > 0; h >>= 1)
                {
                    const float oh = __shfl_xor_sync(FULL, hi, h);
                    const int oc = __shfl_xor_sync(FULL, top_c, h);
                    if (oh > hi || (oh == hi && oc < top_c)) { hi = oh; top_c = oc; }
                }

                // 1. Unperturbed calibrated draft distribution q_draft (used for blind mode,
                //    BayesSAM depth-0 agreement gating, and censored Calibration trace)
                const float s_rel = c_valid ? (sc - hi) : -1e30f;
                const float z = c_valid ? (s_rel * inv_temp) : -1e30f;
                const float ex = c_valid ? __expf(z) : 0.0f;
                float sum_e = ex;
                #pragma unroll
                for (int h = 16; h > 0; h >>= 1)
                    sum_e += __shfl_xor_sync(FULL, sum_e, h);

                float z_tail = 0.0f;
                if (tail_lse != nullptr && hi > -1e20f && fabsf(tail_lse_inv_temp - inv_temp) <= 1e-4f)
                {
                    const float diff = tail_lse[d] - hi * inv_temp;
                    if (diff > -30.0f) z_tail = __expf(fminf(diff, 20.0f));
                }
                const float inv_z = (sum_e + z_tail > 0.0f) ? (1.0f / (sum_e + z_tail)) : 0.0f;
                const float q_draft = c_valid ? (ex * inv_z) : 0.0f;

                // 2. Sampler-matched Zero-Entropy Gumbel-Max margin posterior q_edge
                float q_edge = q_draft;
                if (ze_on)
                {
                    const float z_tgt = c_valid ? (s_rel * ze_logit_scale) : -1e30f;
                    const float g_x = c_valid ? ze_gumbel[d * K + x] : 0.0f;
                    const float v_x = c_valid ? fmaf(z_tgt, ze_inv_temp, g_x) : -1e30f;
                    const float sigma = ze_uncertainty + ze_drift * float(d);
                    const float inv_sigma = 1.0f / sigma;
                    const float inv_sigma_alt = 1.0f / fmaxf(1.0f, sigma);

                    bool keep = c_valid && (z_tgt >= ze_minp_log);

                    // Optional exact support filter for Mode 3 (top_k < 16 or exact-tail top_p)
                    const bool want_topk = (ze_top_k > 0) && (ze_top_k < K);
                    const float filt_scale = ze_logit_scale * ze_inv_temp_filter;
                    const bool want_topp = (ze_top_p < 0.9999f) && (tail_lse != nullptr)
                                           && (fabsf(tail_lse_inv_temp - filt_scale) <= 1e-4f);
                    if (want_topk || want_topp)
                    {
                        const float ex_f = c_valid ? __expf(z_tgt * ze_inv_temp_filter) : 0.0f;
                        float sum_f = ex_f;
                        #pragma unroll
                        for (int h = 8; h > 0; h >>= 1)
                            sum_f += __shfl_xor_sync(FULL, sum_f, h, 16);

                        float z_tail_f = 0.0f;
                        if (want_topp && hi > -1e20f)
                        {
                            const float diff_f = tail_lse[d] - hi * tail_lse_inv_temp;
                            if (diff_f > -30.0f) z_tail_f = __expf(fminf(diff_f, 20.0f));
                        }
                        const float inv_zf = (sum_f + z_tail_f > 0.0f) ? (1.0f / (sum_f + z_tail_f)) : 0.0f;

                        int rank_x = 0;
                        float cum_before = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < K; ++j)
                        {
                            const float zj = __shfl_sync(FULL, z_tgt, j);
                            const float ej = __shfl_sync(FULL, ex_f, j);
                            const bool vj = (j < K) && (zj > -1e20f);
                            if (c_valid && vj && (zj > z_tgt || (zj == z_tgt && j < x)))
                            {
                                rank_x += 1;
                                cum_before += ej;
                            }
                        }
                        if (want_topk && rank_x >= ze_top_k) keep = false;
                        if (want_topp && rank_x > 0 && (cum_before * inv_zf) >= ze_top_p) keep = false;
                    }

                    // Ensure top candidate always remains in main support (prevents empty softmax)
                    if (c_valid && x == top_c) keep = true;

                    const float main_p = softmax16_warp(v_x * inv_sigma, keep);
                    const float alt_p  = softmax16_warp(v_x * inv_sigma_alt, c_valid);
                    if (c_valid)
                    {
                        q_edge = fmaxf(1e-35f, fmaf(1.0f - ze_fallback, main_p, ze_fallback * alt_p));
                    }
                    else
                    {
                        q_edge = 0.0f;
                    }
                }

                const bool prior = (trails != nullptr) && (x >= K) && (x < S)
                                   && ((live[p] & (1u << (x - K))) != 0u);
                int tok = c_valid ? int(cid) : (prior ? trails[(x - K) * N + d + 1] : -1);
                if (tok < 0 || tok >= vocab) tok = -1;

                unsigned peers;
#if __CUDA_ARCH__ >= 700
                peers = __match_any_sync(FULL, tok);
#else
                peers = 0u;
                #pragma unroll
                for (int j = 0; j < 32; ++j)
                    if (tok == __shfl_sync(FULL, tok, j)) peers |= (1u << j);
#endif

                // Bayesian depth-0 SAM posterior update (strictly uses unperturbed q_draft!)
                if (p == 0 && enable_bayes_sam && (trail_flags & 0xffu) != 0u && trails != nullptr)
                {
                    float q0_max = q_draft;
                    #pragma unroll
                    for (int h = 16; h > 0; h >>= 1)
                        q0_max = fmaxf(q0_max, __shfl_xor_sync(FULL, q0_max, h));

                    const unsigned draft_match = peers & K_MASK;
                    const int match_lane = __ffs(draft_match) - 1;
                    const float shfl_q = __shfl_sync(FULL, q_draft, (match_lane >= 0) ? match_lane : 0);
                    const float p0_h = (match_lane >= 0) ? shfl_q : 0.002f;

                    if (x >= K && x < S)
                    {
                        const int hi_idx = x - K;
                        if ((trail_flags & (1u << hi_idx)) != 0u && tok >= 0)
                        {
                            const float wp = trail_wd0[hi_idx];
                            if (wp > 0.0f)
                            {
                                float sdec = (wp <= 0.35f) ? 0.62f : ((wp <= 0.90f) ? 0.86f : 0.94f);
                                float wd0 = wp, wct = wp;
                                if (p0_h >= 0.12f)
                                {
                                    const float boost = 1.0f + 2.0f * p0_h;
                                    const float w_post = fminf(
                                        5.0f,
                                        fmaxf(wp * boost, (wp <= 0.35f) ? 0.75f : wp * 1.15f)
                                    );
                                    wd0 = w_post;
                                    wct = fminf(5.0f, fmaxf(w_post, wp));
                                    sdec = fminf(0.96f, sdec + 0.02f);
                                }
                                else if (p0_h < 0.02f)
                                {
                                    if (wp <= 0.35f)
                                    {
                                        wd0 = wp * 0.20f;
                                        wct = wp * 0.45f;
                                        sdec = 0.55f;
                                    }
                                    else if (q0_max >= 0.70f)
                                    {
                                        const float contra = fminf(1.0f, (q0_max - 0.70f) / 0.25f);
                                        const float damp = 0.22f - 0.16f * contra;
                                        wd0 = fminf(wp * damp, 0.22f);
                                        wct = wp * (0.75f - 0.25f * contra);
                                    }
                                    else if (q0_max >= 0.45f)
                                    {
                                        const float contra = (q0_max - 0.45f) / 0.25f;
                                        const float damp = 0.85f - 0.55f * contra;
                                        wd0 = wp * damp;
                                        wct = wp * 0.90f;
                                    }
                                    else
                                    {
                                        wd0 = wp * 0.90f;
                                        wct = wp * 0.95f;
                                    }
                                }
                                trail_wd0[hi_idx] = wd0;
                                trail_wcont[hi_idx] = wct;
                                trail_sdec[hi_idx] = sdec;
                            }
                        }
                    }
                    __syncwarp();
                }

                // Uncontested HMM continuation check across active trails
                const unsigned active_mask = __ballot_sync(FULL, prior && tok >= 0);
                const int first_lane = __ffs(active_mask) - 1;
                const int first_tok = __shfl_sync(FULL, tok, (first_lane >= 0) ? first_lane : 0);
                const bool uncontested = (d >= 1) && (active_mask != 0u)
                    && (__ballot_sync(FULL, prior && tok >= 0 && tok != first_tok) == 0u);

                int w_q10 = 0;
                if (prior && tok >= 0)
                {
                    const int hi_idx = x - K;
                    float w_f = 0.0f;
                    if (d == 0)
                    {
                        w_f = trail_wd0[hi_idx];
                    }
                    else
                    {
                        const bool is_sam = ((trail_flags & (1u << hi_idx)) != 0u);
                        const bool is_gram = ((trail_flags & (1u << (8 + hi_idx))) != 0u);
                        if (enable_bayes_sam && is_sam)
                        {
                            if (uncontested && trail_wd0[hi_idx] >= 0.35f && trail_wcont[hi_idx] > 0.45f)
                                w_f = fminf(14.0f, trail_wcont[hi_idx] * 3.2f) * powf(trail_sdec[hi_idx], float(d - 1));
                            else
                                w_f = trail_wcont[hi_idx] * powf(trail_sdec[hi_idx], float(d));
                        }
                        else if (enable_fork_opt && !is_sam && is_gram)
                        {
                            w_f = uncontested ? fminf(18.0f, trail_wcont[hi_idx] * 4.0f) : trail_wcont[hi_idx];
                        }
                        else
                        {
                            w_f = trail_wcont[hi_idx];
                        }
                    }
                    const int q = __float2int_rn(w_f * 1024.0f);
                    w_q10 = (q < 0) ? 0 : ((q > 65536) ? 65536 : q);
                }

                int total = 0, own = 0;
#if __CUDA_ARCH__ >= 800
                total = __reduce_add_sync(FULL, w_q10);
                own = __reduce_add_sync(peers, w_q10);
#else
                #pragma unroll
                for (int j = K; j < S; ++j)
                {
                    const int v = __shfl_sync(FULL, w_q10, j);
                    total += v;
                    if (peers & (1u << j)) own += v;
                }
#endif

                const bool par_sp = (node_on_spine[p] != 0);
                const int par_fd = int(node_fdist[p]);
                float gamma_fork = 1.0f;
                if (enable_fork_opt && !par_sp && c_valid)
                {
                    const float big_sig = 1.0f / (1.0f + __expf(-BIGRAM_SLOPE * (pair_dots[x] - BIGRAM_CENTER)));
                    const int fd_pow = (par_fd > 1) ? ((par_fd - 1 < 3) ? (par_fd - 1) : 3) : 0;
                    float step_dec = 1.0f;
                    for (int pp = 0; pp < fd_pow; ++pp) step_dec *= GAMMA_OFF_STEP;
                    gamma_fork = (GAMMA_OFF_BASE + (1.0f - GAMMA_OFF_BASE) * big_sig) * step_dec;
                }

                const float draft_eff = q_edge * gamma_fork;
                const float prob_eff = (1024.0f * draft_eff + float(own)) / (1024.0f + float(total));
                const bool is_stop = (tok == stop_tok0) || (tok == stop_tok1);
                const bool valid = (tok >= 0) && (tok < vocab) && !is_stop
                                   && (__ffs(peers) == x + 1)
                                   && (x < K || own > 0);
                const bool is_sp = par_sp && (x == top_c);
                const float step_decay = (enable_fork_opt && own > 0) ? alpha : decay[d + 1];

                raw[e] = prob_eff;
                dest[e] = tok;
                matches[e] = (peers >> K) & ((1u << A) - 1u);
                f_on_spine[e] = is_sp ? 1 : 0;
                f_fdist[e] = is_sp ? 0 : u8(par_fd + 1);
                mass[e] = valid ? (reach[p] * prob_eff * step_decay) : -1.0f;

                if (out_trace != nullptr)
                {
                    float h_ent = (c_valid && q_draft > 0.0f) ? (-q_draft * __logf(q_draft)) : 0.0f;
                    #pragma unroll
                    for (int j = 16; j > 0; j >>= 1)
                        h_ent += __shfl_xor_sync(FULL, h_ent, j);
                    if (x < K)
                    {
                        float* tr = out_trace + p * (2 * K + 2);
                        tr[x] = float(c_row[x]);
                        tr[K + x] = z;
                        if (x == 0) tr[2 * K + 1] = h_ent;
                    }
                }
            }
            else
            {
                raw[e] = 0.0f;
                dest[e] = -1;
                matches[e] = 0u;
                f_on_spine[e] = 0;
                f_fdist[e] = 1;
                mass[e] = -1.0f;
                if (out_trace != nullptr && x < K)
                {
                    float* tr = out_trace + p * (2 * K + 2);
                    tr[x] = -1.0f;
                    tr[K + x] = 0.0f;
                    if (x == 0) tr[2 * K + 1] = 0.0f;
                }
            }

            __syncwarp();

            int f = -1;
            if (force_spine && can_expand && p < rows && top_c < K && mass[p * 32 + top_c] >= 0.0f)
            {
                f = p * 32 + top_c;
            }
            else
            {
                float best = -1.0f;
                int pos = 0x7fffffff;
                #pragma unroll 1
                for (int i = x; i <= e; i += 32)
                {
                    const float m = mass[i];
                    if (m > best) { best = m; pos = i; }
                }
                f = choose(best, pos);
            }

            if (x == 0)
            {
                const int n = p + 1;
                if (f >= 0 && f < D * 32 && mass[f] >= 0.0f)
                {
                    const int up = f / 32;
                    node_tok[n] = i64(dest[f]);
                    node_par[n] = up;
                    node_dep[n] = node_dep[up] + 1;
                    node_mask[n] = node_mask[up] | (1u << n);
                    live[n] = matches[f];
                    reach[n] = mass[f];
                    node_on_spine[n] = f_on_spine[f];
                    node_fdist[n] = f_fdist[f];
                    mass[f] = -1.0f;
                    if (out_trace != nullptr) out_trace[n * (2 * K + 2) + 2 * K] = raw[f];
                }
                else
                {
                    node_tok[n] = node_tok[0];
                    node_par[n] = 0;
                    node_dep[n] = 1;
                    node_mask[n] = 1u | (1u << n);
                    live[n] = 0u;
                    reach[n] = 0.0f;
                    node_on_spine[n] = 0;
                    node_fdist[n] = 1;
                    if (out_trace != nullptr) out_trace[n * (2 * K + 2) + 2 * K] = 0.0f;
                }
            }
        }
        __syncthreads();
    }

    if (t < N)
    {
        out_ids[t] = node_tok[t];
        out_parent[t] = node_par[t];
        out_depth[t] = node_dep[t];
        out_meta[t] = i32(node_mask[t]);
        out_meta[N + t] = node_dep[t];
    }
    if (out_trace != nullptr)
    {
        if (t < 32) out_trace[D * (2 * K + 2) + t] = 0.0f;
        if (t == 0) out_trace[D * (2 * K + 2) + 2 * K + 1] = 0.0f;
    }
}

#ifndef EXL3_ZE_MARGIN_V3_BIND
// Explicit template instantiations for standalone `nvcc -arch=sm_86 -c` & NVRTC verification
template __global__ void ze_opt_tree_v3_kernel<half, half>(
    const float* __restrict__, const i64* __restrict__, const half* __restrict__,
    const half* __restrict__, const half* __restrict__, const i64* __restrict__,
    const float* __restrict__, float, const i32* __restrict__, u32,
    const u32* __restrict__, float, float, float, int, float, float, float, float, float,
    int, int, int, int, float, float, i64, i64, bool, bool, bool,
    i64* __restrict__, i32* __restrict__, i32* __restrict__, i32* __restrict__, float* __restrict__);
template __global__ void ze_opt_tree_v3_kernel<half, __nv_bfloat16>(
    const float* __restrict__, const i64* __restrict__, const half* __restrict__,
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__, const i64* __restrict__,
    const float* __restrict__, float, const i32* __restrict__, u32,
    const u32* __restrict__, float, float, float, int, float, float, float, float, float,
    int, int, int, int, float, float, i64, i64, bool, bool, bool,
    i64* __restrict__, i32* __restrict__, i32* __restrict__, i32* __restrict__, float* __restrict__);
template __global__ void ze_opt_tree_v3_kernel<float, half>(
    const float* __restrict__, const i64* __restrict__, const float* __restrict__,
    const half* __restrict__, const half* __restrict__, const i64* __restrict__,
    const float* __restrict__, float, const i32* __restrict__, u32,
    const u32* __restrict__, float, float, float, int, float, float, float, float, float,
    int, int, int, int, float, float, i64, i64, bool, bool, bool,
    i64* __restrict__, i32* __restrict__, i32* __restrict__, i32* __restrict__, float* __restrict__);
template __global__ void ze_opt_tree_v3_kernel<float, __nv_bfloat16>(
    const float* __restrict__, const i64* __restrict__, const float* __restrict__,
    const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__, const i64* __restrict__,
    const float* __restrict__, float, const i32* __restrict__, u32,
    const u32* __restrict__, float, float, float, int, float, float, float, float, float,
    int, int, int, int, float, float, i64, i64, bool, bool, bool,
    i64* __restrict__, i32* __restrict__, i32* __restrict__, i32* __restrict__, float* __restrict__);
#endif

} // namespace ze_margin_v3

#ifdef EXL3_ZE_MARGIN_V3_BIND
// Included inside ExLlamaV3 `dflash2.cu` (ATen, CUDAGuard, CUDAContext, cuda_check already included).
void dflash2_ze_margin_tree_v3
(
    const at::Tensor& unary,
    const at::Tensor& cands,
    const at::Tensor& gate,
    const at::Tensor& pred_cb,
    const at::Tensor& succ_cb,
    const at::Tensor& anchor,
    const c10::optional<at::Tensor>& tail_lse,
    double tail_lse_inv_temp,
    const c10::optional<at::Tensor>& trails,
    int64_t trail_flags,
    const c10::optional<at::Tensor>& ze_seeds,
    double ze_logit_scale,
    double ze_inv_temp,
    double ze_minp_log,
    int64_t ze_top_k,
    double ze_top_p,
    double ze_inv_temp_filter,
    double ze_uncertainty,
    double ze_drift,
    double ze_fallback,
    double temperature,
    double alpha,
    int64_t stop_tok0,
    int64_t stop_tok1,
    bool force_spine,
    bool enable_fork_opt,
    bool enable_bayes_sam,
    at::Tensor& out_ids,
    at::Tensor& out_parent,
    at::Tensor& out_depth,
    at::Tensor& out_tree_meta,
    const c10::optional<at::Tensor>& out_trace
)
{
    using namespace ze_margin_v3;
    TORCH_CHECK(unary.is_cuda() && cands.device() == unary.device() && gate.device() == unary.device() &&
                anchor.device() == unary.device() && out_ids.device() == unary.device() &&
                out_parent.device() == unary.device() && out_depth.device() == unary.device() &&
                out_tree_meta.device() == unary.device(),
                "dflash2_ze_margin_tree_v3: all tensors must be on the same CUDA device");
    const at::cuda::OptionalCUDAGuard device_guard(unary.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(unary.dim() == 3 && unary.size(0) == 1 && cands.sizes() == unary.sizes(),
                "dflash2_ze_margin_tree_v3: unary/cands shape mismatch (bsz must be 1)");
    TORCH_CHECK(unary.scalar_type() == at::kFloat && cands.scalar_type() == at::kLong &&
                anchor.scalar_type() == at::kLong && anchor.numel() == 1 &&
                out_ids.scalar_type() == at::kLong && out_parent.scalar_type() == at::kInt &&
                out_depth.scalar_type() == at::kInt && out_tree_meta.scalar_type() == at::kInt,
                "dflash2_ze_margin_tree_v3: input/output scalar type mismatch");

    const int rows = (int)unary.size(1);
    const int k = (int)unary.size(2);
    const int rank = (int)gate.size(2);
    const int vocab = (int)pred_cb.size(0);

    TORCH_CHECK(rows >= 1 && rows <= D, "dflash2_ze_margin_tree_v3: rows must be in 1..15");
    TORCH_CHECK(k == K, "dflash2_ze_margin_tree_v3: k must be 16");
    TORCH_CHECK(gate.dim() == 3 && gate.size(0) == 1 && gate.size(1) == rows && rank >= 1 && rank <= 512,
                "dflash2_ze_margin_tree_v3: gate shape mismatch (rank must be in 1..512)");
    TORCH_CHECK(pred_cb.dim() == 2 && pred_cb.size(1) == rank && succ_cb.sizes() == pred_cb.sizes(),
                "dflash2_ze_margin_tree_v3: codebook shape mismatch");
    TORCH_CHECK(pred_cb.device() == unary.device() && succ_cb.device() == unary.device(),
                "dflash2_ze_margin_tree_v3: codebooks must be CUDA tensors or zero-copy aliases on unary.device");
    TORCH_CHECK(temperature >= 0.05 && temperature <= 16.0 && alpha > 0.0 && alpha <= 1.0,
                "dflash2_ze_margin_tree_v3: invalid temperature or alpha");
    TORCH_CHECK((gate.scalar_type() == at::kHalf || gate.scalar_type() == at::kFloat) &&
                (pred_cb.scalar_type() == at::kHalf || pred_cb.scalar_type() == at::kBFloat16) &&
                pred_cb.scalar_type() == succ_cb.scalar_type(),
                "dflash2_ze_margin_tree_v3: unsupported gate or codebook dtype");
    TORCH_CHECK(unary.is_contiguous() && cands.is_contiguous() && gate.is_contiguous() &&
                pred_cb.is_contiguous() && succ_cb.is_contiguous() && anchor.is_contiguous() &&
                out_ids.is_contiguous() && out_parent.is_contiguous() &&
                out_depth.is_contiguous() && out_tree_meta.is_contiguous(),
                "dflash2_ze_margin_tree_v3: inputs/outputs must be contiguous");
    TORCH_CHECK(out_ids.numel() == N && out_parent.numel() == N &&
                out_depth.numel() == N && out_tree_meta.numel() == 2 * N,
                "dflash2_ze_margin_tree_v3: output size mismatch");

    const float* lse_ptr = nullptr;
    if (tail_lse.has_value() && tail_lse.value().numel() >= rows)
    {
        TORCH_CHECK(tail_lse.value().device() == unary.device() && tail_lse.value().dtype() == at::kFloat &&
                    tail_lse.value().is_contiguous(),
                    "dflash2_ze_margin_tree_v3: tail_lse must be contiguous CUDA float on unary.device");
        lse_ptr = (const float*)tail_lse.value().data_ptr();
    }

    const i32* trails_ptr = nullptr;
    if (trails.has_value() && trails.value().numel() >= A * N)
    {
        TORCH_CHECK(trails.value().device() == unary.device() && trails.value().dtype() == at::kInt &&
                    trails.value().is_contiguous(),
                    "dflash2_ze_margin_tree_v3: trails must be contiguous CUDA int32[8, 16] on unary.device");
        trails_ptr = (const i32*)trails.value().data_ptr();
    }

    const u32* ze_ptr = nullptr;
    if (ze_seeds.has_value() && ze_seeds.value().numel() >= rows)
    {
        TORCH_CHECK(ze_seeds.value().device() == unary.device() &&
                    ze_seeds.value().dtype() == at::kInt &&
                    ze_seeds.value().is_contiguous(),
                    "dflash2_ze_margin_tree_v3: ze_seeds must be contiguous CUDA int32[>=rows] (bitcast u32)");
        TORCH_CHECK(ze_logit_scale > 0.0 && ze_inv_temp > 0.0 && ze_uncertainty > 0.0 &&
                    ze_drift >= 0.0 && ze_fallback >= 0.0 && ze_fallback <= 1.0,
                    "dflash2_ze_margin_tree_v3: invalid ZE margin parameters");
        ze_ptr = reinterpret_cast<const u32*>(ze_seeds.value().data_ptr());
    }

    float* trace_ptr = nullptr;
    if (out_trace.has_value() && out_trace.value().numel() >= N * (2 * K + 2))
    {
        TORCH_CHECK(out_trace.value().device() == unary.device() && out_trace.value().dtype() == at::kFloat &&
                    out_trace.value().is_contiguous(),
                    "dflash2_ze_margin_tree_v3: out_trace must be contiguous CUDA float[16, 34] on unary.device");
        trace_ptr = (float*)out_trace.value().data_ptr();
    }

    const float inv_temp = (float)(1.0 / temperature);
    const int cache_slots = ((size_t)2 * K * rank * sizeof(half) <= 20480) ? 2 : 1;
    const size_t smem = ((size_t)rank + 2 * K) * sizeof(float)
                        + (size_t)cache_slots * K * rank * sizeof(half);

    #define LAUNCH_ZE_V3(TG, TC) \
        ze_margin_v3::ze_opt_tree_v3_kernel<TG, TC><<<1, THREADS, smem, stream>>>( \
            (const float*)unary.data_ptr(), \
            reinterpret_cast<const i64*>(cands.data_ptr()), \
            (const TG*)gate.data_ptr(), \
            (const TC*)pred_cb.data_ptr(), \
            (const TC*)succ_cb.data_ptr(), \
            reinterpret_cast<const i64*>(anchor.data_ptr()), \
            lse_ptr, \
            (float)tail_lse_inv_temp, \
            trails_ptr, \
            (u32)trail_flags, \
            ze_ptr, \
            (float)ze_logit_scale, \
            (float)ze_inv_temp, \
            (float)ze_minp_log, \
            (int)ze_top_k, \
            (float)ze_top_p, \
            (float)ze_inv_temp_filter, \
            (float)ze_uncertainty, \
            (float)ze_drift, \
            (float)ze_fallback, \
            vocab, rows, rank, cache_slots, \
            inv_temp, (float)alpha, \
            (i64)stop_tok0, (i64)stop_tok1, \
            force_spine, enable_fork_opt, enable_bayes_sam, \
            reinterpret_cast<i64*>(out_ids.data_ptr()), \
            reinterpret_cast<i32*>(out_parent.data_ptr()), \
            reinterpret_cast<i32*>(out_depth.data_ptr()), \
            reinterpret_cast<i32*>(out_tree_meta.data_ptr()), \
            trace_ptr \
        );
    if (gate.scalar_type() == at::kHalf)
    {
        if (pred_cb.scalar_type() == at::kHalf) { LAUNCH_ZE_V3(half, half) }
        else                                    { LAUNCH_ZE_V3(half, __nv_bfloat16) }
    }
    else
    {
        if (pred_cb.scalar_type() == at::kHalf) { LAUNCH_ZE_V3(float, half) }
        else                                    { LAUNCH_ZE_V3(float, __nv_bfloat16) }
    }
    #undef LAUNCH_ZE_V3
    cuda_check(cudaPeekAtLastError());
}
#endif
