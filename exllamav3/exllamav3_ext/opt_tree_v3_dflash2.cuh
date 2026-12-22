// =================================================================================================
// Unified Speculative OPT-Tree V3 ("ForkOPT + BayesSAM + TailLSE + CensoredCalib")
// Standalone CUDA source; also included as `opt_tree_v3_dflash2.cuh` by ExLlamaV3 `dflash2.cu`
// with `#define EXL3_OPT_TREE_V3_BIND`.
//
// Synthesizes the DP optimal tree builder with hybrid multi-prior scoring:
//   1. Zero-HBM-overhead Exact Full-Vocab Tail Log-Sum-Exp (`tail_lse`) computed inside
//      `dflash2_topk_kernel` at the exact calibrated `inv_temp = 1 / T_eff`.
//   2. Single-launch `<<<1, 256, smem>>>` tree builder (15 expansions instead of 360 blocks)
//      with 2-slot LRU SMEM `succ_cb` depth cache in native `TC` (`half`/`bf16`), cutting
//      PCIe codebook traffic 2-4x under `EXL3_DFLASH2_HOST_CB=1` with zero bf16 precision loss.
//   3. Shift-invariant ForkOPT off-spine pairwise re-anchoring (`u_max + 0.72*(u-u_max) + 1.32*dot`)
//      + pairwise-adaptive reliability discount applied ONLY to stale draft probability (never
//      discounting live ATEM grammar or confirmed SAM prior trails).
//   4. Warp-parallel 8-trail Q10 odds mixture (`__match_any_sync` + `__reduce_add_sync` +
//      `__reduce_max_sync` deterministic tie-breaking, structurally zero duplicate siblings),
//      plus Bayesian depth-0 SAM posterior gating and uncontested HMM continuation boost.
//   5. Exact stop-token slot exclusion (`END=200001`, `EOT=200008` stay in denominator, never
//      spend a tree slot; `EOM=200007` remains eligible).
//   6. Exact `trace[16, 34]` export for censored online EWMA `Calibration`.
//   7. Dynamic `vocab` (no hardcoded 202048), zero `trap` crashes, 100% CUDA-Graph capture safe.
// =================================================================================================

#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace muse_tree_v3 {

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

// ForkOPT calibrated constants (verified across Suite A & Suite B simulators)
constexpr float OFF_UNARY_W    = 0.72f;
constexpr float OFF_PAIR_W     = 1.32f;
constexpr float GAMMA_OFF_BASE = 0.28f;
constexpr float GAMMA_OFF_STEP = 0.72f;
constexpr float BIGRAM_SLOPE   = 0.85f;
constexpr float BIGRAM_CENTER  = 3.80f;

template <typename T> __device__ __forceinline__ float opt_to_f(T v) { return float(v); }
template <> __device__ __forceinline__ float opt_to_f(half v) { return __half2float(v); }
template <> __device__ __forceinline__ float opt_to_f(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T> __device__ __forceinline__ T from_f(float v) { return T(v); }
template <> __device__ __forceinline__ half from_f(float v) { return __float2half(v); }
template <> __device__ __forceinline__ __nv_bfloat16 from_f(float v) { return __float2bfloat16(v); }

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

template <typename TG, typename TC>
__global__ __launch_bounds__(THREADS)
void opt_tree_v3_kernel
(
    const float* __restrict__ unary,       // [rows, K]
    const i64* __restrict__ cands,         // [rows, K]
    const TG* __restrict__ gate,           // [rows, rank]
    const TC* __restrict__ pred_cb,        // [vocab, rank]
    const TC* __restrict__ succ_cb,        // [vocab, rank]
    const i64* __restrict__ anchor,        // [1]
    const float* __restrict__ tail_lse,    // [rows] or nullptr
    const i32* __restrict__ trails,        // [A, N] or nullptr (col 0 = Q10 odds, cols 1..15 = ids)
    const u32 trail_flags,                 // bits [0..7]=sam_mask, bits [8..15]=grammar_mask
    const int vocab,
    const int rows,
    const int rank,
    const int cache_slots,                 // 1 or 2
    const float inv_temp,                  // 1.0f / T_eff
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
                a_g[r] = opt_to_f(a_row[r]) * opt_to_f(g_row[r]);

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
                        dot = fmaf(a_g[r], opt_to_f(b_row[r]), dot);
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

        // Warp 0 performs exact softmax + tail_lse + BayesSAM + ForkOPT mixture + best-first pop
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

                const float z = c_valid ? ((sc - hi) * inv_temp) : -1e30f;
                const float ex = c_valid ? __expf(z) : 0.0f;
                float sum_e = ex;
                #pragma unroll
                for (int h = 16; h > 0; h >>= 1)
                    sum_e += __shfl_xor_sync(FULL, sum_e, h);

                float z_tail = 0.0f;
                if (tail_lse != nullptr && hi > -1e20f)
                {
                    const float diff = tail_lse[d] - hi * inv_temp;
                    if (diff > -30.0f) z_tail = __expf(fminf(diff, 20.0f));
                }
                const float inv_z = (sum_e + z_tail > 0.0f) ? (1.0f / (sum_e + z_tail)) : 0.0f;
                const float q_x = c_valid ? (ex * inv_z) : 0.0f;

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

                // Bayesian depth-0 SAM posterior update
                if (p == 0 && enable_bayes_sam && (trail_flags & 0xffu) != 0u && trails != nullptr)
                {
                    float q0_max = q_x;
                    #pragma unroll
                    for (int h = 16; h > 0; h >>= 1)
                        q0_max = fmaxf(q0_max, __shfl_xor_sync(FULL, q0_max, h));

                    const unsigned draft_match = peers & K_MASK;
                    const int match_lane = __ffs(draft_match) - 1;
                    const float shfl_q = __shfl_sync(FULL, q_x, (match_lane >= 0) ? match_lane : 0);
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

                // Uncontested HMM continuation check across active trails (4 warp instructions)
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

                // ForkOPT discount applies ONLY to draft probability, never live prior trails!
                const float draft_eff = q_x * gamma_fork;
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
                    float h_ent = (c_valid && q_x > 0.0f) ? (-q_x * __logf(q_x)) : 0.0f;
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

#ifndef EXL3_OPT_TREE_V3_BIND
#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif
// Standalone compilation check copy of zero-HBM-overhead top-k + tail_lse kernel
constexpr int TOPK_THREADS = 256;

template <int E_N, int TOPK_K>
__device__ __forceinline__ void warp_topk_v3(float (&x)[E_N], int (&id)[E_N], float* out_v, int* out_ix)
{
    const int lane = threadIdx.x & 31;
    float cur = -INFINITY; int arg = 0;
    #pragma unroll
    for (int i = 0; i < E_N; ++i) if (x[i] > cur) { cur = x[i]; arg = i; }
    for (int k = 0; k < TOPK_K; ++k)
    {
        float best = cur; int best_lane = lane;
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            float o_best = __shfl_xor_sync(FULL, best, offset);
            int o_lane = __shfl_xor_sync(FULL, best_lane, offset);
            if (o_best > best || (o_best == best && o_lane < best_lane)) { best = o_best; best_lane = o_lane; }
        }
        int best_id = -1;
        #pragma unroll
        for (int i = 0; i < E_N; ++i) if (i == arg) best_id = id[i];
        best_id = __shfl_sync(FULL, best_id, best_lane);
        if (lane == 0) { out_v[k] = best; out_ix[k] = best_id; }
        if (lane == best_lane)
        {
            #pragma unroll
            for (int i = 0; i < E_N; ++i) if (i == arg) x[i] = -INFINITY;
            cur = -INFINITY; arg = 0;
            #pragma unroll
            for (int i = 0; i < E_N; ++i) if (x[i] > cur) { cur = x[i]; arg = i; }
        }
    }
}

template <int E_N, int TOPK_K>
__device__ __forceinline__ void block_topk_v3(float (&x)[E_N], int (&id)[E_N], float* out_v, int* out_ix, float* s_wv, int* s_wix)
{
    constexpr int M = TOPK_K / 4;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    warp_topk_v3<E_N, TOPK_K>(x, id, s_wv + warp * TOPK_K, s_wix + warp * TOPK_K);
    __syncthreads();
    if (warp == 0)
    {
        float y[M]; int yid[M];
        #pragma unroll
        for (int i = 0; i < M; ++i) { y[i] = s_wv[lane * M + i]; yid[i] = s_wix[lane * M + i]; }
        warp_topk_v3<M, TOPK_K>(y, yid, out_v, out_ix);
    }
    __syncthreads();
}

template <typename T, int TOPK_K, int E, bool COMPUTE_LSE>
__global__ __launch_bounds__(TOPK_THREADS)
void dflash2_topk_lse_kernel
(
    const T* __restrict__ logits,
    const i64 stride_b,
    const i64 stride_r,
    const int rows,
    const int splits,
    const int vocab,
    const float scale,
    const float softcap,
    const float lse_inv_temp,
    float* __restrict__ part_v,
    int* __restrict__ part_ix,
    float* __restrict__ part_m,
    float* __restrict__ part_s,
    int* __restrict__ counters,
    float* __restrict__ values,
    i64* __restrict__ indices,
    float* __restrict__ out_tail_lse
)
{
    constexpr int VEC = 16 / sizeof(T);
    constexpr int LOADS = E / VEC;
    constexpr int SPAN = TOPK_THREADS * VEC;

    __shared__ float s_wv[(TOPK_THREADS / 32) * TOPK_K];
    __shared__ int s_wix[(TOPK_THREADS / 32) * TOPK_K];
    __shared__ float s_wm[TOPK_THREADS / 32];
    __shared__ float s_ws[TOPK_THREADS / 32];
    __shared__ bool s_last;

    const int row_id = blockIdx.x / splits;
    const int split = blockIdx.x % splits;
    const int b = row_id / rows, r = row_id % rows;
    const int t = threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const T* row = logits + b * stride_b + r * stride_r;
    const int c0 = split * (TOPK_THREADS * E);

    float x[E]; int id[E];
    float t_max = -INFINITY;
    #pragma unroll
    for (int l = 0; l < LOADS; ++l)
    {
        const int c = c0 + l * SPAN + t * VEC;
        if (c + VEC <= vocab)
        {
            int4 raw = *((const int4*)(row + c));
            const T* xs = (const T*)&raw;
            #pragma unroll
            for (int i = 0; i < VEC; ++i)
            {
                float xv = opt_to_f(xs[i]) * scale;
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
                    xv = opt_to_f(row[c + i]) * scale;
                    if (softcap > 0.0f) xv = tanhf(xv / softcap) * softcap;
                }
                x[l * VEC + i] = xv; id[l * VEC + i] = c + i;
                if constexpr (COMPUTE_LSE) { if (xv > t_max) t_max = xv; }
            }
        }
    }

    if constexpr (COMPUTE_LSE)
    {
        float w_max = t_max;
        for (int offset = 16; offset > 0; offset >>= 1)
            w_max = fmaxf(w_max, __shfl_xor_sync(FULL, w_max, offset));

        float t_sum = 0.0f;
        if (w_max > -INFINITY)
        {
            #pragma unroll
            for (int i = 0; i < E; ++i)
                if (x[i] > -INFINITY) t_sum += __expf((x[i] - w_max) * lse_inv_temp);
        }
        float w_sum = t_sum;
        for (int offset = 16; offset > 0; offset >>= 1)
            w_sum += __shfl_xor_sync(FULL, w_sum, offset);

        if (lane == 0) { s_wm[warp] = w_max; s_ws[warp] = w_sum; }
        __syncthreads();

        if (warp == 0)
        {
            float bm = (lane < 8) ? s_wm[lane] : -INFINITY;
            float bs = (lane < 8) ? s_ws[lane] : 0.0f;
            float gm = bm;
            for (int offset = 4; offset > 0; offset >>= 1)
                gm = fmaxf(gm, __shfl_xor_sync(FULL, gm, offset));
            float scaled = (lane < 8 && bm > -INFINITY && gm > -INFINITY)
                ? bs * __expf((bm - gm) * lse_inv_temp) : 0.0f;
            for (int offset = 4; offset > 0; offset >>= 1)
                scaled += __shfl_xor_sync(FULL, scaled, offset);
            if (lane == 0)
            {
                const i64 ps_idx = (i64)row_id * splits + split;
                part_m[ps_idx] = gm;
                part_s[ps_idx] = scaled;
            }
        }
        __syncthreads();
    }

    float* pv = part_v + ((i64)row_id * splits + split) * TOPK_K;
    int* pix = part_ix + ((i64)row_id * splits + split) * TOPK_K;
    block_topk_v3<E, TOPK_K>(x, id, pv, pix, s_wv, s_wix);

    __threadfence();
    if (t == 0)
    {
        int arrived = atomicAdd(&counters[row_id], 1);
        s_last = (arrived == splits - 1);
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    constexpr int M = TOPK_K / 4;
    float y[M]; int yid[M];
    const float* rv = part_v + (i64)row_id * splits * TOPK_K;
    const int* rix = part_ix + (i64)row_id * splits * TOPK_K;
    #pragma unroll
    for (int i = 0; i < M; ++i)
    {
        int j = t * M + i;
        bool ok = j < splits * TOPK_K;
        y[i] = ok ? __ldcg(rv + j) : -INFINITY;
        yid[i] = ok ? __ldcg(rix + j) : -1;
    }
    __shared__ float o_v[TOPK_K];
    __shared__ int o_ix[TOPK_K];
    block_topk_v3<M, TOPK_K>(y, yid, o_v, o_ix, s_wv, s_wix);

    if (t < TOPK_K)
    {
        i64 o = (i64)row_id * TOPK_K + t;
        values[o] = o_v[t];
        indices[o] = o_ix[t];
    }

    if constexpr (COMPUTE_LSE)
    {
        if (warp == 0)
        {
            const float* rm = part_m + (i64)row_id * splits;
            const float* rs = part_s + (i64)row_id * splits;
            float m0 = (lane < splits) ? __ldcg(rm + lane) : -INFINITY;
            float s0 = (lane < splits) ? __ldcg(rs + lane) : 0.0f;
            float m1 = (lane + 32 < splits) ? __ldcg(rm + lane + 32) : -INFINITY;
            float s1 = (lane + 32 < splits) ? __ldcg(rs + lane + 32) : 0.0f;

            float gm = fmaxf(m0, m1);
            for (int offset = 16; offset > 0; offset >>= 1)
                gm = fmaxf(gm, __shfl_xor_sync(FULL, gm, offset));

            float gs = 0.0f;
            if (gm > -INFINITY)
            {
                if (m0 > -INFINITY) gs += s0 * __expf((m0 - gm) * lse_inv_temp);
                if (m1 > -INFINITY) gs += s1 * __expf((m1 - gm) * lse_inv_temp);
            }
            for (int offset = 16; offset > 0; offset >>= 1)
                gs += __shfl_xor_sync(FULL, gs, offset);

            float tk = (lane < TOPK_K && o_v[lane] > -INFINITY && gm > -INFINITY)
                ? __expf((o_v[lane] - gm) * lse_inv_temp) : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1)
                tk += __shfl_xor_sync(FULL, tk, offset);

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

// Explicit template instantiations for standalone `nvcc -arch=sm_86 -c` verification
template __global__ void opt_tree_v3_kernel<half, half>(
    const float*, const i64*, const half*, const half*, const half*, const i64*,
    const float*, const i32*, u32, int, int, int, int, float, float, i64, i64,
    bool, bool, bool, i64*, i32*, i32*, i32*, float*);
template __global__ void opt_tree_v3_kernel<half, __nv_bfloat16>(
    const float*, const i64*, const half*, const __nv_bfloat16*, const __nv_bfloat16*, const i64*,
    const float*, const i32*, u32, int, int, int, int, float, float, i64, i64,
    bool, bool, bool, i64*, i32*, i32*, i32*, float*);
template __global__ void opt_tree_v3_kernel<float, half>(
    const float*, const i64*, const float*, const half*, const half*, const i64*,
    const float*, const i32*, u32, int, int, int, int, float, float, i64, i64,
    bool, bool, bool, i64*, i32*, i32*, i32*, float*);
template __global__ void opt_tree_v3_kernel<float, __nv_bfloat16>(
    const float*, const i64*, const float*, const __nv_bfloat16*, const __nv_bfloat16*, const i64*,
    const float*, const i32*, u32, int, int, int, int, float, float, i64, i64,
    bool, bool, bool, i64*, i32*, i32*, i32*, float*);
template __global__ void dflash2_topk_lse_kernel<half, 16, 16, true>(
    const half*, i64, i64, int, int, int, float, float, float,
    float*, int*, float*, float*, int*, float*, i64*, float*);
template __global__ void dflash2_topk_lse_kernel<float, 16, 16, true>(
    const float*, i64, i64, int, int, int, float, float, float,
    float*, int*, float*, float*, int*, float*, i64*, float*);
#endif

} // namespace muse_tree_v3

#ifdef EXL3_OPT_TREE_V3_BIND
// Included inside ExLlamaV3 `dflash2.cu` (ATen, CUDAGuard, CUDAContext, cuda_check already included).
void dflash2_opt_tree_v3
(
    const at::Tensor& unary,
    const at::Tensor& cands,
    const at::Tensor& gate,
    const at::Tensor& pred_cb,
    const at::Tensor& succ_cb,
    const at::Tensor& anchor,
    const c10::optional<at::Tensor>& tail_lse,
    const c10::optional<at::Tensor>& trails,
    int64_t trail_flags,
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
    using namespace muse_tree_v3;
    TORCH_CHECK(unary.is_cuda() && cands.device() == unary.device() && gate.device() == unary.device() &&
                anchor.device() == unary.device() && out_ids.device() == unary.device() &&
                out_parent.device() == unary.device() && out_depth.device() == unary.device() &&
                out_tree_meta.device() == unary.device(),
                "dflash2_opt_tree_v3: all tensors must be on the same CUDA device");
    const at::cuda::OptionalCUDAGuard device_guard(unary.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(unary.dim() == 3 && unary.size(0) == 1 && cands.sizes() == unary.sizes(),
                "dflash2_opt_tree_v3: unary/cands shape mismatch (bsz must be 1)");
    TORCH_CHECK(unary.scalar_type() == at::kFloat && cands.scalar_type() == at::kLong &&
                anchor.scalar_type() == at::kLong && anchor.numel() == 1 &&
                out_ids.scalar_type() == at::kLong && out_parent.scalar_type() == at::kInt &&
                out_depth.scalar_type() == at::kInt && out_tree_meta.scalar_type() == at::kInt,
                "dflash2_opt_tree_v3: input/output scalar type mismatch");
    const int rows = (int)unary.size(1);
    const int k = (int)unary.size(2);
    const int rank = (int)gate.size(2);
    const int vocab = (int)pred_cb.size(0);

    TORCH_CHECK(rows >= 1 && rows <= D, "dflash2_opt_tree_v3: rows must be in 1..15");
    TORCH_CHECK(k == K, "dflash2_opt_tree_v3: k must be 16");
    TORCH_CHECK(gate.dim() == 3 && gate.size(0) == 1 && gate.size(1) == rows && rank >= 1 && rank <= 512,
                "dflash2_opt_tree_v3: gate shape mismatch (rank must be in 1..512)");
    TORCH_CHECK(pred_cb.dim() == 2 && pred_cb.size(1) == rank && succ_cb.sizes() == pred_cb.sizes(),
                "dflash2_opt_tree_v3: codebook shape mismatch");
    TORCH_CHECK(pred_cb.device() == unary.device() && succ_cb.device() == unary.device(),
                "dflash2_opt_tree_v3: codebooks must be CUDA tensors or zero-copy aliases on unary.device");
    TORCH_CHECK(temperature >= 0.05 && temperature <= 16.0 && alpha > 0.0 && alpha <= 1.0,
                "dflash2_opt_tree_v3: invalid temperature or alpha");
    TORCH_CHECK((gate.scalar_type() == at::kHalf || gate.scalar_type() == at::kFloat) &&
                (pred_cb.scalar_type() == at::kHalf || pred_cb.scalar_type() == at::kBFloat16) &&
                pred_cb.scalar_type() == succ_cb.scalar_type(),
                "dflash2_opt_tree_v3: unsupported gate or codebook dtype");
    TORCH_CHECK(unary.is_contiguous() && cands.is_contiguous() && gate.is_contiguous() &&
                pred_cb.is_contiguous() && succ_cb.is_contiguous() && anchor.is_contiguous() &&
                out_ids.is_contiguous() && out_parent.is_contiguous() &&
                out_depth.is_contiguous() && out_tree_meta.is_contiguous(),
                "dflash2_opt_tree_v3: inputs/outputs must be contiguous");
    TORCH_CHECK(out_ids.numel() == N && out_parent.numel() == N &&
                out_depth.numel() == N && out_tree_meta.numel() == 2 * N,
                "dflash2_opt_tree_v3: output size mismatch");

    const float* lse_ptr = nullptr;
    if (tail_lse.has_value() && tail_lse.value().numel() >= rows)
    {
        TORCH_CHECK(tail_lse.value().device() == unary.device() && tail_lse.value().dtype() == at::kFloat &&
                    tail_lse.value().is_contiguous(),
                    "dflash2_opt_tree_v3: tail_lse must be contiguous CUDA float on unary.device");
        lse_ptr = (const float*)tail_lse.value().data_ptr();
    }

    const i32* trails_ptr = nullptr;
    if (trails.has_value() && trails.value().numel() >= A * N)
    {
        TORCH_CHECK(trails.value().device() == unary.device() && trails.value().dtype() == at::kInt &&
                    trails.value().is_contiguous(),
                    "dflash2_opt_tree_v3: trails must be contiguous CUDA int32[8, 16] on unary.device");
        trails_ptr = (const i32*)trails.value().data_ptr();
    }

    float* trace_ptr = nullptr;
    if (out_trace.has_value() && out_trace.value().numel() >= N * (2 * K + 2))
    {
        TORCH_CHECK(out_trace.value().device() == unary.device() && out_trace.value().dtype() == at::kFloat &&
                    out_trace.value().is_contiguous(),
                    "dflash2_opt_tree_v3: out_trace must be contiguous CUDA float[16, 34] on unary.device");
        trace_ptr = (float*)out_trace.value().data_ptr();
    }

    const float inv_temp = (float)(1.0 / temperature);
    const int cache_slots = ((size_t)2 * K * rank * sizeof(half) <= 20480) ? 2 : 1;
    const size_t smem = ((size_t)rank + 2 * K) * sizeof(float)
                        + (size_t)cache_slots * K * rank * sizeof(half);

    #define LAUNCH_V3(TG, TC) \
        muse_tree_v3::opt_tree_v3_kernel<TG, TC><<<1, THREADS, smem, stream>>>( \
            (const float*)unary.data_ptr(), \
            reinterpret_cast<const i64*>(cands.data_ptr()), \
            (const TG*)gate.data_ptr(), \
            (const TC*)pred_cb.data_ptr(), \
            (const TC*)succ_cb.data_ptr(), \
            reinterpret_cast<const i64*>(anchor.data_ptr()), \
            lse_ptr, \
            trails_ptr, \
            (u32)trail_flags, \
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
        if (pred_cb.scalar_type() == at::kHalf) { LAUNCH_V3(half, half) }
        else                                    { LAUNCH_V3(half, __nv_bfloat16) }
    }
    else
    {
        if (pred_cb.scalar_type() == at::kHalf) { LAUNCH_V3(float, half) }
        else                                    { LAUNCH_V3(float, __nv_bfloat16) }
    }
    #undef LAUNCH_V3
    cuda_check(cudaPeekAtLastError());
}
#endif
