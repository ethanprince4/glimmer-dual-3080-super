#if !defined(USE_ROCM)

#include "astra86_norm.cuh"

namespace astra86 {
namespace {

// ---- Part 1: Fused QK-Norm + Exact 2*pi RoPE + SWA Write / Global NoPE H32 Q Rotation ----

// Two-piece 2*pi reduction matching util.cuh::sincos_accurate under --use_fast_math.
A86_D float2 rotate(float x, float y, float angle) {
    float k = rintf(angle * 0.15915494309189535f);
    float r = fmaf(-k, 6.28318548202514648f, angle);
    r = fmaf(-k, -1.74845553e-7f, r);
    float s, c;
    __sincosf(r, &s, &c);
    return make_float2(x * c - y * s, y * c + x * s);
}

// 1 warp per head -> 16 * (32 + 2) = 544 warps = 68 CTAs (exact 1.00 wave on 68-SM RTX 3080!).
// Independent launch parameters match BC_Attention Graph::record_param patch sites.
template<bool Rotary>
__global__ void norm_qk(half* q, half* k, const half* v, const float* freq, int base,
                        const int32_t* positions, const int32_t* ids, int stride,
                        const int32_t* pages, const int32_t* prior, int page_count,
                        half* ck, half* cv) {
    int w = int(blockIdx.x) * 8 + (threadIdx.x >> 5);
    int t = w / (QH + KVH), h = w % (QH + KVH);
    bool is_k = (h >= QH);
    int idx = is_k ? (t * KVH + h - QH) : (t * QH + h);
    half* src = (is_k ? k : q) + idx * HD;
    if constexpr (!Rotary) {
        int c = 4 * laneid();
        float4 a = read4(src + c);
        float inv = rsqrtf(warp_sum(squares(a)) / 128.f + 1.e-5f);
        float4 normalized = make_float4(a.x * inv, a.y * inv, a.z * inv, a.w * inv);
        write4(src + c, is_k ? normalized : rotated_half4(normalized));
    } else {
        int c = 2 * laneid();
        const auto* in = reinterpret_cast<const half2*>(src + c);
        float2 u = __half22float2(in[0]), z = __half22float2(in[32]);
        float a = warp_sum(u.x * u.x + u.y * u.y), b = warp_sum(z.x * z.x + z.y * z.y);
        float inv = rsqrtf((a + b) / 128.f + 1.e-5f);
        int pos = positions ? (positions[0] + t) : (ids ? ids[t * stride] : (base + t));
        float2 l = rotate(round_half(u.x * inv), round_half(z.x * inv), freq[c] * float(pos));
        float2 r = rotate(round_half(u.y * inv), round_half(z.y * inv), freq[c + 1] * float(pos));
        half* dst = src;
        if (is_k) {
            int logical = prior[0] + t;
            if (pages && (unsigned(logical) >> 8) >= unsigned(page_count)) return;
            int phys = physical(logical, pages, page_count);
            if (phys < 0) return;
            size_t off = (size_t(phys) * KVH + h - QH) * HD;
            dst = ck + off;
            reinterpret_cast<uint2*>(cv + off)[laneid()] =
                reinterpret_cast<const uint2*>(v + idx * HD)[laneid()];
        }
        auto* out = reinterpret_cast<half2*>(dst + c);
        out[0] = __floats2half2_rn(l.x, r.x);
        out[32] = __floats2half2_rn(l.y, r.y);
    }
}

// ---- Part 2: Double-Buffered Tensor-Core BLOCK_ROWS=64 Flash-Decoding (FP16 SWA + Q4-H32 Global) ----

constexpr float Log2e = 1.4426950408889634f;
struct Tile { uint4 k[256], v[256]; };
struct Raw { uint4 k[64], v[64], ks[16], vs[16]; };
struct Compressed { Raw raw[2]; Tile decoded; };
union StageKV { alignas(16) uint4 q[4][256]; Tile pair[2]; Compressed packed; };
static_assert(sizeof(StageKV) == 16384, "StageKV size");

A86_D uint2 matrix2(const void* ptr) {
    uint2 x;
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(x.x), "=r"(x.y) : "r"(a));
    return x;
}

A86_D uint2 matrix2_t(const void* ptr) {
    uint2 x;
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(x.x), "=r"(x.y) : "r"(a));
    return x;
}

A86_D int lookup(int pos, int stop, const int32_t* pages, int count) {
    return (pos >= stop || (pages && (pos >> 8) >= count)) ? -1 : physical(pos, pages, count);
}

template<bool Q4>
A86_D void prefetch(StageKV& st, int buf, const void* k, const void* v, const half* ks, const half* vs,
                    const int32_t* pages, int count, int head, int start, int stop) {
    const int tid = threadIdx.x;
    if constexpr (Q4) {
        Raw& s = st.packed.raw[buf];
        const int t = tid & 63, r = t >> 2;
        int p = lookup(start + r, stop, pages, count);
        size_t phys = (p >= 0) ? size_t(p) : 0;
        auto* cache = static_cast<const uint4*>(tid < 64 ? k : v);
        cp16((tid < 64 ? s.k : s.v) + t, cache + (phys * 2 + head) * 4 + (t & 3), p >= 0);
        if ((tid & 3) == 0) cp16((tid < 64 ? s.ks : s.vs) + r, (tid < 64 ? ks : vs) + phys * 8, p >= 0);
    } else {
        Tile& s = st.pair[buf];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int r = (tid >> 4) + j * 8, c = tid & 15;
            int p = lookup(start + r, stop, pages, count);
            size_t off = ((p >= 0 ? size_t(p) : 0) * 2 + head) * 16 + c;
            cp16(s.k + swizzle16(r, c), static_cast<const uint4*>(k) + off, p >= 0);
            cp16(s.v + swizzle16(r, c), static_cast<const uint4*>(v) + off, p >= 0);
        }
    }
    commit_async();
}

A86_D uint4 unpack8(uint32_t word, half scale) {
    float s = __half2float(scale) * .125f;
    uint32_t v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        v[i] = pack2((q4_nibble(word, 2 * i) - 7.5f) * s, (q4_nibble(word, 2 * i + 1) - 7.5f) * s);
    return make_uint4(v[0], v[1], v[2], v[3]);
}

A86_D void expand(Compressed& s, int buf, int head) {
    const Raw& raw = s.raw[buf];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int i = threadIdx.x + j * 128, r = i >> 4, c = i & 15, dst = swizzle16(r, c);
        int sc = r * 8 + 4 * head + (c >> 2);
        s.decoded.k[dst] = unpack8(reinterpret_cast<const uint32_t*>(raw.k)[i], reinterpret_cast<const half*>(raw.ks)[sc]);
        s.decoded.v[dst] = unpack8(reinterpret_cast<const uint32_t*>(raw.v)[i], reinterpret_cast<const half*>(raw.vs)[sc]);
    }
}

A86_D float group_max(float x) {
    x = fmaxf(x, __shfl_xor_sync(Full, x, 2));
    return fmaxf(x, __shfl_xor_sync(Full, x, 1));
}

A86_D float group_sum(float x) {
    x += __shfl_xor_sync(Full, x, 2);
    return x + __shfl_xor_sync(Full, x, 1);
}

struct Online { float mx, sum; };
struct Prob { uint32_t lo, hi; float fade; };

template<bool Q4>
A86_D Prob probabilities(float4 z, Online& state, int token, int end, int prior, int qi,
                         const int32_t* meta, float scale) {
    float v[4] = {z.x, z.y, z.z, z.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int p = token + (j / 2) * 8 + (j & 1);
        bool valid = (p < end) && allowed(p, prior, qi, Q4 ? -1 : 2047, meta);
        v[j] = valid ? (v[j] * scale) : -CUDART_INF_F;
    }
    float hi = group_max(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])));
    float mx = fmaxf(state.mx, hi), safe = (mx == -CUDART_INF_F) ? 0.f : mx;
    float alpha = (state.mx == -CUDART_INF_F) ? 0.f : exp2f(state.mx - safe);
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = exp2f(v[i] - safe);
    state.sum = fmaf(state.sum, alpha, group_sum((v[0] + v[1]) + (v[2] + v[3])));
    state.mx = mx;
    return {pack2(v[0], v[1]), pack2(v[2], v[3]), alpha};
}

// Arguments 3, 4, 10, 11 are patched dynamically by BC_Attention Graph::launch.
template<bool Q4>
__global__ __launch_bounds__(128, 3)
void split(const half* q, const void* k, const void* v,
           const int32_t* pages, const int32_t* prior, float* partial, float2* ml,
           const half* ks, const half* vs, const int32_t* meta,
           int page_count, int splits, int cap, float scale, bool rotated) {
    int s = blockIdx.y;
    if (s >= splits) return;
    int warp = threadIdx.x >> 5, lane = laneid(), h = blockIdx.x * 4 + warp, kv = h / 16;
    int seq = prior[0];
    Span span = tree_span(seq, s, splits, Q4);
    if (span.first >= span.end) {
        if (lane < 16) ml[(lane * QH + h) * cap + s] = make_float2(-CUDART_INF_F, 0.f);
        return;
    }
    __shared__ StageKV st;
    if (Q4 && !rotated) {
        #pragma unroll
        for (int row = 0; row < 16; ++row) {
            const half* src = q + (row * QH + h) * HD + 4 * lane;
            auto* dst = st.q[warp] + swizzle16(row, lane >> 1);
            write4(reinterpret_cast<half*>(dst) + (lane & 1) * 4, rotated_half4(read4(src)));
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int row = j * 2 + (lane >> 4), vec = lane & 15;
            int off = (row * QH + h) * HD + 8 * vec;
            st.q[warp][swizzle16(row, vec)] = *reinterpret_cast<const uint4*>(q + off);
        }
    }
    __syncwarp();
    uint4 query[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) query[j] = matrix4(st.q[warp] + swizzle16(lane & 15, j * 2 + (lane >> 4)));
    __syncthreads();
    float4 acc[16] = {};
    Online a{-CUDART_INF_F, 0.f}, b{-CUDART_INF_F, 0.f};
    int buf = 0, qi = lane >> 2, pair = (lane & 3) * 2;
    prefetch<Q4>(st, buf, k, v, ks, vs, pages, page_count, kv, span.first, span.end);
    for (int t = span.first; t < span.end; t += 16) {
        if (t + 16 < span.end) prefetch<Q4>(st, buf ^ 1, k, v, ks, vs, pages, page_count, kv, t + 16, span.end);
        else commit_async();
        wait_one();
        __syncthreads();
        if constexpr (Q4) { expand(st.packed, buf, kv); __syncthreads(); }
        const Tile& tile = Q4 ? st.packed.decoded : st.pair[buf];
        float4 l{}, r{};
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            int c = 2 * d + ((lane >> 3) & 1);
            uint2 kl = matrix2(tile.k + swizzle16(lane & 7, c));
            uint2 kr = matrix2(tile.k + swizzle16((lane & 7) + 8, c));
            mma_f32(query[d], kl, l);
            mma_f32(query[d], kr, r);
        }
        Prob pa = probabilities<Q4>(make_float4(l.x, l.y, r.x, r.y), a, t + pair, span.end, seq, qi, meta, scale);
        Prob pb = probabilities<Q4>(make_float4(l.z, l.w, r.z, r.w), b, t + pair, span.end, seq, qi + 8, meta, scale);
        uint4 prob = make_uint4(pa.lo, pb.lo, pa.hi, pb.hi);
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            uint2 vt = matrix2_t(tile.v + swizzle16(lane & 15, d));
            acc[d].x *= pa.fade; acc[d].y *= pa.fade;
            acc[d].z *= pb.fade; acc[d].w *= pb.fade;
            mma_f32(prob, vt, acc[d]);
        }
        __syncthreads();
        buf ^= 1;
    }
    int x = (qi * QH + h) * cap + s, y = x + 8 * QH * cap;
    if (!pair) {
        ml[x] = make_float2(a.mx, a.sum);
        ml[y] = make_float2(b.mx, b.sum);
    }
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        int i = d * 8 + pair;
        *reinterpret_cast<float2*>(partial + x * HD + i) = make_float2(acc[d].x, acc[d].y);
        *reinterpret_cast<float2*>(partial + y * HD + i) = make_float2(acc[d].z, acc[d].w);
    }
}

template<bool Q4>
__global__ void combine(const float* partial, const float2* ml, half* out, const half* gate, int splits, int cap) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = laneid(), off = row * cap;
    float2 a[3];
    float mx = -CUDART_INF_F;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        int i = 32 * j + lane;
        a[j] = (i < splits) ? ml[off + i] : make_float2(-CUDART_INF_F, 0.f);
        mx = fmaxf(mx, a[j].x);
    }
    mx = warp_max(mx);
    float sum = 0.f;
    float4 v{};
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        float w = (a[j].y > 0.f) ? exp2f(a[j].x - mx) : 0.f;
        sum = fmaf(a[j].y, w, sum);
        for (int i = 0; i < 32 && i + 32 * j < splits; ++i) {
            float alpha = __shfl_sync(Full, w, i);
            if (alpha != 0.f) {
                float4 z = reinterpret_cast<const float4*>(partial + (off + i + 32 * j) * HD)[lane];
                v.x = fmaf(alpha, z.x, v.x); v.y = fmaf(alpha, z.y, v.y);
                v.z = fmaf(alpha, z.z, v.z); v.w = fmaf(alpha, z.w, v.w);
            }
        }
    }
    sum = warp_sum(sum);
    float inv = (sum > 0.f) ? (1.f / sum) : 0.f;
    v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
    if constexpr (Q4) v = rotated_half4(v);
    int pos = row * HD + 4 * lane;
    if (gate) {
        float4 g = read4(gate + pos);
        v.x /= 1.f + exp2f(-g.x * Log2e);
        v.y /= 1.f + exp2f(-g.y * Log2e);
        v.z /= 1.f + exp2f(-g.z * Log2e);
        v.w /= 1.f + exp2f(-g.w * Log2e);
    }
    write4(out + pos, v);
}

template<bool Q4>
void launch_tree(const Tree& p, cudaStream_t stream, TreeKernels* sites) {
    split<Q4><<<dim3(8, p.cap), 128, 0, stream>>>(
        p.q, p.k, p.v, p.pages, p.prior, p.partial, reinterpret_cast<float2*>(p.ml),
        p.ks, p.vs, p.meta, p.page_count, p.splits, p.cap, p.scale * Log2e, p.rotated_q);
    combine<Q4><<<128, 128, 0, stream>>>(
        p.partial, reinterpret_cast<const float2*>(p.ml), p.out, p.gate, p.splits, p.cap);
    if (sites) *sites = {reinterpret_cast<void*>(split<Q4>), reinterpret_cast<void*>(combine<Q4>)};
}

} // namespace

cudaError_t prepare_qkv(const QKV& p, cudaStream_t stream, void** site) {
    if (!p.q || !p.k) return cudaErrorInvalidValue;
    if (p.inv_freq) {
        if (!p.v || !p.prior || p.page_count < 1 || !p.cache_k || !p.cache_v || p.stride != 1)
            return cudaErrorInvalidValue;
        norm_qk<true><<<68, 256, 0, stream>>>(
            p.q, p.k, p.v, p.inv_freq, p.base, p.positions, p.ids, p.stride,
            p.pages, p.prior, p.page_count, p.cache_k, p.cache_v);
        if (site) *site = reinterpret_cast<void*>(norm_qk<true>);
    } else {
        norm_qk<false><<<68, 256, 0, stream>>>(
            p.q, p.k, nullptr, nullptr, 0, nullptr, nullptr, 1,
            nullptr, nullptr, 0, nullptr, nullptr);
        if (site) *site = reinterpret_cast<void*>(norm_qk<false>);
    }
    return cudaPeekAtLastError();
}

int tree_splits(bool q4, int pages, int cap) { return tuned_splits(q4, pages, cap); }

cudaError_t tree_attention(const Tree& p, cudaStream_t stream, TreeKernels* sites) {
    if (!p.q || !p.k || !p.v || !p.prior || !p.partial || !p.ml || !p.out || bool(p.ks) != bool(p.vs) ||
        (p.ks && !p.pages) || p.page_count < 1 || p.splits < 1 || p.splits > p.cap || p.cap > 68 || !(p.scale > 0.f)) {
        return cudaErrorInvalidValue;
    }
    if (p.ks) launch_tree<true>(p, stream, sites);
    else      launch_tree<false>(p, stream, sites);
    return cudaPeekAtLastError();
}

} // namespace astra86

#endif
