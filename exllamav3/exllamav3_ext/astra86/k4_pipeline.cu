#if !defined(USE_ROCM)
#include "k4_pipeline.cuh"
#include "sol_ptx_l2.cuh"
#include <math_constants.h>

namespace astra86::pipe {
namespace {

#define PIPE_D __device__ __forceinline__
constexpr uint32_t Full = 0xffffffffu;

PIPE_D int laneid() { return threadIdx.x & 31; }

PIPE_D float warp_sum(float v) {
    #pragma unroll
    for (int i = 16; i; i >>= 1) v += __shfl_xor_sync(Full, v, i);
    return v;
}

PIPE_D float h32(float x) {
    #pragma unroll
    for (int i = 1; i < 32; i *= 2)
        x = fmaf(x, (laneid() & i) ? -1.f : 1.f, __shfl_xor_sync(Full, x, i));
    return x * 0.17677669529663688f;
}

PIPE_D float4 had128(float4 v) {
    float a = v.x + v.y, b = v.x - v.y, c = v.z + v.w, d = v.z - v.w;
    return make_float4(h32(a + c) * .5f, h32(b + d) * .5f, h32(a - c) * .5f, h32(b - d) * .5f);
}

PIPE_D float4 scale4(float4 x, float4 y) {
    return make_float4(x.x * y.x, x.y * y.y, x.z * y.z, x.w * y.w);
}

PIPE_D float4 read4(const half* p) {
    const auto* q = reinterpret_cast<const half2*>(p);
    float2 lo = __half22float2(q[0]), hi = __half22float2(q[1]);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

PIPE_D void write4(half* p, float4 x) {
    auto* q = reinterpret_cast<half2*>(p);
    q[0] = __floats2half2_rn(x.x, x.y);
    q[1] = __floats2half2_rn(x.z, x.w);
}

PIPE_D float round_half(float f) { return __half2float(__float2half_rn(f)); }

PIPE_D float4 rounded(float4 a) {
    return make_float4(round_half(a.x), round_half(a.y), round_half(a.z), round_half(a.w));
}

PIPE_D float squares(float4 v, float s = 0.f) {
    s = fmaf(v.x, v.x, s);
    s = fmaf(v.y, v.y, s);
    s = fmaf(v.z, v.z, s);
    return fmaf(v.w, v.w, s);
}

// Matches Triton _rot_h32 FP16 rounding semantics (8 lanes per H32 group).
PIPE_D float rot8(float x) {
    #pragma unroll
    for (int s = 1; s <= 4; s *= 2)
        x = ((laneid() & s) ? -x : x) + __shfl_xor_sync(Full, x, s);
    return round_half(x * 0.1767578125f);
}

PIPE_D float4 rotated_half4(float4 y) {
    float a = round_half(y.x), b = round_half(y.y), c = round_half(y.z), d = round_half(y.w);
    return make_float4(rot8((a + b) + (c + d)), rot8((a - b) + (c - d)),
                       rot8((a + b) - (c + d)), rot8((a - b) - (c - d)));
}

PIPE_D void cp16(void* dst, const void* src, bool valid) {
    sol_bw::cp16_256b(dst, src, valid);
}

PIPE_D void commit_async() { asm volatile("cp.async.commit_group;" ::: "memory"); }
PIPE_D void wait_one() { asm volatile("cp.async.wait_group 1;" ::: "memory"); }
PIPE_D void wait_all() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

PIPE_D uint4 matrix4(const void* ptr) {
    uint4 a;
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(addr));
    return a;
}

PIPE_D void mma_half(uint4 a, uint2 b, uint2& c) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
                 : "+r"(c.x), "+r"(c.y)
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

PIPE_D float low(uint32_t x) { return __half2float(__ushort_as_half(static_cast<unsigned short>(x))); }
PIPE_D float high(uint32_t x) { return low(x >> 16); }

// Register-operand fma.rn.f16x2 (avoids ptxas literal-operand rejection on CUDA 13.x).
PIPE_D uint32_t mul1_pair(uint32_t a, uint32_t b) {
    uint32_t s0 = __dp4a(a * 0x83dcd12du, 0x01010101u, 0x6400u);
    uint32_t s1 = __dp4a(b * 0x83dcd12du, 0x01010101u, 0x6400u);
    const uint32_t v = __byte_perm(s0, s1, 0x5410u);
    const uint32_t scale_h2 = 0x1eee1eeeu;
    const uint32_t bias_h2 = 0xc931c931u;
    uint32_t result;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(result) : "r"(v), "r"(scale_h2), "r"(bias_h2));
    return result;
}

PIPE_D uint4 decode_k4(uint32_t b) {
    // One shfl rather than routing the lane's own word through an indexed shuffle.
    const uint32_t a = __shfl_sync(Full, b, (laneid() + 31) & 31);
    const uint32_t m = __funnelshift_r(b, a, 20);
    return make_uint4(
        mul1_pair((m >> 8) & 65535u, (m >> 4) & 65535u),
        mul1_pair(m & 65535u, b >> 16),
        mul1_pair((b >> 12) & 65535u, (b >> 8) & 65535u),
        mul1_pair((b >> 4) & 65535u, b & 65535u));
}

// The 34 width-256 slices are 68 complete output Hadamard blocks. Instead of 544
// independently scheduled CTAs, keep all eight K partitions of one head in one block.
// Each of four teams has eight warps. Its two four-warp halves alternate producing A;
// *all* eight independently prefetch compressed B to registers and issue HMMA.
struct Stages { uint4 a[3][128]; };
union Arena { Stages team[Teams]; float part[Splits][8][RowPitch]; };
static_assert(sizeof(Arena) == 34816);
struct Packet { uint32_t x[Chunk]; };
struct Sum { float4 c[2]; };

__global__ void prep4(const half* x, const half* const* suh, half* had) {
    int w = blockIdx.x * 8 + (threadIdx.x >> 5);
    int i = w * 128 + laneid() * 4;
    float4 a = read4(x + i);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float4 sc = read4(suh[j] + i % H);
        write4(had + j * Rows * H + i, had128(scale4(a, sc)));
    }
}

PIPE_D void team_sync(int team) {
    // PTX named barriers 1..4; 0 is reserved for the whole-block arena exchange.
    asm volatile("bar.sync %0, 256;" :: "r"(team + 1) : "memory");
}

template<int Width = H>
PIPE_D void issue_a(Stages& s, const half* x, int tid, int ck) {
    if ((tid & 128) == producer(ck)) {
        int v = tid & 127, row = v >> 3, col = v & 7;
        cp16(s.a[ck % 3] + swizzle(row, col), x + row * Width + ck * 64 + col * 8, true);
    }
    // Even the non-producer commits an empty group so wait_group 1 is thread-uniform.
    commit_async();
}

PIPE_D Packet issue_b(const uint32_t* base, int stride, int ck) {
    const uint64_t ef = sol_bw::l2_evict_first_policy();
    Packet p;
    #pragma unroll
    for (int j = 0; j < Chunk; ++j) p.x[j] = sol_bw::ldg_ef_256b(base + (ck * Chunk + j) * stride, ef);
    return p;
}

PIPE_D void fold(uint2 (&sub)[2], Sum& sum) {
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint2 a = sub[j];
        float4& r = sum.c[j];
        r.x += low(a.x);
        r.y += high(a.x);
        r.z += low(a.y);
        r.w += high(a.y);
        sub[j] = make_uint2(0, 0);
    }
}

template<int Width = H, int Count = Chunks, int Total = 2 * Chunks>
PIPE_D Sum segment(Stages& s, const half* x, const uint32_t* base, int stride, int team, int tid,
                   int start, Packet& cur, Packet& next) {
    Sum sum{};
    uint2 sub[2] = {};
    // Maintain 8 independent words of B lookahead. Avoid a variable-indexed register
    // ring: the only dynamically indexed array is shared A. 13 chunks is exactly one
    // reference split: three 256-wide half accumulations and one 64-wide tail.
    #pragma unroll 1
    for (int j = 0; j < Count; ++j) {
        int ck = start + j;
        Packet future{};
        if (ck + 2 < Total) future = issue_b(base, stride, ck + 2);
        wait_one();
        team_sync(team); // all of ck is visible; ck-1 no longer has readers
        if (ck + 2 < Total) issue_a<Width>(s, x, tid, ck + 2);
        else commit_async();
        #pragma unroll
        for (int t = 0; t < Chunk; ++t) {
            uint4 a = matrix4(s.a[ck % 3] + swizzle(laneid() & 15, t * 2 + (laneid() >> 4)));
            uint4 b = decode_k4(cur.x[t]);
            mma_half(a, make_uint2(b.x, b.y), sub[0]);
            mma_half(a, make_uint2(b.z, b.w), sub[1]);
        }
        if ((j & 3) == 3 || j == Count - 1) fold(sub, sum);
        cur = next;
        next = future;
    }
    return sum;
}

PIPE_D void scatter(Arena& a, const Sum& s, int split, int warp, int lane, int pass) {
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        float4 v = s.c[n];
        float2 p = pass ? make_float2(v.z, v.w) : make_float2(v.x, v.y);
        *reinterpret_cast<float2*>(&a.part[split][lane / 4][col(warp, n, lane)]) = p;
    }
}

PIPE_D float4 reduce8(const Arena& a, int row, int col4) {
    float4 v{};
    #pragma unroll
    for (int i = 0; i < Splits; ++i) {
        float4 z = *reinterpret_cast<const float4*>(&a.part[i][row][col4]);
        v.x += z.x;
        v.y += z.y;
        v.z += z.z;
        v.w += z.w;
    }
    return v;
}

PIPE_D float rms_inv_swa(float4 a) {
    // rope.cu reduces pairs in two warps, then sums their lane-0 results. In this
    // mapping one lane has two pairs. Reduce even/odd pair streams before joining.
    float u = a.x * a.x + a.y * a.y, v = a.z * a.z + a.w * a.w;
    #pragma unroll
    for (int d = 8; d > 0; d >>= 1) {
        u += __shfl_xor_sync(Full, u, d);
        v += __shfl_xor_sync(Full, v, d);
    }
    float s = u + v;
    s += __shfl_xor_sync(Full, s, 16);
    return rsqrtf(s / 128.f + 1.e-5f);
}

PIPE_D float neo(float own, float other, float angle, bool upper) {
    float n = rintf(angle * 0.15915494309189535f);
    float r = fmaf(-n, 6.28318548202514648f, angle);
    r = fmaf(-n, -1.74845553e-7f, r);
    float s, c;
    __sincosf(r, &s, &c);
    return upper ? own * c + other * s : own * c - other * s;
}

PIPE_D float4 neox(float4 u, const float* freq, int pos) {
    float4 f = *reinterpret_cast<const float4*>(freq + 4 * (laneid() & 15));
    bool hi = laneid() >= 16;
    float4 v = make_float4(__shfl_xor_sync(Full, u.x, 16), __shfl_xor_sync(Full, u.y, 16),
                           __shfl_xor_sync(Full, u.z, 16), __shfl_xor_sync(Full, u.w, 16));
    return make_float4(neo(u.x, v.x, f.x * pos, hi), neo(u.y, v.y, f.y * pos, hi),
                       neo(u.z, v.z, f.z * pos, hi), neo(u.w, v.w, f.w * pos, hi));
}

template<bool SWA>
__global__ __launch_bounds__(1024, 1) void bundle16(
    const half* had, const uint32_t* const* weights, const half* const* svh,
    half* q, half* gate, half* k, half* v,
    const float* freq, int base_pos, const int32_t* positions, const int32_t* ids,
    const int32_t* pages, const int32_t* prior, int page_count, bool rotate_global_q)
{
    __shared__ Arena sm;
    int h = blockIdx.x, team = threadIdx.x >> 8, tid = threadIdx.x & 255, warp = tid >> 5, lane = laneid();
    Source src = source(h);
    const half* a = had + int(src) * Rows * H + first_k16(team) * 16;
    const uint32_t* b = weights[h / 2] + word(h, warp, lane, first_k16(team));
    int stride = width(h) * 2;
    Stages& st = sm.team[team];
    issue_a(st, a, tid, 0);
    Packet p = issue_b(b, stride, 0);
    issue_a(st, a, tid, 1);
    Packet r = issue_b(b, stride, 1);
    Sum s0 = segment(st, a, b, stride, team, tid, 0, p, r);
    Sum s1 = segment(st, a, b, stride, team, tid, Chunks, p, r);
    // Each team has drained its prefetch queue; no one aliases A before all 32 warps finish.
    wait_all();
    #pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        __syncthreads();
        scatter(sm, s0, team * 2, warp, lane, pass);
        scatter(sm, s1, team * 2 + 1, warp, lane, pass);
        __syncthreads();
        // Pass zero and pass one use different teams to spread the epilogue's register liveness.
        if (team == pass) {
            int row = pass * 8 + warp;
            float4 sc = read4(svh[h / 2] + (h & 1) * 128 + 4 * lane);
            float4 y = rounded(scale4(had128(reduce8(sm, warp, lane * 4)), sc));
            if (src == Q || src == K) {
                float inv = SWA ? rms_inv_swa(y) : rsqrtf(warp_sum(squares(y)) / 128.f + 1.e-5f);
                y = rounded(make_float4(y.x * inv, y.y * inv, y.z * inv, y.w * inv));
                if constexpr (SWA) y = neox(y, freq, rope_row(row, base_pos, positions, ids));
                else if (src == Q && rotate_global_q) y = rotated_half4(y);
            }
            int dest = row;
            if (SWA && (src == K || src == V)) dest = data_row(prior[0], row, pages, page_count);
            if (dest >= 0) {
                half* dst = src == Q ? q : (src == K ? k : (src == V ? v : gate));
                write4(dst + size_t(dest) * width(h) + 128 * head_in_source(h) + lane * 4, y);
            }
        }
    }
}

// The remaining K4 shapes reuse the same two-producer team but keep the original
// plane-major partial ABI. Every segment ends at an exact 64-value stage boundary.
template<int Width, int N, int KS, bool Pair>
__global__ __launch_bounds__(256, 4) void linear16(
    const half* x, const uint32_t* b0, const uint32_t* b1, float* partial)
{
    static_assert(Width % (64 * KS) == 0 && Width / (64 * KS) >= 2 && N % 128 == 0);
    constexpr int Count = Width / (64 * KS), Stride = N * 2;
    __shared__ Stages st;
    int tid = threadIdx.x, warp = tid >> 5, lane = laneid(), plane = Pair ? int(blockIdx.z) : 0;
    int tile = blockIdx.x, split = blockIdx.y;
    auto* a = x + plane * Rows * Width + split * Count * 64;
    auto* b = (plane ? b1 : b0) + split * Count * 4 * Stride + (tile * 8 + warp) * 32 + lane;
    issue_a<Width>(st, a, tid, 0);
    Packet p = issue_b(b, Stride, 0);
    issue_a<Width>(st, a, tid, 1);
    Packet r = issue_b(b, Stride, 1);
    Sum s = segment<Width, Count, Count>(st, a, b, Stride, 0, tid, 0, p, r);
    int offset = ((plane * KS + split) * Rows + lane / 4) * N + 128 * tile;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        float* dst = partial + offset + col(warp, j, lane);
        float4 c = s.c[j];
        *reinterpret_cast<float2*>(dst) = make_float2(c.x, c.y);
        *reinterpret_cast<float2*>(dst + 8 * N) = make_float2(c.z, c.w);
    }
}

#undef PIPE_D
} // namespace

cudaError_t qkvg16(const Bundle& p, cudaStream_t stream, Handles* sites) {
    if (!p.x || !p.suh || !p.trellis || !p.svh || !p.had || !p.q || !p.gate || !p.k || !p.v ||
        (p.freq && (!p.prior || p.page_count < 1 || (!p.pages && !valid_ring(p.page_count)) || p.rotate_global_q)))
        return cudaErrorInvalidValue;
    prep4<<<104, 256, 0, stream>>>(p.x, p.suh, p.had);
    if (p.freq)
        bundle16<true><<<Heads, 1024, 0, stream>>>(p.had, p.trellis, p.svh, p.q, p.gate, p.k, p.v,
            p.freq, p.base, p.positions, p.ids, p.pages, p.prior, p.page_count, false);
    else
        bundle16<false><<<Heads, 1024, 0, stream>>>(p.had, p.trellis, p.svh, p.q, p.gate, p.k, p.v,
            nullptr, 0, nullptr, nullptr, nullptr, nullptr, 0, p.rotate_global_q);
    if (sites)
        *sites = {reinterpret_cast<void*>(prep4),
                  p.freq ? reinterpret_cast<void*>(bundle16<true>)
                         : reinterpret_cast<void*>(bundle16<false>)};
    return cudaPeekAtLastError();
}

void* output16(const half* x, const uint32_t* b, float* partial, cudaStream_t stream) {
    linear16<4096, H, 8, false><<<dim3(H / 128, 8), 256, 0, stream>>>(x, b, nullptr, partial);
    return reinterpret_cast<void*>(linear16<4096, H, 8, false>);
}

void gu16(const half* x, const uint32_t* gate, const uint32_t* up, float* partial, cudaStream_t stream) {
    linear16<H, F, 2, true><<<dim3(F / 128, 2, 2), 256, 0, stream>>>(x, gate, up, partial);
}

void down16(const half* x, const uint32_t* b, float* partial, cudaStream_t stream) {
    linear16<F, H, 13, false><<<dim3(H / 128, 13), 256, 0, stream>>>(x, b, nullptr, partial);
}

} // namespace astra86::pipe
#endif
