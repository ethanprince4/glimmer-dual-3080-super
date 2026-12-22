#include "sol_bw_l2_pipe86.cuh"
#include "sol_ptx_l2.cuh"

namespace astra86::pipe_sol {
namespace {

#define SOL_D __device__ __forceinline__
constexpr uint32_t Full = 0xffffffffu;
constexpr int Chunk = 4;

SOL_D int laneid() { return threadIdx.x & 31; }
SOL_D int swizzle(int row, int vec) { return row * 8 + (vec ^ (row & 7)); }
SOL_D int producer(int chunk) { return (chunk & 1) * 128; }
SOL_D int col_out(int warp, int frag, int lane) { return warp * 16 + frag * 8 + 2 * (lane & 3); }

SOL_D float h32(float x) {
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1)
        x = fmaf(x, (laneid() & i) ? -1.f : 1.f, __shfl_xor_sync(Full, x, i));
    return x * 0.17677669529663688f;
}

SOL_D float4 had128(float4 v) {
    float a = v.x + v.y, b = v.x - v.y, c = v.z + v.w, d = v.z - v.w;
    return make_float4(h32(a + c) * .5f, h32(b + d) * .5f, h32(a - c) * .5f, h32(b - d) * .5f);
}

SOL_D float4 read4(const half* p) {
    const half2* q = reinterpret_cast<const half2*>(p);
    float2 lo = __half22float2(q[0]), hi = __half22float2(q[1]);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

SOL_D void write4(half* p, float4 x) {
    half2* q = reinterpret_cast<half2*>(p);
    q[0] = __floats2half2_rn(x.x, x.y);
    q[1] = __floats2half2_rn(x.z, x.w);
}

SOL_D uint4 matrix4(const void* ptr) {
    uint4 a;
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(addr));
    return a;
}

SOL_D void mma_half(uint4 a, uint2 b, uint2& c) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
                 : "+r"(c.x), "+r"(c.y)
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

SOL_D float low_h(uint32_t x)  { return __half2float(__ushort_as_half(static_cast<unsigned short>(x))); }
SOL_D float high_h(uint32_t x) { return low_h(x >> 16); }

SOL_D uint32_t mul1_pair(uint32_t a, uint32_t b) {
    uint32_t s0 = __dp4a(a * 0x83dcd12du, 0x01010101u, 0x6400u);
    uint32_t s1 = __dp4a(b * 0x83dcd12du, 0x01010101u, 0x6400u);
    const uint32_t v = __byte_perm(s0, s1, 0x5410u);
    const uint32_t scale_h2 = 0x1eee1eeeu;
    const uint32_t bias_h2  = 0xc931c931u;
    uint32_t result;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(result) : "r"(v), "r"(scale_h2), "r"(bias_h2));
    return result;
}

SOL_D uint4 decode_k4(uint32_t b) {
    const uint32_t a = __shfl_sync(Full, b, (laneid() + 31) & 31);
    const uint32_t m = __funnelshift_r(b, a, 20);
    return make_uint4(
        mul1_pair((m >> 8) & 65535u, (m >> 4) & 65535u),
        mul1_pair(m & 65535u, b >> 16),
        mul1_pair((b >> 12) & 65535u, (b >> 8) & 65535u),
        mul1_pair((b >> 4) & 65535u, b & 65535u));
}

struct Stages { uint4 a[3][128]; };
struct Packet { uint32_t x[Chunk]; };
struct Sum    { float4 c[2]; };

template<int Width>
SOL_D void issue_a(Stages& s, const half* x, int tid, int ck) {
    if ((tid & 128) == producer(ck)) {
        int v = tid & 127, row = v >> 3, col = v & 7;
        sol_bw::cp16_256b(s.a[ck % 3] + swizzle(row, col), x + row * Width + ck * 64 + col * 8, true);
    }
    sol_bw::cp_commit();
}

SOL_D Packet issue_b_ef(const uint32_t* base, int stride, int ck, uint64_t ef_policy) {
    Packet p;
    #pragma unroll
    for (int j = 0; j < Chunk; ++j)
        p.x[j] = sol_bw::ldg_ef_256b(base + (ck * Chunk + j) * stride, ef_policy);
    return p;
}

SOL_D void fold(uint2 (&sub)[2], Sum& sum) {
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint2 a = sub[j];
        float4& r = sum.c[j];
        r.x += low_h(a.x);
        r.y += high_h(a.x);
        r.z += low_h(a.y);
        r.w += high_h(a.y);
        sub[j] = make_uint2(0, 0);
    }
}

template<int Width, int N, int KS, bool Pair>
__global__ __launch_bounds__(256, 4)
void linear16_fp16_kernel(
    const half* __restrict__ x,
    const uint32_t* __restrict__ b0,
    const uint32_t* __restrict__ b1,
    half* __restrict__ partial_fp16)
{
    static_assert(Width % (64 * KS) == 0 && Width / (64 * KS) >= 2 && N % 128 == 0);
    constexpr int Count  = Width / (64 * KS);
    constexpr int Stride = N * 2; // (N/16)*32 uint32 words per K-tile

    __shared__ Stages st;
    const uint64_t ef = sol_bw::l2_evict_first_policy();

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = laneid();
    const int plane = Pair ? int(blockIdx.z) : 0;
    const int tile  = blockIdx.x;
    const int split = blockIdx.y;

    const half* a = x + size_t(plane) * Rows * Width + split * Count * 64;
    const uint32_t* b = (plane ? b1 : b0) + size_t(split) * Count * 4 * Stride + (tile * 8 + warp) * 32 + lane;

    issue_a<Width>(st, a, tid, 0);
    Packet cur  = issue_b_ef(b, Stride, 0, ef);
    issue_a<Width>(st, a, tid, 1);
    Packet next = issue_b_ef(b, Stride, 1, ef);

    Sum sum{};
    uint2 sub[2] = {};

    #pragma unroll 1
    for (int j = 0; j < Count; ++j) {
        Packet future{};
        if (j + 2 < Count) future = issue_b_ef(b, Stride, j + 2, ef);
        sol_bw::cp_wait<1>();
        __syncthreads();
        if (j + 2 < Count) issue_a<Width>(st, a, tid, j + 2);
        else sol_bw::cp_commit();

        #pragma unroll
        for (int t = 0; t < Chunk; ++t) {
            uint4 fa = matrix4(st.a[j % 3] + swizzle(lane & 15, t * 2 + (lane >> 4)));
            uint4 fb = decode_k4(cur.x[t]);
            mma_half(fa, make_uint2(fb.x, fb.y), sub[0]);
            mma_half(fa, make_uint2(fb.z, fb.w), sub[1]);
        }
        if ((j & 3) == 3 || j == Count - 1) fold(sub, sum);
        cur  = next;
        next = future;
    }

    // Store L2-resident FP16 partials (half the L2 footprint -> 2.55 MB gu / 2.77 MB down / 1.70 MB o!)
    const size_t offset = (size_t(plane * KS + split) * Rows + (lane >> 2)) * N + 128 * tile;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        half* dst = partial_fp16 + offset + col_out(warp, j, lane);
        const float4 c = sum.c[j];
        *reinterpret_cast<half2*>(dst)         = __floats2half2_rn(c.x, c.y);
        *reinterpret_cast<half2*>(dst + 8 * N) = __floats2half2_rn(c.z, c.w);
    }
}

__global__ __launch_bounds__(256, 4)
void mlp_had_in_gu_sol_kernel(
    const half* __restrict__ x,
    half* __restrict__ guh,
    const half* __restrict__ suh_g,
    const half* __restrict__ suh_u,
    int size_m,
    int hidden_size)
{
    const int blocks_k = hidden_size >> 7;
    const int w = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (w >= size_m * blocks_k) return;
    const int m = w / blocks_k;
    const int k0 = (w - m * blocks_k) << 7;
    const int lane = laneid();
    const size_t off = size_t(m) * hidden_size + k0 + (lane << 2);

    float4 xv = read4(x + off);
    float4 sg = read4(suh_g + k0 + (lane << 2));
    float4 su = read4(suh_u + k0 + (lane << 2));
    write4(guh + off, had128(make_float4(xv.x * sg.x, xv.y * sg.y, xv.z * sg.z, xv.w * sg.w)));
    write4(guh + size_t(size_m) * hidden_size + off,
           had128(make_float4(xv.x * su.x, xv.y * su.y, xv.z * su.z, xv.w * su.w)));
}

__global__ __launch_bounds__(256, 4)
void bridge_silu_fp16_ks2_kernel(
    const half* __restrict__ gu_p, // [2, 2, size_m, interm_size] fp16 (2.55 MB L2-resident!)
    const half* __restrict__ svh_g,
    const half* __restrict__ svh_u,
    const half* __restrict__ suh_d,
    half* __restrict__ down_xh,
    int size_m,
    int interm_size)
{
    const int nb128 = interm_size >> 7;
    const int w = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (w >= size_m * nb128) return;
    const int m = w / nb128;
    const int col = (w - m * nb128) << 7;
    const int lane = laneid();
    const int lc = col + (lane << 2);
    const size_t plane_stride = size_t(size_m) * interm_size;
    const size_t off = size_t(m) * interm_size + lc;

    // Gate: ks=0 + ks=1
    float4 g0 = read4(gu_p + off);
    float4 g1 = read4(gu_p + plane_stride + off);
    float4 g  = had128(make_float4(g0.x + g1.x, g0.y + g1.y, g0.z + g1.z, g0.w + g1.w));
    float4 svg = read4(svh_g + lc);
    g.x *= svg.x; g.y *= svg.y; g.z *= svg.z; g.w *= svg.w;

    // Up: ks=0 + ks=1 (plane 1 starts at 2 * plane_stride)
    float4 u0 = read4(gu_p + 2 * plane_stride + off);
    float4 u1 = read4(gu_p + 3 * plane_stride + off);
    float4 u  = had128(make_float4(u0.x + u1.x, u0.y + u1.y, u0.z + u1.z, u0.w + u1.w));
    float4 svu = read4(svh_u + lc);
    u.x *= svu.x; u.y *= svu.y; u.z *= svu.z; u.w *= svu.w;

    float4 sd = read4(suh_d + lc);
    float4 a;
    a.x = (g.x / (1.0f + __expf(-g.x))) * u.x * sd.x;
    a.y = (g.y / (1.0f + __expf(-g.y))) * u.y * sd.y;
    a.z = (g.z / (1.0f + __expf(-g.z))) * u.z * sd.z;
    a.w = (g.w / (1.0f + __expf(-g.w))) * u.w * sd.w;
    write4(down_xh + off, had128(a));
}

template <bool OUT_FP32>
__global__ __launch_bounds__(256, 4)
void reduce_had_out_fp16_kernel(
    const half* __restrict__ partials_fp16,
    void* __restrict__ C_out,
    const half* __restrict__ svh,
    int size_m,
    int size_n,
    int ksplit)
{
    const int nb128 = size_n >> 7;
    const int w = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (w >= size_m * nb128) return;
    const int m = w / nb128;
    const int col = (w - m * nb128) << 7;
    const int lane = laneid();
    const int lc = col + (lane << 2);
    const size_t slice = size_t(size_m) * size_n;

    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int ks = 0; ks < ksplit; ++ks) {
        float4 v = read4(partials_fp16 + size_t(ks) * slice + size_t(m) * size_n + lc);
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    acc = had128(acc);
    float4 sc = read4(svh + lc);
    acc.x *= sc.x; acc.y *= sc.y; acc.z *= sc.z; acc.w *= sc.w;

    const size_t out_off = size_t(m) * size_n + lc;
    if constexpr (OUT_FP32)
        *reinterpret_cast<float4*>(static_cast<float*>(C_out) + out_off) = acc;
    else
        write4(static_cast<half*>(C_out) + out_off, acc);
}

#undef SOL_D
} // namespace

void* output16_fp16(const half* x, const uint32_t* b, half* partial_fp16, cudaStream_t stream) {
    linear16_fp16_kernel<4096, H, 8, false><<<dim3(H / 128, 8), 256, 0, stream>>>(x, b, nullptr, partial_fp16);
    return reinterpret_cast<void*>(linear16_fp16_kernel<4096, H, 8, false>);
}

void* gu16_fp16(const half* x, const uint32_t* gate, const uint32_t* up, half* partial_fp16, cudaStream_t stream) {
    linear16_fp16_kernel<H, F, 2, true><<<dim3(F / 128, 2, 2), 256, 0, stream>>>(x, gate, up, partial_fp16);
    return reinterpret_cast<void*>(linear16_fp16_kernel<H, F, 2, true>);
}

void* up16_k4_fp16(const half* x, const uint32_t* up, half* partial_fp16, cudaStream_t stream) {
    linear16_fp16_kernel<H, F, 2, false><<<dim3(F / 128, 2), 256, 0, stream>>>(x, up, nullptr, partial_fp16);
    return reinterpret_cast<void*>(linear16_fp16_kernel<H, F, 2, false>);
}

void* down16_fp16(const half* x, const uint32_t* b, half* partial_fp16, cudaStream_t stream) {
    linear16_fp16_kernel<F, H, 13, false><<<dim3(H / 128, 13), 256, 0, stream>>>(x, b, nullptr, partial_fp16);
    return reinterpret_cast<void*>(linear16_fp16_kernel<F, H, 13, false>);
}

void* bridge_silu_fp16_ks2(
    const half* gu_partials_fp16,
    const half* svh_gate,
    const half* svh_up,
    const half* suh_down,
    half* down_xh,
    int size_m,
    int interm_size,
    cudaStream_t stream)
{
    int warps = size_m * (interm_size >> 7);
    bridge_silu_fp16_ks2_kernel<<<(warps + 7) / 8, 256, 0, stream>>>(
        gu_partials_fp16, svh_gate, svh_up, suh_down, down_xh, size_m, interm_size);
    return reinterpret_cast<void*>(bridge_silu_fp16_ks2_kernel);
}

void* reduce_had_out_fp16(
    const half* partials_fp16,
    void* C_out,
    const half* svh,
    int size_m,
    int size_n,
    int ksplit,
    bool out_fp32,
    cudaStream_t stream)
{
    int warps = size_m * (size_n >> 7);
    if (out_fp32) {
        reduce_had_out_fp16_kernel<true><<<(warps + 7) / 8, 256, 0, stream>>>(
            partials_fp16, C_out, svh, size_m, size_n, ksplit);
        return reinterpret_cast<void*>(reduce_had_out_fp16_kernel<true>);
    } else {
        reduce_had_out_fp16_kernel<false><<<(warps + 7) / 8, 256, 0, stream>>>(
            partials_fp16, C_out, svh, size_m, size_n, ksplit);
        return reinterpret_cast<void*>(reduce_had_out_fp16_kernel<false>);
    }
}

cudaError_t glimmer_mlp_k4_sol_launch(
    const half* x_ptr,
    const uint16_t* B_gate, const half* suh_gate, const half* svh_gate,
    const uint16_t* B_up,   const half* suh_up,   const half* svh_up,
    const uint16_t* B_down, const half* suh_down, const half* svh_down,
    half* guh_ptr,
    half* down_xh_ptr,
    half* ws_partials_fp16,
    void* d_ptr,
    bool out_fp32,
    cudaStream_t stream)
{
    int in_warps = Rows * (H >> 7);
    mlp_had_in_gu_sol_kernel<<<(in_warps + 7) / 8, 256, 0, stream>>>(
        x_ptr, guh_ptr, suh_gate, suh_up, Rows, H);
    gu16_fp16(guh_ptr, reinterpret_cast<const uint32_t*>(B_gate),
              reinterpret_cast<const uint32_t*>(B_up), ws_partials_fp16, stream);
    bridge_silu_fp16_ks2(ws_partials_fp16, svh_gate, svh_up, suh_down, down_xh_ptr, Rows, F, stream);
    down16_fp16(down_xh_ptr, reinterpret_cast<const uint32_t*>(B_down), ws_partials_fp16, stream);
    reduce_had_out_fp16(ws_partials_fp16, d_ptr, svh_down, Rows, H, 13, out_fp32, stream);
    return cudaPeekAtLastError();
}

} // namespace astra86::pipe_sol
