#include "dflash2_sol_kernels.cuh"
#include "sol_ptx_l2.cuh"

namespace dflash2_sol {
namespace {

#define DF_D __device__ __forceinline__
constexpr uint32_t Full = 0xffffffffu;
constexpr int Chunk = 4;

DF_D int laneid() { return threadIdx.x & 31; }
DF_D int swizzle(int row, int vec) { return row * 8 + (vec ^ (row & 7)); }
DF_D int producer(int chunk) { return (chunk & 1) * 128; }
DF_D int col_out(int warp, int frag, int lane) { return warp * 16 + frag * 8 + 2 * (lane & 3); }

DF_D float h32(float x) {
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1)
        x = fmaf(x, (laneid() & i) ? -1.f : 1.f, __shfl_xor_sync(Full, x, i));
    return x * 0.17677669529663688f;
}

DF_D float4 had128(float4 v) {
    float a = v.x + v.y, b = v.x - v.y, c = v.z + v.w, d = v.z - v.w;
    return make_float4(h32(a + c) * .5f, h32(b + d) * .5f, h32(a - c) * .5f, h32(b - d) * .5f);
}

DF_D float4 read4(const half* p) {
    const half2* q = reinterpret_cast<const half2*>(p);
    float2 lo = __half22float2(q[0]), hi = __half22float2(q[1]);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

DF_D float4 read4_bf16(const __nv_bfloat16* p) {
    const __nv_bfloat162* q = reinterpret_cast<const __nv_bfloat162*>(p);
    float2 lo = __bfloat1622float2(q[0]), hi = __bfloat1622float2(q[1]);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

DF_D void write4(half* p, float4 x) {
    half2* q = reinterpret_cast<half2*>(p);
    q[0] = __floats2half2_rn(x.x, x.y);
    q[1] = __floats2half2_rn(x.z, x.w);
}

DF_D uint4 matrix4(const void* ptr) {
    uint4 a;
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(addr));
    return a;
}

DF_D uint2 matrix2_trans(const void* ptr) {
    uint2 b;
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b.x), "=r"(b.y) : "r"(addr));
    return b;
}

DF_D void mma_half(uint4 a, uint2 b, uint2& c) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
                 : "+r"(c.x), "+r"(c.y)
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

DF_D void mma_f32(uint4 a, uint2 b, float4& c) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

DF_D float low_h(uint32_t x)  { return __half2float(__ushort_as_half(static_cast<unsigned short>(x))); }
DF_D float high_h(uint32_t x) { return low_h(x >> 16); }

DF_D uint32_t mul1_pair(uint32_t a, uint32_t b) {
    uint32_t s0 = __dp4a(a * 0x83dcd12du, 0x01010101u, 0x6400u);
    uint32_t s1 = __dp4a(b * 0x83dcd12du, 0x01010101u, 0x6400u);
    const uint32_t v = __byte_perm(s0, s1, 0x5410u);
    const uint32_t scale_h2 = 0x1eee1eeeu;
    const uint32_t bias_h2  = 0xc931c931u;
    uint32_t result;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(result) : "r"(v), "r"(scale_h2), "r"(bias_h2));
    return result;
}

#define DF_BFE16(dst, src, imm) asm("bfe.u32 %0, %1, " #imm ", 16;" : "=r"(dst) : "r"(src))

struct Meta35 {
    int lo7, hi7, s7, lo3, hi3, s3;
    DF_D Meta35(int lane) {
        const int e7 = ((lane << 2) + 4) * 7 + 896;
        const int e3 = e7 - 14;
        int l7 = (e7 - 27) >> 5, h7 = (e7 - 1) >> 5;
        lo7 = l7 >= 28 ? l7 - 28 : l7;
        hi7 = h7 >= 28 ? h7 - 28 : h7;
        s7  = (-e7) & 31;
        int l3 = (e3 - 27) >> 5, h3 = (e3 - 1) >> 5;
        lo3 = l3 >= 28 ? l3 - 28 : l3;
        hi3 = h3 >= 28 ? h3 - 28 : h3;
        s3  = (-e3) & 31;
    }
};

DF_D uint4 decode_k35(uint32_t b, const Meta35& m) {
    uint32_t a7 = __shfl_sync(Full, b, m.lo7);
    uint32_t b7 = __shfl_sync(Full, b, m.hi7);
    uint32_t t7 = __funnelshift_r(b7, a7, m.s7);
    uint32_t w7 = t7 & 0xffffu, w6, w5, w4;
    DF_BFE16(w6, t7, 4); DF_BFE16(w5, t7, 7); DF_BFE16(w4, t7, 11);

    uint32_t a3 = __shfl_sync(Full, b, m.lo3);
    uint32_t b3 = __shfl_sync(Full, b, m.hi3);
    uint32_t t3 = __funnelshift_r(b3, a3, m.s3);
    uint32_t w3 = t3 & 0xffffu, w2, w1, w0;
    DF_BFE16(w2, t3, 4); DF_BFE16(w1, t3, 7); DF_BFE16(w0, t3, 11);

    return make_uint4(mul1_pair(w0, w1), mul1_pair(w2, w3), mul1_pair(w4, w5), mul1_pair(w6, w7));
}

struct Meta5 {
    int i0, i1, i2, sh;
    DF_D Meta5(int lane) {
        const int idx2 = ((40 * lane + 1319) >> 5) - 40;
        const int idx1 = idx2 - 1;
        const int idx0 = idx1 ? idx1 - 1 : 39;
        i0 = idx0; i1 = idx1; i2 = idx2;
        sh = (24 - (lane << 3)) & 31;
    }
};

DF_D uint32_t shfl40(uint32_t b0, uint32_t b1, int idx) {
    uint32_t lo = __shfl_sync(Full, b0, idx & 31);
    uint32_t hi = __shfl_sync(Full, b1, idx & 7);
    return (idx < 32) ? lo : hi;
}

DF_D uint4 decode_k5(uint32_t b0, uint32_t b1, const Meta5& m) {
    uint32_t u0 = shfl40(b0, b1, m.i0);
    uint32_t u1 = shfl40(b0, b1, m.i1);
    uint32_t u2 = shfl40(b0, b1, m.i2);
    uint32_t lo  = __funnelshift_r(u2, u1, m.sh);
    uint32_t mid = __funnelshift_r(u1, u0, m.sh);
    uint32_t m0;
    asm("shf.r.wrap.b32 %0, %1, %2, 20;" : "=r"(m0) : "r"(lo), "r"(mid));
    uint32_t w7 = lo & 0xffffu, w6, w5, w4, w3 = m0 & 0xffffu, w2, w1, w0;
    DF_BFE16(w6, lo, 5);  DF_BFE16(w5, lo, 10); DF_BFE16(w4, lo, 15);
    DF_BFE16(w2, m0, 5);  DF_BFE16(w1, m0, 10); DF_BFE16(w0, m0, 15);
    return make_uint4(mul1_pair(w0, w1), mul1_pair(w2, w3), mul1_pair(w4, w5), mul1_pair(w6, w7));
}

struct Meta6 {
    int i0, i1, i2, is_even;
    DF_D Meta6(int lane) {
        is_even = ((lane & 1) == 0);
        const int kk = lane >> 1;
        i0 = is_even ? ((3 * kk + 47) % 48) : ((3 * kk + 49) % 48);
        i1 = (i0 + 1 == 48) ? 0 : (i0 + 1);
        i2 = (i1 + 1 == 48) ? 0 : (i1 + 1);
    }
};

DF_D uint32_t shfl48(uint32_t b0, uint32_t b1, int idx) {
    uint32_t lo = __shfl_sync(Full, b0, idx & 31);
    uint32_t hi = __shfl_sync(Full, b1, idx & 15);
    return (idx < 32) ? lo : hi;
}

DF_D uint4 decode_k6(uint32_t b0, uint32_t b1, const Meta6& m) {
    uint32_t u0 = shfl48(b0, b1, m.i0);
    uint32_t u1 = shfl48(b0, b1, m.i1);
    uint32_t u2 = shfl48(b0, b1, m.i2);
    uint32_t t_lo = m.is_even ? __funnelshift_r(u2, u1, 16) : u1;
    uint32_t t_hi = m.is_even ? __funnelshift_r(u1, u0, 16) : u0;
    uint32_t s1;
    asm("shf.r.wrap.b32 %0, %1, %2, 18;" : "=r"(s1) : "r"(t_lo), "r"(t_hi));
    uint32_t w7 = t_lo & 0xffffu, w6, w5, w4 = s1 & 0xffffu, w3, w2, w1, w0;
    DF_BFE16(w6, t_lo, 6); DF_BFE16(w5, t_lo, 12);
    DF_BFE16(w3, s1, 6);   DF_BFE16(w2, s1, 12);
    DF_BFE16(w1, t_hi, 4); DF_BFE16(w0, t_hi, 10);
    return make_uint4(mul1_pair(w0, w1), mul1_pair(w2, w3), mul1_pair(w4, w5), mul1_pair(w6, w7));
}

struct Stages  { uint4 a[3][128]; };
struct Packet  { uint32_t x[Chunk]; };
struct Packet2 { uint32_t lo[Chunk], hi[Chunk]; };
struct Sum     { float4 c[2]; };

template<int Width>
DF_D void issue_a(Stages& s, const half* x, int tid, int ck) {
    if ((tid & 128) == producer(ck)) {
        int v = tid & 127, row = v >> 3, col = v & 7;
        sol_bw::cp16_256b(s.a[ck % 3] + swizzle(row, col), x + row * Width + ck * 64 + col * 8, true);
    }
    sol_bw::cp_commit();
}

DF_D void fold(uint2 (&sub)[2], Sum& sum) {
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint2 a = sub[j];
        float4& r = sum.c[j];
        r.x += low_h(a.x); r.y += high_h(a.x);
        r.z += low_h(a.y); r.w += high_h(a.y);
        sub[j] = make_uint2(0, 0);
    }
}

// =================================================================================================
// 1. Coalesced Split-K DynConv (w_packed[52, 416, 4, 16, 8] -> 100% 128B coalesced, 416 CTAs!)
// =================================================================================================
__global__ __launch_bounds__(256)
void dynconv_pack_weight_kernel(const uint4* __restrict__ w_src, uint4* __restrict__ w_dst) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    constexpr size_t TOTAL = size_t(52) * 416 * 4 * 16;
    if (idx >= TOTAL) return;
    const int r  = idx & 15;
    const int p  = (idx >> 4) & 3;
    const int kt = (idx >> 6) % 416;
    const int b  = int((idx >> 6) / 416);
    const int k  = (kt << 4) + r;
    w_dst[idx] = w_src[size_t(k) * 208 + p * 52 + b];
}

DF_D uint32_t bf2_to_h2(uint32_t pair) {
    float lo = __uint_as_float(pair << 16);
    float hi = __uint_as_float(pair & 0xffff0000u);
    half2 h  = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

struct ConvStage4 { alignas(16) uint4 a[32]; alignas(16) uint4 b[64]; };
union ConvStorage4 {
    ConvStage4 tile[4][2];       // 12,288 B -> 4 CTAs/SM on default 48 KB SMEM!
    float      sums[4][16][4][8];//  8,192 B
};
static_assert(sizeof(ConvStorage4) == 12288);

template <bool WBF>
__global__ __launch_bounds__(128, 4)
void dynconv_prepare_splitk8_kernel(
    const half* __restrict__ x,
    const uint4* __restrict__ w_pack,
    float* __restrict__ partials)
{
    __shared__ ConvStorage4 sh;
    const uint64_t ef = sol_bw::l2_evict_first_policy();

    const int lane = laneid();
    const int warp = threadIdx.x >> 5;
    const int b_id = blockIdx.x; // 0..51
    const int ks   = blockIdx.y; // 0..7
    constexpr int TilesPerWarp = 13; // 8 * 4 * 13 = 416 exact!
    const int kt0 = (ks * 4 + warp) * TilesPerWarp;

    auto load_stage = [&](int kt, int buf) {
        ConvStage4& st = sh.tile[warp][buf];
        sol_bw::cp16_256b(st.a + lane, x + size_t(lane >> 1) * H + (kt << 4) + 8 * (lane & 1), true);
        const uint4* wp = w_pack + (size_t(b_id) * 416 + kt) * 64;
        sol_bw::cp16_ef_256b(st.b + lane,      wp + lane,      ef, true);
        sol_bw::cp16_ef_256b(st.b + lane + 32, wp + lane + 32, ef, true);
        sol_bw::cp_commit();
    };

    float4 acc[4] = {};
    load_stage(kt0, 0);

    #pragma unroll 1
    for (int j = 0; j < TilesPerWarp; ++j) {
        if (j + 1 < TilesPerWarp) load_stage(kt0 + j + 1, (j + 1) & 1);
        else sol_bw::cp_commit();
        sol_bw::cp_wait<1>();
        __syncwarp();

        const ConvStage4& st = sh.tile[warp][j & 1];
        uint4 fa = matrix4(st.a + 2 * (lane & 15) + (lane >> 4));
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint2 fb = matrix2_trans(st.b + p * 16 + (lane & 15));
            if constexpr (WBF) fb = make_uint2(bf2_to_h2(fb.x), bf2_to_h2(fb.y));
            mma_f32(fa, fb, acc[p]);
        }
        __syncwarp();
    }

    __syncthreads();
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int r = lane >> 2, c = (lane & 3) << 1;
        *reinterpret_cast<float2*>(&sh.sums[warp][r][p][c])     = make_float2(acc[p].x, acc[p].y);
        *reinterpret_cast<float2*>(&sh.sums[warp][r + 8][p][c]) = make_float2(acc[p].z, acc[p].w);
    }
    __syncthreads();

    float* dst = partials + (size_t(ks) * 52 + b_id) * 512;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = threadIdx.x + j * 128;
        const int r = i >> 5, p = (i >> 3) & 3, c = i & 7;
        dst[i] = sh.sums[0][r][p][c] + sh.sums[1][r][p][c] + sh.sums[2][r][p][c] + sh.sums[3][r][p][c];
    }
}

template <bool BBF>
__global__ __launch_bounds__(256, 4)
void dynconv_merge_prepare_kernel(
    const float* __restrict__ partials,
    const half*  __restrict__ x,
    const void*  __restrict__ base,
    half*        __restrict__ y,
    half*        __restrict__ finish)
{
    __shared__ float dyn_p[16][2][8];
    const int b_id = blockIdx.x;
    const int g0   = b_id * 8;
    const int tid  = threadIdx.x;

    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = tid + j * 256;
        const int r = i >> 5, p = (i >> 3) & 3, c = i & 7;
        float s = 0.f;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks)
            s += partials[(size_t(ks) * 52 + b_id) * 512 + i];
        if (p < 2)
            dyn_p[r][p][c] = __half2float(__float2half_rn(s));
        else
            finish[(r * 2 + (p - 2)) * Groups + g0 + c] = __float2half_rn(s);
    }
    __syncthreads();

    const int col2  = tid & 63;
    const int r_grp = tid >> 6;
    const int c     = g0 * 16 + col2 * 2;
    const int grp   = col2 >> 3;

    float2 b0, b1;
    if constexpr (BBF) {
        const auto* bp = static_cast<const __nv_bfloat162*>(base);
        b0 = __bfloat1622float2(bp[c >> 1]);
        b1 = __bfloat1622float2(bp[(H + c) >> 1]);
    } else {
        const auto* hp = static_cast<const half2*>(base);
        b0 = __half22float2(hp[c >> 1]);
        b1 = __half22float2(hp[(H + c) >> 1]);
    }

    const half2* x2 = reinterpret_cast<const half2*>(x);
    half2* y2       = reinterpret_cast<half2*>(y);
    constexpr int H2 = H >> 1;

    #pragma unroll
    for (int r = r_grp; r < Rows; r += 4) {
        const float d0 = dyn_p[r][0][grp];
        const float2 xv = __half22float2(x2[r * H2 + (c >> 1)]);
        float vx = (b0.x + d0) * xv.x;
        float vy = (b0.y + d0) * xv.y;
        if (r > 0) {
            const float d1 = dyn_p[r][1][grp];
            const float2 xp = __half22float2(x2[(r - 1) * H2 + (c >> 1)]);
            vx = fmaf(b1.x + d1, xp.x, vx);
            vy = fmaf(b1.y + d1, xp.y, vy);
        }
        y2[r * H2 + (c >> 1)] = __floats2half2_rn(vx, vy);
    }
}

// =================================================================================================
// 2. Pipe86-SOL K=3.5 (8-Warp, <=64 Regs, Triple-Buffered A, 8-K-Tile Deep B Prefetch, FP16 Partials)
// =================================================================================================
template<int Width, int N, int KS>
__global__ __launch_bounds__(256, 4)
void linear16_k35_fp16_kernel(
    const half* __restrict__ x,
    const uint32_t* __restrict__ b0,
    half* __restrict__ partial_fp16)
{
    static_assert(Width % (64 * KS) == 0 && Width / (64 * KS) >= 2 && N % 128 == 0);
    constexpr int TWORDS = 28;
    constexpr int Count  = Width / (64 * KS);
    constexpr size_t Stride = size_t(N >> 4) * TWORDS;

    __shared__ Stages st;
    const uint64_t ef = sol_bw::l2_evict_first_policy();
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = laneid();
    const int tile  = blockIdx.x;
    const int split = blockIdx.y;
    const Meta35 meta(lane);

    const half* a = x + split * Count * 64;
    const uint32_t* b = b0 + size_t(split) * Count * 4 * Stride + size_t(tile * 8 + warp) * TWORDS + lane;

    auto issue_b35 = [&](int ck) -> Packet {
        Packet p{};
        if (lane < TWORDS) {
            #pragma unroll
            for (int j = 0; j < Chunk; ++j)
                p.x[j] = sol_bw::ldg_ef_256b(b + size_t(ck * Chunk + j) * Stride, ef);
        }
        return p;
    };

    issue_a<Width>(st, a, tid, 0);
    Packet cur  = issue_b35(0);
    issue_a<Width>(st, a, tid, 1);
    Packet next = issue_b35(1);

    Sum sum{};
    uint2 sub[2] = {};

    #pragma unroll 1
    for (int j = 0; j < Count; ++j) {
        Packet future{};
        if (j + 2 < Count) future = issue_b35(j + 2);
        sol_bw::cp_wait<1>();
        __syncthreads();
        if (j + 2 < Count) issue_a<Width>(st, a, tid, j + 2);
        else sol_bw::cp_commit();

        #pragma unroll
        for (int t = 0; t < Chunk; ++t) {
            uint4 fa = matrix4(st.a[j % 3] + swizzle(lane & 15, t * 2 + (lane >> 4)));
            uint4 fb = decode_k35(cur.x[t], meta);
            mma_half(fa, make_uint2(fb.x, fb.y), sub[0]);
            mma_half(fa, make_uint2(fb.z, fb.w), sub[1]);
        }
        if ((j & 3) == 3 || j == Count - 1) fold(sub, sum);
        cur  = next;
        next = future;
    }

    const size_t offset = (size_t(split) * Rows + (lane >> 2)) * N + 128 * tile;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        half* dst = partial_fp16 + offset + col_out(warp, j, lane);
        *reinterpret_cast<half2*>(dst)         = __floats2half2_rn(sum.c[j].x, sum.c[j].y);
        *reinterpret_cast<half2*>(dst + 8 * N) = __floats2half2_rn(sum.c[j].z, sum.c[j].w);
    }
}

// =================================================================================================
// 3. Pipe86-SOL K=5 (8-Warp, <=64 Regs, Triple-Buffered A, 4-K-Tile Deep B Prefetch, FP16 Partials)
// =================================================================================================
template<int Width, int N, int KS>
__global__ __launch_bounds__(256, 4)
void linear16_k5_fp16_kernel(
    const half* __restrict__ x,
    const uint32_t* __restrict__ b0,
    half* __restrict__ partial_fp16)
{
    static_assert(Width % (64 * KS) == 0 && Width / (64 * KS) >= 2 && N % 128 == 0);
    constexpr int TWORDS = 40;
    constexpr int Count  = Width / (64 * KS);
    constexpr size_t Stride = size_t(N >> 4) * TWORDS;

    __shared__ Stages st;
    const uint64_t ef = sol_bw::l2_evict_first_policy();
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = laneid();
    const int tile  = blockIdx.x;
    const int split = blockIdx.y;
    const Meta5 meta(lane);

    const half* a = x + split * Count * 64;
    const uint32_t* b = b0 + size_t(split) * Count * 4 * Stride + size_t(tile * 8 + warp) * TWORDS + lane;

    auto issue_b5 = [&](int ck) -> Packet2 {
        Packet2 p{};
        #pragma unroll
        for (int j = 0; j < Chunk; ++j) {
            const uint32_t* ptr = b + size_t(ck * Chunk + j) * Stride;
            p.lo[j] = sol_bw::ldg_ef_256b(ptr, ef);
            p.hi[j] = (lane < 8) ? sol_bw::ldg_ef_256b(ptr + 32, ef) : 0u;
        }
        return p;
    };

    issue_a<Width>(st, a, tid, 0);
    Packet2 cur = issue_b5(0);

    Sum sum{};
    uint2 sub[2] = {};

    #pragma unroll 1
    for (int j = 0; j < Count; ++j) {
        Packet2 next{};
        if (j + 1 < Count) {
            issue_a<Width>(st, a, tid, j + 1);
            next = issue_b5(j + 1);
        } else {
            sol_bw::cp_commit();
        }
        sol_bw::cp_wait<1>();
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < Chunk; ++t) {
            uint4 fa = matrix4(st.a[j % 3] + swizzle(lane & 15, t * 2 + (lane >> 4)));
            uint4 fb = decode_k5(cur.lo[t], cur.hi[t], meta);
            mma_half(fa, make_uint2(fb.x, fb.y), sub[0]);
            mma_half(fa, make_uint2(fb.z, fb.w), sub[1]);
        }
        if ((j & 3) == 3 || j == Count - 1) fold(sub, sum);
        cur = next;
    }

    const size_t offset = (size_t(split) * Rows + (lane >> 2)) * N + 128 * tile;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        half* dst = partial_fp16 + offset + col_out(warp, j, lane);
        *reinterpret_cast<half2*>(dst)         = __floats2half2_rn(sum.c[j].x, sum.c[j].y);
        *reinterpret_cast<half2*>(dst + 8 * N) = __floats2half2_rn(sum.c[j].z, sum.c[j].w);
    }
}

// =================================================================================================
// 4. Pipe86-SOL K=6 Fused 10-Way KV Update (640 CTAs = 9.4 CTAs/SM, 1 Launch vs 30 Launches!)
// =================================================================================================
__global__ __launch_bounds__(256, 4)
void kv10_k6_fp16_kernel(
    const half* __restrict__ x_had,
    const uint32_t* const* __restrict__ b_ptrs,
    half* __restrict__ partial_fp16)
{
    constexpr int Width  = H;
    constexpr int N      = 1024;
    constexpr int KS     = 8;
    constexpr int Count  = 13;
    constexpr int TWORDS = 48;
    constexpr size_t Stride = size_t(N >> 4) * TWORDS;

    __shared__ Stages st;
    const uint64_t ef = sol_bw::l2_evict_first_policy();
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = laneid();
    const int tile  = blockIdx.x;
    const int split = blockIdx.y;
    const int mat   = blockIdx.z;
    const Meta6 meta(lane);

    const half* a = x_had + size_t(mat) * Rows * Width + split * Count * 64;
    const uint32_t* b = b_ptrs[mat] + size_t(split) * Count * 4 * Stride + size_t(tile * 8 + warp) * TWORDS + lane;

    auto issue_b6 = [&](int ck) -> Packet2 {
        Packet2 p{};
        #pragma unroll
        for (int j = 0; j < Chunk; ++j) {
            const uint32_t* ptr = b + size_t(ck * Chunk + j) * Stride;
            p.lo[j] = sol_bw::ldg_ef_256b(ptr, ef);
            p.hi[j] = (lane < 16) ? sol_bw::ldg_ef_256b(ptr + 32, ef) : 0u;
        }
        return p;
    };

    issue_a<Width>(st, a, tid, 0);
    Packet2 cur = issue_b6(0);

    Sum sum{};
    uint2 sub[2] = {};

    #pragma unroll 1
    for (int j = 0; j < Count; ++j) {
        Packet2 next{};
        if (j + 1 < Count) {
            issue_a<Width>(st, a, tid, j + 1);
            next = issue_b6(j + 1);
        } else {
            sol_bw::cp_commit();
        }
        sol_bw::cp_wait<1>();
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < Chunk; ++t) {
            uint4 fa = matrix4(st.a[j % 3] + swizzle(lane & 15, t * 2 + (lane >> 4)));
            uint4 fb = decode_k6(cur.lo[t], cur.hi[t], meta);
            mma_half(fa, make_uint2(fb.x, fb.y), sub[0]);
            mma_half(fa, make_uint2(fb.z, fb.w), sub[1]);
        }
        if ((j & 3) == 3 || j == Count - 1) fold(sub, sum);
        cur = next;
    }

    const size_t offset = (size_t(mat * KS + split) * Rows + (lane >> 2)) * N + 128 * tile;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        half* dst = partial_fp16 + offset + col_out(warp, j, lane);
        *reinterpret_cast<half2*>(dst)         = __floats2half2_rn(sum.c[j].x, sum.c[j].y);
        *reinterpret_cast<half2*>(dst + 8 * N) = __floats2half2_rn(sum.c[j].z, sum.c[j].w);
    }
}

// =================================================================================================
// 5. Zero-Spill Indexed 5-Tap fc Hadamard + Zero-Spill Reduce->H128->RMSNorm (FIXES LIVE STK=64!)
// =================================================================================================
__global__ __launch_bounds__(256, 4)
void fc_5tap_indexed_had_in_kernel(
    const half* __restrict__ tap0,
    const half* __restrict__ tap1,
    const half* __restrict__ tap2,
    const half* __restrict__ tap3,
    const half* __restrict__ tap4,
    const int32_t* __restrict__ row_idx_opt,
    const half* __restrict__ suh_fc,
    half* __restrict__ fc_xh,
    int size_m)
{
    constexpr int BPT  = H >> 7;
    constexpr int BTOT = BPT * 5;
    const int w = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (w >= size_m * BTOT) return;

    const int m = w / BTOT;
    const int blk = w - m * BTOT;
    const int tap_idx = blk / BPT;
    const int local_k0 = (blk - tap_idx * BPT) << 7;
    const int global_k0 = blk << 7;
    const int lane = laneid();

    const int src_m = row_idx_opt ? row_idx_opt[m] : m;
    const half* src_tap = (tap_idx == 0) ? tap0 :
                          (tap_idx == 1) ? tap1 :
                          (tap_idx == 2) ? tap2 :
                          (tap_idx == 3) ? tap3 : tap4;

    float4 v  = read4(src_tap + size_t(src_m) * H + local_k0 + (lane << 2));
    float4 sc = read4(suh_fc + global_k0 + (lane << 2));
    v.x *= sc.x; v.y *= sc.y; v.z *= sc.z; v.w *= sc.w;
    write4(fc_xh + size_t(m) * (H * 5) + global_k0 + (lane << 2), had128(v));
}

template <bool NORM_BF16>
__global__ __launch_bounds__(512, 2)
void fc_reduce_had_rmsnorm_6656_nospill_kernel(
    const half* __restrict__ partials_fp16,
    const half* __restrict__ svh,
    const void* __restrict__ norm_w,
    half* __restrict__ out,
    int size_m,
    int ksplit,
    float eps)
{
    const int m = blockIdx.x;
    if (m >= size_m) return;
    const int warp = threadIdx.x >> 5;
    const int lane = laneid();
    constexpr int NB128 = H >> 7;

    auto load_block = [&](int b) -> float4 {
        const int col = (b << 7) + (lane << 2);
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int ks = 0; ks < ksplit; ++ks) {
            float4 p = read4(partials_fp16 + (size_t(ks) * size_m + m) * H + col);
            acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
        }
        acc = had128(acc);
        float4 sc = read4(svh + col);
        return make_float4(acc.x * sc.x, acc.y * sc.y, acc.z * sc.z, acc.w * sc.w);
    };

    auto add_sq = [](float4 v, float s) -> float {
        return fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, s))));
    };

    const int b0 = warp;
    const int b1 = warp + 16;
    const int b2 = warp + 32;
    const int b3 = warp + 48;

    float4 v0 = load_block(b0);
    float4 v1 = load_block(b1);
    float4 v2 = load_block(b2);
    float4 v3 = (b3 < NB128) ? load_block(b3) : make_float4(0.f, 0.f, 0.f, 0.f);

    float local_sq = add_sq(v0, 0.f);
    local_sq = add_sq(v1, local_sq);
    local_sq = add_sq(v2, local_sq);
    if (b3 < NB128) local_sq = add_sq(v3, local_sq);

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        local_sq += __shfl_xor_sync(Full, local_sq, off);

    __shared__ float s_wsq[16];
    if (lane == 0) s_wsq[warp] = local_sq;
    __syncthreads();

    float tot_sq = (lane < 16) ? s_wsq[lane] : 0.f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        tot_sq += __shfl_xor_sync(Full, tot_sq, off);
    const float rmf = rsqrtf(tot_sq / float(H) + eps);

    auto store_block = [&](int b, float4 v) {
        const int lc = (b << 7) + (lane << 2);
        float4 w4 = NORM_BF16
            ? read4_bf16(static_cast<const __nv_bfloat16*>(norm_w) + lc)
            : read4(static_cast<const half*>(norm_w) + lc);
        write4(out + size_t(m) * H + lc,
               make_float4(v.x * rmf * w4.x, v.y * rmf * w4.y, v.z * rmf * w4.z, v.w * rmf * w4.w));
    };

    store_block(b0, v0);
    store_block(b1, v1);
    store_block(b2, v2);
    if (b3 < NB128) store_block(b3, v3);
}

#undef DF_BFE16
#undef DF_D
} // namespace

cudaError_t dynconv_pack_weight(const void* w_src, void* w_packed, bool is_bf16, cudaStream_t stream) {
    (void)is_bf16;
    constexpr size_t TOTAL = size_t(52) * 416 * 4 * 16;
    dynconv_pack_weight_kernel<<<int((TOTAL + 255) / 256), 256, 0, stream>>>(
        static_cast<const uint4*>(w_src), static_cast<uint4*>(w_packed));
    return cudaPeekAtLastError();
}

cudaError_t dynconv_prepare_sol(
    const half* x, const void* w_packed, bool w_bf16, const void* base, bool base_bf16,
    float* ws_part, half* y_out, half* finish_dyn, cudaStream_t stream)
{
    const auto* wp = static_cast<const uint4*>(w_packed);
    if (w_bf16)
        dynconv_prepare_splitk8_kernel<true><<<dim3(52, 8), 128, 0, stream>>>(x, wp, ws_part);
    else
        dynconv_prepare_splitk8_kernel<false><<<dim3(52, 8), 128, 0, stream>>>(x, wp, ws_part);

    if (base_bf16)
        dynconv_merge_prepare_kernel<true><<<52, 256, 0, stream>>>(ws_part, x, base, y_out, finish_dyn);
    else
        dynconv_merge_prepare_kernel<false><<<52, 256, 0, stream>>>(ws_part, x, base, y_out, finish_dyn);
    return cudaPeekAtLastError();
}

void* gate16_k35_fp16(const half* x_had, const uint32_t* b_gate35, half* partial_fp16, cudaStream_t stream) {
    linear16_k35_fp16_kernel<H, F, 2><<<dim3(F / 128, 2), 256, 0, stream>>>(x_had, b_gate35, partial_fp16);
    return reinterpret_cast<void*>(linear16_k35_fp16_kernel<H, F, 2>);
}

void* down16_k35_fp16(const half* x_had, const uint32_t* b_down35, half* partial_fp16, cudaStream_t stream) {
    linear16_k35_fp16_kernel<F, H, 13><<<dim3(H / 128, 13), 256, 0, stream>>>(x_had, b_down35, partial_fp16);
    return reinterpret_cast<void*>(linear16_k35_fp16_kernel<F, H, 13>);
}

void* fc16_k5_fp16(const half* x_had, const uint32_t* b_fc5, half* partial_fp16, cudaStream_t stream) {
    linear16_k5_fp16_kernel<H * 5, H, 13><<<dim3(H / 128, 13), 256, 0, stream>>>(x_had, b_fc5, partial_fp16);
    return reinterpret_cast<void*>(linear16_k5_fp16_kernel<H * 5, H, 13>);
}

void* q16_k5_fp16(const half* x_had, const uint32_t* b_q5, half* partial_fp16, cudaStream_t stream) {
    linear16_k5_fp16_kernel<H, 4096, 13><<<dim3(4096 / 128, 13), 256, 0, stream>>>(x_had, b_q5, partial_fp16);
    return reinterpret_cast<void*>(linear16_k5_fp16_kernel<H, 4096, 13>);
}

void* o16_k5_fp16(const half* x_had, const uint32_t* b_o5, half* partial_fp16, cudaStream_t stream) {
    linear16_k5_fp16_kernel<4096, H, 8><<<dim3(H / 128, 8), 256, 0, stream>>>(x_had, b_o5, partial_fp16);
    return reinterpret_cast<void*>(linear16_k5_fp16_kernel<4096, H, 8>);
}

void* kv10_k6_fp16(const half* x_had, const uint32_t* const* b_kv10, half* partial_fp16, cudaStream_t stream) {
    kv10_k6_fp16_kernel<<<dim3(8, 8, 10), 256, 0, stream>>>(x_had, b_kv10, partial_fp16);
    return reinterpret_cast<void*>(kv10_k6_fp16_kernel);
}

cudaError_t fc_5tap_indexed_rmsnorm_sol(
    const half* tap0, const half* tap1, const half* tap2, const half* tap3, const half* tap4,
    const int32_t* row_idx_opt,
    const uint32_t* fc_trellis5, const half* fc_suh, const half* fc_svh,
    const void* norm_w, bool norm_bf16,
    half* fc_xh_scratch, half* ws_part_fp16, half* out_hidden,
    int size_m, float norm_eps, cudaStream_t stream)
{
    if (size_m < 1 || size_m > Rows) return cudaErrorInvalidValue;
    const int in_warps = size_m * ((H * 5) >> 7);
    fc_5tap_indexed_had_in_kernel<<<(in_warps + 7) / 8, 256, 0, stream>>>(
        tap0, tap1, tap2, tap3, tap4, row_idx_opt, fc_suh, fc_xh_scratch, size_m);
    fc16_k5_fp16(fc_xh_scratch, fc_trellis5, ws_part_fp16, stream);
    if (norm_bf16)
        fc_reduce_had_rmsnorm_6656_nospill_kernel<true><<<size_m, 512, 0, stream>>>(
            ws_part_fp16, fc_svh, norm_w, out_hidden, size_m, 13, norm_eps);
    else
        fc_reduce_had_rmsnorm_6656_nospill_kernel<false><<<size_m, 512, 0, stream>>>(
            ws_part_fp16, fc_svh, norm_w, out_hidden, size_m, 13, norm_eps);
    return cudaPeekAtLastError();
}

} // namespace dflash2_sol
