#pragma once
#include "astra86_warp.cuh"
#include "../astra86/sol_ptx_l2.cuh"

namespace astra86 {

template<int Rate> struct Packed {
    uint32_t first, tail;
    A86_D static Packed load(const uint32_t* p) {
        constexpr int words = Rate * 4;
        const uint64_t ef = sol_bw::l2_evict_first_policy();
        int lane = laneid();
        Packed v{};
        if (lane < words) v.first = sol_bw::ldg_ef_256b(p + lane, ef);
        if constexpr (words > 32) {
            if (lane < words - 32) v.tail = sol_bw::ldg_ef_256b(p + lane + 32, ef);
        }
        return v;
    }
    A86_D uint32_t operator()(int i) const {
        uint32_t a = __shfl_sync(Full, first, i & 31);
        if constexpr (Rate > 8) {
            uint32_t b = __shfl_sync(Full, tail, i & 31);
            return i < 32 ? a : b;
        }
        return a;
    }
};

A86_D Windows dq8_5bits_reg(Packed<10> p) { return extract8<10>(laneid(), p); }
A86_D Windows dq8_6bits_reg(Packed<12> p) { return extract8<12>(laneid(), p); }

A86_D uint32_t mul1_pair(uint32_t a, uint32_t b) {
    uint32_t s0 = __dp4a(a * 0x83dcd12du, 0x01010101u, 0x6400u);
    uint32_t s1 = __dp4a(b * 0x83dcd12du, 0x01010101u, 0x6400u);
    const uint32_t v = __byte_perm(s0, s1, 0x5410u);
    const uint32_t scale_h2 = 0x1eee1eeeu;
    const uint32_t bias_h2 = 0xc931c931u;
    uint32_t result;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(result) : "r"(v), "r"(scale_h2), "r"(bias_h2));
    return result;
}

template<int Rate>
A86_D uint4 decode(Packed<Rate> p) {
    Windows w;
    if constexpr (Rate == 8) {
        const uint32_t b = p.first, a = __shfl_sync(Full, b, (laneid() + 31) & 31);
        const uint32_t m = funnel(b, a, 20);
        w = {{(m >> 8) & 65535, (m >> 4) & 65535, m & 65535, b >> 16,
              (b >> 12) & 65535, (b >> 8) & 65535, (b >> 4) & 65535, b & 65535}};
    } else if constexpr (Rate == 10) {
        w = dq8_5bits_reg(p);
    } else if constexpr (Rate == 12) {
        w = dq8_6bits_reg(p);
    } else {
        w = extract8<7>(laneid(), p);
    }
    return make_uint4(mul1_pair(w.x[0], w.x[1]), mul1_pair(w.x[2], w.x[3]),
                      mul1_pair(w.x[4], w.x[5]), mul1_pair(w.x[6], w.x[7]));
}

struct Stage { alignas(16) uint4 a[2][128]; };
struct Fragment { float4 x[4]; };

A86_D void stage_a(Stage& s, const half* x, int m, int k, int begin, int end, int buf) {
    int r = threadIdx.x >> 3, c = threadIdx.x & 7;
    bool valid = r < m && (begin * 16 + 8 * c) < end * 16;
    sol_bw::cp16_256b(&s.a[buf][swizzle(r, c)], valid ? x + r * k + begin * 16 + 8 * c : x, valid);
    commit_async();
}

template<int Rate>
A86_D Fragment reg_tile(Stage& s, const half* a, const uint32_t* b, int m, int k, int n, int splits) {
    constexpr int Words = Rate * 4;
    const int kt = k / 16, begin = split_begin(kt, blockIdx.y, splits), end = split_begin(kt, blockIdx.y + 1, splits);
    const int warp = threadIdx.x >> 5, lane = laneid();
    const int bstride = (n / 16) * Words;
    const uint32_t* base = b + int(blockIdx.x * 8 + 2 * warp) * Words;
    stage_a(s, a, m, k, begin, end, 0);
    Packed<Rate> cur[2], next[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) cur[j] = Packed<Rate>::load(base + begin * bstride + j * Words);
    Fragment acc{};
    uint2 sub[4] = {};
    int buf = 0;
    for (int t = begin; t < end; t += 4) {
        if (t + 4 < end) stage_a(s, a, m, k, t + 4, end, 1 - buf);
        else commit_async();
        wait_one();
        __syncthreads();
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (t + u >= end) break;
            const bool more = t + u + 1 < end;
            if (more) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) next[j] = Packed<Rate>::load(base + (t + u + 1) * bstride + j * Words);
            }
            const uint4 fa = matrix4(&s.a[buf][swizzle(lane & 15, 2 * u + (lane >> 4))]);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint4 v = decode(cur[j]);
                mma_half(fa, make_uint2(v.x, v.y), sub[2 * j]);
                mma_half(fa, make_uint2(v.z, v.w), sub[2 * j + 1]);
                if (more) cur[j] = next[j];
            }
        }
        __syncthreads();
        buf ^= 1;
        if (((t - begin) & 15) == 12 || t + 4 >= end) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc.x[i].x += low(sub[i].x);
                acc.x[i].y += high(sub[i].x);
                acc.x[i].z += low(sub[i].y);
                acc.x[i].w += high(sub[i].y);
                sub[i] = make_uint2(0, 0);
            }
        }
    }
    return acc;
}

} // namespace astra86
