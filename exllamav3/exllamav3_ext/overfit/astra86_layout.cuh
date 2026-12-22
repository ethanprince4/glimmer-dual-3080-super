#pragma once
#include <cstdint>
#if defined(__CUDACC__)
#define ASTRA_HD __host__ __device__ __forceinline__
#else
#define ASTRA_HD inline
#endif

namespace astra86 {

// Shared with CPU verifiers. A trellis is a circular MSB-first stream of uint32s.
// Rate is twice bpw: 7 means alternating 3,4 starting with 3.
struct Windows { uint32_t x[8]; };

ASTRA_HD uint32_t funnel(uint32_t lo, uint32_t hi, unsigned n) {
#ifdef __CUDA_ARCH__
    return __funnelshift_r(lo, hi, n);
#else
    return n == 0 ? lo : (lo >> n) | (hi << (32 - n));
#endif
}

template<int Rate, class Fetch>
ASTRA_HD Windows extract8(int lane, Fetch fetch) {
    static_assert(Rate == 7 || Rate == 8 || Rate == 10 || Rate == 12, "Unsupported trellis rate");
    constexpr int words = 4 * Rate;
    const unsigned end = (lane + 1) * words;
    const int last = int((end - 1) >> 5);
    const int prev = last ? last - 1 : words - 1;
    const unsigned sh = (0u - end) & 31u;
    const uint32_t b = fetch(last), a = fetch(prev);
    const uint32_t lo = funnel(b, a, sh);
    uint32_t hi = a;
    if constexpr (Rate != 8) {
        const uint32_t z = fetch(prev ? prev - 1 : words - 1);
        hi = funnel(a, z, sh);
    }
    if constexpr (Rate == 7) {
        const uint32_t m = funnel(lo, hi, 14);
        return {{(m >> 11) & 65535, (m >> 7) & 65535, (m >> 4) & 65535, m & 65535,
                 (lo >> 11) & 65535, (lo >> 7) & 65535, (lo >> 4) & 65535, lo & 65535}};
    } else if constexpr (Rate == 12) {
        const uint32_t m = funnel(lo, hi, 18);
        return {{(hi >> 10) & 65535, (hi >> 4) & 65535, (m >> 12) & 65535, (m >> 6) & 65535,
                 m & 65535, (lo >> 12) & 65535, (lo >> 6) & 65535, lo & 65535}};
    } else {
        constexpr int k = Rate / 2;
        const uint32_t m = funnel(lo, hi, 4 * k);
        return {{(m >> (3 * k)) & 65535, (m >> (2 * k)) & 65535, (m >> k) & 65535, m & 65535,
                 (lo >> (3 * k)) & 65535, (lo >> (2 * k)) & 65535, (lo >> k) & 65535, lo & 65535}};
    }
}

ASTRA_HD int swizzle(int row, int vec) { return row * 8 + (vec ^ (row & 7)); }
ASTRA_HD int swizzle16(int row, int vec) { return row * 16 + (vec ^ (row & 7)); }
ASTRA_HD int split_begin(int tiles, int s, int splits) { return tiles * s / splits; }

struct Span { int first, end; };
ASTRA_HD Span tree_span(int prior, int split, int splits, bool q4) {
    int start = q4 || prior < 2047 ? 0 : prior - 2047;
    int end = prior + 16, tiles = (end - start + 15) / 16;
    int a = start + 16 * split_begin(tiles, split, splits);
    int b = start + 16 * split_begin(tiles, split + 1, splits);
    return {a, b < end ? b : end};
}

ASTRA_HD int q4_nibble(uint32_t word, int col) { return int((word >> ((col & 7) * 4)) & 15u); }

ASTRA_HD int physical(int pos, const int32_t* pages, int n) {
    return pages ? pages[pos >> 8] * 256 + (pos & 255) : pos % (n * 256);
}

ASTRA_HD bool allowed(int pos, int prior, int qi, int window_left, const int32_t* meta) {
    const int d = meta ? meta[16 + qi] : qi;
    if (window_left >= 0 && pos < prior + d - window_left) return false;
    if (pos < prior) return true;
    const unsigned j = unsigned(pos - prior);
    return j < 16 && (meta ? ((uint32_t(meta[qi]) >> j) & 1u) != 0 : j <= unsigned(qi));
}

ASTRA_HD int tie_order(int id, bool selector, bool fp16) {
    if (!selector) return id;
    const int vec = fp16 ? 8 : 4;
    return (id & ~4095) + ((id / vec) & 255) * 16 + ((id & 4095) / (256 * vec)) * vec + id % vec;
}

ASTRA_HD int tuned_splits(bool q4, int pages, int cap) {
    // 8 CTAs/split, 4 warps/CTA, 64 query rows/CTA. 34 splits -> exact 4 SM waves on 68-SM RTX 3080.
    const int bound = q4 ? pages * 256 : 2063;
    const int wanted = !q4 ? 17 : (bound <= 4096 ? 17 : (bound <= 32768 ? 34 : 68));
    int n = (bound + 63) / 64;
    if (n > wanted) n = wanted;
    if (n < 1) n = 1;
    return n < cap ? n : cap;
}

} // namespace astra86
#undef ASTRA_HD
