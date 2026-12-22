#pragma once
// Self-contained sm_86 K=4 triple-buffered QKVG + linear pipeline geometry.
// Lives exclusively in namespace astra86::pipe so it stacks with zero ODR/header
// collision alongside Stage-3's overfit/astra86*.cuh OR standalone on stock ExLlamaV3.
#include <cstdint>

#ifdef __CUDACC__
#define PIPE_HD __host__ __device__ __forceinline__
#else
#define PIPE_HD inline
#endif

namespace astra86::pipe {

constexpr int H = 6656, F = 19968, Rows = 16, HD = 128;
constexpr int Slices = 34, Heads = 68, Teams = 4, Warps = 8, Chunk = 4, Chunks = 13;
constexpr int Splits = 8, SplitK = 52, RowPitch = 136;
static_assert(H == 52 * 128 && F == 3 * H);
static_assert(Splits * SplitK * 16 == H && Chunk * Chunks == SplitK && Teams * 2 == Splits);

// The fork slices each output into 256-column strips, Q,K,V,G in that order. The
// table entries already include the strip's byte offset. Never add it twice.
enum Source : int { Q = 0, K = 1, V = 2, G = 3 };

PIPE_HD Source source(int h) { return h < 32 ? Q : (h < 34 ? K : (h < 36 ? V : G)); }
PIPE_HD int width(int h) { return h < 32 || h >= 36 ? 4096 : 256; }
PIPE_HD int head_in_source(int h) { return h < 32 ? h : (h >= 36 ? h - 36 : h % 2); }
PIPE_HD int first_k16(int team) { return team * 2 * SplitK; }
PIPE_HD int word(int h, int warp, int lane, int k16) {
    return (k16 * (width(h) / 16) + (h % 2) * 8 + warp) * 32 + lane;
}
PIPE_HD int col(int warp, int frag, int lane) { return warp * 16 + frag * 8 + 2 * (lane % 4); }
PIPE_HD int producer(int chunk) { return (chunk & 1) * 128; }
PIPE_HD int swizzle(int row, int vec) { return row * 8 + (vec ^ (row & 7)); }
PIPE_HD int physical(int pos, const int32_t* pages, int n) {
    return pages ? pages[pos >> 8] * 256 + (pos & 255) : pos % (n * 256);
}
PIPE_HD int data_row(int seq, int token, const int32_t* pages, int page_count) {
    int i = seq + token;
    if (i < 0 || (pages && (i >> 8) >= page_count)) return -1;
    return physical(i, pages, page_count);
}
PIPE_HD int rope_row(int token, int base, const int32_t* positions, const int32_t* ids) {
    return positions ? positions[0] + token : (ids ? ids[token] : base + token);
}
// A true ring must retain the 2,047-prefix union until all 16 queries consume it.
PIPE_HD bool valid_ring(int pages) { return pages >= 9; }

} // namespace astra86::pipe
#undef PIPE_HD
