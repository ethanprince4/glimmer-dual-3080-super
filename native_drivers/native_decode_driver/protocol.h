#pragma once
#include <cstddef>
#include <cstdint>
#ifdef __CUDACC__
#define ND_HD __host__ __device__
#else
#define ND_HD
#endif

namespace nd {
constexpr int M = 16, page = 256, max_pos = 131072, max_flush = 256;
// 512 full pages plus an append guard, padded as in Generator._stage_arena.
constexpr int table_width = 528;
enum PlaneKind : int { Global, TargetRing, DraftRing };
enum Stop : int { More, Budget, Eos };
enum Fault : int { Ok, Tree, NonFinite, Sample, Page };

// Packed in an int32 tensor on each device. torch views are bound at capture, not updated on replay.
struct alignas(16) State {
    int pos, start, ring, draft_ring;
    int slot, draft_slot, window, draft_window;
    int shift, draft_shift, accepted, total;
    int limit, done, error, nstop;
    int stops[M], ids[M], parent[M], meta[2*M];
    int positions[M], path[M], tokens[M], physical[M];
    int64_t anchor;
};
static_assert(sizeof(int) == 4 && sizeof(void*) == 8 && sizeof(State) == 164 * 4);
static_assert(offsetof(State, positions) == 96 * 4 && offsetof(State, path) == 112 * 4);
static_assert(offsetof(State, anchor) == 160 * 4);

struct Plane { uint64_t base; int64_t bytes, kind; };
struct Sampling { int mode, filters, k, size; float inv_temp, minp_log, p, inv_filter; };
struct Output {
    int count, rounds, done, pos, window, draft_window;
    int tokens[max_flush], lengths[max_flush];
};

ND_HD inline int logical_row(const int* table, int position) {
    return table[position / page] * page + position % page;
}

ND_HD inline int prepare_ring(int pos, int cap, int& window, int& shift) {
    shift = pos - window + M > cap ? page : 0;
    window += shift;
    return pos - window;
}

ND_HD inline void advance_metadata(State& s, int target_cap, int draft_cap) {
    s.start = s.pos;
    s.ring = prepare_ring(s.pos, target_cap, s.window, s.shift);
    s.draft_ring = prepare_ring(s.pos, draft_cap, s.draft_window, s.draft_shift);
    s.accepted = 0;
}

ND_HD inline bool is_tree(const State& s, int vocab) {
    if (s.ids[0] != s.anchor || s.parent[0] != -1 || s.meta[0] != 1 || s.meta[M] != 0)
        return false;
    for (int i = 0; i < M; ++i) {
        if (s.ids[i] < 0 || s.ids[i] >= vocab) return false;
        if (!i) continue;
        const int p = s.parent[i];
        if (p < 0 || p >= i || s.meta[i] != (s.meta[p] | (1 << i)) ||
            s.meta[M+i] != s.meta[M+p] + 1) return false;
    }
    return true;
}

// The sampled bonus token becomes the *next* anchor; the KV rows are the input nodes,
// not the sampled children. At EOS/flush never append a matched child without its output.
ND_HD inline void accept(State& s, const uint64_t* samples, int vocab) {
    for (int i = 0; i < M; ++i) s.path[i] = 0;  // valid padding for fixed-size index_select
    if (s.error) return;
    int node = 0;
    for (int k = 0; k < M; ++k) {
        const uint64_t tok = samples[node];
        if (tok >= static_cast<uint64_t>(vocab)) { s.error = Sample; s.accepted = 0; return; }
        s.tokens[k] = static_cast<int>(tok);
        s.path[k] = node;
        s.accepted = k + 1;
        s.anchor = static_cast<int64_t>(tok);
        for (int i = 0; i < s.nstop; ++i) if (s.stops[i] == s.anchor) s.done = Eos;
        if (!s.done && s.total + s.accepted >= s.limit) s.done = Budget;
        if (s.done) break;
        int child = node + 1;
        while (child < M && (s.parent[child] != node || s.ids[child] != s.anchor)) ++child;
        if (child == M) break;
        node = child;
    }
    s.total += s.accepted;
    s.pos = s.start + s.accepted;
}

ND_HD inline int compact_row(const State& s, int row, int cap, bool global) {
    return global ? s.physical[row] : s.slot * cap + s.ring + row;
}

// Single owner per 16-byte lane. A source never precedes its destination logically,
// even when physical page numbers run backwards. No concurrent row scatter.
template<class Word>
ND_HD inline void compact_lane(Word* data, int width, int lane, int stride,
                               const State& s, int cap, bool global) {
    for (int k = 1; k < s.accepted; ++k) {
        if (s.path[k] == k) continue;
        const int from = compact_row(s, s.path[k], cap, global);
        const int to = compact_row(s, k, cap, global);
        for (int j = lane; j < width; j += stride)
            data[size_t(to)*width+j] = data[size_t(from)*width+j];
    }
}

// Rows 0..255 each start an independent chain. Copy low destinations first within
// each chain; this implements the upstream linear SWA representation without clone().
template<class Word>
ND_HD inline void shift_lane(Word* data, int width, int cap, int lane, int stride) {
    size_t step = size_t(page) * width;
    for (size_t p = lane; p < step; p += stride)
        for (size_t i = p; i + step < size_t(cap)*width; i += step) data[i] = data[i+step];
}
} // namespace nd
#undef ND_HD
