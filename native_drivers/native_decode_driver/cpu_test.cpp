// Compiles with ordinary C++17: exercises the exact inline functions used by CUDA.
#include "protocol.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>
using namespace nd;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

static State spine(int limit = 100) {
    State s{};
    s.anchor = 100; s.limit = limit;
    for (int i = 0; i < M; ++i) {
        s.ids[i] = i + 100; s.parent[i] = i - 1;
        s.meta[i] = (1 << (i+1))-1; s.meta[M+i] = i;
    }
    return s;
}

static void boundaries() {
    int pages[table_width];
    std::iota(pages, pages+table_width, 0);
    std::swap(pages[0], pages[1]);
    CHECK(logical_row(pages, 255) == 511 && logical_row(pages, 256) == 0);
    CHECK(logical_row(pages, max_pos-1 + 15) == 512*page+14);
    int target = 0, draft = 0;
    for (int pos = 0; pos < max_pos; ++pos) {
        State s{};
        s.pos = pos; s.window = target; s.draft_window = draft;
        advance_metadata(s, 2560, 2816);
        CHECK(s.start == pos && s.ring+M <= 2560 && s.draft_ring+M <= 2816);
        CHECK(s.ring >= std::min(pos,2048) && s.draft_ring >= std::min(pos,2048));
        CHECK(s.window == (pos+15 < 2560 ? 0 : ((pos+15-2560)/page+1)*page));
        CHECK(s.draft_window == (pos+15 < 2816 ? 0 : ((pos+15-2816)/page+1)*page));
        CHECK(s.shift == s.window-target && s.draft_shift == s.draft_window-draft);
        target = s.window; draft = s.draft_window;
    }
    State s = spine();
    CHECK(is_tree(s, 202048));
    s.parent[5] = 5; CHECK(!is_tree(s,202048));
    s = spine(); s.meta[8] ^= 2; CHECK(!is_tree(s,202048));
    s = spine(); s.meta[17] = 0; CHECK(!is_tree(s,202048));
    s = spine(); s.ids[9] = 202048; CHECK(!is_tree(s,202048));
    s = spine(); s.anchor = 101; CHECK(!is_tree(s,202048));
}

static void stops() {
    uint64_t samples[M];
    std::iota(samples, samples+M, 101);
    for (int n = 1; n <= M; ++n) {
        State s = spine(n);
        s.start = max_pos-n;
        accept(s, samples, 202048);
        CHECK(s.done == Budget && s.total == n && s.pos == max_pos);
        CHECK(s.anchor == 100+n && s.path[n-1] == n-1 && s.accepted == n);
        for (int i = n; i < M; ++i) CHECK(s.path[i] == 0);
    }
    State s = spine(); s.nstop = 2; s.stops[0] = 200001; s.stops[1] = 200008;
    samples[0] = 200008;
    accept(s, samples, 202048);
    CHECK(s.done == Eos && s.accepted == 1 && s.tokens[0] == 200008);
    s = spine(); s.nstop = 2; s.stops[0] = 200001; s.stops[1] = 200008;
    s.ids[1] = 200007; samples[0] = 200007; samples[1] = 102; samples[2] = 999;
    accept(s, samples, 202048);
    CHECK(s.done == More && s.accepted == 3 && s.tokens[0] == 200007 && s.tokens[1] == 102 && s.anchor == 999);
    std::iota(samples, samples+M, 101);
    s = spine(17); s.total = 13; s.start = 2000; s.nstop = 2;
    s.stops[0] = 200008; s.stops[1] = 200001; samples[0] = 101; samples[3] = 200001;
    accept(s, samples, 202048);
    CHECK(s.done == Eos && s.total == 17 && s.pos == 2004 && s.anchor == 200001);
    s = spine(); samples[0] = 202048;
    accept(s, samples, 202048);
    CHECK(s.error == Sample && !s.accepted && !s.total);
    s = spine(); s.error = NonFinite; accept(s, samples, 202048);
    CHECK(s.error == NonFinite && !s.accepted);
}

static void moves() {
    // Adversarial branch: a destination is an earlier source, and pages run backwards.
    std::mt19937 gen(0x3080);
    for (int trial = 0; trial < 2048; ++trial) {
        int table[2] = {1,0};
        State s = spine(); s.start = 241 + trial % 15; s.slot = 1; s.ring = 14;
        std::array<int,M> expected{};
        uint64_t samples[M]{};
        for (int i = 0; i < M; ++i) {
            s.physical[i] = logical_row(table, s.start+i);
            if (i) {
                const int p = trial == 0 ? (i==1 || i==2 ? 0 : i-1) : int(gen()%i);
                s.parent[i] = p;
                s.meta[i] = s.meta[p] | (1<<i); s.meta[M+i] = 1+s.meta[M+p];
            }
        }
        CHECK(is_tree(s,202048));
        int leaf = trial == 0 ? M-1 : int(gen()%M), n = 0;
        for (int i = leaf; i >= 0; i = s.parent[i]) expected[n++] = i;
        std::reverse(expected.begin(), expected.begin()+n);
        for (int i = 1; i < n; ++i) samples[expected[i-1]] = s.ids[expected[i]];
        samples[leaf] = 999;
        accept(s,samples,202048);
        CHECK(s.accepted == n && s.pos == s.start+n && s.anchor == 999);
        constexpr int width = 7, cap = 256;
        for (bool global : {false, true}) {
            std::vector<int> v(512*width);
            std::iota(v.begin(),v.end(),1);
            auto ref = v;
            auto row = [&](int k) { const int pos = s.start+k;
                return global ? (1-pos/256)*256+pos%256 : cap+s.ring+k; };
            for (int i = 0; i < n; ++i) {
                CHECK(s.path[i] == expected[i]);
                std::copy_n(v.begin()+row(expected[i])*width,width,ref.begin()+row(i)*width);
            }
            for (int lane = 2; lane >= 0; --lane) compact_lane(v.data(),width,lane,3,s,cap,global);
            CHECK(v == ref);
        }
    }
    constexpr int cap = 2560, width = 13;
    std::vector<int> v(cap*width);
    std::iota(v.begin(),v.end(),0);
    for (int lane = 0; lane < 1024; ++lane) shift_lane(v.data(),width,cap,lane,1024);
    for (int i = 0; i < cap*width; ++i)
        CHECK(v[i] == (i < (cap-page)*width ? i+page*width : i));
}

int main() {
    boundaries(); stops(); moves();
    std::puts("CPU PASS: 131072 positions, 2048 branch/alias trees, both caches, shift, EOS, flush and rejection");
}
