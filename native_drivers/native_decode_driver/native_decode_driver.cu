// Standalone Windows x64 CUDA DLL. No ATen, Python, or per-round allocations.
#include "bridge.cuh"
#include <atomic>

namespace nd {
thread_local char error_message[1024];
// BC tree masks and DFlash top-k scratch are process-global in v1.7.5.
std::atomic_flag lease = ATOMIC_FLAG_INIT;
struct Driver : Bridge {
    cudaGraphExec_t graphs[3]{};   // borrowed in C,A,B order
    bool poisoned = false;
    explicit Driver(const Binding& spec) : Bridge(spec) {}

    void prime(const int* args, const uint32_t* draws) {
        require(args && draws && !poisoned, "invalid input or previously failed driver");
        State& s = host->resolved;
        s = {};
        s.pos = args[0]; s.window = args[1]; s.draft_window = args[2];
        s.slot = args[3]; s.draft_slot = args[4]; s.anchor = args[5];
        s.limit = args[6]; s.nstop = args[7];
        require(s.pos >= 0 && s.pos < max_pos && s.limit > 0 && s.limit <= max_flush &&
                s.limit <= max_pos-s.pos && s.nstop >= 0 && s.nstop <= M &&
                s.anchor >= 0 && s.anchor < b.vocab, "invalid position, anchor or flush budget");
        require(s.slot >= 0 && s.slot < b.target_slots && s.draft_slot >= 0 && s.draft_slot < b.draft_slots &&
                s.window >= 0 && s.window <= s.pos && s.pos-s.window <= b.target_cap &&
                s.draft_window >= 0 && s.draft_window <= s.pos && s.pos-s.draft_window <= b.draft_cap,
                "invalid SWA slot or history");
        std::memcpy(s.stops, args+8, s.nstop*sizeof(int));
        const size_t bytes = (s.limit+M)*sizeof(uint32_t);
        std::memcpy(host->seeds, draws, bytes);
        device(1);
        GPU(cudaMemcpyAsync(b.state[1], &s, sizeof(State), cudaMemcpyHostToDevice, b.stream[1]));
        GPU(cudaMemcpyAsync(scratch->seeds, host->seeds, bytes, cudaMemcpyHostToDevice, b.stream[1]));
    }
    void bind(cudaGraphExec_t c, cudaGraphExec_t a, cudaGraphExec_t v) {
        require(c && a && v && !graphs[0], "invalid or already-bound graph executable");
        graphs[0] = c; graphs[1] = a; graphs[2] = v;
        capturing = false;
        device(0); GPU(cudaGraphUpload(a, b.stream[0]));
        device(1); GPU(cudaGraphUpload(c, b.stream[1])); GPU(cudaGraphUpload(v, b.stream[1]));
    }
    void kick(cudaEvent_t e) const {
        if (!b.kick) return;
        // A diagnostic, not a CUDA flush API. Never query a null or unrecorded event.
        const auto rc = cudaEventQuery(e);
        if (rc != cudaErrorNotReady) check(rc, "event query");
    }
    void run(const int* args, const uint32_t* draws, Output& out) {
        require(graphs[0] && graphs[1] && graphs[2] && !capturing, "capture incomplete");
        prime(args, draws);
        poisoned = true;  // partial replay cannot be rolled back safely
        out = {};
        const int limit = args[6];
        while (out.count < limit) {
            // C precedes both consumers; A must be submitted before B to bind the
            // current event generation. B's GPU0 compaction is a joined substream.
            GPU(cudaGraphLaunch(graphs[0], b.stream[1]));
            kick(proposal);
            device(0);
            GPU(cudaGraphLaunch(graphs[1], b.stream[0]));
            kick(transferred[3]);
            device(1);
            GPU(cudaGraphLaunch(graphs[2], b.stream[1]));
            GPU(cudaStreamSynchronize(b.stream[1]));
            const State& s = host->resolved;
            if (s.error == Tree) throw std::runtime_error("malformed selector tree");
            if (s.error == NonFinite) throw std::runtime_error("non-finite target logits");
            require(!s.error && s.accepted > 0 && s.accepted <= M && s.total == out.count+s.accepted &&
                    s.total <= limit && s.pos == args[0]+s.total, "invalid or stale verification packet");
            std::memcpy(out.tokens+out.count, s.tokens, s.accepted*sizeof(int));
            out.lengths[out.rounds++] = s.accepted;
            out.count = s.total; out.done = s.done; out.pos = s.pos;
            out.window = s.window; out.draft_window = s.draft_window;
            if (s.done != More) break;
        }
        poisoned = false;
    }
};

template<class F> int attempt(F&& body) noexcept {
    try {
        RestoreDevice restore;
        body();
        return 0;
    } catch (const std::exception& e) {
        std::snprintf(error_message, sizeof(error_message), "%s", e.what());
        return -1;
    }
}
} // namespace nd

using namespace nd;
#ifdef _WIN32
#define ND_API extern "C" __declspec(dllexport)
#else
#define ND_API extern "C" __attribute__((visibility("default")))
#endif
ND_API const char* nd_error() noexcept { return error_message; }
ND_API int nd_create(const Binding* binding, int size, int out_size, Driver** out) noexcept {
    return attempt([&] {
        require(binding && out && size == sizeof(Binding) && out_size == sizeof(Output), "ABI mismatch");
        require(!lease.test_and_set(), "Tree-16 graph engine already leased in this process");
        try {
            auto engine = std::make_unique<Driver>(*binding);
            engine->init();
            *out = engine.release();
        } catch (...) { lease.clear(); throw; }
    });
}
ND_API void nd_destroy(Driver* d) noexcept { if (d) { delete d; lease.clear(); } }
ND_API int nd_prime(Driver* d, const int* args, const uint32_t* draws) noexcept {
    return attempt([&] { d->prime(args, draws); });
}
ND_API int nd_capture(Driver* d) noexcept { return attempt([&] { d->capturing = true; }); }
ND_API int nd_bind(Driver* d, cudaGraphExec_t c, cudaGraphExec_t a, cudaGraphExec_t v) noexcept {
    return attempt([&] { d->bind(c, a, v); });
}
ND_API int nd_draft(Driver* d) noexcept { return attempt([&] { d->draft_begin(); }); }
ND_API int nd_publish(Driver* d, const int64_t* ids, const int* parents, const int* meta) noexcept {
    return attempt([&] { d->publish(ids, parents, meta); });
}
ND_API int nd_first(Driver* d) noexcept { return attempt([&] { d->first_begin(); }); }
ND_API int nd_tap(Driver* d, int i, const void* p) noexcept { return attempt([&] { d->send_tap(i,p); }); }
ND_API int nd_split(Driver* d, const void* p) noexcept { return attempt([&] { d->send_split(p); }); }
ND_API int nd_second(Driver* d) noexcept { return attempt([&] { d->second_begin(); }); }
ND_API int nd_verify(Driver* d, const void* logits, int dim, int fp32) noexcept {
    return attempt([&] { d->verify(logits,dim,fp32); });
}
ND_API int nd_append(Driver* d, const int4* k, const int4* v, int4* ks, int4* vs, int bytes) noexcept {
    return attempt([&] { d->append(k,v,ks,vs,bytes); });
}
ND_API int nd_end(Driver* d) noexcept { return attempt([&] { d->second_end(); }); }
ND_API int nd_run(Driver* d, const int* args, const uint32_t* draws, Output* out) noexcept {
    return attempt([&] { d->run(args,draws,*out); });
}
