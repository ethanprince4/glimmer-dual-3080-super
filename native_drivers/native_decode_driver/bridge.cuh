#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <cstring>
#include "kernels.cuh"

namespace nd {
inline void check(cudaError_t rc, const char* api) {
    if (rc == cudaSuccess) return;
    char msg[512];
    std::snprintf(msg, sizeof(msg), "%s: %s (%d)", api, cudaGetErrorString(rc), int(rc));
    throw std::runtime_error(msg);
}
#define GPU(expr) ::nd::check((expr), #expr)
inline void require(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(message);
}
struct RestoreDevice {
    int old;
    RestoreDevice() { GPU(cudaGetDevice(&old)); }
    ~RestoreDevice() { (void)cudaSetDevice(old); }
};
inline void device(int d) { GPU(cudaSetDevice(d)); }

// All fields borrowed for the life of the engine. The Python owner retains tensors,
// streams, model, per-graph private pools and raw graph executables until close().
struct Binding {
    cudaStream_t stream[2];
    State* state[2];
    int* pages[2];
    int* target_bt[2];
    int* tree[2];
    Plane* planes[2];
    float* input[2];  // A: target embeddings, C: drafter embeddings
    int* draft_bt;
    void* taps[3];    // destination tensors on device 1
    void* split;
    void* weight;
    int counts[2];
    int target_cap, draft_cap, target_slots, draft_slots;
    int hidden, vocab, mask, dtype, pinned, kick;
    float draft_scale;
    Sampling sampler;
};
static_assert(sizeof(Binding) == 248 && sizeof(Output) == 2072, "x64 ctypes ABI mismatch");

struct alignas(16) Transit {
    State proposal, resolved;
    uint32_t seeds[max_flush+M];
};

// Unlike async_p2p_bridge.cu's process-global mutable slot map there is exactly one
// owner and one in-flight round. The copy streams participate in graph capture.
struct Bridge {
    Binding b;
    CacheView cache[2]{};
    void* weight[2]{};
    Scratch* scratch{};
    Transit* host{};
    void* bounce[4]{}; // 3 fp16 taps plus an unmodified fp32 residual
    size_t tap_bytes{};
    cudaStream_t tx{}, rx{}, commit0{};
    cudaEvent_t proposal{}, tap_ready[3]{}, transferred[4]{}, tx_idle{};
    cudaEvent_t rx_start{}, rx_idle{}, path_ready{}, commit_done{};
    bool registered = false, capturing = false;
    explicit Bridge(const Binding& spec) : b(spec) {}
    Bridge(const Bridge&) = delete;
    Bridge& operator=(const Bridge&) = delete;

    static void stream(cudaStream_t& s) {
        int low, high;
        GPU(cudaDeviceGetStreamPriorityRange(&low, &high));
        GPU(cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, high));
    }
    static void event(cudaEvent_t& e) { GPU(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); }
    void record(cudaEvent_t e, cudaStream_t s) const {
        GPU(cudaEventRecordWithFlags(e, s, capturing ? cudaEventRecordExternal : cudaEventRecordDefault));
    }
    void wait(cudaStream_t s, cudaEvent_t e) const {
        GPU(cudaStreamWaitEvent(s, e, capturing ? cudaEventWaitExternal : cudaEventWaitDefault));
    }
    void init() {
        require(b.hidden == 6656 && b.vocab > 0 && b.mask >= 0 && b.mask < b.vocab &&
                b.dtype >= 0 && b.dtype <= 2 && b.sampler.size > 0 && b.sampler.size <= b.vocab &&
                b.sampler.mode >= 0 && b.sampler.mode <= 3, "unsupported model or sampler");
        require(b.target_cap >= 2*page && b.draft_cap >= 2*page &&
                b.target_cap%page == 0 && b.draft_cap%page == 0 && b.weight, "bad binding");
        tap_bytes = size_t(M) * b.hidden * 2;
        device(0);
        GPU(cudaHostAlloc(&host, sizeof(Transit), cudaHostAllocPortable));
        for (int i = 0; i < 4; ++i)
            GPU(cudaHostAlloc(&bounce[i], (i == 3 ? 2 : 1)*tap_bytes, cudaHostAllocPortable));
        if (!b.pinned) {
            size_t bytes = size_t(b.vocab)*b.hidden*(b.dtype == 2 ? 4 : 2);
            GPU(cudaHostRegister(b.weight, bytes, cudaHostRegisterMapped | cudaHostRegisterPortable));
            registered = true;
        }
        stream(tx); stream(commit0); event(tx_idle); event(commit_done);
        for (auto& e : tap_ready) event(e);
        for (auto& e : transferred) event(e);
        for (int d = 0; d < 2; ++d) {
            device(d);
            require(b.stream[d] && b.state[d] && b.planes[d] && b.counts[d] > 0, "missing device storage");
            GPU(cudaHostGetDevicePointer(&weight[d], b.weight, 0));
            cache[d] = {b.planes[d], b.counts[d], b.target_cap, b.draft_cap, b.pages[d],
                        b.target_bt[d], d == 1 ? b.draft_bt : nullptr};
        }
        stream(rx); event(proposal); event(rx_start); event(rx_idle); event(path_ready);
        GPU(cudaMalloc(&scratch, sizeof(Scratch)));
    }

    // On success, B joins every stream. On an error never release a live buffer
    // until the relevant streams have been drained. Destructors must not throw.
    ~Bridge() {
        int old = 0;
        (void)cudaGetDevice(&old);
        for (int d = 0; d < 2; ++d) {
            (void)cudaSetDevice(d);
            if (b.stream[d]) (void)cudaStreamSynchronize(b.stream[d]);
        }
        if (rx) { (void)cudaStreamSynchronize(rx); (void)cudaStreamDestroy(rx); }
        if (scratch) (void)cudaFree(scratch);
        for (auto e : {proposal, rx_start, rx_idle, path_ready}) if (e) (void)cudaEventDestroy(e);
        (void)cudaSetDevice(0);
        for (auto s : {tx, commit0}) if (s) { (void)cudaStreamSynchronize(s); (void)cudaStreamDestroy(s); }
        for (auto e : tap_ready) if (e) (void)cudaEventDestroy(e);
        for (auto e : transferred) if (e) (void)cudaEventDestroy(e);
        if (tx_idle) (void)cudaEventDestroy(tx_idle);
        if (commit_done) (void)cudaEventDestroy(commit_done);
        for (auto p : bounce) if (p) (void)cudaFreeHost(p);
        if (host) (void)cudaFreeHost(host);
        if (registered) (void)cudaHostUnregister(b.weight);
        (void)cudaSetDevice(old);
    }

    void gather(int d) {
        const dim3 grid((b.hidden+255)/256, d ? 2 : M);
        const float scale = d ? b.draft_scale : 1.f;
#define GATHER(T) embed<T><<<grid,256,0,b.stream[d]>>>(b.state[d], static_cast<const T*>(weight[d]), \
                           b.input[d], b.hidden, d == 1, b.mask, scale)
        if (b.dtype == 0) { GATHER(half); }
        else if (b.dtype == 1) { GATHER(__nv_bfloat16); }
        else { GATHER(float); }
#undef GATHER
        GPU(cudaPeekAtLastError());
    }
    void draft_begin() {
        auto s = b.stream[1];
        update_step_metadata_kernel<<<1,64,0,s>>>(b.state[1], cache[1]);
        slide<<<dim3(b.counts[1],4),256,0,s>>>(b.state[1], cache[1]);
        gather(1);
    }
    void publish(const int64_t* ids, const int* parents, const int* meta) {
        auto s = b.stream[1];
        finish_tree<<<1,2*M,0,s>>>(b.state[1], ids, parents, meta, b.vocab);
        GPU(cudaPeekAtLastError());
        GPU(cudaMemcpyAsync(&host->proposal, b.state[1], sizeof(State), cudaMemcpyDeviceToHost, s));
        record(proposal, s);
    }
    void first_begin() {
        auto s = b.stream[0];
        wait(s, proposal);
        GPU(cudaMemcpyAsync(b.state[0], &host->proposal, sizeof(State), cudaMemcpyHostToDevice, s));
        bind_target<<<1,64,0,s>>>(b.state[0], b.tree[0], b.target_bt[0], b.target_cap);
        slide<<<dim3(b.counts[0],4),256,0,s>>>(b.state[0], cache[0]);
        gather(0);
    }
    // Called immediately at layers 1, 13 and 25, not after A.replay().
    void send_tap(int i, const void* tensor) {
        require(i >= 0 && i < 3 && tensor, "invalid tap slot");
        GPU(cudaEventRecord(tap_ready[i], b.stream[0]));
        GPU(cudaStreamWaitEvent(tx, tap_ready[i], 0));
        GPU(cudaMemcpyAsync(bounce[i], tensor, tap_bytes, cudaMemcpyDeviceToHost, tx));
        record(transferred[i], tx);
        if (i == 2) GPU(cudaEventRecord(tx_idle, tx));
    }
    void send_split(const void* tensor) {
        auto s = b.stream[0];
        GPU(cudaMemcpyAsync(bounce[3], tensor, 2*tap_bytes, cudaMemcpyDeviceToHost, s));
        record(transferred[3], s);
        GPU(cudaStreamWaitEvent(s, tx_idle, 0));
        causal_reset<<<1,M,0,s>>>(b.tree[0]);
        GPU(cudaPeekAtLastError());
    }
    void second_begin() {
        auto s = b.stream[1];
        GPU(cudaEventRecord(rx_start, s));
        GPU(cudaStreamWaitEvent(rx, rx_start, 0));
        for (int i = 0; i < 3; ++i) {
            wait(rx, transferred[i]);
            GPU(cudaMemcpyAsync(b.taps[i], bounce[i], tap_bytes, cudaMemcpyHostToDevice, rx));
        }
        GPU(cudaEventRecord(rx_idle, rx));
        bind_target<<<1,64,0,s>>>(b.state[1], b.tree[1], nullptr, 0);
        GPU(cudaPeekAtLastError());
        wait(s, transferred[3]);
        GPU(cudaMemcpyAsync(b.split, bounce[3], 2*tap_bytes, cudaMemcpyHostToDevice, s));
    }
    void verify(const void* logits, int dim, int fp32) {
        require(dim >= b.sampler.size, "head narrower than sampler vocabulary");
        auto s = b.stream[1];
        causal_reset<<<1,M,0,s>>>(b.tree[1]);
        if (fp32) GPU(sample16(s, b.state[1], static_cast<const float*>(logits), dim, scratch, b.sampler));
        else GPU(sample16(s, b.state[1], static_cast<const half*>(logits), dim, scratch, b.sampler));
        // One B-internal fork, *not* a backwards event wait from A on an unlaunched B.
        GPU(cudaMemcpyAsync(&host->resolved, b.state[1], sizeof(State), cudaMemcpyDeviceToHost, s));
        GPU(cudaEventRecord(path_ready, s));
        device(0);
        GPU(cudaStreamWaitEvent(commit0, path_ready, 0));
        GPU(cudaMemcpyAsync(b.state[0], &host->resolved, sizeof(State), cudaMemcpyHostToDevice, commit0));
        compact<<<b.counts[0],128,0,commit0>>>(b.state[0], cache[0]);
        GPU(cudaPeekAtLastError());
        GPU(cudaEventRecord(commit_done, commit0));
        device(1);
        compact<<<b.counts[1],128,0,s>>>(b.state[1], cache[1]);
        GPU(cudaPeekAtLastError());
        GPU(cudaStreamWaitEvent(s, rx_idle, 0));
    }
    void append(const int4* k, const int4* v, int4* ks, int4* vs, int width) {
        require(width > 0 && width % 16 == 0, "unaligned draft row");
        append_rows<<<M,128,0,b.stream[1]>>>(b.state[1], b.draft_cap, width/16, k, v, ks, vs);
        GPU(cudaPeekAtLastError());
    }
    void second_end() { GPU(cudaStreamWaitEvent(b.stream[1], commit_done, 0)); }
};
} // namespace nd
