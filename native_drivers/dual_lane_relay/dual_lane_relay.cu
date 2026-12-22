// Stage-5 Dual-Lane Relay CUDA implementation (sm_86 Windows x64 DLL).
// Builds directly on Track 1 `dual_lane.cu/.cuh` + Track 4 `DESIGN.md` §2.3:
//   - 2 alternating lanes (Cohort A = slots 0..3, Cohort B = slots 4..7)
//   - 2,129,920 B portable pinned host staging (`cudaHostAllocPortable`), ZERO P2P
//   - Dedicated high-priority non-blocking D2H stream on src_dev (GPU 0)
//   - Strict ChannelFSM event/epoch ordering: never waits on an unrecorded event
//   - Explicit drain before reset/close: never frees pinned memory under live DMA

#define DLR_BUILD_DLL 1
#include "dual_lane_relay.h"
#include "dual_lane_state.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <new>

namespace {

thread_local char g_last_error[512] = "";

void clear_error() noexcept {
    g_last_error[0] = '\0';
}

void set_error(const char* msg) noexcept {
    if (!msg) {
        g_last_error[0] = '\0';
        return;
    }
    std::snprintf(g_last_error, sizeof(g_last_error), "%s", msg);
}

void set_cuda_error(const char* op, cudaError_t err) noexcept {
    std::snprintf(
        g_last_error,
        sizeof(g_last_error),
        "%s failed: %s (cudaError=%d)",
        op ? op : "cuda",
        cudaGetErrorString(err),
        static_cast<int>(err)
    );
}

struct RestoreDevice {
    int  saved = -1;
    bool valid = false;

    RestoreDevice() noexcept {
        if (cudaGetDevice(&saved) == cudaSuccess) {
            valid = true;
        }
    }
    ~RestoreDevice() noexcept {
        if (valid && saved >= 0) {
            (void)cudaSetDevice(saved);
        }
    }
    RestoreDevice(const RestoreDevice&) = delete;
    RestoreDevice& operator=(const RestoreDevice&) = delete;
};

struct RelayChannel {
    dlr::ChannelFSM fsm{};
    void*           host    = nullptr;
    cudaEvent_t     ready   = nullptr; // owned by src_dev
    cudaEvent_t     copied  = nullptr; // owned by src_dev
    cudaEvent_t     arrived = nullptr; // owned by dst_dev

    cudaError_t init(int src_dev, int dst_dev, uint64_t cap_bytes) noexcept {
        if (fsm.state != dlr::STATE_EMPTY || cap_bytes == 0 || src_dev == dst_dev) {
            return cudaErrorInvalidValue;
        }
        cudaError_t e = cudaSetDevice(src_dev);
        if (e == cudaSuccess) e = cudaHostAlloc(&host, static_cast<size_t>(cap_bytes), cudaHostAllocPortable);
        if (e == cudaSuccess) e = cudaEventCreateWithFlags(&ready, cudaEventDisableTiming);
        if (e == cudaSuccess) e = cudaEventCreateWithFlags(&copied, cudaEventDisableTiming);
        if (e == cudaSuccess) e = cudaSetDevice(dst_dev);
        if (e == cudaSuccess) e = cudaEventCreateWithFlags(&arrived, cudaEventDisableTiming);
        if (e != cudaSuccess) {
            (void)close_unlocked();
            return e;
        }
        (void)fsm.init(cap_bytes);
        return cudaSuccess;
    }

    cudaError_t close_unlocked() noexcept {
        cudaError_t first = cudaSuccess;
        auto note = [&](cudaError_t e) {
            if (first == cudaSuccess && e != cudaSuccess) first = e;
        };
        if (ready)   note(cudaEventDestroy(ready));
        if (copied)  note(cudaEventDestroy(copied));
        if (arrived) note(cudaEventDestroy(arrived));
        if (host)    note(cudaFreeHost(host));
        ready   = nullptr;
        copied  = nullptr;
        arrived = nullptr;
        host    = nullptr;
        fsm.close();
        return first;
    }
};

} // namespace

struct DlrBank {
    int          src_dev          = 0;
    int          dst_dev          = 1;
    uint64_t     total_pinned     = 0;
    cudaStream_t copy_d2h         = nullptr;
    RelayChannel slots[dlr::TOTAL_SLOTS];
};

// =========================================================================
// Pure-CPU ABI introspection (ZERO CUDA runtime calls!)
// =========================================================================

extern "C" {

DLR_API uint32_t dlr_abi_version(void) {
    return dlr::ABI_VERSION;
}

DLR_API int32_t dlr_slot_index(int32_t lane, int32_t kind) {
    return dlr::slot_index(lane, kind);
}

DLR_API uint64_t dlr_default_tap_bytes(void) {
    return dlr::DEFAULT_TAP_BYTES;
}

DLR_API uint64_t dlr_default_boundary_bytes(void) {
    return dlr::DEFAULT_BOUNDARY_BYTES;
}

DLR_API uint64_t dlr_default_lane_bytes(void) {
    return dlr::DEFAULT_LANE_BYTES;
}

DLR_API uint64_t dlr_default_total_bytes(void) {
    return dlr::DEFAULT_TOTAL_BYTES;
}

DLR_API const char* dlr_last_error(void) {
    return g_last_error;
}

DLR_API int32_t dlr_channel_state(const DlrBank* bank, int32_t lane, int32_t kind) {
    int32_t idx = dlr::slot_index(lane, kind);
    if (!bank || idx < 0) return dlr::STATE_EMPTY;
    return static_cast<int32_t>(bank->slots[idx].fsm.state);
}

DLR_API uint64_t dlr_channel_epoch(const DlrBank* bank, int32_t lane, int32_t kind) {
    int32_t idx = dlr::slot_index(lane, kind);
    if (!bank || idx < 0) return 0ULL;
    return bank->slots[idx].fsm.next_epoch;
}

DLR_API uint64_t dlr_total_pinned_bytes(const DlrBank* bank) {
    return bank ? bank->total_pinned : 0ULL;
}

DLR_API void* dlr_copy_stream(const DlrBank* bank) {
    return bank ? static_cast<void*>(bank->copy_d2h) : nullptr;
}

// =========================================================================
// CUDA Relay Lifecycle & Operations
// =========================================================================

DLR_API int32_t dlr_create(
    int32_t   src_dev,
    int32_t   dst_dev,
    uint64_t  tap_bytes,
    uint64_t  boundary_bytes,
    DlrBank** out_bank
) {
    clear_error();
    if (!out_bank || src_dev < 0 || dst_dev < 0 || src_dev == dst_dev) {
        set_error("dlr_create: invalid devices or NULL out_bank");
        return dlr::STATUS_ERR_INVALID;
    }
    *out_bank = nullptr;

    uint64_t tb = (tap_bytes == 0) ? dlr::DEFAULT_TAP_BYTES : tap_bytes;
    uint64_t bb = (boundary_bytes == 0) ? dlr::DEFAULT_BOUNDARY_BYTES : boundary_bytes;

    RestoreDevice guard;
    if (!guard.valid) {
        set_error("dlr_create: cudaGetDevice failed (no CUDA context/device)");
        return dlr::STATUS_ERR_CUDA;
    }

    int ndev = 0;
    cudaError_t e = cudaGetDeviceCount(&ndev);
    if (e != cudaSuccess) {
        set_cuda_error("dlr_create/cudaGetDeviceCount", e);
        return dlr::STATUS_ERR_CUDA;
    }
    if (src_dev >= ndev || dst_dev >= ndev) {
        set_error("dlr_create: device index exceeds cudaGetDeviceCount");
        return dlr::STATUS_ERR_INVALID;
    }

    DlrBank* bank = new (std::nothrow) DlrBank();
    if (!bank) {
        set_error("dlr_create: host allocation failed");
        return dlr::STATUS_ERR_INVALID;
    }
    bank->src_dev = src_dev;
    bank->dst_dev = dst_dev;

    // Dedicated high-priority non-blocking D2H copy stream on GPU 0 (src_dev).
    e = cudaSetDevice(src_dev);
    if (e == cudaSuccess) {
        int lo = 0, hi = 0;
        (void)cudaDeviceGetStreamPriorityRange(&lo, &hi);
        e = cudaStreamCreateWithPriority(&bank->copy_d2h, cudaStreamNonBlocking, hi);
    }
    if (e != cudaSuccess) {
        set_cuda_error("dlr_create/copy_d2h", e);
        delete bank;
        return dlr::STATUS_ERR_CUDA;
    }

    uint64_t total = 0;
    for (int32_t lane = 0; lane < dlr::NUM_LANES; ++lane) {
        for (int32_t kind = 0; kind < dlr::KINDS_PER_LANE; ++kind) {
            int32_t idx = dlr::slot_index(lane, kind);
            uint64_t cap = (kind == dlr::KIND_BOUNDARY) ? bb : tb;
            e = bank->slots[idx].init(src_dev, dst_dev, cap);
            if (e != cudaSuccess) {
                set_cuda_error("dlr_create/channel_init", e);
                for (int32_t k = 0; k < dlr::TOTAL_SLOTS; ++k) {
                    (void)bank->slots[k].close_unlocked();
                }
                if (bank->copy_d2h) (void)cudaStreamDestroy(bank->copy_d2h);
                delete bank;
                return dlr::STATUS_ERR_CUDA;
            }
            total += cap;
        }
    }
    bank->total_pinned = total;
    *out_bank = bank;
    return dlr::STATUS_OK;
}

DLR_API int32_t dlr_drain(DlrBank* bank, void* producer_stream, void* consumer_stream) {
    clear_error();
    if (!bank) {
        set_error("dlr_drain: NULL bank");
        return dlr::STATUS_ERR_INVALID;
    }
    RestoreDevice guard;
    cudaError_t first = cudaSuccess;
    auto note = [&](const char* op, cudaError_t e) {
        if (first == cudaSuccess && e != cudaSuccess) {
            first = e;
            set_cuda_error(op, e);
        }
    };

    note("dlr_drain/set_src", cudaSetDevice(bank->src_dev));
    if (producer_stream) {
        note("dlr_drain/sync_producer", cudaStreamSynchronize(static_cast<cudaStream_t>(producer_stream)));
    }
    if (bank->copy_d2h) {
        note("dlr_drain/sync_copy_d2h", cudaStreamSynchronize(bank->copy_d2h));
    }

    note("dlr_drain/set_dst", cudaSetDevice(bank->dst_dev));
    if (consumer_stream) {
        note("dlr_drain/sync_consumer", cudaStreamSynchronize(static_cast<cudaStream_t>(consumer_stream)));
    }

    return (first == cudaSuccess) ? dlr::STATUS_OK : dlr::STATUS_ERR_CUDA;
}

DLR_API int32_t dlr_reset_after_drain(DlrBank* bank, void* producer_stream, void* consumer_stream) {
    int32_t rc = dlr_drain(bank, producer_stream, consumer_stream);
    if (rc != dlr::STATUS_OK) {
        return rc;
    }
    for (int32_t lane = 0; lane < dlr::NUM_LANES; ++lane) {
        uint64_t max_epoch = 0;
        for (int32_t kind = 0; kind < dlr::KINDS_PER_LANE; ++kind) {
            auto& fsm = bank->slots[dlr::slot_index(lane, kind)].fsm;
            fsm.reset_after_drain();
            if (fsm.next_epoch > max_epoch) {
                max_epoch = fsm.next_epoch;
            }
        }
        // Keep all 4 channels in a lane on one lockstep epoch after partial-send abort.
        for (int32_t kind = 0; kind < dlr::KINDS_PER_LANE; ++kind) {
            auto& fsm = bank->slots[dlr::slot_index(lane, kind)].fsm;
            if (fsm.state != dlr::STATE_EMPTY) {
                fsm.next_epoch = max_epoch;
            }
        }
    }
    return dlr::STATUS_OK;
}

DLR_API int32_t dlr_destroy(DlrBank* bank) {
    clear_error();
    if (!bank) {
        return dlr::STATUS_OK;
    }
    RestoreDevice guard;
    cudaError_t first = cudaSuccess;
    auto note = [&](const char* op, cudaError_t e) {
        if (first == cudaSuccess && e != cudaSuccess) {
            first = e;
            set_cuda_error(op, e);
        }
    };

    // Always drain internal copy_d2h before freeing portable pinned host buffers!
    if (bank->copy_d2h) {
        (void)cudaSetDevice(bank->src_dev);
        note("dlr_destroy/sync_copy_d2h", cudaStreamSynchronize(bank->copy_d2h));
    }
    for (int32_t idx = 0; idx < dlr::TOTAL_SLOTS; ++idx) {
        note("dlr_destroy/channel_close", bank->slots[idx].close_unlocked());
    }
    if (bank->copy_d2h) {
        (void)cudaSetDevice(bank->src_dev);
        note("dlr_destroy/destroy_copy_d2h", cudaStreamDestroy(bank->copy_d2h));
        bank->copy_d2h = nullptr;
    }
    delete bank;
    return (first == cudaSuccess) ? dlr::STATUS_OK : dlr::STATUS_ERR_CUDA;
}

DLR_API int32_t dlr_send(
    DlrBank*    bank,
    int32_t     lane,
    int32_t     kind,
    uint64_t    epoch,
    const void* src_ptr,
    uint64_t    nbytes,
    void*       producer_stream,
    void*       copy_stream
) {
    clear_error();
    int32_t idx = dlr::slot_index(lane, kind);
    if (!bank || idx < 0 || !src_ptr || !producer_stream) {
        set_error("dlr_send: invalid arguments");
        return dlr::STATUS_ERR_INVALID;
    }

    RelayChannel& ch = bank->slots[idx];
    uint64_t bytes = (nbytes == 0) ? ch.fsm.capacity : nbytes;
    bool wait_arrived = false;
    dlr::Status st = ch.fsm.begin_send(epoch, bytes, wait_arrived);
    if (st != dlr::STATUS_OK) {
        set_error(st == dlr::STATUS_ERR_EPOCH ? "dlr_send: epoch mismatch"
                : st == dlr::STATUS_ERR_SIZE  ? "dlr_send: byte size out of range"
                                              : "dlr_send: invalid channel state");
        return st;
    }

    cudaStream_t prod = static_cast<cudaStream_t>(producer_stream);
    cudaStream_t copy = copy_stream ? static_cast<cudaStream_t>(copy_stream) : bank->copy_d2h;
    if (!copy) {
        set_error("dlr_send: missing copy stream");
        return dlr::STATUS_ERR_INVALID;
    }

    RestoreDevice guard;
    cudaError_t e = cudaSetDevice(bank->src_dev);
    // Record ready on producer, wait for previous arrived ONLY if previously recorded (never unrecorded!),
    // wait for ready, D2H copy to portable pinned slab, record copied on copy stream.
    if (e == cudaSuccess) e = cudaEventRecord(ch.ready, prod);
    if (e == cudaSuccess && wait_arrived) e = cudaStreamWaitEvent(copy, ch.arrived, 0);
    if (e == cudaSuccess) e = cudaStreamWaitEvent(copy, ch.ready, 0);
    if (e == cudaSuccess) e = cudaMemcpyAsync(ch.host, src_ptr, static_cast<size_t>(bytes), cudaMemcpyDeviceToHost, copy);
    if (e == cudaSuccess) e = cudaEventRecord(ch.copied, copy);

    ch.fsm.commit_send(bytes, e == cudaSuccess);
    if (e != cudaSuccess) {
        set_cuda_error("dlr_send", e);
        return dlr::STATUS_ERR_CUDA;
    }
    return dlr::STATUS_OK;
}

DLR_API int32_t dlr_fence_source(
    DlrBank* bank,
    int32_t  lane,
    int32_t  kind,
    void*    producer_stream
) {
    clear_error();
    int32_t idx = dlr::slot_index(lane, kind);
    if (!bank || idx < 0 || !producer_stream) {
        set_error("dlr_fence_source: invalid arguments");
        return dlr::STATUS_ERR_INVALID;
    }
    RelayChannel& ch = bank->slots[idx];
    dlr::Status st = ch.fsm.check_fence_source();
    if (st != dlr::STATUS_OK) {
        set_error("dlr_fence_source: channel has no recorded copied event");
        return st;
    }

    RestoreDevice guard;
    cudaError_t e = cudaSetDevice(bank->src_dev);
    if (e == cudaSuccess) {
        e = cudaStreamWaitEvent(static_cast<cudaStream_t>(producer_stream), ch.copied, 0);
    }
    if (e != cudaSuccess) {
        set_cuda_error("dlr_fence_source", e);
        return dlr::STATUS_ERR_CUDA;
    }
    return dlr::STATUS_OK;
}

DLR_API int32_t dlr_receive(
    DlrBank* bank,
    int32_t  lane,
    int32_t  kind,
    uint64_t epoch,
    void*    dst_ptr,
    uint64_t nbytes,
    void*    consumer_stream
) {
    clear_error();
    int32_t idx = dlr::slot_index(lane, kind);
    if (!bank || idx < 0 || !dst_ptr || !consumer_stream) {
        set_error("dlr_receive: invalid arguments");
        return dlr::STATUS_ERR_INVALID;
    }

    RelayChannel& ch = bank->slots[idx];
    uint64_t bytes = (nbytes == 0) ? ch.fsm.inflight_bytes : nbytes;
    dlr::Status st = ch.fsm.begin_receive(epoch, bytes);
    if (st != dlr::STATUS_OK) {
        set_error(st == dlr::STATUS_ERR_EPOCH ? "dlr_receive: epoch mismatch"
                : st == dlr::STATUS_ERR_SIZE  ? "dlr_receive: byte size mismatch"
                                              : "dlr_receive: channel not in SENT state");
        return st;
    }

    RestoreDevice guard;
    cudaError_t e = cudaSetDevice(bank->dst_dev);
    cudaStream_t cons = static_cast<cudaStream_t>(consumer_stream);
    // Cross-device wait on `copied` (ZERO P2P mapping required!), H2D copy, record `arrived`.
    if (e == cudaSuccess) e = cudaStreamWaitEvent(cons, ch.copied, 0);
    if (e == cudaSuccess) e = cudaMemcpyAsync(dst_ptr, ch.host, static_cast<size_t>(bytes), cudaMemcpyHostToDevice, cons);
    if (e == cudaSuccess) e = cudaEventRecord(ch.arrived, cons);

    ch.fsm.commit_receive(e == cudaSuccess);
    if (e != cudaSuccess) {
        set_cuda_error("dlr_receive", e);
        return dlr::STATUS_ERR_CUDA;
    }
    return dlr::STATUS_OK;
}

} // extern "C"
