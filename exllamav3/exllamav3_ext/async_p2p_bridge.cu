#include <ATen/ATen.h>
#if !defined(USE_ROCM)

#include "async_p2p_bridge.cuh"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <chrono>
#include <mutex>
#include <vector>
#include "util.h"
#include "util.cuh"

namespace {

constexpr int BRIDGE_MAX_DEVS = 8;
constexpr int BRIDGE_MAX_SLOTS = 16;

struct AsyncBridgeState
{
    std::mutex mtx;
    bool initialized = false;
    int num_slots = 0;

    // Dedicated high-priority non-blocking DMA copy streams per GPU
    cudaStream_t copy_d2h[BRIDGE_MAX_DEVS] = {};
    cudaStream_t copy_h2d[BRIDGE_MAX_DEVS] = {};

    // Portable pinned host buffers (accessible by ALL CUDA contexts on Windows WDDM!)
    void* pinned_buf[BRIDGE_MAX_SLOTS] = {};
    size_t pinned_cap[BRIDGE_MAX_SLOTS] = {};

    // Per-slot cross-stream synchronization events (cudaEventDisableTiming for minimal overhead)
    cudaEvent_t ev_compute_done[BRIDGE_MAX_SLOTS] = {};
    cudaEvent_t ev_d2h_done[BRIDGE_MAX_SLOTS] = {};
    cudaEvent_t ev_h2d_done[BRIDGE_MAX_SLOTS] = {};
    int slot_src_dev[BRIDGE_MAX_SLOTS] = {};
    int slot_dst_dev[BRIDGE_MAX_SLOTS] = {};
    bool slot_pending[BRIDGE_MAX_SLOTS] = {};
    bool slot_has_h2d_event[BRIDGE_MAX_SLOTS] = {};

    void ensure_device_streams(int dev)
    {
        TORCH_CHECK(dev >= 0 && dev < BRIDGE_MAX_DEVS, "async_bridge: device index out of range");
        if (copy_d2h[dev]) return;
        c10::cuda::CUDAGuard guard(dev);
        int lo = 0, hi = 0;
        (void) cudaDeviceGetStreamPriorityRange(&lo, &hi);
        cuda_check(cudaStreamCreateWithPriority(&copy_d2h[dev], cudaStreamNonBlocking, hi));
        cuda_check(cudaStreamCreateWithPriority(&copy_h2d[dev], cudaStreamNonBlocking, hi));
    }

    void ensure_slot(int slot, size_t nbytes, int src_dev, int dst_dev)
    {
        TORCH_CHECK(slot >= 0 && slot < BRIDGE_MAX_SLOTS, "async_bridge: slot out of range");
        ensure_device_streams(src_dev);
        ensure_device_streams(dst_dev);

        if (!pinned_buf[slot] || pinned_cap[slot] < nbytes)
        {
            if (pinned_buf[slot])
            {
                if (copy_d2h[slot_src_dev[slot]]) (void) cudaStreamSynchronize(copy_d2h[slot_src_dev[slot]]);
                if (copy_h2d[slot_dst_dev[slot]]) (void) cudaStreamSynchronize(copy_h2d[slot_dst_dev[slot]]);
                (void) cudaFreeHost(pinned_buf[slot]);
                pinned_buf[slot] = nullptr;
                pinned_cap[slot] = 0;
            }
            size_t alloc_sz = nbytes < (1u << 20) ? (size_t)(1u << 20) : nbytes;
            c10::cuda::CUDAGuard guard(src_dev);
            cuda_check(cudaHostAlloc(&pinned_buf[slot], alloc_sz, cudaHostAllocPortable));
            pinned_cap[slot] = alloc_sz;
        }

        // Events belong to the device where they are recorded!
        if (!ev_compute_done[slot] || slot_src_dev[slot] != src_dev)
        {
            if (ev_compute_done[slot]) (void) cudaEventDestroy(ev_compute_done[slot]);
            if (ev_d2h_done[slot]) (void) cudaEventDestroy(ev_d2h_done[slot]);
            c10::cuda::CUDAGuard guard(src_dev);
            cuda_check(cudaEventCreateWithFlags(&ev_compute_done[slot], cudaEventDisableTiming));
            cuda_check(cudaEventCreateWithFlags(&ev_d2h_done[slot], cudaEventDisableTiming));
            slot_src_dev[slot] = src_dev;
        }
        if (!ev_h2d_done[slot] || slot_dst_dev[slot] != dst_dev)
        {
            if (ev_h2d_done[slot]) (void) cudaEventDestroy(ev_h2d_done[slot]);
            c10::cuda::CUDAGuard guard(dst_dev);
            cuda_check(cudaEventCreateWithFlags(&ev_h2d_done[slot], cudaEventDisableTiming));
            slot_dst_dev[slot] = dst_dev;
            slot_has_h2d_event[slot] = false;
        }
    }

    ~AsyncBridgeState()
    {
        // Note: on process teardown CUDA runtime may already be unloading; ignore errors.
        for (int s = 0; s < BRIDGE_MAX_SLOTS; ++s)
        {
            if (ev_compute_done[s]) (void) cudaEventDestroy(ev_compute_done[s]);
            if (ev_d2h_done[s]) (void) cudaEventDestroy(ev_d2h_done[s]);
            if (ev_h2d_done[s]) (void) cudaEventDestroy(ev_h2d_done[s]);
            if (pinned_buf[s]) (void) cudaFreeHost(pinned_buf[s]);
        }
        for (int d = 0; d < BRIDGE_MAX_DEVS; ++d)
        {
            if (copy_d2h[d]) (void) cudaStreamDestroy(copy_d2h[d]);
            if (copy_h2d[d]) (void) cudaStreamDestroy(copy_h2d[d]);
        }
    }
};

static AsyncBridgeState& bridge()
{
    static AsyncBridgeState st;
    return st;
}

} // namespace

void async_bridge_init(int max_taps, int64_t max_bytes_per_slot)
{
    auto& st = bridge();
    std::lock_guard<std::mutex> lock(st.mtx);
    int n = max_taps;
    if (n < 1) n = 1;
    if (n > BRIDGE_MAX_SLOTS) n = BRIDGE_MAX_SLOTS;
    size_t bytes = (size_t) (max_bytes_per_slot > 0 ? max_bytes_per_slot : (1 << 20));
    int ndev = 0;
    cuda_check(cudaGetDeviceCount(&ndev));
    int d0 = 0;
    int d1 = ndev > 1 ? 1 : 0;
    for (int s = 0; s < n; ++s)
    {
        st.ensure_slot(s, bytes, d0, d1);
        st.slot_pending[s] = false;
    }
    st.num_slots = n;
    st.initialized = true;
}

void async_bridge_reset()
{
    auto& st = bridge();
    std::lock_guard<std::mutex> lock(st.mtx);
    for (int s = 0; s < BRIDGE_MAX_SLOTS; ++s)
    {
        st.slot_pending[s] = false;
        st.slot_has_h2d_event[s] = false;
    }
}

void async_bridge_send_slot
(
    int slot,
    const at::Tensor& src,
    at::Tensor& dst
)
{
    TORCH_CHECK(src.is_cuda() && dst.is_cuda(), "async_bridge_send_slot: src and dst must be CUDA tensors");
    TORCH_CHECK(src.is_contiguous() && dst.is_contiguous(), "async_bridge_send_slot: src and dst must be contiguous");
    size_t nbytes = (size_t) src.numel() * src.element_size();
    TORCH_CHECK(nbytes == (size_t) dst.numel() * dst.element_size(), "async_bridge_send_slot: byte size mismatch");

    int src_dev = src.device().index();
    int dst_dev = dst.device().index();

    if (src_dev == dst_dev)
    {
        c10::cuda::CUDAGuard guard(src_dev);
        cudaStream_t stream = at::cuda::getCurrentCUDAStream(src_dev).stream();
        cuda_check(cudaMemcpyAsync(dst.data_ptr(), src.data_ptr(), nbytes, cudaMemcpyDeviceToDevice, stream));
        return;
    }

    auto& st = bridge();
    std::lock_guard<std::mutex> lock(st.mtx);
    st.ensure_slot(slot, nbytes, src_dev, dst_dev);

    // 1. On src_dev: wait for src compute stream, then DMA D2H to portable pinned buffer on dedicated copy stream
    {
        c10::cuda::CUDAGuard guard(src_dev);
        cudaStream_t src_compute = at::cuda::getCurrentCUDAStream(src_dev).stream();
        cudaStream_t d2h = st.copy_d2h[src_dev];
        // Prevent PyTorch caching allocator from reusing src storage before copy_d2h finishes reading it
        c10::cuda::CUDACachingAllocator::recordStream(
            src.storage().data_ptr(),
            c10::cuda::getStreamFromExternal(d2h, (c10::DeviceIndex) src_dev)
        );
        // Always ensure prior H2D on this slot has finished reading pinned_buf[slot] before overwriting
        if (st.slot_has_h2d_event[slot])
            cuda_check(cudaStreamWaitEvent(d2h, st.ev_h2d_done[slot], 0));
        cuda_check(cudaEventRecord(st.ev_compute_done[slot], src_compute));
        cuda_check(cudaStreamWaitEvent(d2h, st.ev_compute_done[slot], 0));
        cuda_check(cudaMemcpyAsync(st.pinned_buf[slot], src.data_ptr(), nbytes, cudaMemcpyDeviceToHost, d2h));
        cuda_check(cudaEventRecord(st.ev_d2h_done[slot], d2h));
    }

    // 2. On dst_dev: wait for D2H completion event, then DMA H2D into dst on dedicated copy stream
    {
        c10::cuda::CUDAGuard guard(dst_dev);
        cudaStream_t h2d = st.copy_h2d[dst_dev];
        c10::cuda::CUDACachingAllocator::recordStream(
            dst.storage().data_ptr(),
            c10::cuda::getStreamFromExternal(h2d, (c10::DeviceIndex) dst_dev)
        );
        cuda_check(cudaStreamWaitEvent(h2d, st.ev_d2h_done[slot], 0));
        cuda_check(cudaMemcpyAsync(dst.data_ptr(), st.pinned_buf[slot], nbytes, cudaMemcpyHostToDevice, h2d));
        cuda_check(cudaEventRecord(st.ev_h2d_done[slot], h2d));
        st.slot_pending[slot] = true;
        st.slot_has_h2d_event[slot] = true;
    }
}

void async_bridge_wait_slot(int slot, int dst_device)
{
    auto& st = bridge();
    std::lock_guard<std::mutex> lock(st.mtx);
    if (slot < 0 || slot >= BRIDGE_MAX_SLOTS || !st.slot_pending[slot]) return;
    c10::cuda::CUDAGuard guard(dst_device);
    cudaStream_t dst_compute = at::cuda::getCurrentCUDAStream(dst_device).stream();
    cuda_check(cudaStreamWaitEvent(dst_compute, st.ev_h2d_done[slot], 0));
    st.slot_pending[slot] = false;
}

void async_bridge_wait_all(int num_slots, int dst_device)
{
    auto& st = bridge();
    std::lock_guard<std::mutex> lock(st.mtx);
    c10::cuda::CUDAGuard guard(dst_device);
    cudaStream_t dst_compute = at::cuda::getCurrentCUDAStream(dst_device).stream();
    int limit = num_slots < BRIDGE_MAX_SLOTS ? num_slots : BRIDGE_MAX_SLOTS;
    for (int s = 0; s < limit; ++s)
    {
        if (st.slot_pending[s] && st.slot_dst_dev[s] == dst_device)
        {
            cuda_check(cudaStreamWaitEvent(dst_compute, st.ev_h2d_done[s], 0));
            st.slot_pending[s] = false;
        }
    }
}

std::vector<double> async_bridge_p2p_audit(int src_dev, int dst_dev, int iters)
{
    // Returns [can_access_01, can_access_10, enable_ok,
    //          tap_213kb_bridge_us, split_426kb_bridge_us, split_426kb_peer_us]
    int can01 = 0, can10 = 0;
    cuda_check(cudaDeviceCanAccessPeer(&can01, src_dev, dst_dev));
    cuda_check(cudaDeviceCanAccessPeer(&can10, dst_dev, src_dev));

    double enable_ok = 0.0;
    if (can01)
    {
        c10::cuda::CUDAGuard g(src_dev);
        cudaError_t e = cudaDeviceEnablePeerAccess(dst_dev, 0);
        if (e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled)
        {
            enable_ok = 1.0;
            if (e != cudaSuccess) (void) cudaGetLastError();
        }
        else
        {
            (void) cudaGetLastError();
        }
    }

    auto bench_bridge = [&](size_t bytes) -> double {
        auto opts_s = at::TensorOptions().dtype(at::kByte).device(at::kCUDA, src_dev);
        auto opts_d = at::TensorOptions().dtype(at::kByte).device(at::kCUDA, dst_dev);
        at::Tensor s = at::empty({(int64_t) bytes}, opts_s);
        at::Tensor d = at::empty({(int64_t) bytes}, opts_d);
        for (int i = 0; i < 5; ++i)
        {
            async_bridge_send_slot(0, s, d);
            async_bridge_wait_slot(0, dst_dev);
        }
        {
            c10::cuda::CUDAGuard g(dst_dev);
            cuda_check(cudaDeviceSynchronize());
        }
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iters; ++i)
        {
            async_bridge_send_slot(0, s, d);
            async_bridge_wait_slot(0, dst_dev);
        }
        {
            c10::cuda::CUDAGuard g(dst_dev);
            cuda_check(cudaDeviceSynchronize());
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count() / (double) iters;
    };

    auto bench_peer = [&](size_t bytes) -> double {
        auto opts_s = at::TensorOptions().dtype(at::kByte).device(at::kCUDA, src_dev);
        auto opts_d = at::TensorOptions().dtype(at::kByte).device(at::kCUDA, dst_dev);
        at::Tensor s = at::empty({(int64_t) bytes}, opts_s);
        at::Tensor d = at::empty({(int64_t) bytes}, opts_d);
        c10::cuda::CUDAGuard g(dst_dev);
        cudaStream_t st_d = at::cuda::getCurrentCUDAStream(dst_dev).stream();
        for (int i = 0; i < 5; ++i)
            cuda_check(cudaMemcpyPeerAsync(d.data_ptr(), dst_dev, s.data_ptr(), src_dev, bytes, st_d));
        cuda_check(cudaStreamSynchronize(st_d));
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iters; ++i)
            cuda_check(cudaMemcpyPeerAsync(d.data_ptr(), dst_dev, s.data_ptr(), src_dev, bytes, st_d));
        cuda_check(cudaStreamSynchronize(st_d));
        auto t1 = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count() / (double) iters;
    };

    double tap_us = bench_bridge(16ULL * 6656ULL * 2ULL);     // 212,992 B (1 tap fp16)
    double split_us = bench_bridge(16ULL * 6656ULL * 4ULL);   // 425,984 B (split fp32)
    double peer_us = bench_peer(16ULL * 6656ULL * 4ULL);
    return {(double) can01, (double) can10, enable_ok, tap_us, split_us, peer_us};
}

#endif
