#pragma once

#if !defined(USE_ROCM)

#include <ATen/Tensor.h>
#include <cstdint>
#include <vector>

// =================================================================================================
// Dual-GPU Zero-Stall Async Pinned Transfer Bridge (Windows WDDM / non-P2P PCIe 4.0 x16 <-> x4)
//
// Uses cudaHostAlloc(..., cudaHostAllocPortable) + dedicated non-blocking copy streams per GPU +
// lightweight cudaEventDisableTiming events so:
//   1. DFlash-2 tap hidden states from GPU 0 layers (1, 13, 25) copy asynchronously D2H -> H2D to
//      GPU 1 completely overlapped while GPU 0 computes layers 2..K-1 and GPU 1 computes K..51.
//   2. Pipeline split activation [M, 6656] copies GPU 0 -> pinned -> GPU 1 without blocking CPU,
//      letting Python/WDDM submit all GPU 1 work (or replay GPU 1 Mega-Graph) behind GPU 0 compute!
// =================================================================================================

void async_bridge_init(int max_taps, int64_t max_bytes_per_slot);
void async_bridge_reset();

// Fire async D2H (on src_dev copy stream, after src compute stream) -> async H2D (on dst_dev copy stream).
// Returns dst_tensor (caller-owned or pre-allocated destination on dst_dev). Zero CPU synchronization!
void async_bridge_send_slot
(
    int slot,
    const at::Tensor& src,
    at::Tensor& dst
);

// Make dst_dev's current compute stream wait on slot's H2D completion event (GPU-side wait, zero CPU sync).
void async_bridge_wait_slot(int slot, int dst_device);

// Wait on all active slots [0..num_slots-1] on dst_device's current compute stream (zero CPU sync).
void async_bridge_wait_all(int num_slots, int dst_device);

// Diagnostic: audit cudaDeviceCanAccessPeer + measure actual P2P vs pinned-bridge microsecond latency
// for 213 KB (tap) and 426 KB (split) payloads between src_dev and dst_dev.
std::vector<double> async_bridge_p2p_audit(int src_dev, int dst_dev, int iters);

#endif
