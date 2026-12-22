#pragma once
// Self-contained public ABI for sm_86 cp.async triple-buffered K=4 QKVG + linear kernels.
// Zero dependency on overfit/astra86.cuh or ATen headers -> clean stacking with Stage-3.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include "pipe_layout.cuh"

namespace astra86::pipe {

// Exact B=1, M=16, sm_86 (68 SMs), mul1 K=4, no bias, no LoRA, no GQA alias/stacked input.
// All pointers are device-local. Descriptor content is an immutable slot property.
struct Bundle {
    const half* x;                         // [16, 6656] normalized fp16
    const half* const* suh;                // 4 CUDA pointers: Q, K, V, G
    const uint32_t* const* trellis;        // 34 pre-offset pointers, as SlicedMultiLinear.ptrs_trellis
    const half* const* svh;                // 34 pre-offset pointers
    half* had;                             // reuse xh [4, 16, 6656], 851,968 B, no partial arena
    half *q, *gate;                        // two [16, 4096] half outputs (can be adjacent)
    half *k, *v;                           // SWA: physical cache. Global: [16, 256] K,V before Q4 write
    const float* freq;                     // null for global; else 64 fp32 NEOX frequencies (16B aligned)
    int base;
    const int32_t *positions, *ids;        // scalar base override or 16 absolute per-node IDs
    const int32_t *prior, *pages;          // prior is local cache length; pages optional in real ring mode
    int page_count;
    bool rotate_global_q;                  // true only when consuming kernel expects H32(Q) (Stage-3 TC attn)
};

// Host registration data. Arguments of prep: x=0. Fused SWA kernel: freq=7, base=8,
// positions=9, ids=10, pages=11, prior=12, page_count=13 (ints are 4B). Global has
// no dynamic kernel arguments beyond prep. No scratch, stream or event allocation.
struct Handles { void* prep; void* fused; };

cudaError_t qkvg16(const Bundle& p, cudaStream_t stream, Handles* sites = nullptr);

// Optional fixed M=16 K=4 linear bodies; args 0/1 are A_had and B for existing graph sites.
// Callers retain their original half fold points, workspace and reduction/SiLU launch.
void* output16(const half* x, const uint32_t* b, float* partial, cudaStream_t stream);
void gu16(const half* x, const uint32_t* gate, const uint32_t* up, float* partial, cudaStream_t stream);
void down16(const half* x, const uint32_t* b, float* partial, cudaStream_t stream);

// Check the CPU SlicedMultiLinear.meta tensor, contiguous int32 [5, 34], once at slot creation.
inline bool accepts_meta(const int32_t* m, int rows, int slices) {
    if (!m || rows != 5 || slices != Slices) return false;
    for (int j = 0; j < Slices; ++j) {
        int h = 2 * j;
        if (m[j] != source(h) || m[Slices + j] != head_in_source(h) * HD || m[2 * Slices + j] != 256 ||
            m[3 * Slices + j] != width(h) || m[4 * Slices + j] != source(h)) return false;
    }
    return true;
}

} // namespace astra86::pipe
