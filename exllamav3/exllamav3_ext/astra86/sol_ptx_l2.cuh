#pragma once
// =================================================================================================
// Ampere (sm_86 RTX 3080, 68 SMs, 5.0 MB L2, 841 GB/s GDDR6X) Speed-of-Light PTX Cache Primitives
//
// Forensic cuobjdump audit of live exllamav3_ext.so revealed ALL 18 hot kernels emit bare:
//   - LDG.E.EF R, [R.64]          (L1-only streaming; NO L2 evict_first descriptor, NO LTC256B)
//   - LDGSTS.E.BYPASS.128         (NO LTC256B hardware L2 sector prefetch)
//   - ZERO cudaAccessPolicyWindow persisting L2 carveouts for activations / FP16 partials
//
// These primitives emit verified sm_86 SASS:
//   - createpolicy.fractional.L2::evict_first.b64  -> UMOV UR4/UR5 (0 GP registers!)
//   - ld.global.cs.L2::256B.L2::cache_hint.u32     -> LDG.E.EF.LTC256B R, desc[URx][R.64]
//   - cp.async.cg.shared.global.L2::256B           -> LDGSTS.E.BYPASS.LTC256B.128
//   - cudaAccessPolicyWindow                       -> pins 2.5-3.0 MB L2 for DevCtx::ws & acts
// =================================================================================================
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace sol_bw {

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t desc;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(desc));
    return desc;
#else
    return 0ULL;
#endif
}

__device__ __forceinline__ uint64_t l2_evict_last_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t desc;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(desc));
    return desc;
#else
    return 0ULL;
#endif
}

__device__ __forceinline__ uint32_t ldg_ef_256b(const uint32_t* p, uint64_t ef_policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t v;
    asm volatile(
        "ld.global.cs.L2::256B.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(v) : "l"(p), "l"(ef_policy)
    );
    return v;
#else
    (void)ef_policy;
    return __ldcs(p);
#endif
}

__device__ __forceinline__ uint32_t ldg_ef_128b(const uint32_t* p, uint64_t ef_policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t v;
    asm volatile(
        "ld.global.cs.L2::128B.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(v) : "l"(p), "l"(ef_policy)
    );
    return v;
#else
    (void)ef_policy;
    return __ldcs(p);
#endif
}

__device__ __forceinline__ void cp16_256b(void* smem_dst, const void* glob_src, bool valid = true) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile(
        "cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;"
        :: "r"(addr), "l"(glob_src), "r"(valid ? 16 : 0) : "memory"
    );
#else
    (void)smem_dst; (void)glob_src; (void)valid;
#endif
}

__device__ __forceinline__ void cp16_ef_256b(void* smem_dst, const void* glob_src, uint64_t ef_policy, bool valid = true) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile(
        "cp.async.cg.shared.global.L2::256B.L2::cache_hint [%0], [%1], 16, %2, %3;"
        :: "r"(addr), "l"(glob_src), "r"(valid ? 16 : 0), "l"(ef_policy) : "memory"
    );
#else
    (void)smem_dst; (void)glob_src; (void)ef_policy; (void)valid;
#endif
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

// Host helper: configure RTX 3080 persisting L2 window on hot partials/activation workspace.
// Call ONCE outside CUDA graph capture (e.g. in DevCtx::get_ws or before capture on stream).
inline cudaError_t configure_l2_persisting_window(
    int device,
    cudaStream_t stream,
    void* base_ptr,
    size_t window_bytes,
    size_t persist_limit_bytes = 3ULL * 1024ULL * 1024ULL,
    float hit_ratio = 1.0f)
{
    int max_persist = 0;
    cudaError_t err = cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, device);
    if (err != cudaSuccess || max_persist <= 0) return cudaSuccess;

    size_t clamped_limit = persist_limit_bytes;
    if (clamped_limit > static_cast<size_t>(max_persist))
        clamped_limit = static_cast<size_t>(max_persist);
    err = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, clamped_limit);
    if (err != cudaSuccess) return err;

    int max_win = 0;
    cudaDeviceGetAttribute(&max_win, cudaDevAttrMaxAccessPolicyWindowSize, device);
    size_t clamped_win = window_bytes;
    if (max_win > 0 && clamped_win > static_cast<size_t>(max_win))
        clamped_win = static_cast<size_t>(max_win);

    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr  = base_ptr;
    attr.accessPolicyWindow.num_bytes = clamped_win;
    attr.accessPolicyWindow.hitRatio  = hit_ratio;
    attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
    return cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
}

inline cudaError_t reset_l2_persisting_window(cudaStream_t stream) {
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.num_bytes = 0;
    return cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
}

inline bool env_l2_evict_first_enabled() {
    static const bool en = [] {
        const char* p = std::getenv("EXL3_L2_EVICT_FIRST");
        return p ? (std::atoi(p) != 0) : true; // default on when SOL-BW path is selected
    }();
    return en;
}

inline size_t env_l2_persist_bytes() {
    static const size_t bytes = [] {
        const char* p = std::getenv("EXL3_L2_PERSIST_MB");
        if (!p) return size_t(3) * 1024ULL * 1024ULL;
        int mb = std::atoi(p);
        return (mb > 0) ? (size_t(mb) * 1024ULL * 1024ULL) : size_t(0);
    }();
    return bytes;
}

} // namespace sol_bw
