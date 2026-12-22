#pragma once
// Stage-5 Dual-Lane Relay C ABI (Windows x64 sm_86 DLL, ZERO P2P, portable pinned staging).
// Lane 0 (Cohort A) owns bridge slots 0..3; Lane 1 (Cohort B) owns bridge slots 4..7.

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef _WIN32
#  ifdef DLR_BUILD_DLL
#    define DLR_API __declspec(dllexport)
#  else
#    define DLR_API __declspec(dllimport)
#  endif
#else
#  define DLR_API __attribute__((visibility("default")))
#endif

typedef struct DlrBank DlrBank;

// Pure-CPU ABI & geometry introspection (never touches CUDA runtime).
DLR_API uint32_t    dlr_abi_version(void);
DLR_API int32_t     dlr_slot_index(int32_t lane, int32_t kind);
DLR_API uint64_t    dlr_default_tap_bytes(void);
DLR_API uint64_t    dlr_default_boundary_bytes(void);
DLR_API uint64_t    dlr_default_lane_bytes(void);
DLR_API uint64_t    dlr_default_total_bytes(void);
DLR_API const char* dlr_last_error(void);

// Lifecycle (allocate outside CUDA graph capture; drain streams before destroy!).
// Passing 0 for tap_bytes / boundary_bytes selects the default Muse-Glimmer M16 sizes
// (212,992 B tap, 425,984 B boundary -> 2,129,920 B total portable pinned host staging).
DLR_API int32_t  dlr_create(
    int32_t  src_dev,
    int32_t  dst_dev,
    uint64_t tap_bytes,
    uint64_t boundary_bytes,
    DlrBank** out_bank
);
DLR_API int32_t  dlr_destroy(DlrBank* bank);

// Producer side (src_dev = GPU 0).
// If copy_stream is NULL, uses the bank's dedicated high-priority non-blocking D2H stream.
// If nbytes is 0, copies the channel's full allocated capacity.
DLR_API int32_t  dlr_send(
    DlrBank*    bank,
    int32_t     lane,
    int32_t     kind,
    uint64_t    epoch,
    const void* src_ptr,
    uint64_t    nbytes,
    void*       producer_stream,
    void*       copy_stream
);
DLR_API int32_t  dlr_fence_source(
    DlrBank* bank,
    int32_t  lane,
    int32_t  kind,
    void*    producer_stream
);

// Consumer side (dst_dev = GPU 1). Cross-device wait on `copied`, H2D on consumer_stream,
// records `arrived` on consumer_stream. ZERO P2P mapping required.
DLR_API int32_t  dlr_receive(
    DlrBank* bank,
    int32_t  lane,
    int32_t  kind,
    uint64_t epoch,
    void*    dst_ptr,
    uint64_t nbytes,
    void*    consumer_stream
);

// Synchronization & recovery.
// dlr_drain synchronizes producer_stream (if non-NULL), internal copy_d2h, and consumer_stream (if non-NULL).
DLR_API int32_t  dlr_drain(DlrBank* bank, void* producer_stream, void* consumer_stream);
// dlr_reset_after_drain runs dlr_drain and resets all 8 channels cleanly to FREE (bumping aborted epochs).
DLR_API int32_t  dlr_reset_after_drain(DlrBank* bank, void* producer_stream, void* consumer_stream);

// Bank state inspection (host-only reads, no CUDA calls).
DLR_API int32_t  dlr_channel_state(const DlrBank* bank, int32_t lane, int32_t kind);
DLR_API uint64_t dlr_channel_epoch(const DlrBank* bank, int32_t lane, int32_t kind);
DLR_API uint64_t dlr_total_pinned_bytes(const DlrBank* bank);
DLR_API void*    dlr_copy_stream(const DlrBank* bank);

#ifdef __cplusplus
}
#endif
