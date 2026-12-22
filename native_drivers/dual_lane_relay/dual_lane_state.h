#pragma once
// Pure C++17 state machine & geometry for Stage-5 Dual-Lane Relay.
// ZERO CUDA headers or runtime dependencies: shared identically between
// dual_lane_relay.cu (sm_86 DLL) and dual_lane_cpu_test.cpp (pure CPU tests).

#include <cstddef>
#include <cstdint>

namespace dlr {

constexpr uint32_t ABI_VERSION          = 0x00050001u; // Stage 5 v1
constexpr int32_t  NUM_LANES            = 2;
constexpr int32_t  KINDS_PER_LANE       = 4;           // 3 taps + 1 cut boundary
constexpr int32_t  TOTAL_SLOTS          = NUM_LANES * KINDS_PER_LANE; // 8 slots: 0..3 (A), 4..7 (B)

// Exact Muse-Glimmer 30B K=31 M16 payload geometry (Track 1 dual_lane.cuh & Track 4 DESIGN.md):
//   Tap (layers 1, 13, 25): 16 * 6656 * 2 B (fp16) = 212,992 B
//   Boundary (layer 30->31): 16 * 6656 * 4 B (fp32) = 425,984 B
//   Per lane: 3 * 212,992 + 425,984 = 1,064,960 B
//   Both lanes: 2 * 1,064,960 = 2,129,920 B (~2.03 MiB / 2.13 MB)
constexpr uint64_t DEFAULT_TAP_BYTES      = 32ULL * 6656ULL * 2ULL;
constexpr uint64_t DEFAULT_BOUNDARY_BYTES = 32ULL * 6656ULL * 4ULL;
constexpr uint64_t DEFAULT_LANE_BYTES     = 3ULL * DEFAULT_TAP_BYTES + DEFAULT_BOUNDARY_BYTES;
constexpr uint64_t DEFAULT_TOTAL_BYTES    = 2ULL * DEFAULT_LANE_BYTES;

static_assert(DEFAULT_TAP_BYTES == 425984ULL, "tap byte size mismatch");
static_assert(DEFAULT_BOUNDARY_BYTES == 851968ULL, "boundary byte size mismatch");
static_assert(DEFAULT_LANE_BYTES == 2129920ULL, "per-lane byte size mismatch");
static_assert(DEFAULT_TOTAL_BYTES == 4259840ULL, "total staging byte size mismatch");

enum Kind : int32_t {
    KIND_TAP0     = 0,
    KIND_TAP1     = 1,
    KIND_TAP2     = 2,
    KIND_BOUNDARY = 3,
};

enum State : int32_t {
    STATE_EMPTY  = 0,
    STATE_FREE   = 1,
    STATE_SENT   = 2,
    STATE_TAKEN  = 3,
    STATE_BROKEN = 4,
};

enum Status : int32_t {
    STATUS_OK          = 0,
    STATUS_ERR_INVALID = -1,
    STATUS_ERR_STATE   = -2,
    STATUS_ERR_EPOCH   = -3,
    STATUS_ERR_SIZE    = -4,
    STATUS_ERR_CUDA    = -5,
    STATUS_ERR_DRAIN   = -6,
};

// Lane 0 (Cohort A) strictly owns bridge slots 0..3; Lane 1 (Cohort B) strictly owns 4..7.
inline constexpr int32_t slot_index(int32_t lane, int32_t kind) noexcept {
    if (lane < 0 || lane >= NUM_LANES || kind < 0 || kind >= KINDS_PER_LANE) {
        return -1;
    }
    return lane * KINDS_PER_LANE + kind;
}

struct ChannelFSM {
    State    state            = STATE_EMPTY;
    uint64_t capacity         = 0;
    uint64_t inflight_bytes   = 0;
    uint64_t next_epoch       = 0;
    bool     arrived_recorded = false;
    bool     copied_recorded  = false;

    Status init(uint64_t cap_bytes) noexcept {
        if (state != STATE_EMPTY || cap_bytes == 0) {
            return STATUS_ERR_INVALID;
        }
        capacity         = cap_bytes;
        inflight_bytes   = 0;
        next_epoch       = 0;
        arrived_recorded = false;
        copied_recorded  = false;
        state            = STATE_FREE;
        return STATUS_OK;
    }

    // Validate send preconditions. Sets wait_arrived=true ONLY when `arrived` has ALREADY
    // been recorded by a completed receive(), preventing any wait on an unrecorded event.
    Status begin_send(uint64_t epoch, uint64_t nbytes, bool& wait_arrived) const noexcept {
        wait_arrived = false;
        if (state != STATE_FREE && state != STATE_TAKEN) {
            return STATUS_ERR_STATE;
        }
        if (epoch != next_epoch) {
            return STATUS_ERR_EPOCH;
        }
        if (nbytes == 0 || nbytes > capacity) {
            return STATUS_ERR_SIZE;
        }
        wait_arrived = (state == STATE_TAKEN && arrived_recorded);
        return STATUS_OK;
    }

    void commit_send(uint64_t nbytes, bool ok) noexcept {
        if (ok) {
            inflight_bytes  = nbytes;
            copied_recorded = true;
            state           = STATE_SENT;
        } else {
            inflight_bytes = 0;
            state          = STATE_BROKEN;
        }
    }

    Status check_fence_source() const noexcept {
        if ((state != STATE_SENT && state != STATE_TAKEN) || !copied_recorded) {
            return STATUS_ERR_STATE;
        }
        return STATUS_OK;
    }

    // Validate receive preconditions. Only allowed when state == SENT and copied_recorded == true.
    Status begin_receive(uint64_t epoch, uint64_t nbytes) const noexcept {
        if (state != STATE_SENT || !copied_recorded) {
            return STATUS_ERR_STATE;
        }
        if (epoch != next_epoch) {
            return STATUS_ERR_EPOCH;
        }
        if (nbytes == 0 || nbytes != inflight_bytes) {
            return STATUS_ERR_SIZE;
        }
        return STATUS_OK;
    }

    void commit_receive(bool ok) noexcept {
        if (ok) {
            inflight_bytes   = 0;
            arrived_recorded = true;
            ++next_epoch;
            state            = STATE_TAKEN;
        } else {
            inflight_bytes = 0;
            state          = STATE_BROKEN;
        }
    }

    // Safe ONLY after producer, D2H copy, and consumer streams have all been synchronized.
    // Any aborted/broken in-flight transfer bumps next_epoch so stale tickets cannot match.
    void reset_after_drain() noexcept {
        if (state == STATE_EMPTY) {
            return;
        }
        if (state == STATE_SENT || state == STATE_BROKEN) {
            ++next_epoch;
        }
        inflight_bytes   = 0;
        arrived_recorded = false;
        copied_recorded  = false;
        state            = STATE_FREE;
    }

    void close() noexcept {
        state            = STATE_EMPTY;
        capacity         = 0;
        inflight_bytes   = 0;
        arrived_recorded = false;
        copied_recorded  = false;
    }
};

} // namespace dlr
