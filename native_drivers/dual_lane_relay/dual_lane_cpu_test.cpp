// Pure-CPU C++17 verification of dual_lane_state.h (ZERO CUDA runtime).
#include "dual_lane_state.h"

#include <cassert>
#include <cstdio>
#include <initializer_list>

static void test_slot_isolation_and_geometry() {
    assert(dlr::ABI_VERSION == 0x00050001u);
    assert(dlr::DEFAULT_TAP_BYTES == 212992ULL);
    assert(dlr::DEFAULT_BOUNDARY_BYTES == 425984ULL);
    assert(dlr::DEFAULT_LANE_BYTES == 1064960ULL);
    assert(dlr::DEFAULT_TOTAL_BYTES == 2129920ULL);

    // Lane 0 owns 0..3; Lane 1 owns 4..7; out-of-range returns -1.
    for (int k = 0; k < 4; ++k) {
        assert(dlr::slot_index(0, k) == k);
        assert(dlr::slot_index(1, k) == 4 + k);
    }
    assert(dlr::slot_index(-1, 0) == -1);
    assert(dlr::slot_index(2, 0) == -1);
    assert(dlr::slot_index(0, -1) == -1);
    assert(dlr::slot_index(0, 4) == -1);
}

static void test_strict_event_epoch_and_drain_fsm() {
    dlr::ChannelFSM ch{};
    assert(ch.state == dlr::STATE_EMPTY);
    assert(ch.init(0) == dlr::STATUS_ERR_INVALID);
    assert(ch.init(dlr::DEFAULT_BOUNDARY_BYTES) == dlr::STATUS_OK);
    assert(ch.state == dlr::STATE_FREE);
    assert(ch.init(dlr::DEFAULT_BOUNDARY_BYTES) == dlr::STATUS_ERR_INVALID);

    // Cannot fence or receive before first send (no unrecorded event waits!).
    assert(ch.check_fence_source() == dlr::STATUS_ERR_STATE);
    assert(ch.begin_receive(0, dlr::DEFAULT_BOUNDARY_BYTES) == dlr::STATUS_ERR_STATE);

    // Epoch 0 send: MUST NOT wait on unrecorded `arrived`.
    bool wait_arrived = true;
    assert(ch.begin_send(1, dlr::DEFAULT_BOUNDARY_BYTES, wait_arrived) == dlr::STATUS_ERR_EPOCH);
    assert(ch.begin_send(0, 0, wait_arrived) == dlr::STATUS_ERR_SIZE);
    assert(ch.begin_send(0, dlr::DEFAULT_BOUNDARY_BYTES + 1, wait_arrived) == dlr::STATUS_ERR_SIZE);
    assert(ch.begin_send(0, dlr::DEFAULT_BOUNDARY_BYTES, wait_arrived) == dlr::STATUS_OK);
    assert(!wait_arrived);
    ch.commit_send(dlr::DEFAULT_BOUNDARY_BYTES, true);
    assert(ch.state == dlr::STATE_SENT);
    assert(ch.check_fence_source() == dlr::STATUS_OK);

    // Double send before receive is rejected.
    assert(ch.begin_send(0, dlr::DEFAULT_BOUNDARY_BYTES, wait_arrived) == dlr::STATUS_ERR_STATE);

    // Receive checks epoch and exact byte size.
    assert(ch.begin_receive(1, dlr::DEFAULT_BOUNDARY_BYTES) == dlr::STATUS_ERR_EPOCH);
    assert(ch.begin_receive(0, dlr::DEFAULT_TAP_BYTES) == dlr::STATUS_ERR_SIZE);
    assert(ch.begin_receive(0, dlr::DEFAULT_BOUNDARY_BYTES) == dlr::STATUS_OK);
    ch.commit_receive(true);
    assert(ch.state == dlr::STATE_TAKEN);
    assert(ch.next_epoch == 1);
    assert(ch.arrived_recorded);

    // Duplicate receive rejected.
    assert(ch.begin_receive(0, dlr::DEFAULT_BOUNDARY_BYTES) == dlr::STATUS_ERR_STATE);
    assert(ch.begin_receive(1, dlr::DEFAULT_BOUNDARY_BYTES) == dlr::STATUS_ERR_STATE);

    // Epoch 1 send with sub-capacity payload (e.g., 15-row packed batch): MUST wait on `arrived`.
    const uint64_t sub_bytes = 15ULL * 6656ULL * 4ULL;
    assert(ch.begin_send(0, sub_bytes, wait_arrived) == dlr::STATUS_ERR_EPOCH);
    assert(ch.begin_send(1, sub_bytes, wait_arrived) == dlr::STATUS_OK);
    assert(wait_arrived);
    ch.commit_send(sub_bytes, true);

    // Simulate mid-flight abort + drain + reset: epoch MUST bump to 2 so stale epoch 1 fails,
    // and next send MUST NOT wait on arrived (state is FREE, arrived_recorded is false).
    ch.reset_after_drain();
    assert(ch.state == dlr::STATE_FREE);
    assert(ch.next_epoch == 2);
    assert(!ch.arrived_recorded);
    assert(!ch.copied_recorded);
    assert(ch.begin_send(1, sub_bytes, wait_arrived) == dlr::STATUS_ERR_EPOCH);
    assert(ch.begin_send(2, sub_bytes, wait_arrived) == dlr::STATUS_OK);
    assert(!wait_arrived);

    // Broken channel rejects further ops until reset_after_drain().
    ch.commit_send(sub_bytes, false);
    assert(ch.state == dlr::STATE_BROKEN);
    assert(ch.begin_send(2, sub_bytes, wait_arrived) == dlr::STATUS_ERR_STATE);
    assert(ch.begin_receive(2, sub_bytes) == dlr::STATUS_ERR_STATE);
    ch.reset_after_drain();
    assert(ch.state == dlr::STATE_FREE);
    assert(ch.next_epoch == 3);

    ch.close();
    assert(ch.state == dlr::STATE_EMPTY);
}

static void test_interleaved_two_lane_bank() {
    dlr::ChannelFSM slots[dlr::TOTAL_SLOTS]{};
    for (int lane = 0; lane < 2; ++lane) {
        for (int k = 0; k < 4; ++k) {
            uint64_t cap = (k == dlr::KIND_BOUNDARY) ? dlr::DEFAULT_BOUNDARY_BYTES : dlr::DEFAULT_TAP_BYTES;
            assert(slots[dlr::slot_index(lane, k)].init(cap) == dlr::STATUS_OK);
        }
    }

    // Interleave 20 ping-pong rounds: Lane 0 and Lane 1 strictly isolated on 0..3 vs 4..7.
    for (uint64_t round = 0; round < 20; ++round) {
        // Send Lane 0 (epoch=round) while Lane 1 may be in flight from previous round.
        for (int k = 0; k < 4; ++k) {
            auto& ch = slots[dlr::slot_index(0, k)];
            bool wait_arr = false;
            assert(ch.begin_send(round, ch.capacity, wait_arr) == dlr::STATUS_OK);
            assert(wait_arr == (round > 0));
            ch.commit_send(ch.capacity, true);
        }
        if (round > 0) {
            // Receive Lane 1 (epoch=round-1) concurrently with Lane 0 in SENT.
            for (int k : {3, 0, 1, 2}) {
                auto& ch = slots[dlr::slot_index(1, k)];
                assert(ch.begin_receive(round - 1, ch.capacity) == dlr::STATUS_OK);
                ch.commit_receive(true);
            }
        }
        // Send Lane 1 (epoch=round) while Lane 0 is in SENT.
        for (int k = 0; k < 4; ++k) {
            auto& ch = slots[dlr::slot_index(1, k)];
            bool wait_arr = false;
            assert(ch.begin_send(round, ch.capacity, wait_arr) == dlr::STATUS_OK);
            assert(wait_arr == (round > 0));
            ch.commit_send(ch.capacity, true);
        }
        // Receive Lane 0 (epoch=round): boundary first (3), then taps (0,1,2).
        for (int k : {3, 0, 1, 2}) {
            auto& ch = slots[dlr::slot_index(0, k)];
            assert(ch.begin_receive(round, ch.capacity) == dlr::STATUS_OK);
            ch.commit_receive(true);
        }
    }
    // Drain final Lane 1 (epoch=19).
    for (int k : {3, 0, 1, 2}) {
        auto& ch = slots[dlr::slot_index(1, k)];
        assert(ch.begin_receive(19, ch.capacity) == dlr::STATUS_OK);
        ch.commit_receive(true);
    }
    for (int i = 0; i < 8; ++i) {
        assert(slots[i].state == dlr::STATE_TAKEN);
        assert(slots[i].next_epoch == 20);
    }

    // Verify lane-epoch harmonization after partial-send abort on Lane 0 only:
    // Lane 0 sends tap0 only then aborts; Lane 1 remains untouched at epoch 20.
    bool wait_arr = false;
    assert(slots[dlr::slot_index(0, dlr::KIND_TAP0)].begin_send(20, dlr::DEFAULT_TAP_BYTES, wait_arr) == dlr::STATUS_OK);
    assert(wait_arr);
    slots[dlr::slot_index(0, dlr::KIND_TAP0)].commit_send(dlr::DEFAULT_TAP_BYTES, true);
    uint64_t max_ep = 0;
    for (int k = 0; k < 4; ++k) {
        auto& ch = slots[dlr::slot_index(0, k)];
        ch.reset_after_drain();
        if (ch.next_epoch > max_ep) max_ep = ch.next_epoch;
    }
    for (int k = 0; k < 4; ++k) {
        slots[dlr::slot_index(0, k)].next_epoch = max_ep;
        assert(slots[dlr::slot_index(0, k)].next_epoch == 21);
        assert(slots[dlr::slot_index(0, k)].state == dlr::STATE_FREE);
        assert(slots[dlr::slot_index(1, k)].next_epoch == 20);
    }
}

int main() {
    test_slot_isolation_and_geometry();
    test_strict_event_epoch_and_drain_fsm();
    test_interleaved_two_lane_bank();
    std::printf("dual_lane_cpu_test: ALL PASS\n");
    return 0;
}
