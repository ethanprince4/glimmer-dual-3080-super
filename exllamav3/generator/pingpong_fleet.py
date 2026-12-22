"""Stage-5 Alternating Dual-GPU Ping-Pong Subagent Fleet Scheduler & Relay Driver.

Combines Track 1 (`dual_lane.cu/.cuh`, `pipeline_model.py`) and Track 4
(`fleet_model.py`, `DESIGN.md`) on top of Stage 4 (`packed_tree.py`):

  - Alternates two packed cohorts (even/odd physical slots, e.g. two 2x8 cohorts
    for a 4-agent fleet) across a 2-GPU K=31 pipeline split: GPU 0 computes layers
    0..30 for Cohort B while GPU 1 verifies + samples + drafts Cohort A.
  - Uses `dual_lane_relay.dll` (2.13 MB portable pinned host staging, ZERO P2P,
    bridge slots 0..3 for Lane 0 / Cohort A and 4..7 for Lane 1 / Cohort B).
  - Strict ChannelFSM event/epoch ordering: never waits on an unrecorded event,
    always drains both streams before prefill, cancel, clear_queue, disk flush,
    or close.
  - Strictly gated behind `EXL3_PINGPONG_FLEET=1` (default OFF -> zero change
    to Stage 4 behavior).
  - No torch/CUDA imports at module load time so CPU planning, partitioning,
    and state-machine verification run purely on CPU.
"""
from __future__ import annotations

import ctypes as ct
import os
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any, Callable

try:
    from .packed_tree import Layout, Round, restore_suffix, widths
except ImportError:
    from packed_tree import Layout, Round, restore_suffix, widths

try:
    from . import pingpong_graph as _ppg
except ImportError:
    import importlib.util as _ilu
    import sys as _sys
    _ppg_spec = _ilu.spec_from_file_location("pingpong_graph", Path(__file__).with_name("pingpong_graph.py"))
    _ppg = _ilu.module_from_spec(_ppg_spec)
    _sys.modules[_ppg_spec.name] = _ppg  # dataclasses resolve their module through sys.modules
    _ppg_spec.loader.exec_module(_ppg)

try:
    from ..constants import PAGE_SIZE as _EXL3_PAGE_SIZE
except ImportError:
    _EXL3_PAGE_SIZE = 256


# =========================================================================
# ABI & Geometry Constants (must match dual_lane_state.h exactly)
# =========================================================================

ABI_VERSION            = 0x00050001
NUM_LANES              = 2
KINDS_PER_LANE         = 4
TOTAL_SLOTS            = NUM_LANES * KINDS_PER_LANE  # 8 slots: 0..3 (Lane 0), 4..7 (Lane 1)

KIND_TAP0              = 0
KIND_TAP1              = 1
KIND_TAP2              = 2
KIND_BOUNDARY          = 3

STATE_EMPTY            = 0
STATE_FREE             = 1
STATE_SENT             = 2
STATE_TAKEN            = 3
STATE_BROKEN           = 4

STATUS_OK              = 0
STATUS_ERR_INVALID     = -1
STATUS_ERR_STATE       = -2
STATUS_ERR_EPOCH       = -3
STATUS_ERR_SIZE        = -4
STATUS_ERR_CUDA        = -5
STATUS_ERR_DRAIN       = -6

TAP_BYTES              = 32 * 6656 * 2             # 212,992 B (fp16)
BOUNDARY_BYTES         = 32 * 6656 * 4             # 425,984 B (fp32)
LANE_BYTES             = 3 * TAP_BYTES + BOUNDARY_BYTES  # 1,064,960 B
TOTAL_PINNED_BYTES     = 2 * LANE_BYTES            # 2,129,920 B (~2.03 MiB / 2.13 MB)

EXPECTED_DLL_EXPORTS = (
    "dlr_abi_version",
    "dlr_channel_epoch",
    "dlr_channel_state",
    "dlr_copy_stream",
    "dlr_create",
    "dlr_default_boundary_bytes",
    "dlr_default_lane_bytes",
    "dlr_default_tap_bytes",
    "dlr_default_total_bytes",
    "dlr_destroy",
    "dlr_drain",
    "dlr_fence_source",
    "dlr_last_error",
    "dlr_receive",
    "dlr_reset_after_drain",
    "dlr_send",
    "dlr_slot_index",
    "dlr_total_pinned_bytes",
)


# =========================================================================
# Feature Gating & Helpers
# =========================================================================

def pingpong_enabled() -> bool:
    return os.getenv("EXL3_PINGPONG_FLEET", "0").strip().lower() in ("1", "true", "yes", "on")


def pingpong_min_jobs() -> int:
    raw = os.getenv("EXL3_PINGPONG_MIN_JOBS", "2").strip()
    val = int(raw)
    if not 2 <= val <= 10:
        raise ValueError("EXL3_PINGPONG_MIN_JOBS must be between 2 and 10")
    return val


def pingpong_split_layer() -> int:
    raw = os.getenv("EXL3_PINGPONG_SPLIT_LAYER", "0").strip()
    val = int(raw)
    if val < 0:
        raise ValueError("EXL3_PINGPONG_SPLIT_LAYER must be >= 0")
    return val


def pingpong_sync_fence() -> bool:
    """GPU-side fence after each relay send (`dlr_fence_source` = cudaStreamWaitEvent(producer, copied):
    GPU 0 stalls until the D2H finished; the host never blocks). Not needed for memory safety: every
    relay source is a fresh allocation (graph outputs are cloned) held in `Ticket.src_refs` /
    `LaneBank.prev_src_refs` until a host sync that follows its consumer-side receive."""
    return os.getenv("EXL3_PINGPONG_SYNC_FENCE", "0") == "1"


def _env_on(name: str, default: str = "1") -> bool:
    return os.getenv(name, default).strip().lower() not in ("0", "", "false", "no", "off")


def bridge_slot(lane: int, kind: int) -> int:
    """Lane 0 owns bridge slots 0..3; Lane 1 owns bridge slots 4..7."""
    if lane not in (0, 1) or kind not in (0, 1, 2, 3):
        raise ValueError(f"invalid relay lane={lane} or kind={kind}")
    return lane * KINDS_PER_LANE + kind


def lane_bridge_slots(lane: int) -> tuple[int, int, int, int]:
    if lane not in (0, 1):
        raise ValueError(f"invalid lane={lane}")
    base = lane * KINDS_PER_LANE
    return (base, base + 1, base + 2, base + 3)


def cohort_slots(n: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Canonical even/odd cohort partitioning for 2..10 active jobs (Track 4 contract)."""
    if not 2 <= n <= 10:
        raise ValueError("two alternating cohorts require 2..10 jobs")
    return tuple(range(0, n, 2)), tuple(range(1, n, 2))


def _job_slot_id(job: Any, fallback: int) -> int:
    rs = getattr(job, "recurrent_state", None)
    target = getattr(rs, "target", None) if rs is not None else None
    slot = getattr(target, "slot", None)
    return int(slot) if slot is not None else fallback


def _job_draft_slot_id(job: Any, fallback: int) -> int:
    rs = getattr(job, "recurrent_state", None)
    draft = getattr(rs, "draft", None) if rs is not None else None
    slot = getattr(draft, "slot", None)
    return int(slot) if slot is not None else fallback


def partition_cohorts(
    jobs: list[Any],
    prev_assignment: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
    delivered_tokens: dict[int, int] | None = None,
) -> tuple[list[Any], list[Any]]:
    """Partition 2..10 ready jobs into two strictly disjoint, balanced cohorts (Lane 0, Lane 1).

    Invariants:
      - 1 <= len(lane0) <= 5 and 1 <= len(lane1) <= 5, |len(lane0) - len(lane1)| <= 1.
      - Stable physical slot ownership: never swaps a job's physical SWA slot.
      - Sticky membership while the exact active job set is unchanged.
      - At drained rebalances: prefers canonical even/odd physical slot parity when balanced;
        for odd counts with delivered_tokens deficit tracking, gives the smaller (higher
        per-job throughput) cohort to the lowest-delivered jobs; for sparse same-parity slot
        sets (e.g. {0, 2, 4, 6}), falls back to rank-parity so both lanes stay balanced.
    """
    n = len(jobs)
    if not 2 <= n <= 10:
        raise ValueError(f"ping-pong cohorts require 2..10 jobs, got {n}")

    by_id = {id(j): j for j in jobs}
    if len(by_id) != n:
        raise ValueError("duplicate job instance in ready batch")

    slots = [_job_slot_id(j, idx) for idx, j in enumerate(jobs)]
    if len(set(slots)) != n:
        raise ValueError("duplicate physical target SWA slot across jobs")

    # Sticky lane membership during steady state (same job set).
    if prev_assignment is not None:
        p0, p1 = prev_assignment
        if set(p0).isdisjoint(p1) and set(p0) | set(p1) == set(by_id):
            if 1 <= len(p0) <= 5 and 1 <= len(p1) <= 5 and abs(len(p0) - len(p1)) <= 1:
                return [by_id[jid] for jid in p0], [by_id[jid] for jid in p1]

    indexed = sorted(enumerate(jobs), key=lambda pair: (_job_slot_id(pair[1], pair[0]), pair[0]))
    ordered = [j for _, j in indexed]
    ordered_slots = [_job_slot_id(j, i) for i, j in indexed]

    even_jobs = [j for j, s in zip(ordered, ordered_slots) if s % 2 == 0]
    odd_jobs = [j for j, s in zip(ordered, ordered_slots) if s % 2 == 1]

    # When odd count (e.g. 2+1 or 3+2) and delivered-token deficit exists, assign the smaller
    # (faster per-job) lane to the lowest-delivered jobs at the drained boundary.
    if n % 2 == 1 and delivered_tokens:
        deficit_ordered = sorted(
            ordered,
            key=lambda j: (delivered_tokens.get(id(j), 0), _job_slot_id(j, 0)),
        )
        small_n = n // 2
        lane1 = sorted(deficit_ordered[:small_n], key=lambda j: _job_slot_id(j, 0))
        lane1_ids = {id(j) for j in lane1}
        lane0 = [j for j in ordered if id(j) not in lane1_ids]
    elif (
        1 <= len(even_jobs) <= 5
        and 1 <= len(odd_jobs) <= 5
        and abs(len(even_jobs) - len(odd_jobs)) <= 1
    ):
        lane0, lane1 = even_jobs, odd_jobs
    else:
        a_idx, b_idx = cohort_slots(n)
        lane0 = [ordered[i] for i in a_idx]
        lane1 = [ordered[i] for i in b_idx]

    # Paranoid disjointness verification on both job IDs and physical slots.
    ids0 = {id(j) for j in lane0}
    ids1 = {id(j) for j in lane1}
    assert ids0.isdisjoint(ids1), "job assigned to both ping-pong lanes"
    slots0 = {_job_slot_id(j, -1) for j in lane0}
    slots1 = {_job_slot_id(j, -2) for j in lane1}
    assert slots0.isdisjoint(slots1), "physical target SWA slot shared across ping-pong lanes"
    assert 1 <= len(lane0) <= 5 and 1 <= len(lane1) <= 5
    return lane0, lane1


# =========================================================================
# Relay Backends: Pure-CPU Simulated Mirror + Native C ABI DLL Wrapper
# =========================================================================

@dataclass
class _SimChannel:
    slot: int
    lane: int
    kind: int
    capacity: int
    state: int = STATE_FREE
    inflight_bytes: int = 0
    next_epoch: int = 0
    ready_recorded: bool = False
    copied_recorded: bool = False
    arrived_recorded: bool = False
    pinned_payload: Any = None


class SimulatedDualLaneRelay:
    """100% faithful pure-CPU mirror of dual_lane_state.h + dual_lane_relay.cu.

    Tracks every event record, stream wait, D2H/H2D transfer, fence, drain,
    and close, asserting strict event/epoch ordering with ZERO GPU runtime.
    """

    def __init__(
        self,
        src_dev: int = 0,
        dst_dev: int = 1,
        tap_bytes: int = TAP_BYTES,
        boundary_bytes: int = BOUNDARY_BYTES,
    ):
        if src_dev == dst_dev or src_dev < 0 or dst_dev < 0:
            raise ValueError("relay requires two distinct non-negative devices")
        if tap_bytes <= 0 or boundary_bytes <= 0:
            raise ValueError("relay channel sizes must be positive")
        self.src_dev = src_dev
        self.dst_dev = dst_dev
        self.tap_bytes = tap_bytes
        self.boundary_bytes = boundary_bytes
        self.total_pinned_bytes = 2 * (3 * tap_bytes + boundary_bytes)
        self.closed = False
        self.copy_stream = ("copy_d2h", src_dev)
        self.ops: list[tuple[Any, ...]] = []
        self.wait_on_unrecorded_attempts = 0
        self.slots: list[_SimChannel] = []
        for lane in range(NUM_LANES):
            for kind in range(KINDS_PER_LANE):
                cap = boundary_bytes if kind == KIND_BOUNDARY else tap_bytes
                self.slots.append(_SimChannel(bridge_slot(lane, kind), lane, kind, cap))

    def _ch(self, lane: int, kind: int) -> _SimChannel:
        if self.closed:
            raise RuntimeError("relay is closed")
        return self.slots[bridge_slot(lane, kind)]

    def channel_state(self, lane: int, kind: int) -> int:
        if self.closed:
            return STATE_EMPTY
        return self.slots[bridge_slot(lane, kind)].state

    def channel_epoch(self, lane: int, kind: int) -> int:
        if self.closed:
            return 0
        return self.slots[bridge_slot(lane, kind)].next_epoch

    def has_inflight_dma(self) -> bool:
        return any(ch.state == STATE_SENT for ch in self.slots)

    def send(
        self,
        lane: int,
        kind: int,
        epoch: int,
        src_obj: Any,
        nbytes: int,
        producer_stream: Any,
        copy_stream: Any = None,
    ) -> int:
        ch = self._ch(lane, kind)
        if producer_stream is None or src_obj is None:
            raise ValueError("send requires non-null src and producer_stream")
        bytes_ = ch.capacity if nbytes == 0 else nbytes
        if ch.state not in (STATE_FREE, STATE_TAKEN):
            raise RuntimeError(f"send rejected on slot {ch.slot}: state={ch.state}")
        if epoch != ch.next_epoch:
            raise RuntimeError(f"send epoch mismatch on slot {ch.slot}: got {epoch}, expected {ch.next_epoch}")
        if not 0 < bytes_ <= ch.capacity:
            raise ValueError(f"send size {bytes_} out of range (1..{ch.capacity}) on slot {ch.slot}")

        copy = self.copy_stream if copy_stream is None else copy_stream
        wait_arrived = (ch.state == STATE_TAKEN and ch.arrived_recorded)

        ch.ready_recorded = True
        self.ops.append(("record_ready", ch.slot, lane, kind, epoch, producer_stream))
        if wait_arrived:
            if not ch.arrived_recorded:
                self.wait_on_unrecorded_attempts += 1
                raise AssertionError("BUG: wait on unrecorded arrived event")
            self.ops.append(("wait_arrived", ch.slot, lane, kind, epoch, copy))
        if not ch.ready_recorded:
            self.wait_on_unrecorded_attempts += 1
            raise AssertionError("BUG: wait on unrecorded ready event")
        self.ops.append(("wait_ready", ch.slot, lane, kind, epoch, copy))
        # Copy snapshot into simulated portable pinned host staging.
        ch.pinned_payload = src_obj.clone() if hasattr(src_obj, "clone") else src_obj
        ch.inflight_bytes = bytes_
        ch.copied_recorded = True
        ch.state = STATE_SENT
        self.ops.append(("d2h", ch.slot, lane, kind, epoch, bytes_, copy))
        self.ops.append(("record_copied", ch.slot, lane, kind, epoch, copy))
        return ch.slot

    def fence_source(self, lane: int, kind: int, producer_stream: Any) -> None:
        ch = self._ch(lane, kind)
        if producer_stream is None:
            raise ValueError("fence_source requires producer_stream")
        if ch.state not in (STATE_SENT, STATE_TAKEN) or not ch.copied_recorded:
            self.wait_on_unrecorded_attempts += 1
            raise RuntimeError(f"fence_source rejected on slot {ch.slot}: copied not recorded")
        self.ops.append(("fence_source", ch.slot, lane, kind, ch.next_epoch, producer_stream))

    def receive(
        self,
        lane: int,
        kind: int,
        epoch: int,
        dst_obj: Any,
        nbytes: int,
        consumer_stream: Any,
    ) -> Any:
        ch = self._ch(lane, kind)
        if consumer_stream is None:
            raise ValueError("receive requires consumer_stream")
        bytes_ = ch.inflight_bytes if nbytes == 0 else nbytes
        if ch.state != STATE_SENT or not ch.copied_recorded:
            self.wait_on_unrecorded_attempts += 1
            raise RuntimeError(f"receive rejected on slot {ch.slot}: state={ch.state} (copied not sent)")
        if epoch != ch.next_epoch:
            raise RuntimeError(f"receive epoch mismatch on slot {ch.slot}: got {epoch}, expected {ch.next_epoch}")
        if bytes_ == 0 or bytes_ != ch.inflight_bytes:
            raise ValueError(f"receive size mismatch on slot {ch.slot}: got {bytes_}, inflight {ch.inflight_bytes}")

        self.ops.append(("wait_copied", ch.slot, lane, kind, epoch, consumer_stream))
        payload = ch.pinned_payload
        if dst_obj is not None and hasattr(dst_obj, "copy_") and payload is not None:
            dst_obj.copy_(payload)
            out = dst_obj
        else:
            out = payload
        ch.inflight_bytes = 0
        ch.arrived_recorded = True
        ch.next_epoch += 1
        ch.state = STATE_TAKEN
        self.ops.append(("h2d", ch.slot, lane, kind, epoch, bytes_, consumer_stream))
        self.ops.append(("record_arrived", ch.slot, lane, kind, epoch, consumer_stream))
        return out

    def drain(self, producer_stream: Any = None, consumer_stream: Any = None) -> None:
        if self.closed:
            return
        self.ops.append(("drain", producer_stream, self.copy_stream, consumer_stream))

    def reset_after_drain(self, producer_stream: Any = None, consumer_stream: Any = None) -> None:
        self.drain(producer_stream, consumer_stream)
        for lane in range(NUM_LANES):
            max_epoch = 0
            for kind in range(KINDS_PER_LANE):
                ch = self.slots[bridge_slot(lane, kind)]
                if ch.state in (STATE_SENT, STATE_BROKEN):
                    ch.next_epoch += 1
                ch.inflight_bytes = 0
                ch.ready_recorded = False
                ch.copied_recorded = False
                ch.arrived_recorded = False
                ch.pinned_payload = None
                ch.state = STATE_FREE
                if ch.next_epoch > max_epoch:
                    max_epoch = ch.next_epoch
            for kind in range(KINDS_PER_LANE):
                ch = self.slots[bridge_slot(lane, kind)]
                if ch.state != STATE_EMPTY:
                    ch.next_epoch = max_epoch
        self.ops.append(("reset_after_drain",))

    def destroy(self, require_drained: bool = False) -> None:
        if self.closed:
            return
        if require_drained and self.has_inflight_dma():
            raise RuntimeError("cannot destroy relay while DMA is still in flight; drain first")
        self.drain()
        for ch in self.slots:
            ch.state = STATE_EMPTY
            ch.inflight_bytes = 0
            ch.ready_recorded = False
            ch.copied_recorded = False
            ch.arrived_recorded = False
            ch.pinned_payload = None
        self.closed = True
        self.ops.append(("destroy",))


class NativeDualLaneRelay:
    """ctypes wrapper around compiled sm_86 `dual_lane_relay.dll` (ZERO P2P)."""

    # dlr_drain runs cudaStreamSynchronize on producer, internal copy and consumer streams.
    drain_syncs_streams = True

    def __init__(
        self,
        src_dev: int = 0,
        dst_dev: int = 1,
        tap_bytes: int = TAP_BYTES,
        boundary_bytes: int = BOUNDARY_BYTES,
        dll_path: str | Path | None = None,
    ):
        path = Path(dll_path) if dll_path else self.default_dll_path()
        if not path.is_file():
            raise FileNotFoundError(f"dual_lane_relay.dll not found at {path}")
        self._lib = ct.CDLL(str(path))
        self._bind_signatures()
        ver = int(self._lib.dlr_abi_version())
        if ver != ABI_VERSION:
            raise RuntimeError(f"dual_lane_relay.dll ABI mismatch: got 0x{ver:08x}, expected 0x{ABI_VERSION:08x}")

        self.src_dev = int(src_dev)
        self.dst_dev = int(dst_dev)
        self.tap_bytes = int(tap_bytes)
        self.boundary_bytes = int(boundary_bytes)
        self._bank = ct.c_void_p()
        rc = self._lib.dlr_create(
            self.src_dev, self.dst_dev, self.tap_bytes, self.boundary_bytes, ct.byref(self._bank)
        )
        self._check(rc, "dlr_create")
        self.total_pinned_bytes = int(self._lib.dlr_total_pinned_bytes(self._bank))
        self.closed = False

    @staticmethod
    def default_dll_path() -> Path:
        env = os.getenv("EXL3_DUAL_LANE_RELAY_DLL")
        if env:
            return Path(env)
        return Path(__file__).resolve().with_name(("dual_lane_relay.dll" if __import__("os").name == "nt" else "dual_lane_relay.so"))

    def _bind_signatures(self) -> None:
        lib = self._lib
        lib.dlr_abi_version.argtypes = []
        lib.dlr_abi_version.restype = ct.c_uint32
        lib.dlr_slot_index.argtypes = [ct.c_int32, ct.c_int32]
        lib.dlr_slot_index.restype = ct.c_int32
        lib.dlr_default_tap_bytes.argtypes = []
        lib.dlr_default_tap_bytes.restype = ct.c_uint64
        lib.dlr_default_boundary_bytes.argtypes = []
        lib.dlr_default_boundary_bytes.restype = ct.c_uint64
        lib.dlr_default_lane_bytes.argtypes = []
        lib.dlr_default_lane_bytes.restype = ct.c_uint64
        lib.dlr_default_total_bytes.argtypes = []
        lib.dlr_default_total_bytes.restype = ct.c_uint64
        lib.dlr_last_error.argtypes = []
        lib.dlr_last_error.restype = ct.c_char_p
        lib.dlr_create.argtypes = [ct.c_int32, ct.c_int32, ct.c_uint64, ct.c_uint64, ct.POINTER(ct.c_void_p)]
        lib.dlr_create.restype = ct.c_int32
        lib.dlr_destroy.argtypes = [ct.c_void_p]
        lib.dlr_destroy.restype = ct.c_int32
        lib.dlr_send.argtypes = [
            ct.c_void_p, ct.c_int32, ct.c_int32, ct.c_uint64,
            ct.c_void_p, ct.c_uint64, ct.c_void_p, ct.c_void_p,
        ]
        lib.dlr_send.restype = ct.c_int32
        lib.dlr_fence_source.argtypes = [ct.c_void_p, ct.c_int32, ct.c_int32, ct.c_void_p]
        lib.dlr_fence_source.restype = ct.c_int32
        lib.dlr_receive.argtypes = [
            ct.c_void_p, ct.c_int32, ct.c_int32, ct.c_uint64,
            ct.c_void_p, ct.c_uint64, ct.c_void_p,
        ]
        lib.dlr_receive.restype = ct.c_int32
        lib.dlr_drain.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p]
        lib.dlr_drain.restype = ct.c_int32
        lib.dlr_reset_after_drain.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p]
        lib.dlr_reset_after_drain.restype = ct.c_int32
        lib.dlr_channel_state.argtypes = [ct.c_void_p, ct.c_int32, ct.c_int32]
        lib.dlr_channel_state.restype = ct.c_int32
        lib.dlr_channel_epoch.argtypes = [ct.c_void_p, ct.c_int32, ct.c_int32]
        lib.dlr_channel_epoch.restype = ct.c_uint64
        lib.dlr_total_pinned_bytes.argtypes = [ct.c_void_p]
        lib.dlr_total_pinned_bytes.restype = ct.c_uint64
        lib.dlr_copy_stream.argtypes = [ct.c_void_p]
        lib.dlr_copy_stream.restype = ct.c_void_p

    def _check(self, rc: int, op: str) -> None:
        if rc != STATUS_OK:
            msg = self._lib.dlr_last_error()
            detail = msg.decode("utf8", errors="replace") if msg else f"status={rc}"
            raise RuntimeError(f"{op}: {detail}")

    @staticmethod
    def _ptr(obj: Any) -> int:
        if obj is None:
            return 0
        if isinstance(obj, int):
            return obj
        if hasattr(obj, "cuda_stream"):
            return int(obj.cuda_stream)
        if hasattr(obj, "data_ptr"):
            return int(obj.data_ptr())
        raise TypeError(f"cannot extract pointer from {type(obj).__name__}")

    def channel_state(self, lane: int, kind: int) -> int:
        if self.closed or not self._bank:
            return STATE_EMPTY
        return int(self._lib.dlr_channel_state(self._bank, lane, kind))

    def channel_epoch(self, lane: int, kind: int) -> int:
        if self.closed or not self._bank:
            return 0
        return int(self._lib.dlr_channel_epoch(self._bank, lane, kind))

    def send(
        self,
        lane: int,
        kind: int,
        epoch: int,
        src_obj: Any,
        nbytes: int,
        producer_stream: Any,
        copy_stream: Any = None,
    ) -> int:
        rc = self._lib.dlr_send(
            self._bank, lane, kind, int(epoch),
            self._ptr(src_obj), int(nbytes),
            self._ptr(producer_stream), self._ptr(copy_stream),
        )
        self._check(rc, f"dlr_send(lane={lane},kind={kind},epoch={epoch})")
        return bridge_slot(lane, kind)

    def fence_source(self, lane: int, kind: int, producer_stream: Any) -> None:
        rc = self._lib.dlr_fence_source(self._bank, lane, kind, self._ptr(producer_stream))
        self._check(rc, f"dlr_fence_source(lane={lane},kind={kind})")

    def receive(
        self,
        lane: int,
        kind: int,
        epoch: int,
        dst_obj: Any,
        nbytes: int,
        consumer_stream: Any,
    ) -> Any:
        rc = self._lib.dlr_receive(
            self._bank, lane, kind, int(epoch),
            self._ptr(dst_obj), int(nbytes),
            self._ptr(consumer_stream),
        )
        self._check(rc, f"dlr_receive(lane={lane},kind={kind},epoch={epoch})")
        return dst_obj

    def drain(self, producer_stream: Any = None, consumer_stream: Any = None) -> None:
        if self.closed or not self._bank:
            return
        rc = self._lib.dlr_drain(self._bank, self._ptr(producer_stream), self._ptr(consumer_stream))
        self._check(rc, "dlr_drain")

    def reset_after_drain(self, producer_stream: Any = None, consumer_stream: Any = None) -> None:
        if self.closed or not self._bank:
            return
        rc = self._lib.dlr_reset_after_drain(self._bank, self._ptr(producer_stream), self._ptr(consumer_stream))
        self._check(rc, "dlr_reset_after_drain")

    def destroy(self, require_drained: bool = False) -> None:
        if self.closed or not self._bank:
            return
        rc = self._lib.dlr_destroy(self._bank)
        self._bank = ct.c_void_p()
        self.closed = True
        self._check(rc, "dlr_destroy")


# =========================================================================
# Pipeline Cut & Per-Lane Isolated Storage
# =========================================================================

@dataclass(frozen=True)
class PipelineCut:
    """Resolved 2-GPU pipeline split directly from model.fwd_modules (never hardcoded index 31)."""
    src_device: Any
    dst_device: Any
    cut_idx: int
    end_idx: int
    cut_layer_idx: int | None = None
    split_idx: int | None = None

    @classmethod
    def resolve(cls, model: Any, draft_model: Any, split_layer: int = 0) -> PipelineCut | None:
        modules = getattr(model, "fwd_modules", None)
        if not modules or getattr(model, "loaded_tp", False):
            return None
        stages: list[tuple[Any, int, int | None]] = []
        for i, (mod, _, _) in enumerate(modules):
            dev = getattr(mod, "device", None)
            if dev is None or getattr(dev, "type", None) != "cuda":
                continue
            if not stages or stages[-1][0] != dev:
                if any(s[0] == dev for s in stages):
                    return None
                stages.append((dev, i if stages else 0, None))
        if len(stages) != 2:
            return None
        src_dev, _, _ = stages[0]
        dst_dev, cut_idx, _ = stages[1]
        end_idx = len(modules)

        # Draft model must live on dst_dev (GPU 1) so GPU 0 stays 100% dedicated to prefix layers.
        draft_mods = getattr(draft_model, "fwd_modules", None)
        if draft_mods:
            d_devs = {
                getattr(m, "device", None)
                for m, _, _ in draft_mods
                if getattr(m, "device", None) is not None and getattr(m.device, "type", None) == "cuda"
            }
            if d_devs != {dst_dev}:
                return None

        cut_layer_idx = getattr(modules[cut_idx][0], "layer_idx", None)
        split_idx = None
        if split_layer > 0:
            for i in range(cut_idx + 1, end_idx):
                mod = modules[i][0]
                if getattr(mod, "layer_idx", None) == split_layer and getattr(mod, "device", None) == dst_dev:
                    split_idx = i
                    break
            if split_idx is None:
                raise ValueError(
                    f"EXL3_PINGPONG_SPLIT_LAYER={split_layer} is not a legal GPU 1 block boundary "
                    f"(cut_layer={cut_layer_idx})"
                )

        return cls(
            src_device=src_dev,
            dst_device=dst_dev,
            cut_idx=cut_idx,
            end_idx=end_idx,
            cut_layer_idx=cut_layer_idx,
            split_idx=split_idx,
        )


class _TapRelayList(list):
    """Intercepts TransformerBlock's `params['export_states'].append(x_exp)` without patching transformer.py.

    GPU 0 taps (layers 1, 13, 25 -> kinds 0, 1, 2) immediately fire async D2H via DualLaneRelay
    on the lane's isolated bridge slots (0..2 for Lane 0, 4..6 for Lane 1) and fence producer_stream,
    while holding `src` alive in `src_refs` until hardware completion. GPU 1 taps (layers 37, 49)
    stay local on dst_device with zero copy.
    """

    def __init__(
        self,
        relay: Any,
        lane_bank: LaneBank,
        epoch: int,
        src_device: Any,
        dst_device: Any,
        producer_stream: Any,
        src_refs: list[Any],
        alloc_dst_fn: Callable[[Any, int], Any] | None = None,
        sync_fence: bool | None = None,
    ):
        super().__init__()
        self.relay = relay
        self.lane_bank = lane_bank
        self.epoch = epoch
        self.src_device = src_device
        self.dst_device = dst_device
        self.producer_stream = producer_stream
        self.src_refs = src_refs
        self._alloc_dst_fn = alloc_dst_fn
        self.sync_fence = pingpong_sync_fence() if sync_fence is None else bool(sync_fence)
        self.pending_receives: list[tuple[int, int, int, Any]] = []  # (list_idx, kind, nbytes, dst_buf)
        self.remote_count = 0
        self.received = False

    def append(self, x_exp: Any) -> None:
        x_dev = getattr(x_exp, "device", None)
        is_remote = x_dev is not None and x_dev != self.dst_device and getattr(x_dev, "type", None) != "cpu"
        if not is_remote:
            super().append(x_exp)
            return

        kind = self.remote_count
        if kind >= 3:
            raise RuntimeError(f"unexpected >3 remote GPU 0 taps (got tap #{kind})")
        self.remote_count += 1

        src = x_exp.contiguous() if hasattr(x_exp, "contiguous") else x_exp
        self.src_refs.append(src)
        nbytes = int(src.numel() * src.element_size()) if hasattr(src, "numel") else TAP_BYTES

        self.relay.send(self.lane_bank.lane_id, kind, self.epoch, src, nbytes, self.producer_stream)
        if self.sync_fence:
            self.relay.fence_source(self.lane_bank.lane_id, kind, self.producer_stream)

        if self._alloc_dst_fn is not None:
            dst_buf = self._alloc_dst_fn(src, kind)
        else:
            dst_buf = self.lane_bank.get_tap_dst_view(kind, src, self.dst_device)

        list_idx = len(self)
        self.pending_receives.append((list_idx, kind, nbytes, dst_buf))
        super().append(dst_buf)

    def receive_all(self, consumer_stream: Any) -> None:
        if self.received:
            return
        for list_idx, kind, nbytes, dst_buf in self.pending_receives:
            out = self.relay.receive(self.lane_bank.lane_id, kind, self.epoch, dst_buf, nbytes, consumer_stream)
            if out is not None:
                self[list_idx] = out
        self.received = True


@dataclass
class ReadyDraft:
    lane: int
    jobs: list[Any]
    job_ids: tuple[int, ...]
    slot_ids: tuple[int, ...]
    layout: Layout
    parents: list[list[int]]
    draft_ids: Any          # [batch, width-1] drafted tokens (excluding anchor)
    full_ids: Any           # [batch, width] anchor + drafted tokens
    window: int
    # Lazy readback (EXL3_PINGPONG_LAZY_DRAFT_SYNC=1): (event, parents_host, batch_ids). `parents` and
    # `full_ids` are filled by `PingPongFleetCoordinator._resolve_ready_draft` right before launch.
    pending: Any = None


@dataclass
class Ticket:
    ticket_id: int
    lane: int
    epoch: int
    jobs: list[Any]
    job_ids: tuple[int, ...]
    slot_ids: tuple[int, ...]
    bases: list[int]
    layout: Layout
    round_obj: Round
    rect_input_ids: Any
    block_index: Any
    cache_seqlens: Any
    positions: Any
    batch_states: list[Any]
    params: dict[str, Any]
    page_kvp_snapshots: list[list[tuple[Any, int, bool]]]
    tap_relay_list: _TapRelayList
    boundary_bytes: int
    boundary_shape: tuple[int, ...]
    boundary_dtype: Any
    src_refs: list[Any]
    begin_ms: float


class LaneBank:
    """Isolated per-lane mutable buffers, staging arenas, and graph-keyed device metadata.

    Lane 0 (Cohort A) and Lane 1 (Cohort B) NEVER share any buffer, arena, pinned staging
    tensor, turn counter, or bridge slot range (0..3 vs 4..7). Because `packed_buffers[dev]`
    has distinct data pointers per lane, `bc_attn` graph caches automatically isolate lanes.
    """

    def __init__(self, lane_id: int):
        if lane_id not in (0, 1):
            raise ValueError(f"lane_id must be 0 or 1, got {lane_id}")
        self.lane_id = lane_id
        self.bridge_slots = lane_bridge_slots(lane_id)
        self.epoch = 0
        self.packed_turn = 0

        # Isolated Round.prepare / Round.finish buffers (replaces generator._packed_* singletons).
        self.packed_buffers: dict[Any, Any] = {}
        self.packed_maps: dict[Any, Any] = {}
        self.packed_meta_host: Any = None
        self.packed_pos_host: Any = None
        self.packed_pos_buffers: dict[Any, Any] = {}
        self.packed_sample_pinned: Any = None

        # Isolated staging arenas & draft pinned buffers.
        self.stage_arenas: dict[Any, Any] = {}
        self.staging_buffers: dict[Any, Any] = {}
        self.draft_input_ids_pinned: Any = None
        self.draft_ids_pinned: Any = None

        # Preallocated GPU 1 receive slabs & optional E-split spill buffer.
        self.boundary_dst_slab: Any = None
        self.tap_dst_slabs: list[Any] = [None, None, None]
        self.v_early_buf: Any = None
        # Lane-private H2D staging for the GPU 0 prefix input (the CPU embedding's own pinned
        # buffer is shared by both lanes and refilled before the other lane's upload is ordered).
        self.prefix_in_host: dict[Any, Any] = {}
        self.prefix_in_dev: dict[Any, Any] = {}

        # In-flight state.
        self.ready_draft: ReadyDraft | None = None
        self.inflight_ticket: Ticket | None = None
        self.prev_src_refs: list[Any] = []

    def next_layout(self, num_jobs: int, budget: int) -> Layout:
        turn = self.packed_turn
        self.packed_turn = turn + 1
        uniform = os.getenv("EXL3_PINGPONG_UNIFORM", "1") != "0"
        return Layout(widths(num_jobs, budget, turn, uniform=uniform))

    def get_tap_dst_view(self, kind: int, src: Any, dst_device: Any) -> Any:
        import torch
        nbytes = int(src.numel() * src.element_size())
        slab = self.tap_dst_slabs[kind]
        if slab is None or slab.numel() < max(nbytes, TAP_BYTES):
            slab = torch.empty(max(nbytes, TAP_BYTES), dtype=torch.uint8, device=dst_device)
            self.tap_dst_slabs[kind] = slab
        return slab[:nbytes].view(src.dtype).view(*src.shape)

    def get_boundary_dst_view(self, shape: tuple[int, ...], dtype: Any, nbytes: int, dst_device: Any) -> Any:
        import torch
        slab = self.boundary_dst_slab
        if slab is None or slab.numel() < max(nbytes, BOUNDARY_BYTES):
            slab = torch.empty(max(nbytes, BOUNDARY_BYTES), dtype=torch.uint8, device=dst_device)
            self.boundary_dst_slab = slab
        return slab[:nbytes].view(dtype).view(*shape)

    def clear_runtime_buffers(self) -> None:
        self.packed_buffers.clear()
        self.packed_maps.clear()
        self.packed_meta_host = None
        self.packed_pos_host = None
        self.packed_pos_buffers.clear()
        self.packed_sample_pinned = None
        self.stage_arenas.clear()
        self.staging_buffers.clear()
        self.draft_input_ids_pinned = None
        self.draft_ids_pinned = None
        self.boundary_dst_slab = None
        self.tap_dst_slabs = [None, None, None]
        self.v_early_buf = None
        self.prefix_in_host.clear()
        self.prefix_in_dev.clear()
        self.ready_draft = None
        self.inflight_ticket = None
        self.prev_src_refs.clear()


# =========================================================================
# Ping-Pong Fleet Coordinator
# =========================================================================

class PingPongFleetCoordinator:
    """Single-coordinator alternating two-cohort (2x8) dual-GPU decode engine.

    Enforces:
      - One ordered compute stream per GPU (`stream_src` on GPU 0, `stream_dst` on GPU 1)
      - Isolated bridge slots (Lane 0: 0..3, Lane 1: 4..7) via DualLaneRelay (ZERO P2P)
      - Disjoint cohorts, disjoint physical SWA slots, disjoint per-lane buffers/arenas
      - Strict drain before prefill, cancel, clear_queue, disk flush, fallback, or close
      - Rollback / quarantine safety on mid-flight cancel or error
    """

    def __init__(
        self,
        generator: Any,
        relay: Any = None,
        cut: PipelineCut | None = None,
        stream_src: Any = None,
        stream_dst: Any = None,
        clock_ms: Callable[[], float] | None = None,
    ):
        self.g = generator
        self.lanes = (LaneBank(0), LaneBank(1))
        self.cut = cut if cut is not None else PipelineCut.resolve(
            generator.model, generator.draft_model, split_layer=pingpong_split_layer()
        )
        self._relay = relay
        self.stream_src = stream_src
        self.stream_dst = stream_dst
        self._clock_ms = clock_ms or (lambda: time.perf_counter() * 1000.0)

        self.ticket_counter = 0
        self.active_assignment: tuple[tuple[int, ...], tuple[int, ...]] | None = None
        self.delivered_tokens: dict[int, int] = {}
        self.cancelled_jobs: set[int] = set()
        self.deferred_results: list[dict[str, Any]] = []
        self.trace_records: deque[dict[str, Any]] = deque(
            maxlen=max(1, int(os.getenv("EXL3_PINGPONG_TRACE_MAX", "4096")))
        )
        self.epoch_start_ms: float | None = None
        self.disabled_by_fault = False
        self.drain_count = 0
        self.soft_release_count = 0
        self.abort_count = 0
        self.quarantined_jobs: list[Any] = []
        self._graphs: Any = None  # PingPongGraphs | False (unavailable) | None (not resolved yet)

    @property
    def has_inflight(self) -> bool:
        return any(lb.inflight_ticket is not None for lb in self.lanes)

    @property
    def inflight_lane(self) -> LaneBank | None:
        for lb in self.lanes:
            if lb.inflight_ticket is not None:
                return lb
        return None

    def take_deferred_results(self) -> list[dict[str, Any]]:
        if not self.deferred_results:
            return []
        out = self.deferred_results
        self.deferred_results = []
        return out

    def _ensure_backend(self) -> bool:
        if self.disabled_by_fault or self.cut is None:
            return False
        if self._relay is None:
            try:
                raw_rows = int(os.getenv("EXL3_PACKED_TREE_ROWS", "32"))
                lane_rows = max(32, min(64, raw_rows))
                self._relay = NativeDualLaneRelay(
                    src_dev=self.cut.src_device.index,
                    dst_dev=self.cut.dst_device.index,
                    tap_bytes=lane_rows * 6656 * 2,
                    boundary_bytes=lane_rows * 6656 * 4,
                )
            except Exception:
                self.disabled_by_fault = True
                return False
        if self.stream_src is None or self.stream_dst is None:
            import torch
            if self.stream_src is None:
                self.stream_src = torch.cuda.Stream(device=self.cut.src_device)
            if self.stream_dst is None:
                self.stream_dst = torch.cuda.Stream(device=self.cut.dst_device)
        return True

    def is_eligible(self, ready_jobs: list[Any], window: int) -> bool:
        if self.disabled_by_fault or not pingpong_enabled() or self.cut is None:
            return False
        mode = os.getenv("EXL3_PACKED_TREE_ROWS", "0")
        tree_on = (
            os.getenv("EXL3_DFLASH2_TREE") in ("16", "32")
            or os.getenv("EXL3_OPT_TREE", "0") not in ("0", "", "false", "False")
            or os.getenv("EXL3_DFLASH2_OPT_TREE", "0") not in ("0", "", "false", "False")
        )
        if mode not in ("15", "16", "30", "32", "48", "60", "64") or not tree_on:
            return False
        min_jobs = pingpong_min_jobs()
        if not min_jobs <= len(ready_jobs) <= 10:
            return False
        g = self.g
        # No concurrent prefill while ping-pong decode is active.
        if any(not j.is_prefill_done() for j in g.active_jobs):
            return False
        if (
            window != 15
            or g.dynamic_draft
            or g.hybrid_draft_tokens
            or g.prev_ids
            or g.sparse_head is not None
            or g.draft_calibrator is not None
            or g.model.loaded_tp
            or type(g.model).__name__ != "MuseGlimmerTextModel"
            or type(g.draft_model).__name__ != "DFlash2Model"
            or g.draft_model.config.block_size != 16
            or not g.target_recurrent
            or not g.draft_recurrent
        ):
            return False
        # Jobs currently owned by an active Ping-Pong lane (inflight_ticket or ready_draft)
        # legitimately have their draft SWA cursor pre-advanced (+16) by _draft_cohort().
        predrafted_ids: set[int] = set()
        for lb in self.lanes:
            tk = lb.inflight_ticket
            if tk is not None:
                for _j in (getattr(tk, "jobs", None) or ()):
                    predrafted_ids.add(id(_j))
            rd = lb.ready_draft
            if rd is not None:
                for _j in (getattr(rd, "jobs", None) or ()):
                    predrafted_ids.add(id(_j))

        seen_target_slots: set[int] = set()
        seen_draft_slots: set[int] = set()
        for job in ready_jobs:
            if (
                len(job.sequences) != 1
                or job.banned_strings
                or job.checkpoint
                or job.embeddings
                or job.new_tokens < 0
                or job.recurrent_state is None
            ):
                return False
            seq = job.sequences[0]
            if id(job) in predrafted_ids:
                tgt_rs = getattr(job.recurrent_state, "target", None)
                settled_ok = (tgt_rs is not None and int(getattr(tgt_rs, "position", -1)) == seq.kv_position)
            else:
                settled_ok = job.recurrent_state.settled_at(seq.kv_position)
            if (
                len(seq.sequence_ids) - seq.kv_position != 1
                or not settled_ok
                or any(type(rs).__name__ != "SWAState" for rs in job.recurrent_state.components)
            ):
                return False
            ts = _job_slot_id(job, -1)
            ds = _job_draft_slot_id(job, -1)
            if ts in seen_target_slots or ds in seen_draft_slots:
                return False
            seen_target_slots.add(ts)
            seen_draft_slots.add(ds)
        return True

    # ------------------------------------------------------------------
    # Low-level Execution Primitives (overridable / mockable for pure CPU)
    # ------------------------------------------------------------------

    @staticmethod
    def _stream_ctx(device: Any, stream: Any):
        """Enter CUDA device + stream context when running with real torch CUDA streams."""
        if hasattr(stream, "cuda_stream"):
            import torch
            class _Ctx:
                def __enter__(self):
                    self._d = torch.cuda.device(device)
                    self._s = torch.cuda.stream(stream)
                    self._d.__enter__()
                    self._s.__enter__()
                    return self
                def __exit__(self, *exc):
                    self._s.__exit__(*exc)
                    self._d.__exit__(*exc)
                    return False
            return _Ctx()
        class _NoopCtx:
            def __enter__(self): return self
            def __exit__(self, *exc): return False
        return _NoopCtx()

    @staticmethod
    def _sync_stream(stream: Any) -> None:
        if stream is not None and hasattr(stream, "synchronize"):
            stream.synchronize()

    @staticmethod
    def _record_event(stream: Any) -> Any:
        """CUDA event on `stream` (None for mock streams: callers then fall back to a stream sync)."""
        if stream is None or not hasattr(stream, "record_event"):
            return None
        return stream.record_event()

    def _resolve_ready_draft(self, lb: LaneBank, draft: ReadyDraft) -> None:
        """Finish a draft's host readback (tree parents, full ids). Idempotent."""
        if draft.pending is None:
            return
        import torch
        event, parents_cpu, batch_ids = draft.pending
        if event is not None:
            event.synchronize()
        else:
            self._sync_stream(self.stream_dst)
        draft.parents = parents_cpu.tolist()
        draft.full_ids = torch.cat([batch_ids, draft.draft_ids], dim=1)
        draft.pending = None
        # stream_dst work up to the draft (incl. the lane's previous tap receives) is complete,
        # so the previous ticket's relay sources can go.
        lb.prev_src_refs.clear()

    # ------------------------------------------------------------------
    # CUDA-graph sections (EXL3_PINGPONG_CUDA_GRAPH=1, see pingpong_graph.py)
    # ------------------------------------------------------------------

    def _prefix_head_idx(self) -> int:
        """Index of the first CUDA module: [0, head) is the CPU embedding run eagerly."""
        head = getattr(self, "_head_idx", None)
        if head is None:
            head = 0
            for i, (mod, _, _) in enumerate(self.g.model.fwd_modules[: self.cut.cut_idx]):
                if getattr(getattr(mod, "device", None), "type", None) == "cuda":
                    head = i
                    break
            self._head_idx = head
        return head

    def _stage_prefix_input(self, lb: LaneBank, x: Any) -> tuple[Any, bool]:
        """Host embedding output -> lane-private pinned copy -> lane-private device buffer on stream_src.

        The embedding's pinned staging buffer is shared by both lanes; copying it out on the host
        right away means the other lane may refill it while this lane's upload is still queued."""
        if getattr(getattr(x, "device", None), "type", None) != "cpu":
            return x, False
        import torch
        key = (tuple(x.shape), x.dtype)
        host = lb.prefix_in_host.get(key)
        dev = lb.prefix_in_dev.get(key)
        if host is None or dev is None:
            if len(lb.prefix_in_host) >= 8:
                lb.prefix_in_host.clear()
                lb.prefix_in_dev.clear()
            host = torch.empty(x.shape, dtype=x.dtype, pin_memory=True)
            dev = torch.empty(x.shape, dtype=x.dtype, device=self.cut.src_device)
            lb.prefix_in_host[key] = host
            lb.prefix_in_dev[key] = dev
        host.copy_(x)
        dev.copy_(host, non_blocking=True)
        return dev, True

    def _prefix_body(self, x: Any, params: dict, head: int) -> Any:
        """GPU 0 modules [head, cut) plus the deferred residual / HC flush -> contiguous FP32 boundary."""
        from ..modules.hyperconnections import hc_flush
        x = self.g.model.run_section(x, params, head, self.cut.cut_idx, prefill=False)
        pending = params.pop("resid_pending", None)
        if pending is not None:
            x = x + pending
        hc_flush(params)
        return x.contiguous()

    def _suffix_graph_end(self) -> int | None:
        """End of the graphed GPU 1 section: everything before the final norm + LM head."""
        mods = self.g.model.fwd_modules
        end = self.cut.end_idx
        if end != len(mods) or end - 2 <= self.cut.cut_idx:
            return None
        if not mods[end - 1][0].caps.get("logits_output") or getattr(mods[end - 3][0], "attn", None) is None:
            return None
        return end - 2

    def _graph_geometry(self) -> dict[Any, tuple[int, int]]:
        """device -> (SWA ring size, pages per slot) for devices whose sections may be graphed."""
        geo: dict[Any, tuple[int, int]] = {}
        mods = self.g.model.fwd_modules
        for dev in (self.cut.src_device, self.cut.dst_device):
            sizes: set[int] = set()
            ok = True
            for mod, _, _ in mods:
                if getattr(mod, "device", None) != dev:
                    continue
                attn = getattr(mod, "attn", None)
                if attn is None:
                    continue
                if getattr(attn, "qsa_indexer", None) is not None:
                    ok = False  # sparse regime is chosen from host lengths per step
                s = getattr(attn, "kv_state_size", None)
                if s is not None:
                    sizes.add(int(s))
            if not ok or len(sizes) > 1 or any(s % _EXL3_PAGE_SIZE for s in sizes):
                continue
            s = sizes.pop() if sizes else 1 << 30
            geo[dev] = (s, max(1, s // _EXL3_PAGE_SIZE))
        return geo

    def _graph_runner(self) -> Any:
        """PingPongGraphs, or None when graphs are off or this model/backend cannot use them."""
        runner = self._graphs
        if runner is None:
            runner = False
            try:
                if (
                    _ppg.graph_enabled()
                    and hasattr(self.stream_src, "cuda_stream")
                    and hasattr(self.stream_dst, "cuda_stream")
                    and self._prefix_head_idx() > 0
                ):
                    geo = self._graph_geometry()
                    if geo:
                        runner = _ppg.PingPongGraphs(geo)
            except Exception as exc:
                print(f" -- ping-pong graphs unavailable: {type(exc).__name__}: {exc}", flush=True)
                runner = False
            self._graphs = runner
        return runner or None

    @staticmethod
    def _graph_ptr_key(params: dict, device: Any) -> tuple:
        """Pointer/shape/stride of every per-step device buffer a captured section reads."""
        from ..util.tensor import get_for_device
        tensor_sig = _ppg.tensor_sig
        sigs: list[Any] = []
        for name in ("block_table", "cache_seqlens", "position_ids", "inv_freq", "positions"):
            v = params.get(name)
            sigs.append(tensor_sig(get_for_device(params, name, device) if v is not None and hasattr(v, "device") else None))
        tree = params.get("packed_tree")
        buf = tree.buffers.get(device) if tree is not None else None
        sigs.append(tensor_sig(buf))
        return tuple(sigs)

    def _lane_staging(self, lb: LaneBank, name: str, rows: int, width: int | None = None, dtype=None):
        import torch
        if dtype is None:
            dtype = torch.int32
        key = (name, width, dtype)
        buf = lb.staging_buffers.get(key)
        if buf is None or buf.shape[0] < rows:
            alloc_rows = max(rows, 16)
            shape = (alloc_rows,) if width is None else (alloc_rows, width)
            buf = torch.zeros(shape, dtype=dtype, pin_memory=True)
            lb.staging_buffers[key] = buf
        return buf[:rows]

    def _lane_stage_arena(self, lb: LaneBank, rows: int, width: int, with_positions: bool):
        import torch
        key = (rows, width, with_positions)
        arena = lb.stage_arenas.get(key)
        if arena is None:
            if len(lb.stage_arenas) >= 32:
                lb.stage_arenas.clear()
            n = rows * width + rows * (2 if with_positions else 1)
            host = torch.zeros((n,), dtype=torch.int32, pin_memory=True)
            arena = (host, self.g._arena_views(host, rows, width, with_positions), {})
            lb.stage_arenas[key] = arena
        return arena

    def _upload_lane_arena(self, lb: LaneBank, arena: Any, rows: int, width: int, with_positions: bool, params: dict) -> None:
        import torch
        from ..ext import exllamav3_ext as ext
        g = self.g
        if g.stage_devices is None:
            g.stage_devices = [] if g.model.loaded_tp else sorted(
                {
                    torch.device(m.device)
                    for m in g.model.get_cache_layers()
                    if m.device is not None and torch.device(m.device).type == "cuda"
                },
                key=lambda d: d.index,
            )
        if not g.stage_devices:
            return
        host, views, dev_map = arena
        dev_cache = params.setdefault("dev_cache", {})
        for device in g.stage_devices:
            stream = self.stream_src if device == self.cut.src_device else self.stream_dst
            d = dev_map.get(device)
            if d is None:
                darena = torch.empty_like(host, device=device)
                d = (darena, g._arena_views(darena, rows, width, with_positions))
                dev_map[device] = d
            darena, dviews = d
            with self._stream_ctx(device, stream):
                ext.cuda_memcpy_async(darena.data_ptr(), host.data_ptr(), host.numel() * 4, 1)
            for hv, dv in zip(views, dviews):
                if hv is not None:
                    dev_cache[(id(hv), device)] = (hv, dv)

    def _draft_cohort(self, lb: LaneBank, jobs: list[Any], budget: int, window: int) -> ReadyDraft:
        """Run packed DFlash-2 draft for one cohort strictly on GPU 1 (`stream_dst`)."""
        import torch
        PAGE_SIZE = _EXL3_PAGE_SIZE

        g = self.g
        layout = lb.next_layout(len(jobs), budget)
        batch_size = len(jobs)
        max_seq_len = max(
            max(
                job.get_max_seq_len() + window + 1,
                job.get_max_seq_len() + g.draft_model.config.block_size + 1,
            )
            for job in jobs
        )
        max_pages = ((max_seq_len + PAGE_SIZE - 1) // PAGE_SIZE + 15) // 16 * 16
        block_index = self._lane_staging(lb, "draft_block_index", batch_size, max_pages, torch.int32)
        block_index.zero_()
        cache_seqlens = self._lane_staging(lb, "draft_cache_seqlens", batch_size, None, torch.int32)

        input_ids_list = []
        for b, job in enumerate(jobs):
            seq = job.sequences[0]
            sb = seq.block_index_tensor[:, :max_pages]
            block_index[b : b + 1, : sb.shape[-1]].copy_(sb)
            cache_seqlens[b] = seq.kv_position
            if job.time_first_token is None:
                self._sync_stream(self.stream_dst)
                job.time_first_token = time.time()
            input_ids_list += job.get_input_ids_list()

        if lb.draft_input_ids_pinned is None or lb.draft_input_ids_pinned.shape[0] < batch_size:
            lb.draft_input_ids_pinned = torch.empty((max(batch_size, 8), 1), dtype=torch.long, pin_memory=True)
        batch_ids = lb.draft_input_ids_pinned[:batch_size, :]
        batch_ids.copy_(torch.cat(input_ids_list, dim=0))

        params = {
            "attn_mode": "flash_attn",
            "block_table": block_index,
            "cache": g.draft_cache,
            "cache_seqlens": cache_seqlens,
            "recurrent_states": [job.recurrent_state.draft for job in jobs],
            "sparse_head": g._sparse_flag,
            "dflash2_tree_size": layout.width,
            "dflash2_packed": True,
            "dflash2_tree_spine": os.getenv("EXL3_DFLASH2_TREE_SPINE", "0") != "0",
        }
        if temp := os.getenv("EXL3_DFLASH2_TREE_TEMP"):
            params["dflash2_tree_temp"] = float(temp)

        with self._stream_ctx(self.cut.dst_device, self.stream_dst):
            out_state = g.draft_model.forward(input_ids=batch_ids, params=params)
            new_ids = g.draft_model.sample_from_state(out_state, params)

        if "dflash2_tree_meta" not in params:
            raise RuntimeError("ping-pong packed draft did not produce a tree")

        draft_w = layout.width - 1
        if lb.draft_ids_pinned is None or lb.draft_ids_pinned.shape[0] < batch_size or lb.draft_ids_pinned.shape[1] < draft_w:
            lb.draft_ids_pinned = torch.empty((max(batch_size, 8), max(draft_w, 15)), dtype=torch.long, pin_memory=True)
        draft_ids = lb.draft_ids_pinned[:batch_size, :draft_w]
        with self._stream_ctx(self.cut.dst_device, self.stream_dst):
            draft_ids.copy_(new_ids[:batch_size, 1 : layout.width], non_blocking=True)
            parents_cpu = params["dflash2_tree_parent"].view(batch_size, layout.width).to("cpu", non_blocking=True)
            # Lazy readback: the host returns to the generator (result streaming) while the draft
            # runs; `_resolve_ready_draft` waits for this event right before the cohort launches.
            event = self._record_event(self.stream_dst) if _env_on("EXL3_PINGPONG_LAZY_DRAFT_SYNC") else None

        draft = ReadyDraft(
            lane=lb.lane_id,
            jobs=list(jobs),
            job_ids=tuple(id(j) for j in jobs),
            slot_ids=tuple(_job_slot_id(j, i) for i, j in enumerate(jobs)),
            layout=layout,
            parents=[],
            draft_ids=draft_ids,
            full_ids=None,
            window=draft_w,
            pending=(event, parents_cpu, batch_ids),
        )
        if event is None:
            self._resolve_ready_draft(lb, draft)
        return draft

    @staticmethod
    def _snapshot_page_kvp(jobs: list[Any]) -> list[list[tuple[Any, int, bool]]]:
        """Record pre-reservation page kv_position & can_revert for rollback safety."""
        snaps = []
        for job in jobs:
            seq = job.sequences[0]
            snaps.append([(p, int(p.kv_position), bool(getattr(p, "can_revert", True))) for p in seq.allocated_pages])
        return snaps

    @staticmethod
    def _restore_page_kvp_snapshot(snaps: list[list[tuple[Any, int, bool]]]) -> None:
        for job_pages in snaps:
            for page, kvp, can_rev in job_pages:
                if getattr(page, "ref_count", 1) == 1:
                    page.kv_position = kvp
                    if hasattr(page, "can_revert"):
                        page.can_revert = can_rev

    def _launch_gpu0_prefix(self, lb: LaneBank, draft: ReadyDraft) -> Ticket:
        """Enqueue GPU 0 prefix layers [0..cut) + async relay sends on `stream_src` (ZERO CPU sync!)."""
        import torch
        PAGE_SIZE = _EXL3_PAGE_SIZE
        from ..ext import exllamav3_ext as ext

        g = self.g
        self._resolve_ready_draft(lb, draft)
        jobs = draft.jobs
        layout = draft.layout
        batch_size = len(jobs)
        draft_len = draft.draft_ids.shape[-1]
        max_seq_len = max(job.get_max_seq_len() + 2 * draft_len for job in jobs)
        max_pages = ((max_seq_len + PAGE_SIZE - 1) // PAGE_SIZE + 15) // 16 * 16
        use_offsets = "mrope" in g.model.caps

        # Snapshot pre-reservation page positions BEFORE get_input_ids_list(..., add_to_cache=True).
        page_snaps = self._snapshot_page_kvp(jobs)

        arena = self._lane_stage_arena(lb, batch_size, max_pages, use_offsets)
        block_index, cache_seqlens, positions = arena[1]
        seq_bi, seq_kvp, seq_rope = [], [], []
        for job in jobs:
            seq = job.sequences[0]
            seq_bi.append(seq.block_index_tensor)
            seq_kvp.append(seq.kv_position)
            if use_offsets:
                seq_rope.append(job.alt_rope_offset)

        ext.generator_stage_decode(
            arena[0], max_pages, seq_bi, seq_kvp, seq_rope, None, [], [], []
        )

        input_ids_list = []
        for job in jobs:
            input_ids_list += job.get_input_ids_list(draft.draft_ids, len(input_ids_list), add_to_cache=True)
        ids_width = input_ids_list[0].shape[-1]
        ids_staging = self._lane_staging(lb, "batch_ids", len(input_ids_list), ids_width, torch.long)
        batch_ids = torch.cat(input_ids_list, dim=0, out=ids_staging)
        batch_states = [job.recurrent_state.target for job in jobs]

        for job in jobs:
            if job.new_tokens < 0:
                continue
            assert len(job.filter_futures) == 0
            for f in job.filters:
                if not f.is_active:
                    continue
                if f.use_background_worker():
                    job.filter_futures.append(g.filter_pool.submit(f.get_next_logit_mask))
                else:
                    job.filter_futures.append(None)

        src_refs: list[Any] = []
        epoch = lb.epoch
        sync_fence = pingpong_sync_fence()
        tap_list = _TapRelayList(
            relay=self._relay,
            lane_bank=lb,
            epoch=epoch,
            src_device=self.cut.src_device,
            dst_device=self.cut.dst_device,
            producer_stream=self.stream_src,
            src_refs=src_refs,
            sync_fence=sync_fence,
        )

        params: dict[str, Any] = {
            "attn_mode": "flash_attn",
            "block_table": block_index,
            "cache": g.cache,
            "cache_seqlens": cache_seqlens,
            "recurrent_states": batch_states,
            "indexed_embeddings": [],
            "positions": positions,
            "recurrent_history": True,
            "pinned_staging": True,
            "export_states": tap_list,
        }
        # Deliberately DO NOT set params["async_tap_target_device"]: taps flow exclusively
        # through DualLaneRelay's isolated slots (0..2 for Lane 0, 4..6 for Lane 1).
        params.update(g.draft_model.draft_verifier_params)
        self._upload_lane_arena(lb, arena, batch_size, max_pages, use_offsets, params)

        if g._tree_devices is None and not g.model.loaded_tp:
            devs = set()
            for m in g.model.get_cache_layers():
                if m.device is not None and torch.device(m.device).type == "cuda":
                    devs.add(torch.device(m.device))
            for m in g.model.get_recurrent_layers():
                if m.device is not None and torch.device(m.device).type == "cuda":
                    devs.add(torch.device(m.device))
            g._tree_devices = sorted(devs, key=lambda d: d.index)

        rnd = Round(layout, draft.parents, batch_ids.tolist(), seq_kvp)
        rnd.prepare(
            g,
            params,
            g._tree_devices,
            lane_bank=lb,
            device_streams={self.cut.src_device: self.stream_src, self.cut.dst_device: self.stream_dst},
        )

        begin_ms = self._clock_ms()
        if self.epoch_start_ms is None:
            self.epoch_start_ms = begin_ms

        graphs = None if layout.ragged else self._graph_runner()
        with self._stream_ctx(self.cut.src_device, self.stream_src):
            x = g.model.prepare_inputs(batch_ids, params)
            for m in g.model._get_prefetch_layers:
                m.prefetch(x, params)
            head = self._prefix_head_idx()
            x_static = False
            if head > 0:
                # CPU embedding first, then a lane-private upload (identical section semantics:
                # no residual is deferred across the embedding boundary).
                x = g.model.run_section(x, params, 0, head, prefill=False)
                x, x_static = self._stage_prefix_input(lb, x)
            gres = None
            if graphs is not None:
                gres = graphs.run(
                    section="prefix",
                    lane=lb.lane_id,
                    device=self.cut.src_device,
                    stream=self.stream_src,
                    params=params,
                    states=batch_states,
                    seqlen=layout.width,
                    x=x,
                    x_static=x_static,
                    body=lambda xi, p: self._prefix_body(xi, p, head),
                    ptr_key=self._graph_ptr_key(params, self.cut.src_device),
                )
            graph_taps: list[Any] = []
            if gres is not None and not gres.validate:
                x_boundary = gres.out
                graph_taps = gres.taps
            else:
                # Eager section: GPU 0 taps stream out through tap_list while later layers run.
                x_boundary = self._prefix_body(x, params, head)
                if gres is not None:
                    graphs.verify(gres, x_boundary, list(src_refs))
            src_refs.append(x_boundary)
            boundary_bytes = int(x_boundary.numel() * x_boundary.element_size())
            self._relay.send(lb.lane_id, KIND_BOUNDARY, epoch, x_boundary, boundary_bytes, self.stream_src)
            if sync_fence:
                self._relay.fence_source(lb.lane_id, KIND_BOUNDARY, self.stream_src)
            # Graph taps ship behind the boundary on the FIFO copy stream: GPU 1 needs the boundary
            # first, the taps only after its suffix and sampling.
            for tap in graph_taps:
                tap_list.append(tap)

        tid = self.ticket_counter
        self.ticket_counter += 1
        ticket = Ticket(
            ticket_id=tid,
            lane=lb.lane_id,
            epoch=epoch,
            jobs=list(jobs),
            job_ids=draft.job_ids,
            slot_ids=draft.slot_ids,
            bases=list(seq_kvp),
            layout=layout,
            round_obj=rnd,
            rect_input_ids=batch_ids,
            block_index=block_index,
            cache_seqlens=cache_seqlens,
            positions=positions,
            batch_states=batch_states,
            params=params,
            page_kvp_snapshots=page_snaps,
            tap_relay_list=tap_list,
            boundary_bytes=boundary_bytes,
            boundary_shape=tuple(x_boundary.shape),
            boundary_dtype=x_boundary.dtype,
            src_refs=src_refs,
            begin_ms=begin_ms,
        )
        lb.inflight_ticket = ticket
        lb.ready_draft = None
        return ticket

    def _compact_split_devices(
        self,
        states: list[Any],
        block_table: Any,
        base: int,
        path: list[int],
        page_boundary: bool = False,
    ) -> None:
        """Issue GPU 0 compaction strictly on `stream_src` and GPU 1 compaction on `stream_dst`."""
        with self._stream_ctx(self.cut.src_device, self.stream_src):
            self.g._compact_tree_kv(states, block_table, base, path, target_device=self.cut.src_device)
        if page_boundary and getattr(self.g, "cpu_page_cache", None) is not None:
            self._sync_stream(self.stream_src)
        with self._stream_ctx(self.cut.dst_device, self.stream_dst):
            self.g._compact_tree_kv(states, block_table, base, path, target_device=self.cut.dst_device)

    def _run_suffix(self, lb: LaneBank, ticket: Ticket, x: Any, dst_boundary: Any) -> Any:
        """GPU 1 modules [cut, end) on stream_dst: graphed up to the final norm when possible."""
        g = self.g
        params = ticket.params
        cut, end = self.cut.cut_idx, self.cut.end_idx
        graphs = None if ticket.layout.ragged else self._graph_runner()
        tail = self._suffix_graph_end() if graphs is not None else None
        if tail is None:
            return g.model.run_section(x, params, cut, end, prefill=False)
        taps = ticket.tap_relay_list
        gres = graphs.run(
            section="suffix",
            lane=lb.lane_id,
            device=self.cut.dst_device,
            stream=self.stream_dst,
            params=params,
            states=ticket.batch_states,
            seqlen=ticket.layout.width,
            x=x,
            x_static=x.data_ptr() == dst_boundary.data_ptr(),
            body=lambda xi, p: g.model.run_section(xi, p, cut, tail, prefill=False),
            ptr_key=self._graph_ptr_key(params, self.cut.dst_device),
        )
        if gres is not None and not gres.validate:
            for t in gres.taps:
                taps.append(t)
            x = gres.out
        else:
            n_taps = len(taps)
            x = g.model.run_section(x, params, cut, tail, prefill=False)
            if gres is not None:
                graphs.verify(gres, x, list(taps[n_taps:]))
        return g.model.run_section(x, params, tail, end, prefill=False)

    def _finish_gpu1_suffix(
        self,
        lb: LaneBank,
        results: list[dict[str, Any]],
        interleaved_fn: Callable[[], None] | None = None,
    ) -> tuple[list[Any], list[Any], list[list[int]]]:
        """Execute GPU 1 suffix [cut..end), sampling, compaction, tap receive & draft KV update."""
        PAGE_SIZE = _EXL3_PAGE_SIZE
        from ..cache.recurrent_util import advance_recurrent_states
        from ..modules.hyperconnections import hc_flush

        ticket = lb.inflight_ticket
        if ticket is None:
            raise RuntimeError(f"lane {lb.lane_id} has no in-flight ticket to finish")

        g = self.g
        params = ticket.params
        params.pop("resid_defer", None)

        dst_boundary = lb.get_boundary_dst_view(
            ticket.boundary_shape, ticket.boundary_dtype, ticket.boundary_bytes, self.cut.dst_device
        )

        with self._stream_ctx(self.cut.dst_device, self.stream_dst):
            x = self._relay.receive(
                lb.lane_id, KIND_BOUNDARY, ticket.epoch, dst_boundary, ticket.boundary_bytes, self.stream_dst
            )
            if self.cut.split_idx is not None and interleaved_fn is not None:
                # Track 4 optional E-split: V_early(curr) -> interleaved D(other)+G0(other) -> V_late(curr)
                x = g.model.run_section(x, params, self.cut.cut_idx, self.cut.split_idx, prefill=False)
                pending = params.pop("resid_pending", None)
                if pending is not None:
                    x = x + pending
                hc_flush(params)
                lb.v_early_buf = x
            else:
                x = self._run_suffix(lb, ticket, x, dst_boundary)

        if self.cut.split_idx is not None and interleaved_fn is not None:
            interleaved_fn()
            with self._stream_ctx(self.cut.dst_device, self.stream_dst):
                x = lb.v_early_buf
                lb.v_early_buf = None
                x = g.model.run_section(x, params, self.cut.split_idx, self.cut.end_idx, prefill=False)

        with self._stream_ctx(self.cut.dst_device, self.stream_dst):
            hc_flush(params)
            params.pop("_gr_export_next", None)
            params.pop("resid_defer", None)
            pending = params.pop("resid_pending", None)
            if pending is not None:
                x = x + pending
            # Advance target recurrent states ONCE using the original rectangular (batch, width) IDs!
            advance_recurrent_states(ticket.rect_input_ids, params, g.model)

        batch_logits = x
        for job in ticket.jobs:
            if job.new_tokens < 0 or id(job) in self.cancelled_jobs:
                continue
            assert len(job.logit_masks) == 0
            for f in job.filters:
                if not f.is_active:
                    continue
                if f.use_background_worker():
                    job.logit_masks.append(None)
                else:
                    job.logit_masks.append(f.get_next_logit_mask())
            job.prepare_logit_mask()
            job.prepare_sampling_past_ids()

        with self._stream_ctx(self.cut.dst_device, self.stream_dst):
            paths, completed_jobs, requeuing_jobs = ticket.round_obj.finish(
                g,
                ticket.jobs,
                batch_logits,
                ticket.batch_states,
                ticket.block_index,
                ticket.bases,
                results,
                PAGE_SIZE,
                lane_bank=lb,
                compact_fn=self._compact_split_devices,
                cancelled_jobs=self.cancelled_jobs,
                sync_fn=lambda _dev: self._sync_stream(self.stream_dst),
            )

        # Receive GPU 0 taps (slots 0..2 or 4..6) strictly via DualLaneRelay on GPU 1 compute stream,
        # gather accepted rows, and update draft KV cache without any global async_bridge_wait_all().
        with self._stream_ctx(self.cut.dst_device, self.stream_dst):
            ticket.tap_relay_list.receive_all(self.stream_dst)
            p_export_states = ticket.round_obj.gather_taps(
                ticket.tap_relay_list, paths, skip_global_wait=True
            )
            lengths = [
                0 if id(job) in self.cancelled_jobs or job.recurrent_state is None else len(p)
                for job, p in zip(ticket.jobs, paths)
            ]
            for job, p in zip(ticket.jobs, paths):
                if id(job) in self.cancelled_jobs or job.recurrent_state is None:
                    continue
                ds = job.recurrent_state.draft
                ds.rewind(max(0, ds.last_history - (len(p) - 1)))
            g.draft_model.update_kv_from_target(
                target_hidden=p_export_states,
                cache=g.draft_cache,
                lengths=lengths,
                params={
                    "block_table": ticket.block_index,
                    "cache_seqlens": ticket.cache_seqlens,
                    "recurrent_states": [job.recurrent_state.draft for job in ticket.jobs],
                },
            )

        # Update fairness deficit accounting and record fenced wall-trace sample.
        emitted = []
        for job, p in zip(ticket.jobs, paths):
            n_em = 0 if id(job) in self.cancelled_jobs else len(p)
            emitted.append(n_em)
            self.delivered_tokens[id(job)] = self.delivered_tokens.get(id(job), 0) + n_em

        end_ms = self._clock_ms()
        self.trace_records.append({
            "ticket": ticket.ticket_id,
            "lane": lb.lane_id,
            "epoch": ticket.epoch,
            "slots": list(ticket.slot_ids),
            "widths": list(ticket.layout.sizes),
            "emitted": emitted,
            "begin_ms": ticket.begin_ms,
            "end_ms": end_ms,
        })

        # Retain GPU 0 source refs until the next stream_dst sync (draft readback or drain)
        # so PyTorch's caching allocator never reuses tap source tensors before D2H finishes.
        lb.prev_src_refs = list(ticket.src_refs)
        ticket.src_refs.clear()
        lb.inflight_ticket = None
        lb.epoch += 1
        return completed_jobs, requeuing_jobs, paths

    @staticmethod
    def _discard_ready_draft(lb: LaneBank) -> None:
        """Rewind every job's draft SWA cursor back to seq.kv_position when dropping an unlaunched
        pre-drafted ReadyDraft. Fixes 'native Tree-16: target and draft must agree with the committed
        cursor' when Ping-Pong transitions to single-agent native_tree or prefill!"""
        rd = lb.ready_draft
        lb.ready_draft = None
        if rd is None:
            return
        if rd.pending is not None and rd.pending[0] is not None:
            # Lane staging (pinned ids/tables) is refilled by the next draft: let this one's uploads land.
            rd.pending[0].synchronize()
            rd.pending = None
        for job in rd.jobs:
            rs = getattr(job, "recurrent_state", None)
            ds = getattr(rs, "draft", None) if rs is not None else None
            seqs = getattr(job, "sequences", None)
            if ds is None or not seqs:
                continue
            kvp = int(seqs[0].kv_position)
            delta = int(ds.position) - kvp
            if delta > 0:
                cap = ds.rollback_capacity() if hasattr(ds, "rollback_capacity") else delta
                ds.rewind(min(delta, cap))
            else:
                ds.last_history = 0

    def _release_finished_jobs(self, completed_jobs: list[Any], requeuing_jobs: list[Any]) -> None:
        PAGE_SIZE = _EXL3_PAGE_SIZE
        g = self.g
        num_jobs = g.num_remaining_jobs()
        for job in completed_jobs + requeuing_jobs:
            if id(job) in self.cancelled_jobs:
                continue
            if job in requeuing_jobs and g.recurrent_cache is not None:
                job.maybe_stash_recurrent(g.recurrent_cache, PAGE_SIZE)
            job.commit_recurrent_checkpoint()
            job.deallocate_pages()
            if job in g.active_jobs:
                g.active_jobs.remove(job)
            self.delivered_tokens.pop(id(job), None)
        for job in requeuing_jobs:
            if id(job) in self.cancelled_jobs:
                continue
            rq_job = job.prepare_for_requeue()
            g.pending_jobs.insert(0, rq_job)
        if num_jobs and not g.num_remaining_jobs():
            g.on_queue_drained()

    # ------------------------------------------------------------------
    # Public Coordinator API (called by Generator.iterate / cancel / close)
    # ------------------------------------------------------------------

    def try_step(self, results: list[dict[str, Any]], window: int) -> bool:
        """Attempt one alternating ping-pong fleet step. Returns False to fall back to Stage 4."""
        g = self.g
        ready_jobs = [job for job in g.active_jobs if job.is_prefill_done()]
        if not self.is_eligible(ready_jobs, window) or not self._ensure_backend():
            if self.has_inflight:
                self.drain_clean(results)
            return False

        budget = int(os.getenv("EXL3_PACKED_TREE_ROWS", "16"))
        if os.getenv("EXL3_PINGPONG_AUTO_BUDGET", "1") != "0" and budget > 32 and len(ready_jobs) <= 5:
            budget = 32
        lane0_jobs, lane1_jobs = partition_cohorts(
            ready_jobs, self.active_assignment, self.delivered_tokens
        )
        new_assignment = (tuple(id(j) for j in lane0_jobs), tuple(id(j) for j in lane1_jobs))

        # If membership changed while a lane was in flight, drain cleanly before repartitioning.
        if self.has_inflight and new_assignment != self.active_assignment:
            self.drain_clean(results)
            ready_jobs = [job for job in g.active_jobs if job.is_prefill_done()]
            if not self.is_eligible(ready_jobs, window):
                return False
            lane0_jobs, lane1_jobs = partition_cohorts(ready_jobs, None, self.delivered_tokens)
            new_assignment = (tuple(id(j) for j in lane0_jobs), tuple(id(j) for j in lane1_jobs))

        self.active_assignment = new_assignment
        cohorts = (lane0_jobs, lane1_jobs)

        try:
            # Cold fill: align starting lane with ticket_counter % 2 so ticket_id % 2 == lane_id
            # stays an unbroken bank invariant across drain/restart boundaries!
            if not self.has_inflight:
                # CRITICAL: Prefill runs on PyTorch's default stream; establish a zero-CPU-stall
                # GPU-side causal edge so stream_src / stream_dst never read half-written KV pages!
                if hasattr(self.stream_src, "wait_stream") and hasattr(self.stream_dst, "wait_stream"):
                    import torch as _t
                    self.stream_src.wait_stream(_t.cuda.current_stream(self.cut.src_device))
                    self.stream_dst.wait_stream(_t.cuda.current_stream(self.cut.dst_device))
                first_id = self.ticket_counter % 2
                second_id = 1 - first_id
                lb_first, lb_second = self.lanes[first_id], self.lanes[second_id]
                draft_first = self._draft_cohort(lb_first, cohorts[first_id], budget, window)
                self._launch_gpu0_prefix(lb_first, draft_first)
                if self.cut.split_idx is None:
                    # Overlapped with G0(lb_first) executing on GPU 0!
                    lb_second.ready_draft = self._draft_cohort(lb_second, cohorts[second_id], budget, window)

            curr = self.inflight_lane
            assert curr is not None
            other = self.lanes[1 - curr.lane_id]

            if self.cut.split_idx is not None:
                # Track 4 E-split schedule: V_early(curr) -> D(other)+G0(other) -> V_late(curr)
                def _interleave():
                    d_other = self._draft_cohort(other, cohorts[other.lane_id], budget, window)
                    self._launch_gpu0_prefix(other, d_other)
                done, rq, _ = self._finish_gpu1_suffix(curr, results, interleaved_fn=_interleave)
            else:
                # Integration-first E=0 schedule: queue G0(other) right behind G0(curr) on C0,
                # then run G1(curr)+sample+compact+draft_update(curr) on C1 in parallel!
                if other.ready_draft is None:
                    other.ready_draft = self._draft_cohort(other, cohorts[other.lane_id], budget, window)
                self._launch_gpu0_prefix(other, other.ready_draft)
                done, rq, _ = self._finish_gpu1_suffix(curr, results)

            # Decide whether to keep pipelining or drain cleanly at a cohort transition.
            # Only drain for pending_jobs when an active batch slot is actually free!
            has_free_slot = len(g.active_jobs) < getattr(g, "max_batch_size", len(g.active_jobs) + 1)
            need_drain = bool(done or rq or (g.pending_jobs and has_free_slot) or self.cancelled_jobs)
            if need_drain and self._soft_release(curr, other, cohorts, done, rq, budget, window):
                return True
            if need_drain:
                other_done, other_rq, _ = self._finish_gpu1_suffix(other, results)
                self._quiesce_streams()
                for lb in self.lanes:
                    self._discard_ready_draft(lb)
                    lb.v_early_buf = None
                    lb.prev_src_refs.clear()
                self.drain_count += 1
                self.active_assignment = None
                self._release_finished_jobs(done + other_done, rq + other_rq)
            elif self.cut.split_idx is None:
                # Steady state: immediately draft curr's next epoch on C1 while G0(other) runs on C0!
                curr.ready_draft = self._draft_cohort(curr, cohorts[curr.lane_id], budget, window)

            return True
        except Exception as exc:
            self.abort_on_fault(exc, results)
            raise

    def _quiesce_streams(self) -> None:
        """Drain the relay and make both compute streams idle (one round of host syncs)."""
        relay = self._relay
        if relay is not None and not getattr(relay, "closed", False):
            relay.drain(self.stream_src, self.stream_dst)
            if getattr(relay, "drain_syncs_streams", False):
                return
        self._sync_stream(self.stream_src)
        self._sync_stream(self.stream_dst)

    def _soft_release(
        self,
        curr: LaneBank,
        other: LaneBank,
        cohorts: tuple[list[Any], list[Any]],
        done: list[Any],
        rq: list[Any],
        budget: int,
        window: int,
    ) -> bool:
        """Retire jobs that finished on `curr` without draining `other` (EXL3_PINGPONG_SOFT_RELEASE).

        Only when nothing else needs a drain (no requeue, cancel or admission) and the surviving
        cohorts still form the sticky assignment `partition_cohorts` keeps on the next step.
        Returns False to take the full drain."""
        g = self.g
        if (
            not done or rq or self.cancelled_jobs or g.pending_jobs
            or self.cut.split_idx is not None
            or not _env_on("EXL3_PINGPONG_SOFT_RELEASE")
        ):
            return False
        done_ids = {id(j) for j in done}
        keep = [j for j in cohorts[curr.lane_id] if id(j) not in done_ids]
        rest = cohorts[other.lane_id]
        if len(keep) + len(done_ids) != len(cohorts[curr.lane_id]) or any(id(j) in done_ids for j in rest):
            return False
        if not (1 <= len(keep) <= 5 and 1 <= len(rest) <= 5 and abs(len(keep) - len(rest)) <= 1):
            return False
        if len(keep) + len(rest) < pingpong_min_jobs():
            return False
        # curr's whole round (its GPU 0 prefix fed the boundary GPU 1 consumed; tap receives and
        # draft-KV update follow on stream_dst) is complete once stream_dst is idle; `other`'s
        # prefix keeps running on stream_src and touches none of the released pages or slots.
        self._sync_stream(self.stream_dst)
        curr.prev_src_refs.clear()
        self._release_finished_jobs(done, [])
        lanes = (keep, rest) if curr.lane_id == 0 else (rest, keep)
        self.active_assignment = (tuple(id(j) for j in lanes[0]), tuple(id(j) for j in lanes[1]))
        if len(keep) + len(rest) <= 5 and budget > 32 and os.getenv("EXL3_PINGPONG_AUTO_BUDGET", "1") != "0":
            budget = 32
        curr.ready_draft = self._draft_cohort(curr, keep, budget, window)
        self.soft_release_count += 1
        return True

    def drain_clean(self, results: list[dict[str, Any]] | None = None) -> None:
        """Complete any in-flight GPU 0 lane through GPU 1 and synchronize both devices."""
        out = self.deferred_results if results is None else results
        done_all: list[Any] = []
        rq_all: list[Any] = []
        try:
            while (lb := self.inflight_lane) is not None:
                done, rq, _ = self._finish_gpu1_suffix(lb, out)
                done_all.extend(done)
                rq_all.extend(rq)
            self._quiesce_streams()
            for lb in self.lanes:
                self._discard_ready_draft(lb)
                lb.v_early_buf = None
                lb.prev_src_refs.clear()
            self.active_assignment = None
            self.drain_count += 1
        except Exception as exc:
            self.abort_on_fault(exc, out)
            raise
        if done_all or rq_all:
            self._release_finished_jobs(done_all, rq_all)

    def drain_before_cancel(self, job: Any) -> None:
        """Retain cancelled job's leases until in-flight lanes drain; emit ZERO tokens for it."""
        self.cancelled_jobs.add(id(job))
        try:
            if self.has_inflight:
                self.drain_clean(self.deferred_results)
            else:
                for lb in self.lanes:
                    self._discard_ready_draft(lb)
                self.active_assignment = None
        finally:
            self.cancelled_jobs.discard(id(job))
            self.delivered_tokens.pop(id(job), None)

    def drain_and_abort(self) -> None:
        """Hard drain for clear_queue() / close(): sync both streams and reset relay cleanly."""
        if self._relay is not None and not getattr(self._relay, "closed", False):
            self._relay.reset_after_drain(self.stream_src, self.stream_dst)
        self._sync_stream(self.stream_src)
        self._sync_stream(self.stream_dst)
        for lb in self.lanes:
            if lb.inflight_ticket is not None:
                lb.inflight_ticket.src_refs.clear()
                lb.inflight_ticket = None
                lb.epoch = self._relay.channel_epoch(lb.lane_id, KIND_BOUNDARY) if self._relay is not None else lb.epoch + 1
            self._discard_ready_draft(lb)
            lb.v_early_buf = None
            lb.prev_src_refs.clear()
        self.deferred_results.clear()
        self.cancelled_jobs.clear()
        self.active_assignment = None
        self.abort_count += 1

    def abort_on_fault(self, error: BaseException, results: list[dict[str, Any]] | None = None) -> None:
        """Quarantine & rollback on mid-flight error.

        1. Synchronize both GPU streams and copy stream, resetting relay channels cleanly
           (bumping aborted channel epochs so stale tickets can never match).
        2. For any in-flight ticket whose G0 ran without G1 completing:
           - If ANY job's GPU 0 SWA ring shifted (`wshift > 0`) without GPU 1 shifting,
             quarantine/reap that job so skewed GPU 0 / GPU 1 ring state is NEVER reused!
           - Otherwise restore uncommitted speculative `page.kv_position` back to pre-G0 snapshot.
        3. Disable ping-pong fallback so the generator degrades cleanly to Stage 4 serial packed mode.
        """
        if self._relay is not None and not getattr(self._relay, "closed", False):
            try:
                self._relay.reset_after_drain(self.stream_src, self.stream_dst)
            except Exception:
                pass
        self._sync_stream(self.stream_src)
        self._sync_stream(self.stream_dst)

        out = self.deferred_results if results is None else results
        for lb in self.lanes:
            ticket = lb.inflight_ticket
            lb.inflight_ticket = None
            self._discard_ready_draft(lb)
            lb.v_early_buf = None
            lb.prev_src_refs.clear()
            if ticket is None:
                continue
            ticket.src_refs.clear()
            for job, rs, job_snaps in zip(ticket.jobs, ticket.batch_states, ticket.page_kvp_snapshots):
                if getattr(rs, "wshift", 0) > 0:
                    # GPU 0 shifted its SWA ring without GPU 1 shifting -> quarantine job!
                    self.quarantined_jobs.append(job)
                    if hasattr(self.g, "reap_failed_job") and job in self.g.active_jobs:
                        self.g.reap_failed_job(job, error, out)
                else:
                    self._restore_page_kvp_snapshot([job_snaps])
            if self._relay is not None and not getattr(self._relay, "closed", False):
                lb.epoch = self._relay.channel_epoch(lb.lane_id, KIND_BOUNDARY)
            else:
                lb.epoch += 1

        self.active_assignment = None
        self.disabled_by_fault = True
        self.abort_count += 1

    def export_fenced_trace(self) -> list[dict[str, Any]]:
        """Emit records compatible with Track 4 `fleet_model.wall_trace`."""
        if not self.trace_records:
            return []
        t0 = min(r["begin_ms"] for r in self.trace_records)
        t1 = max(r["end_ms"] for r in self.trace_records)
        return [
            {
                "epoch_start_ms": t0,
                "epoch_end_ms": t1,
                "ticket": r["ticket"],
                "slots": r["slots"],
                "widths": r["widths"],
                "emitted": r["emitted"],
                "begin_ms": r["begin_ms"],
                "end_ms": r["end_ms"],
            }
            for r in self.trace_records
        ]

    def close(self) -> None:
        """Drain both streams before releasing relay pinned host memory and per-lane buffers."""
        self.drain_and_abort()
        if self._relay is not None and not getattr(self._relay, "closed", False):
            self._relay.destroy(require_drained=True)
        for lb in self.lanes:
            lb.clear_runtime_buffers()
        if self._graphs:
            self._graphs.close()
        self._graphs = None
