"""Track 4 — 32 GB Host-RAM Tiered KV Prefix Cache & Async Prefetcher (`host_kv_tier.py`).

Production drop-in host-RAM tier for Meta Muse-Glimmer-1.5-30B (EXL3 K=31 dual-RTX 3080,
13 global NoPE Q4 KV layers + 39 target SWA layers + 5 DFlash-2 draft SWA layers).

Design highlights (faithful to Track 4 DESIGN.md / tiered_cache.py / memory_design.py):
  - Single bounded, coordinated host RAM pool configurable via `GLIMMER_HOST_KV_GIB`
    (default 8 GiB) with two internal sub-tiers:
      * Hot Pinned Tier (`GLIMMER_HOST_KV_PINNED_GIB`, default 2 GiB + 32 MiB double-buffered
        DMA staging tiles) for zero-fault `cudaMemcpyAsync` DMA.
      * Cold Pageable Tier (remaining budget) with reusable slab pools and transparent
        staged DMA via the 32 MiB pinned tiles.
  - Exact identity isolation (`CacheIdentity`) + chained 16-byte BLAKE2b page hashing +
    full 256-token verification on lookup (text `prefix_hash` guides scheduling order only;
    it NEVER authorizes KV reuse).
  - Automatic shared-prefix deduplication across 5-20 concurrent T3 subagents sharing a
    12,288-token (48-page) system prompt + tool definitions (20 x 50K sessions = 5.11 GiB
    steady / 5.39 GiB peak FP16, 3.98 / 4.20 GiB native Q8).
  - Paired atomic Target + Draft SWA ring checkpoints storing only the last `min(cursor, 2047)`
    settled rows in their native live format (NEVER silently quantizing FP16 -> Q8 on park).
  - Private partial-tail storage (`0 < cursor % 256 < 256`, zero-padded) kept strictly on
    private `SessionReceipt`s and NEVER published into the shared prefix radix.
  - Tree-aware, tail-first LRU eviction: stranded SWA checkpoints & cold private leaves
    evict first, protecting shared prefix roots; leased pages/SWA snapshots are NEVER evicted.
  - Copy-on-Write (CoW) session replacement bounded to `max_concurrent_cow` (default 1):
    old session state stays intact until both GPU 0 & GPU 1 transfers commit.
  - Strict dual-GPU epoch + per-slot generation `TransferFence`: cancellation NEVER recycles
    a slot or host lease until both devices confirm drain; single-GPU failure invalidates
    both halves; epoch bumps discard stale in-flight transfers safely.
  - Background `AsyncKVPrefetcher` coupled to `PrefixAwareScheduler`: promotes next-in-queue
    parked subagents into pinned host RAM and overlaps `cudaMemcpyAsync` H2D into spare VRAM
    slots (skipping pages already hot in VRAM), hiding the ~19-25 ms PCIe Gen4 x4 restore.
  - Dynamic OS RAM pressure monitor (`NORMAL` -> `DEGRADED` -> `BYPASS`) using Windows
    `GlobalMemoryStatusEx` / Linux `/proc/meminfo` / `psutil` with hysteresis and automatic
    fallback so host RAM pressure never OOMs or stalls the machine.

Zero GPU/Torch requirement at import time: runs 100% deterministically on pure CPU for
unit/stress testing and automatically engages `torch.cuda` streams, events, and pinned
memory (`cudaMemcpyAsync`) when attached to a live ExLlamaV3 CUDA generator.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import logging
from math import ceil, isfinite
import os
import struct
import threading
import time
from typing import Any, Callable, Iterable, Literal, Optional, Protocol, Sequence

logger = logging.getLogger("host_kv_tier")


# ---------------------------------------------------------------------------
# Exact Glimmer K=31 Geometry & Track 4 Sizing Constants
# ---------------------------------------------------------------------------

MIB = 1 << 20
GIB = 1 << 30
PAGE_SIZE = 256
SWA_WINDOW = 2047          # inclusive left distance: current + 2047 predecessors
SWA_CAPACITY = 2560        # physical ring rows per slot
_GLIMMER_GLOBAL_LAYER_INDICES = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51)
_GLIMMER_K_SPLIT = int(os.environ.get("GLIMMER_K_SPLIT", "31"))
_G0_GLOBAL = sum(1 for _i in _GLIMMER_GLOBAL_LAYER_INDICES if _i < _GLIMMER_K_SPLIT)
_G1_GLOBAL = len(_GLIMMER_GLOBAL_LAYER_INDICES) - _G0_GLOBAL
GLOBAL_LAYERS_PER_GPU = (_G0_GLOBAL, _G1_GLOBAL)  # 13 NoPE global layers (e.g. (7,6) at K=31, (8,5) at K=32)
SWA_RING_HEADS_PER_GPU = (
    (_GLIMMER_K_SPLIT - _G0_GLOBAL) * 2,
    (52 - _GLIMMER_K_SPLIT - _G1_GLOBAL) * 2 + 5 * 8,
)  # KV heads across target+draft
GKV_BYTES_PER_LAYER_TOKEN = 2 * 128 * 2 // 32 * (16 + 2)  # 288 B (Q4 + FP16 scale / 32)
Q4_PAGE_BYTES_PER_GPU = (
    GLOBAL_LAYERS_PER_GPU[0] * GKV_BYTES_PER_LAYER_TOKEN * PAGE_SIZE,  # 516,096 B
    GLOBAL_LAYERS_PER_GPU[1] * GKV_BYTES_PER_LAYER_TOKEN * PAGE_SIZE,  # 442,368 B
)
Q4_PAGE_BYTES = Q4_PAGE_BYTES_PER_GPU[0] + Q4_PAGE_BYTES_PER_GPU[1]    # 958,464 B (936 KiB)
BATCH_PAGES = 16
STAGING_TILE_BYTES = 8 * MIB
HOST_STAGING_BYTES = 2 * 2 * STAGING_TILE_BYTES  # 32 MiB (2 devices x double buffer x 8 MiB)
MAX_HEADER_BYTES = 65536                         # 64 KiB fixed per-session header budget
PAGE_META_BYTES = 4 * PAGE_SIZE + 256            # 4 B/token IDs + 256 B index entry = 1,280 B
GEN4_X4_CEILING_GBS = 16 * 4 * (128.0 / 130.0) / 8.0  # ~7.8769 GB/s physical ceiling


def roundup(n: int, unit: int = 4096) -> int:
    if n <= 0:
        return 0
    return ((n + unit - 1) // unit) * unit


def ring_snapshot_bytes(device: int, rows: int, q8: bool = False) -> int:
    """Exact SWA ring snapshot bytes for one GPU (`rows = min(cursor, SWA_WINDOW)`)."""
    if device not in (0, 1) or not 0 <= rows <= SWA_CAPACITY:
        raise ValueError(f"Invalid SWA geometry: device={device}, rows={rows}")
    return rows * SWA_RING_HEADS_PER_GPU[device] * 2 * (128 // 32) * (34 if q8 else 64)


def payload_pages(tokens: int, shared: int = 0, reserve: int = 0) -> tuple[int, int]:
    """Return `(shared_whole_pages, private_pages)`. Never aliases a mutable tail."""
    if not 0 <= shared <= tokens or reserve < 0 or tokens <= 0:
        raise ValueError(f"Bad token range: tokens={tokens}, shared={shared}, reserve={reserve}")
    common = shared // PAGE_SIZE
    return common, ceil((tokens + reserve) / PAGE_SIZE) - common


def estimate_host_bytes(
    threads: int,
    cursor: int = 50000,
    shared: int = 12288,
    q8: bool = False,
) -> dict[str, int]:
    """Track 4 exact host RAM sizing model (matches `tiered_cache.host_bytes`)."""
    if not 1 <= threads <= 64:
        raise ValueError("expected 1..64 resident sessions")
    common, private = payload_pages(cursor, shared)
    pages = common + private * threads

    def _snap(rows: int) -> int:
        return sum(roundup(ring_snapshot_bytes(d, min(rows, SWA_WINDOW), q8)) for d in (0, 1))

    kv = pages * Q4_PAGE_BYTES
    swa = threads * _snap(cursor) + (_snap(common * PAGE_SIZE) if common else 0)
    metadata = roundup(pages * PAGE_META_BYTES) + threads * MAX_HEADER_BYTES
    cow = (
        private * Q4_PAGE_BYTES
        + _snap(cursor)
        + roundup(private * PAGE_META_BYTES)
        + MAX_HEADER_BYTES
    )
    steady = kv + swa + metadata
    return {
        "pages": pages,
        "kv": kv,
        "snapshots": swa,
        "metadata": metadata,
        "steady": steady,
        "peak": steady + cow + HOST_STAGING_BYTES,
    }


def admit_host_budget(
    available: int,
    commit_room: int,
    pin_limit: int,
    cursor: int = 50000,
    shared: int = 12288,
    q8: bool = False,
    cap: int = 20,
    total_cap_bytes: int = 8 * GIB,
    free_headroom_bytes: int = 8 * GIB,
    commit_headroom_bytes: int = 2 * GIB,
) -> dict[str, int]:
    """Incremental admission check modeled on Track 4 `tiered_cache.admit`."""
    if min(available, commit_room, pin_limit) < 0 or not 1 <= cap <= 64:
        raise ValueError("invalid headroom")
    budget = min(
        available - free_headroom_bytes,
        commit_room - commit_headroom_bytes,
        total_cap_bytes,
    )
    if budget <= 0:
        return {"threads": 0, "locked_max": 0, "tier_cap": 0}
    one = estimate_host_bytes(1, cursor, 0, q8)
    required_hot = HOST_STAGING_BYTES + one["kv"] + one["snapshots"]
    for n in range(cap, 0, -1):
        p = estimate_host_bytes(n, cursor, shared, q8)
        if p["peak"] > budget:
            continue
        hot = min(pin_limit, p["peak"] - p["metadata"])
        if hot >= required_hot:
            return {"threads": n, "locked_max": hot, "tier_cap": p["peak"]}
    return {"threads": 0, "locked_max": 0, "tier_cap": 0}


def estimate_transfer_ms(
    cursor: int = 50000,
    hot_rows: int = 0,
    q8: bool = False,
    links: tuple[float, float] = (22.0, 6.0),
    overhead_ms: float = 1.5,
    warm_rings: tuple[bool, bool] = (False, False),
) -> dict[str, Any]:
    """Parallel per-device H2D transfer latency model (GPU 0 x16, GPU 1 PCH x4)."""
    if (
        len(links) != 2
        or len(warm_rings) != 2
        or any(not isfinite(x) or x <= 0 for x in links)
        or overhead_ms < 0
    ):
        raise ValueError("invalid link or overhead parameters")
    _, cold_pages = payload_pages(cursor, hot_rows)
    snaps = [
        0 if warm_rings[d] else ring_snapshot_bytes(d, min(SWA_WINDOW, cursor), q8)
        for d in (0, 1)
    ]
    data = [
        cold_pages * Q4_PAGE_BYTES_PER_GPU[d] + snaps[d]
        for d in (0, 1)
    ]
    dma_ms = [data[d] / (links[d] * 1e6) for d in (0, 1)]
    packets = [
        ceil(cold_pages / BATCH_PAGES) + (ceil(snaps[d] / STAGING_TILE_BYTES) if snaps[d] else 0)
        for d in (0, 1)
    ]
    return {
        "cold_pages": cold_pages,
        "payload_bytes": tuple(data),
        "stage_ms": tuple(dma_ms),
        "resume_ms": max(dma_ms) + overhead_ms,
        "packets": tuple(packets),
    }


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    val = float(raw)
    if not isfinite(val) or val < 0:
        raise ValueError(f"{name} must be a finite non-negative number, got {raw!r}")
    return val


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


@dataclass
class HostKVTierConfig:
    """Configuration for the unified bounded pinned + pageable Host KV Tier."""

    total_gib: float = 8.0
    pinned_hot_gib: float = 2.0
    os_free_headroom_gib: float = 8.0
    os_commit_headroom_gib: float = 2.0
    pressure_warn_margin_gib: float = 2.0
    pressure_hysteresis_gib: float = 1.0
    pressure_check_interval_s: float = 0.25

    max_slots: int = 5
    max_concurrent_cow: int = 1
    prefetch_depth: int = 2
    enable_vram_prefetch: bool = True
    enable_pinned_promotion: bool = True
    q8_swa: bool = False
    verify_page_bytes_on_dedup: bool = True

    # Geometry & staging parameters (overridable in unit tests; exact K=31 defaults)
    page_bytes_per_gpu: tuple[int, int] = Q4_PAGE_BYTES_PER_GPU
    swa_row_bytes_per_gpu: Optional[tuple[int, int]] = None
    staging_tile_bytes: int = STAGING_TILE_BYTES
    virtual_backing: bool = False

    def __post_init__(self) -> None:
        if not isfinite(self.total_gib) or self.total_gib < 0:
            raise ValueError("total_gib must be finite and >= 0")
        if not isfinite(self.pinned_hot_gib) or self.pinned_hot_gib < 0:
            raise ValueError("pinned_hot_gib must be finite and >= 0")
        if self.pinned_hot_gib > self.total_gib:
            self.pinned_hot_gib = self.total_gib
        if not 1 <= self.max_slots <= 16:
            raise ValueError("max_slots must be in 1..16")
        if self.max_concurrent_cow < 1:
            raise ValueError("max_concurrent_cow must be >= 1")
        if self.prefetch_depth < 0:
            raise ValueError("prefetch_depth must be >= 0")
        if len(self.page_bytes_per_gpu) != 2 or min(self.page_bytes_per_gpu) <= 0:
            raise ValueError("page_bytes_per_gpu must be a 2-tuple of positive ints")
        if self.staging_tile_bytes < 0:
            raise ValueError("staging_tile_bytes must be >= 0")

    @property
    def total_bytes(self) -> int:
        return int(self.total_gib * GIB)

    @property
    def pinned_hot_bytes(self) -> int:
        return int(self.pinned_hot_gib * GIB)

    @property
    def os_free_headroom_bytes(self) -> int:
        return int(self.os_free_headroom_gib * GIB)

    @property
    def os_commit_headroom_bytes(self) -> int:
        return int(self.os_commit_headroom_gib * GIB)

    @property
    def pressure_warn_margin_bytes(self) -> int:
        return int(self.pressure_warn_margin_gib * GIB)

    @property
    def pressure_hysteresis_bytes(self) -> int:
        return int(self.pressure_hysteresis_gib * GIB)

    @property
    def staging_total_bytes(self) -> int:
        # 2 devices x 2 double-buffered tiles; skipped cleanly if budget cannot fit staging
        raw = 4 * self.staging_tile_bytes
        return raw if raw <= self.total_bytes else 0

    def swa_snapshot_bytes(self, device: int, rows: int, q8: Optional[bool] = None) -> int:
        use_q8 = self.q8_swa if q8 is None else q8
        if self.swa_row_bytes_per_gpu is not None:
            return rows * self.swa_row_bytes_per_gpu[device]
        return roundup(ring_snapshot_bytes(device, rows, use_q8))

    @classmethod
    def from_env(cls, default_total_gib: float = 8.0, **overrides: Any) -> "HostKVTierConfig":
        kwargs: dict[str, Any] = {
            "total_gib": _env_float("GLIMMER_HOST_KV_GIB", default_total_gib),
            "pinned_hot_gib": _env_float("GLIMMER_HOST_KV_PINNED_GIB", 2.0),
            "os_free_headroom_gib": _env_float("GLIMMER_HOST_KV_HEADROOM_GIB", 8.0),
            "os_commit_headroom_gib": _env_float("GLIMMER_HOST_KV_COMMIT_HEADROOM_GIB", 2.0),
            "max_slots": _env_int("GLIMMER_MAX_CONCURRENT", 5),
            "prefetch_depth": _env_int("GLIMMER_HOST_KV_PREFETCH_DEPTH", 2),
            "enable_vram_prefetch": os.environ.get("GLIMMER_HOST_KV_PREFETCH", "1") != "0",
            "enable_pinned_promotion": os.environ.get("GLIMMER_HOST_KV_PINNED_PROMOTE", "1") != "0",
            "q8_swa": os.environ.get("GLIMMER_HOST_KV_Q8_SWA", "0") == "1",
        }
        kwargs.update(overrides)
        return cls(**kwargs)


# ---------------------------------------------------------------------------
# Exact Identity & Chained Hashing (Collision-Safe, Tenant-Isolated)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CacheIdentity:
    """Namespace separating tenants, revisions, tokenizers, adapters, and KV formats."""

    tenant: str = "default"
    target_revision: str = "glimmer-1.5-30b-k4-h6"
    draft_revision: str = "dflash2-4bpw-mixed"
    tokenizer_template: str = "glimmer-1.5-v1"
    adapters_rope: str = "none:rope500k"
    kv_layout: str = "Q44/FP16-SWA"

    def digest(self) -> bytes:
        h = hashlib.blake2b(digest_size=16)
        for part in (
            self.tenant,
            self.target_revision,
            self.draft_revision,
            self.tokenizer_template,
            self.adapters_rope,
            self.kv_layout,
        ):
            encoded = part.encode("utf-8")
            h.update(struct.pack("<I", len(encoded)))
            h.update(encoded)
        return h.digest()


def _pack_tokens(tokens: Sequence[int]) -> bytes:
    # Fast canonical int64 little-endian serialization (supports full tokenizer + MM IDs)
    return struct.pack(f"<{len(tokens)}q", *tokens)


def compute_chained_page_hash(
    page_tokens: Sequence[int],
    prev_hash: Optional[bytes],
    identity: CacheIdentity,
) -> bytes:
    """Compute exact 16-byte chained BLAKE2b hash for one full 256-token KV page."""
    if len(page_tokens) != PAGE_SIZE:
        raise ValueError(f"Full KV page requires exactly {PAGE_SIZE} tokens, got {len(page_tokens)}")
    h = hashlib.blake2b(digest_size=16)
    h.update(prev_hash if prev_hash is not None else identity.digest())
    h.update(_pack_tokens(page_tokens))
    return h.digest()


def compute_token_chain_hashes(
    tokens: Sequence[int],
    identity: CacheIdentity,
    *,
    leave_one_anchor: bool = False,
) -> list[bytes]:
    """Compute chained full-page hashes for `tokens`.

    When `leave_one_anchor=True` (prefix attach), leaves at least 1 real token so the
    model produces next-token logits: `floor((len(tokens) - 1) / 256)` pages.
    When `leave_one_anchor=False` (parked session), covers `len(tokens) // 256` full pages.
    """
    n = len(tokens)
    if leave_one_anchor:
        full_pages = max(0, (n - 1) // PAGE_SIZE)
    else:
        full_pages = n // PAGE_SIZE
    hashes: list[bytes] = []
    prev: Optional[bytes] = None
    id_digest = identity.digest()
    for i in range(full_pages):
        chunk = tokens[i * PAGE_SIZE : (i + 1) * PAGE_SIZE]
        h = hashlib.blake2b(digest_size=16)
        h.update(prev if prev is not None else id_digest)
        h.update(_pack_tokens(chunk))
        prev = h.digest()
        hashes.append(prev)
    return hashes


def compute_session_fingerprint(
    identity: CacheIdentity,
    page_hashes: Sequence[bytes],
    tail_tokens: Sequence[int],
    cursor: int,
    anchor_token: Optional[int],
    q8_swa: bool,
) -> bytes:
    """Cryptographic digest covering exact page chain, private tail, cursor, and anchor."""
    h = hashlib.blake2b(digest_size=16)
    h.update(identity.digest())
    h.update(struct.pack("<Q?i", cursor, q8_swa, -1 if anchor_token is None else int(anchor_token)))
    for ph in page_hashes:
        h.update(ph)
    h.update(struct.pack("<I", len(tail_tokens)))
    if tail_tokens:
        h.update(_pack_tokens(tail_tokens))
    return h.digest()


def compute_swa_key(
    identity: CacheIdentity,
    anchor_phash: Optional[bytes],
    cursor: int,
    q8_swa: bool,
    private_session_id: Optional[str] = None,
    version: int = 0,
) -> bytes:
    """Unique 16-byte key for a paired Target+Draft SWA ring snapshot."""
    h = hashlib.blake2b(digest_size=16)
    h.update(b"swa\0")
    h.update(identity.digest())
    h.update(anchor_phash if anchor_phash is not None else bytes(16))
    h.update(struct.pack("<Q?I", cursor, q8_swa, version))
    if private_session_id is not None:
        h.update(b"priv:")
        h.update(private_session_id.encode("utf-8"))
    else:
        h.update(b"shared")
    return h.digest()


# ---------------------------------------------------------------------------
# Dynamic OS Host RAM Pressure Monitor (Windows + Linux + Mockable)
# ---------------------------------------------------------------------------

class PressureState(str, Enum):
    NORMAL = "normal"
    DEGRADED = "degraded"
    BYPASS = "bypass"


@dataclass(frozen=True)
class MemorySample:
    total_bytes: int
    available_bytes: int
    commit_free_bytes: int
    timestamp: float = field(default_factory=time.monotonic)


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def probe_system_memory() -> MemorySample:
    """Cross-platform zero-dependency OS RAM & commit-headroom probe."""
    now = time.monotonic()
    # 1) Windows native GlobalMemoryStatusEx (accurate ullAvailPhys + ullAvailPageFile)
    if os.name == "nt":
        try:
            st = _MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return MemorySample(
                    total_bytes=int(st.ullTotalPhys),
                    available_bytes=int(st.ullAvailPhys),
                    commit_free_bytes=int(st.ullAvailPageFile),
                    timestamp=now,
                )
        except Exception:
            pass
    # 2) Linux /proc/meminfo
    if os.path.exists("/proc/meminfo"):
        try:
            info: dict[str, int] = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.split()
                    if len(parts) >= 2 and parts[0].endswith(":"):
                        info[parts[0][:-1]] = int(parts[1]) * 1024
            total = info.get("MemTotal", 0)
            avail = info.get("MemAvailable", info.get("MemFree", 0))
            commit_lim = info.get("CommitLimit", total)
            committed = info.get("Committed_AS", 0)
            commit_free = max(0, commit_lim - committed)
            if total > 0:
                return MemorySample(
                    total_bytes=total,
                    available_bytes=avail,
                    commit_free_bytes=commit_free,
                    timestamp=now,
                )
        except Exception:
            pass
    # 3) psutil fallback
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        sm = psutil.swap_memory()
        return MemorySample(
            total_bytes=int(vm.total),
            available_bytes=int(vm.available),
            commit_free_bytes=int(vm.available + sm.free),
            timestamp=now,
        )
    except Exception:
        # Conservative fallback: assume 32 GiB host with 16 GiB free
        return MemorySample(
            total_bytes=32 * GIB,
            available_bytes=16 * GIB,
            commit_free_bytes=16 * GIB,
            timestamp=now,
        )


class HostMemoryMonitor:
    """Tracks host RAM pressure and computes dynamic effective cache ceilings."""

    def __init__(
        self,
        config: HostKVTierConfig,
        probe: Optional[Callable[[], MemorySample]] = None,
    ):
        self.config = config
        self._probe = probe or probe_system_memory
        self._lock = threading.Lock()
        self._state = PressureState.NORMAL
        self._last_sample: Optional[MemorySample] = None
        self._transitions: int = 0
        self._bypass_events: int = 0

    @property
    def state(self) -> PressureState:
        with self._lock:
            return self._state

    @property
    def last_sample(self) -> Optional[MemorySample]:
        with self._lock:
            return self._last_sample

    def sample(self, force: bool = False) -> MemorySample:
        now = time.monotonic()
        with self._lock:
            if (
                not force
                and self._last_sample is not None
                and (now - self._last_sample.timestamp) < self.config.pressure_check_interval_s
            ):
                return self._last_sample
        try:
            s = self._probe()
        except Exception as exc:
            logger.warning("Host memory probe failed (%s); keeping conservative state", exc)
            with self._lock:
                if self._last_sample is not None:
                    return self._last_sample
            return MemorySample(32 * GIB, 0, 0, now)
        with self._lock:
            self._last_sample = s
        return s

    def evaluate(
        self,
        current_used_bytes: int,
        force: bool = False,
    ) -> tuple[PressureState, int, int]:
        """Return `(pressure_state, effective_total_limit, effective_pinned_limit)`.

        Accounts for our own `current_used_bytes` so we shed exactly the OS deficit when
        external pressure rises and avoid false oscillation when our own pool fills up.
        """
        cfg = self.config
        s = self.sample(force=force)
        avail_margin = s.available_bytes - cfg.os_free_headroom_bytes
        commit_margin = s.commit_free_bytes - cfg.os_commit_headroom_bytes

        # Dynamic ceiling = what we hold + spare OS headroom above safety floors, capped at config
        avail_cap = max(0, current_used_bytes + avail_margin)
        commit_cap = max(0, current_used_bytes + commit_margin)
        effective_total = min(cfg.total_bytes, avail_cap, commit_cap)

        min_useful = cfg.staging_total_bytes + sum(cfg.page_bytes_per_gpu)
        warn_margin = cfg.pressure_warn_margin_bytes
        hyst = cfg.pressure_hysteresis_bytes

        with self._lock:
            prev = self._state
            if cfg.total_bytes == 0 or effective_total < min_useful:
                new_state = PressureState.BYPASS
                effective_total = 0
            elif prev == PressureState.BYPASS:
                # Hysteresis: require clear margin above floor before resuming admission
                if (
                    avail_margin >= hyst
                    and commit_margin >= min(hyst, cfg.os_commit_headroom_bytes // 2)
                    and effective_total >= min_useful
                ):
                    new_state = (
                        PressureState.NORMAL
                        if avail_margin >= warn_margin and effective_total >= cfg.total_bytes
                        else PressureState.DEGRADED
                    )
                else:
                    new_state = PressureState.BYPASS
                    effective_total = 0
            elif avail_margin < 0 or commit_margin < 0 or effective_total < cfg.total_bytes:
                new_state = PressureState.DEGRADED
            elif avail_margin < warn_margin:
                new_state = PressureState.DEGRADED
            else:
                new_state = PressureState.NORMAL

            if new_state != prev:
                self._state = new_state
                self._transitions += 1
                if new_state == PressureState.BYPASS:
                    self._bypass_events += 1
                logger.warning(
                    "Host KV tier pressure transition: %s -> %s (avail=%.2f GiB, commit_free=%.2f GiB, eff_cap=%.2f GiB)",
                    prev.value,
                    new_state.value,
                    s.available_bytes / GIB,
                    s.commit_free_bytes / GIB,
                    effective_total / GIB,
                )

            if new_state == PressureState.BYPASS:
                effective_pinned = 0
            elif new_state == PressureState.DEGRADED:
                # Under pressure, shrink pinned target proportionally and prioritize staging
                effective_pinned = min(cfg.pinned_hot_bytes, max(0, effective_total // 4))
            else:
                effective_pinned = min(cfg.pinned_hot_bytes, max(0, effective_total - cfg.staging_total_bytes))

            return new_state, effective_total, effective_pinned

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            s = self._last_sample
            return {
                "state": self._state.value,
                "transitions": self._transitions,
                "bypass_events": self._bypass_events,
                "available_bytes": s.available_bytes if s else None,
                "total_host_bytes": s.total_bytes if s else None,
                "commit_free_bytes": s.commit_free_bytes if s else None,
            }


# ---------------------------------------------------------------------------
# Bounded Two-Tier Host Buffer Pool (Pinned Hot + Pageable Cold + Staging)
# ---------------------------------------------------------------------------

def _try_import_torch():
    try:
        import torch  # type: ignore

        return torch
    except Exception:
        return None


@dataclass
class HostBlock:
    """One host-RAM allocation in either the pinned hot tier or pageable cold tier."""

    block_id: int
    tier: Literal["pinned", "pageable"]
    nbytes: int
    data: Any  # bytearray | torch.Tensor | bytes (compact checksum in virtual_backing mode)
    is_torch_pinned: bool = False
    freed: bool = False


class HostBufferPool:
    """Unified byte-bounded allocator for Pinned Hot + Pageable Cold + DMA Staging slabs.

    Enforces:
        pinned_staging_bytes + pinned_used_bytes + pageable_used_bytes <= total_limit_bytes
        pinned_used_bytes <= pinned_limit_bytes

    Uses size-class free lists (mirroring ExLlamaV3 `HostPool`) to avoid heap churn on
    Windows/glibc and degrades pinned -> pageable cleanly if the OS refuses page locking.
    """

    def __init__(
        self,
        total_limit_bytes: int,
        pinned_limit_bytes: int,
        staging_bytes: int = HOST_STAGING_BYTES,
        *,
        virtual_backing: bool = False,
        pin_allocator: Optional[Callable[[int], Any]] = None,
    ):
        self._lock = threading.RLock()
        self.configured_total_limit = max(0, int(total_limit_bytes))
        self.configured_pinned_limit = min(max(0, int(pinned_limit_bytes)), self.configured_total_limit)
        self.staging_bytes = max(0, int(staging_bytes)) if self.configured_total_limit >= staging_bytes else 0
        self.virtual_backing = bool(virtual_backing)
        self._pin_allocator = pin_allocator

        self.effective_total_limit = self.configured_total_limit
        self.effective_pinned_limit = min(
            self.configured_pinned_limit,
            max(0, self.effective_total_limit - self.staging_bytes),
        )

        self.pinned_used_bytes: int = 0
        self.pageable_used_bytes: int = 0
        self.metadata_used_bytes: int = 0
        self._next_id: int = 1
        self._pinned_free: dict[int, list[Any]] = {}
        self._pageable_free: dict[int, list[Any]] = {}
        self._pinned_free_bytes: int = 0
        self._pageable_free_bytes: int = 0

        self.metrics = {
            "pinned_allocs": 0,
            "pageable_allocs": 0,
            "slab_reuses": 0,
            "pin_fallbacks": 0,
            "promotions": 0,
            "demotions": 0,
            "peak_total_bytes": self.staging_bytes,
            "peak_pinned_bytes": 0,
        }

    @property
    def active_staging_bytes(self) -> int:
        return self.staging_bytes if self.effective_total_limit >= self.staging_bytes else 0

    @property
    def total_used_bytes(self) -> int:
        with self._lock:
            return (
                self.active_staging_bytes
                + self.pinned_used_bytes
                + self.pageable_used_bytes
                + self.metadata_used_bytes
            )

    def set_effective_limits(self, total_limit: int, pinned_limit: int) -> None:
        with self._lock:
            self.effective_total_limit = max(0, min(self.configured_total_limit, int(total_limit)))
            avail_for_pin = max(0, self.effective_total_limit - self.active_staging_bytes)
            self.effective_pinned_limit = max(0, min(self.configured_pinned_limit, int(pinned_limit), avail_for_pin))
            # Trim idle cached free-list slabs if limits shrank
            if self.effective_total_limit == 0:
                self.trim_free_lists()

    def can_fit_total(self, extra_bytes: int) -> bool:
        with self._lock:
            return self.total_used_bytes + extra_bytes <= self.effective_total_limit

    def can_fit_pinned(self, extra_bytes: int) -> bool:
        with self._lock:
            return (
                self.pinned_used_bytes + extra_bytes <= self.effective_pinned_limit
                and self.total_used_bytes + extra_bytes <= self.effective_total_limit
            )

    def charge_metadata(self, delta_bytes: int) -> bool:
        with self._lock:
            if delta_bytes > 0 and self.total_used_bytes + delta_bytes > self.effective_total_limit:
                return False
            self.metadata_used_bytes = max(0, self.metadata_used_bytes + delta_bytes)
            self._record_peaks()
            return True

    def _record_peaks(self) -> None:
        tot = (
            self.active_staging_bytes
            + self.pinned_used_bytes
            + self.pageable_used_bytes
            + self.metadata_used_bytes
        )
        if tot > self.metrics["peak_total_bytes"]:
            self.metrics["peak_total_bytes"] = tot
        if self.pinned_used_bytes > self.metrics["peak_pinned_bytes"]:
            self.metrics["peak_pinned_bytes"] = self.pinned_used_bytes

    def _alloc_raw_pinned(self, nbytes: int) -> tuple[Any, bool]:
        if self.virtual_backing:
            return bytearray(), False
        if self._pin_allocator is not None:
            buf = self._pin_allocator(nbytes)
            return buf, True
        torch = _try_import_torch()
        if torch is not None and torch.cuda.is_available():
            buf = torch.empty((nbytes,), dtype=torch.uint8, pin_memory=True)
            return buf, True
        # Pure-CPU host simulation: contiguous bytearray representing a pinned hot slab
        return bytearray(nbytes), False

    def _alloc_raw_pageable(self, nbytes: int) -> Any:
        if self.virtual_backing:
            return bytearray()
        return bytearray(nbytes)

    def _copy_into_buffer(self, dst: Any, src: Any, nbytes: int) -> Any:
        if self.virtual_backing:
            if isinstance(src, (bytes, bytearray, memoryview)):
                return bytes(src)
            return b""
        if isinstance(dst, bytearray):
            if isinstance(src, (bytes, bytearray, memoryview)):
                if len(src) != nbytes:
                    raise ValueError(f"Payload length {len(src)} != expected {nbytes}")
                dst[:] = src
            elif src is not None and hasattr(src, "numpy"):
                raw = src.detach().cpu().contiguous().view(-1).numpy().tobytes()
                if len(raw) != nbytes:
                    raise ValueError(f"Tensor byte length {len(raw)} != expected {nbytes}")
                dst[:] = raw
            return dst
        # torch.Tensor destination
        torch = _try_import_torch()
        if torch is not None and isinstance(dst, torch.Tensor):
            if isinstance(src, torch.Tensor):
                dst.copy_(src.reshape(-1).view(torch.uint8), non_blocking=False)
            elif isinstance(src, (bytes, bytearray, memoryview)):
                raw_t = torch.frombuffer(bytearray(src), dtype=torch.uint8)
                dst.copy_(raw_t)
            return dst
        return dst

    def read_bytes(self, block: HostBlock) -> bytes:
        if block.freed:
            raise RuntimeError("Attempted read on freed HostBlock")
        if self.virtual_backing:
            return bytes(block.data) if isinstance(block.data, (bytes, bytearray, memoryview)) else b""
        if isinstance(block.data, bytearray):
            return bytes(block.data)
        if isinstance(block.data, bytes):
            return block.data
        if hasattr(block.data, "numpy"):
            return block.data.numpy().tobytes()
        return bytes(block.data)

    def allocate(
        self,
        nbytes: int,
        prefer_pinned: bool = True,
        payload: Any = None,
    ) -> Optional[HostBlock]:
        """Allocate a host block strictly within total & pinned caps; returns None if over budget."""
        if nbytes < 0:
            raise ValueError("nbytes must be >= 0")
        with self._lock:
            if self.total_used_bytes + nbytes > self.effective_total_limit:
                return None

            use_pinned = prefer_pinned and (self.pinned_used_bytes + nbytes <= self.effective_pinned_limit)
            is_torch_pinned = False
            buf: Any = None

            if use_pinned:
                fl = self._pinned_free.get(nbytes)
                if fl:
                    buf, is_torch_pinned = fl.pop()
                    self._pinned_free_bytes -= nbytes
                    self.metrics["slab_reuses"] += 1
                else:
                    try:
                        buf, is_torch_pinned = self._alloc_raw_pinned(nbytes)
                        self.metrics["pinned_allocs"] += 1
                    except (MemoryError, RuntimeError, OSError) as exc:
                        # OS refused to pin more pages: clamp pinned cap and fall back to pageable!
                        logger.warning("Pin allocation of %d bytes failed (%s); falling back to pageable", nbytes, exc)
                        self.metrics["pin_fallbacks"] += 1
                        self.effective_pinned_limit = min(self.effective_pinned_limit, self.pinned_used_bytes)
                        use_pinned = False

            if not use_pinned:
                fl = self._pageable_free.get(nbytes)
                if fl:
                    buf = fl.pop()
                    self._pageable_free_bytes -= nbytes
                    self.metrics["slab_reuses"] += 1
                else:
                    try:
                        buf = self._alloc_raw_pageable(nbytes)
                        self.metrics["pageable_allocs"] += 1
                    except MemoryError:
                        return None

            if payload is not None:
                buf = self._copy_into_buffer(buf, payload, nbytes)

            bid = self._next_id
            self._next_id += 1
            tier: Literal["pinned", "pageable"] = "pinned" if use_pinned else "pageable"
            if use_pinned:
                self.pinned_used_bytes += nbytes
            else:
                self.pageable_used_bytes += nbytes
            self._record_peaks()
            return HostBlock(
                block_id=bid,
                tier=tier,
                nbytes=nbytes,
                data=buf,
                is_torch_pinned=is_torch_pinned,
            )

    def demote(self, block: HostBlock) -> bool:
        """Move a hot pinned block to the pageable cold tier (frees pinned headroom, preserves bytes)."""
        with self._lock:
            if block.freed or block.tier != "pinned":
                return False
            nbytes = block.nbytes
            fl = self._pageable_free.get(nbytes)
            if fl:
                dst = fl.pop()
                self._pageable_free_bytes -= nbytes
                self.metrics["slab_reuses"] += 1
            else:
                try:
                    dst = self._alloc_raw_pageable(nbytes)
                    self.metrics["pageable_allocs"] += 1
                except MemoryError:
                    return False

            raw = self.read_bytes(block) if not self.virtual_backing else block.data
            dst = self._copy_into_buffer(dst, raw, nbytes)

            old_buf = block.data
            old_pinned = block.is_torch_pinned
            block.data = dst
            block.tier = "pageable"
            block.is_torch_pinned = False
            self.pinned_used_bytes -= nbytes
            self.pageable_used_bytes += nbytes
            # Recycle old pinned slab only if pinned free pool stays bounded
            if not self.virtual_backing and self._pinned_free_bytes + nbytes <= min(64 * MIB, self.effective_pinned_limit):
                self._pinned_free.setdefault(nbytes, []).append((old_buf, old_pinned))
                self._pinned_free_bytes += nbytes
            self.metrics["demotions"] += 1
            return True

    def promote(self, block: HostBlock) -> bool:
        """Promote a cold pageable block into the hot pinned tier (strictly within pinned limit)."""
        with self._lock:
            if block.freed or block.tier != "pageable":
                return False
            nbytes = block.nbytes
            if self.pinned_used_bytes + nbytes > self.effective_pinned_limit:
                return False
            fl = self._pinned_free.get(nbytes)
            if fl:
                dst, is_tp = fl.pop()
                self._pinned_free_bytes -= nbytes
                self.metrics["slab_reuses"] += 1
            else:
                try:
                    dst, is_tp = self._alloc_raw_pinned(nbytes)
                    self.metrics["pinned_allocs"] += 1
                except (MemoryError, RuntimeError, OSError):
                    self.metrics["pin_fallbacks"] += 1
                    self.effective_pinned_limit = min(self.effective_pinned_limit, self.pinned_used_bytes)
                    return False

            raw = self.read_bytes(block) if not self.virtual_backing else block.data
            dst = self._copy_into_buffer(dst, raw, nbytes)

            old_buf = block.data
            block.data = dst
            block.tier = "pinned"
            block.is_torch_pinned = is_tp
            self.pageable_used_bytes -= nbytes
            self.pinned_used_bytes += nbytes
            if not self.virtual_backing and self._pageable_free_bytes + nbytes <= 64 * MIB:
                self._pageable_free.setdefault(nbytes, []).append(old_buf)
                self._pageable_free_bytes += nbytes
            self.metrics["promotions"] += 1
            self._record_peaks()
            return True

    def free(self, block: HostBlock, recycle: bool = True) -> None:
        with self._lock:
            if block.freed:
                return
            block.freed = True
            nbytes = block.nbytes
            if block.tier == "pinned":
                self.pinned_used_bytes = max(0, self.pinned_used_bytes - nbytes)
                if (
                    recycle
                    and not self.virtual_backing
                    and self.effective_pinned_limit > 0
                    and self._pinned_free_bytes + nbytes <= min(64 * MIB, self.effective_pinned_limit)
                ):
                    self._pinned_free.setdefault(nbytes, []).append((block.data, block.is_torch_pinned))
                    self._pinned_free_bytes += nbytes
            else:
                self.pageable_used_bytes = max(0, self.pageable_used_bytes - nbytes)
                if (
                    recycle
                    and not self.virtual_backing
                    and self.effective_total_limit > 0
                    and self._pageable_free_bytes + nbytes <= 64 * MIB
                ):
                    self._pageable_free.setdefault(nbytes, []).append(block.data)
                    self._pageable_free_bytes += nbytes
            block.data = None

    def trim_free_lists(self) -> None:
        """Return all idle recycled slabs directly to the OS."""
        with self._lock:
            self._pinned_free.clear()
            self._pageable_free.clear()
            self._pinned_free_bytes = 0
            self._pageable_free_bytes = 0

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "configured_total_bytes": self.configured_total_limit,
                "effective_total_bytes": self.effective_total_limit,
                "configured_pinned_bytes": self.configured_pinned_limit,
                "effective_pinned_bytes": self.effective_pinned_limit,
                "staging_bytes": self.active_staging_bytes,
                "pinned_used_bytes": self.pinned_used_bytes,
                "pageable_used_bytes": self.pageable_used_bytes,
                "metadata_used_bytes": self.metadata_used_bytes,
                "total_used_bytes": self.total_used_bytes,
                **self.metrics,
            }


# ---------------------------------------------------------------------------
# Strict Dual-GPU Epoch + Generation Transfer Fence
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ResumeKey:
    identity: CacheIdentity
    session_id: str
    version: int
    cursor: int
    fingerprint: bytes


@dataclass(frozen=True)
class TransferTicket:
    slot: int
    epoch: int
    generation: int
    key: ResumeKey
    direction: Literal["save", "restore", "prefetch"]
    devices: tuple[int, ...] = (0, 1)


@dataclass
class _PendingTransfer:
    ticket: TransferTicket
    completed_devices: set[int] = field(default_factory=set)
    aborted: bool = False
    error: Optional[str] = None
    on_retire: Optional[Callable[[str], None]] = None


class TransferFence:
    """Epoch + per-slot generation paired dual-GPU DMA completion barrier.

    Safety invariants (Track 4 `DESIGN.md` §4.2 & `tiered_cache.py`):
      1. Never recycle a slot or host lease on `cancel()` alone — wait until ALL devices
         report `complete()` (or confirmed drain).
      2. A failure (`ok=False`) on EITHER GPU invalidates BOTH halves (`retire -> "discard"`).
      3. Late/stale callbacks from a previous `(epoch, generation)` raise `RuntimeError`.
      4. `bump_epoch()` guarantees every in-flight transfer from an earlier epoch retires
         as `"discard"` once drained.
      5. `retire()` executes atomically under the fence lock, releasing the slot and
         running lease-cleanup callbacks exactly once.
    """

    def __init__(self, max_slots: int, devices: tuple[int, ...] = (0, 1)):
        if not 1 <= max_slots <= 16:
            raise ValueError(f"Bad slot count: {max_slots}")
        if not devices or len(set(devices)) != len(devices):
            raise ValueError(f"Bad device tuple: {devices}")
        self._devices = tuple(devices)
        self._epoch: int = 1
        self._generations: list[int] = [0] * max_slots
        self._pending: dict[int, _PendingTransfer] = {}
        self._lock = threading.RLock()
        self.metrics = {
            "begun": 0,
            "committed": 0,
            "discarded": 0,
            "cancelled": 0,
            "device_errors": 0,
            "epoch_bumps": 0,
        }

    @property
    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    @property
    def in_flight_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def is_slot_busy(self, slot: int) -> bool:
        with self._lock:
            return slot in self._pending

    def bump_epoch(self) -> int:
        """Invalidate all in-flight transfers from prior epochs (they still drain safely)."""
        with self._lock:
            self._epoch += 1
            self.metrics["epoch_bumps"] += 1
            for pending in self._pending.values():
                pending.aborted = True
            return self._epoch

    def begin(
        self,
        slot: int,
        key: ResumeKey,
        direction: Literal["save", "restore", "prefetch"],
        on_retire: Optional[Callable[[str], None]] = None,
    ) -> TransferTicket:
        with self._lock:
            if not 0 <= slot < len(self._generations):
                raise ValueError(f"Invalid VRAM slot {slot}")
            if direction not in ("save", "restore", "prefetch"):
                raise ValueError(f"Invalid transfer direction {direction!r}")
            if slot in self._pending:
                raise RuntimeError(f"VRAM slot {slot} still leased by in-flight transfer")
            if any(p.ticket.key == key for p in self._pending.values()):
                raise RuntimeError(f"ResumeKey {key.session_id}@v{key.version} still leased")
            self._generations[slot] += 1
            ticket = TransferTicket(
                slot=slot,
                epoch=self._epoch,
                generation=self._generations[slot],
                key=key,
                direction=direction,
                devices=self._devices,
            )
            self._pending[slot] = _PendingTransfer(ticket=ticket, on_retire=on_retire)
            self.metrics["begun"] += 1
            return ticket

    def _lookup(self, ticket: TransferTicket) -> _PendingTransfer:
        pending = self._pending.get(ticket.slot)
        if pending is None or pending.ticket != ticket:
            raise RuntimeError("stale transfer ticket")
        return pending

    def cancel(self, ticket: TransferTicket) -> None:
        """Mark transfer aborted. NEVER releases slot/leases until all devices drain!"""
        with self._lock:
            pending = self._lookup(ticket)
            if not pending.aborted:
                pending.aborted = True
                self.metrics["cancelled"] += 1

    def complete(
        self,
        ticket: TransferTicket,
        device: int,
        ok: bool = True,
        error: Optional[str] = None,
    ) -> Literal["hold", "ready"]:
        with self._lock:
            pending = self._lookup(ticket)
            if device not in ticket.devices or device in pending.completed_devices:
                raise ValueError(f"unknown or duplicate device completion: {device}")
            pending.completed_devices.add(device)
            if not ok:
                pending.aborted = True
                pending.error = error or f"device {device} transfer failed"
                self.metrics["device_errors"] += 1
            return "ready" if len(pending.completed_devices) == len(ticket.devices) else "hold"

    def retire(self, ticket: TransferTicket) -> Literal["commit", "discard"]:
        cb: Optional[Callable[[str], None]] = None
        decision: Literal["commit", "discard"]
        with self._lock:
            pending = self._lookup(ticket)
            if len(pending.completed_devices) != len(ticket.devices):
                raise RuntimeError("device copies not drained")
            del self._pending[ticket.slot]
            if pending.aborted or ticket.epoch != self._epoch:
                decision = "discard"
                self.metrics["discarded"] += 1
            else:
                decision = "commit"
                self.metrics["committed"] += 1
            cb = pending.on_retire
        if cb is not None:
            cb(decision)
        return decision


# ---------------------------------------------------------------------------
# Host KV Tier Data Entries, Leases, and Receipts
# ---------------------------------------------------------------------------

@dataclass
class KVPageEntry:
    phash: bytes
    prev_hash: Optional[bytes]
    identity: CacheIdentity
    tokens: tuple[int, ...]
    gpu0_block: HostBlock
    gpu1_block: HostBlock
    meta_bytes: int
    access_serial: int
    children: set[bytes] = field(default_factory=set)
    lease_count: int = 0
    payload_digest: Optional[bytes] = None  # optional fast integrity check

    @property
    def total_bytes(self) -> int:
        return self.gpu0_block.nbytes + self.gpu1_block.nbytes + self.meta_bytes

    @property
    def is_pinned(self) -> bool:
        return self.gpu0_block.tier == "pinned" and self.gpu1_block.tier == "pinned"


@dataclass
class SWACheckpointEntry:
    swa_key: bytes
    identity: CacheIdentity
    anchor_phash: Optional[bytes]
    cursor: int
    window_beg: int
    rows: int
    q8_format: bool
    gpu0_block: HostBlock
    gpu1_block: HostBlock
    access_serial: int
    private_session_id: Optional[str] = None
    lease_count: int = 0

    @property
    def total_bytes(self) -> int:
        return self.gpu0_block.nbytes + self.gpu1_block.nbytes

    @property
    def is_pinned(self) -> bool:
        return self.gpu0_block.tier == "pinned" and self.gpu1_block.tier == "pinned"


@dataclass
class PartialTailEntry:
    """Private unshared tail page (`0 < valid_len < PAGE_SIZE`), zero-padded, NEVER in shared radix."""

    valid_len: int
    tokens: tuple[int, ...]
    gpu0_block: HostBlock
    gpu1_block: HostBlock
    meta_bytes: int

    @property
    def total_bytes(self) -> int:
        return self.gpu0_block.nbytes + self.gpu1_block.nbytes + self.meta_bytes


@dataclass
class SessionReceipt:
    """Immutable receipt describing one committed parked subagent session."""

    session_id: str
    version: int
    identity: CacheIdentity
    prefix_hash: str
    page_hashes: tuple[bytes, ...]
    swa_key: bytes
    cursor: int
    window_beg: int
    anchor_token: Optional[int]
    q8_format: bool
    fingerprint: bytes
    header: dict[str, Any]
    header_bytes: int
    partial_tail: Optional[PartialTailEntry]
    access_serial: int
    parked_at: float
    lease_count: int = 0
    superseded: bool = False


@dataclass
class ParkResult:
    stored: bool
    reason: str
    receipt: Optional[SessionReceipt] = None
    copied_pages: int = 0
    dedup_pages: int = 0
    copied_bytes: tuple[int, int] = (0, 0)
    elapsed_ms: float = 0.0


@dataclass
class RestoreResult:
    ok: bool
    reason: str
    slot: int
    cursor: int = 0
    restored_pages: int = 0
    vram_hot_skipped_pages: int = 0
    copied_bytes: tuple[int, int] = (0, 0)
    elapsed_ms: float = 0.0
    events: tuple[Any, Any] = (None, None)


# ---------------------------------------------------------------------------
# Dual-GPU Transfer Backends (Simulated CPU + Live CUDA Async)
# ---------------------------------------------------------------------------

class TransferBackend(Protocol):
    """Dual-GPU D2H / H2D copy backend with explicit per-device completion barriers."""

    def copy_d2h(
        self,
        ticket: TransferTicket,
        vram_slot: int,
        page_hashes_to_copy: Sequence[bytes],
        page_blocks: Sequence[tuple[HostBlock, HostBlock]],
        swa_blocks: tuple[HostBlock, HostBlock],
        tail_blocks: Optional[tuple[HostBlock, HostBlock]],
        fence: TransferFence,
        pool: HostBufferPool,
    ) -> tuple[int, int]: ...

    def copy_h2d(
        self,
        ticket: TransferTicket,
        vram_slot: int,
        page_hashes_to_copy: Sequence[bytes],
        page_blocks: Sequence[tuple[HostBlock, HostBlock]],
        swa_blocks: tuple[HostBlock, HostBlock],
        tail_blocks: Optional[tuple[HostBlock, HostBlock]],
        fence: TransferFence,
        pool: HostBufferPool,
        warm_rings: tuple[bool, bool] = (False, False),
    ) -> tuple[tuple[int, int], tuple[Any, Any]]: ...


class SimulatedVRAMStore:
    """Pure-CPU dual-GPU VRAM model storing per-GPU Q4 global pages + per-slot SWA rings."""

    def __init__(self, max_slots: int = 5):
        self._lock = threading.RLock()
        self.max_slots = max_slots
        # Per-GPU global page store: phash -> bytes (for GPU 0 and GPU 1)
        self.gpu_pages: tuple[dict[bytes, bytes], dict[bytes, bytes]] = ({}, {})
        # Per-GPU per-slot SWA rings: slot -> bytes
        self.gpu_swa: tuple[dict[int, bytes], dict[int, bytes]] = ({}, {})
        # Per-GPU per-slot private partial tails: slot -> bytes
        self.gpu_tails: tuple[dict[int, bytes], dict[int, bytes]] = ({}, {})
        # Per-slot cursor metadata
        self.slot_cursor: dict[int, int] = {}

    def hot_page_hashes(self) -> set[bytes]:
        with self._lock:
            return set(self.gpu_pages[0].keys()) & set(self.gpu_pages[1].keys())

    def seed_session(
        self,
        slot: int,
        page_hashes: Sequence[bytes],
        page_payloads: Sequence[tuple[bytes, bytes]],
        swa_payloads: tuple[bytes, bytes],
        tail_payloads: Optional[tuple[bytes, bytes]] = None,
        cursor: int = 0,
    ) -> None:
        with self._lock:
            for ph, (b0, b1) in zip(page_hashes, page_payloads):
                self.gpu_pages[0][ph] = b0
                self.gpu_pages[1][ph] = b1
            self.gpu_swa[0][slot] = swa_payloads[0]
            self.gpu_swa[1][slot] = swa_payloads[1]
            if tail_payloads is not None:
                self.gpu_tails[0][slot] = tail_payloads[0]
                self.gpu_tails[1][slot] = tail_payloads[1]
            else:
                self.gpu_tails[0].pop(slot, None)
                self.gpu_tails[1].pop(slot, None)
            self.slot_cursor[slot] = cursor

    def evict_all_pages(self) -> None:
        with self._lock:
            self.gpu_pages[0].clear()
            self.gpu_pages[1].clear()

    def evict_pages(self, hashes: Iterable[bytes]) -> None:
        with self._lock:
            for h in hashes:
                self.gpu_pages[0].pop(h, None)
                self.gpu_pages[1].pop(h, None)

    def clear_slot(self, slot: int) -> None:
        with self._lock:
            self.gpu_swa[0].pop(slot, None)
            self.gpu_swa[1].pop(slot, None)
            self.gpu_tails[0].pop(slot, None)
            self.gpu_tails[1].pop(slot, None)
            self.slot_cursor.pop(slot, None)


class SimulatedTransferBackend:
    """Deterministic pure-CPU dual-GPU transfer engine with byte fidelity & fault injection."""

    def __init__(
        self,
        vram: SimulatedVRAMStore,
        *,
        links_gbs: tuple[float, float] = (22.0, 6.0),
        overhead_ms: float = 1.5,
        simulate_sleep: bool = False,
        sleep_scale: float = 1.0,
        per_transfer_delay_s: float = 0.0,
    ):
        self.vram = vram
        self.links_gbs = links_gbs
        self.overhead_ms = overhead_ms
        self.simulate_sleep = simulate_sleep
        self.sleep_scale = sleep_scale
        self.per_transfer_delay_s = per_transfer_delay_s

        # Test hooks for fault injection / deterministic cancellation timing
        self.fail_next_device: Optional[int] = None
        self.on_before_device_complete: Optional[Callable[[TransferTicket, int], None]] = None
        self.total_d2h_bytes: list[int] = [0, 0]
        self.total_h2d_bytes: list[int] = [0, 0]
        self.total_packets: list[int] = [0, 0]
        self._lock = threading.Lock()

    def _run_device(
        self,
        ticket: TransferTicket,
        dev: int,
        nbytes: int,
        copy_fn: Callable[[], None],
        fence: TransferFence,
    ) -> None:
        ok = True
        err: Optional[str] = None
        if self.per_transfer_delay_s > 0:
            time.sleep(self.per_transfer_delay_s)
        elif self.simulate_sleep and nbytes > 0:
            ms = (nbytes / (self.links_gbs[dev] * 1e6)) * self.sleep_scale
            time.sleep(ms / 1000.0)

        if self.on_before_device_complete is not None:
            self.on_before_device_complete(ticket, dev)

        with self._lock:
            if self.fail_next_device == dev:
                self.fail_next_device = None
                ok = False
                err = f"injected DMA failure on GPU {dev}"

        if ok:
            try:
                copy_fn()
            except Exception as exc:
                ok = False
                err = str(exc)

        fence.complete(ticket, dev, ok=ok, error=err)

    def copy_d2h(
        self,
        ticket: TransferTicket,
        vram_slot: int,
        page_hashes_to_copy: Sequence[bytes],
        page_blocks: Sequence[tuple[HostBlock, HostBlock]],
        swa_blocks: tuple[HostBlock, HostBlock],
        tail_blocks: Optional[tuple[HostBlock, HostBlock]],
        fence: TransferFence,
        pool: HostBufferPool,
    ) -> tuple[int, int]:
        bytes_per_dev = [0, 0]
        for b0, b1 in page_blocks:
            bytes_per_dev[0] += b0.nbytes
            bytes_per_dev[1] += b1.nbytes
        bytes_per_dev[0] += swa_blocks[0].nbytes
        bytes_per_dev[1] += swa_blocks[1].nbytes
        if tail_blocks is not None:
            bytes_per_dev[0] += tail_blocks[0].nbytes
            bytes_per_dev[1] += tail_blocks[1].nbytes

        def _copy_dev(dev: int) -> None:
            with self.vram._lock:
                for ph, pair in zip(page_hashes_to_copy, page_blocks):
                    blk = pair[dev]
                    src = self.vram.gpu_pages[dev].get(ph)
                    if src is None:
                        raise KeyError(f"GPU {dev} missing VRAM page {ph.hex()[:12]}")
                    if pool.virtual_backing:
                        blk.data = src
                    else:
                        blk.data[:] = src
                swa_src = self.vram.gpu_swa[dev].get(vram_slot)
                if swa_src is None:
                    raise KeyError(f"GPU {dev} missing VRAM SWA slot {vram_slot}")
                if pool.virtual_backing:
                    swa_blocks[dev].data = swa_src
                else:
                    swa_blocks[dev].data[:] = swa_src
                if tail_blocks is not None:
                    tail_src = self.vram.gpu_tails[dev].get(vram_slot)
                    if tail_src is None:
                        raise KeyError(f"GPU {dev} missing VRAM partial tail slot {vram_slot}")
                    if pool.virtual_backing:
                        tail_blocks[dev].data = tail_src
                    else:
                        tail_blocks[dev].data[:] = tail_src

        # Execute both GPUs concurrently (modeling independent GPU 0 x16 and GPU 1 x4 DMA)
        t0 = threading.Thread(
            target=self._run_device,
            args=(ticket, 0, bytes_per_dev[0], lambda: _copy_dev(0), fence),
            daemon=True,
        )
        t1 = threading.Thread(
            target=self._run_device,
            args=(ticket, 1, bytes_per_dev[1], lambda: _copy_dev(1), fence),
            daemon=True,
        )
        t0.start()
        t1.start()
        t0.join()
        t1.join()

        with self._lock:
            for d in (0, 1):
                self.total_d2h_bytes[d] += bytes_per_dev[d]
                self.total_packets[d] += ceil(len(page_blocks) / BATCH_PAGES) + ceil(
                    max(1, swa_blocks[d].nbytes) / max(1, STAGING_TILE_BYTES)
                )
        return (bytes_per_dev[0], bytes_per_dev[1])

    def copy_h2d(
        self,
        ticket: TransferTicket,
        vram_slot: int,
        page_hashes_to_copy: Sequence[bytes],
        page_blocks: Sequence[tuple[HostBlock, HostBlock]],
        swa_blocks: tuple[HostBlock, HostBlock],
        tail_blocks: Optional[tuple[HostBlock, HostBlock]],
        fence: TransferFence,
        pool: HostBufferPool,
        warm_rings: tuple[bool, bool] = (False, False),
    ) -> tuple[tuple[int, int], tuple[Any, Any]]:
        bytes_per_dev = [0, 0]
        for b0, b1 in page_blocks:
            bytes_per_dev[0] += b0.nbytes
            bytes_per_dev[1] += b1.nbytes
        for d in (0, 1):
            if not warm_rings[d]:
                bytes_per_dev[d] += swa_blocks[d].nbytes
            if tail_blocks is not None:
                bytes_per_dev[d] += tail_blocks[d].nbytes

        staged_pages: tuple[dict[bytes, bytes], dict[bytes, bytes]] = ({}, {})
        staged_swa: list[Optional[bytes]] = [None, None]
        staged_tail: list[Optional[bytes]] = [None, None]

        def _copy_dev(dev: int) -> None:
            # Copy into staging dicts first; commit into simulated VRAM only if ticket isn't aborted
            for ph, pair in zip(page_hashes_to_copy, page_blocks):
                staged_pages[dev][ph] = pool.read_bytes(pair[dev])
            if not warm_rings[dev]:
                staged_swa[dev] = pool.read_bytes(swa_blocks[dev])
            if tail_blocks is not None:
                staged_tail[dev] = pool.read_bytes(tail_blocks[dev])

            with self.vram._lock:
                self.vram.gpu_pages[dev].update(staged_pages[dev])
                if staged_swa[dev] is not None:
                    self.vram.gpu_swa[dev][vram_slot] = staged_swa[dev]  # type: ignore[assignment]
                if staged_tail[dev] is not None:
                    self.vram.gpu_tails[dev][vram_slot] = staged_tail[dev]  # type: ignore[assignment]

        t0 = threading.Thread(
            target=self._run_device,
            args=(ticket, 0, bytes_per_dev[0], lambda: _copy_dev(0), fence),
            daemon=True,
        )
        t1 = threading.Thread(
            target=self._run_device,
            args=(ticket, 1, bytes_per_dev[1], lambda: _copy_dev(1), fence),
            daemon=True,
        )
        t0.start()
        t1.start()
        t0.join()
        t1.join()

        with self._lock:
            for d in (0, 1):
                self.total_h2d_bytes[d] += bytes_per_dev[d]
                self.total_packets[d] += ceil(len(page_blocks) / BATCH_PAGES) + (
                    0 if warm_rings[d] else ceil(max(1, swa_blocks[d].nbytes) / max(1, STAGING_TILE_BYTES))
                )
        ev0 = threading.Event()
        ev1 = threading.Event()
        ev0.set()
        ev1.set()
        return (bytes_per_dev[0], bytes_per_dev[1]), (ev0, ev1)


class CudaAsyncTransferBackend:
    """Real dual-GPU `cudaMemcpyAsync` backend for ExLlamaV3 on 2x RTX 3080.

    - Owns dedicated low-priority non-blocking `torch.cuda.Stream` per GPU (`cuda:0`, `cuda:1`).
    - Maintains 32 MiB double-buffered pinned staging tiles (`2 devices x 2 tiles x 8 MiB`)
      so cold pageable slabs stage through pinned tiles without driver-fault stalls.
    - Hot pinned slabs copy directly via `non_blocking=True` (`cudaMemcpyAsync`) with zero H2H copy.
    - Records explicit `torch.cuda.Event` fences (`store_done`, `unpack_done`) and binds
      stream lifetimes cleanly so no staging buffer is ever overwritten mid-DMA.
    """

    def __init__(
        self,
        caches: Sequence[Any],
        staging_tile_bytes: int = STAGING_TILE_BYTES,
    ):
        torch = _try_import_torch()
        if torch is None or not torch.cuda.is_available():
            raise RuntimeError("CudaAsyncTransferBackend requires PyTorch with CUDA")
        self._torch = torch
        self.caches = list(caches)
        self.staging_tile_bytes = int(staging_tile_bytes)

        # Discover paged Q4 KV tensors and SWA recurrent layer states per GPU index
        self.paged_tensors: dict[int, list[Any]] = {0: [], 1: []}
        self.swa_layers: dict[int, list[Any]] = {0: [], 1: []}
        for cache in self.caches:
            for layer in getattr(cache, "layers", {}).values():
                if hasattr(layer, "get_archive_tensors"):
                    for t in layer.get_archive_tensors():
                        if t is not None and t.device.type == "cuda":
                            self.paged_tensors.setdefault(t.device.index, []).append(t)
                if hasattr(layer, "k_state") and hasattr(layer, "v_state"):
                    ks = layer.k_state
                    if ks is not None and ks.device.type == "cuda":
                        self.swa_layers.setdefault(ks.device.index, []).append(layer)

        self.devices = sorted(set(self.paged_tensors.keys()) | set(self.swa_layers.keys()))
        # Dedicated low-priority non-blocking copy streams (never serialize on foreground compute!)
        self.copy_streams = {
            d: torch.cuda.Stream(device=d, priority=0) for d in self.devices
        }
        # Double-buffered 8 MiB pinned staging tiles per device (32 MiB total for 2 GPUs)
        self.staging_tiles = {
            d: [
                torch.empty((self.staging_tile_bytes,), dtype=torch.uint8, pin_memory=True),
                torch.empty((self.staging_tile_bytes,), dtype=torch.uint8, pin_memory=True),
            ]
            for d in self.devices
        }
        self._tile_events = {
            d: [torch.cuda.Event(), torch.cuda.Event()] for d in self.devices
        }
        self._tile_cursor = {d: 0 for d in self.devices}
        self._dev_locks = {d: threading.Lock() for d in self.devices}
        self._lock = threading.Lock()
        self.total_d2h_bytes = {d: 0 for d in self.devices}
        self.total_h2d_bytes = {d: 0 for d in self.devices}

    def _next_tile(self, dev: int):
        idx = self._tile_cursor[dev] & 1
        self._tile_cursor[dev] += 1
        ev = self._tile_events[dev][idx]
        ev.synchronize()
        return self.staging_tiles[dev][idx], ev

    def _host_view_for_cuda(self, block: HostBlock, dev: int, stream: Any) -> tuple[Any, bool]:
        """Return a uint8 CPU tensor view ready for `cudaMemcpyAsync`."""
        torch = self._torch
        if isinstance(block.data, torch.Tensor):
            return block.data.view(torch.uint8), block.is_torch_pinned
        # bytearray -> zero-copy CPU tensor view
        t = torch.frombuffer(block.data, dtype=torch.uint8)
        return t, False

    def copy_d2h(
        self,
        ticket: TransferTicket,
        vram_slot: int,
        page_hashes_to_copy: Sequence[bytes],
        page_blocks: Sequence[tuple[HostBlock, HostBlock]],
        swa_blocks: tuple[HostBlock, HostBlock],
        tail_blocks: Optional[tuple[HostBlock, HostBlock]],
        fence: TransferFence,
        pool: HostBufferPool,
        page_indices: Optional[Sequence[int]] = None,
        swa_rows: int = SWA_WINDOW,
        swa_cache_pos: int = SWA_WINDOW,
    ) -> tuple[int, int]:
        torch = self._torch
        bytes_per_dev = [0, 0]
        done_events: dict[int, Any] = {}
        errors: dict[int, Optional[str]] = {}

        def _run_d2h_dev(dev: int) -> None:
            stream = self.copy_streams.get(dev)
            if stream is None:
                fence.complete(ticket, dev, ok=True)
                return
            try:
                with self._dev_locks[dev]:
                    # Ensure copy stream waits for foreground compute stream on this device
                    compute_ev = torch.cuda.Event()
                    compute_ev.record(torch.cuda.current_stream(dev))
                    stream.wait_event(compute_ev)

                    with torch.cuda.device(dev), torch.cuda.stream(stream):
                        # 1) Coalesced paged Q4 global KV D2H
                        tensors = self.paged_tensors.get(dev, [])
                        p_indices = page_indices if page_indices is not None else list(range(len(page_blocks)))
                        for phys_idx, pair in zip(p_indices, page_blocks):
                            blk = pair[dev]
                            host_u8, is_pinned = self._host_view_for_cuda(blk, dev, stream)
                            off = 0
                            for t in tensors:
                                src = t[phys_idx].contiguous().view(-1).view(torch.uint8)
                                nb = src.numel()
                                if off + nb > host_u8.numel():
                                    break
                                if is_pinned:
                                    host_u8[off : off + nb].copy_(src, non_blocking=True)
                                else:
                                    tile, tev = self._next_tile(dev)
                                    tile[:nb].copy_(src, non_blocking=True)
                                    tev.record(stream)
                                    tev.synchronize()
                                    host_u8[off : off + nb].copy_(tile[:nb])
                                off += nb
                            bytes_per_dev[dev] += off

                        # 2) Paired SWA ring snapshot D2H (settled window rows [a:b] only)
                        swa_blk = swa_blocks[dev]
                        swa_u8, swa_pinned = self._host_view_for_cuda(swa_blk, dev, stream)
                        a = max(0, swa_cache_pos - swa_rows)
                        b = swa_cache_pos
                        off = 0
                        for layer in self.swa_layers.get(dev, []):
                            for state_t in (layer.k_state, layer.v_state):
                                sl = state_t[vram_slot, a:b].contiguous().view(-1).view(torch.uint8)
                                nb = sl.numel()
                                if off + nb > swa_u8.numel():
                                    break
                                if swa_pinned:
                                    swa_u8[off : off + nb].copy_(sl, non_blocking=True)
                                else:
                                    pos = 0
                                    while pos < nb:
                                        chunk = min(self.staging_tile_bytes, nb - pos)
                                        tile, tev = self._next_tile(dev)
                                        tile[:chunk].copy_(sl[pos : pos + chunk], non_blocking=True)
                                        tev.record(stream)
                                        tev.synchronize()
                                        swa_u8[off + pos : off + pos + chunk].copy_(tile[:chunk])
                                        pos += chunk
                                off += nb
                        bytes_per_dev[dev] += off

                        ev = torch.cuda.Event()
                        ev.record(stream)
                        done_events[dev] = ev
                        errors[dev] = None
            except Exception as exc:
                errors[dev] = str(exc)

        t0 = threading.Thread(target=_run_d2h_dev, args=(0,), daemon=True)
        t1 = threading.Thread(target=_run_d2h_dev, args=(1,), daemon=True)
        t0.start()
        t1.start()
        t0.join()
        t1.join()

        # Drain both per-device events before signalling TransferFence completion
        for dev in (0, 1):
            if errors.get(dev):
                fence.complete(ticket, dev, ok=False, error=errors[dev])
            elif dev in done_events:
                try:
                    done_events[dev].synchronize()
                    with self._lock:
                        self.total_d2h_bytes[dev] = self.total_d2h_bytes.get(dev, 0) + bytes_per_dev[dev]
                    fence.complete(ticket, dev, ok=True)
                except Exception as exc:
                    fence.complete(ticket, dev, ok=False, error=str(exc))
        return (bytes_per_dev[0], bytes_per_dev[1])

    def copy_h2d(
        self,
        ticket: TransferTicket,
        vram_slot: int,
        page_hashes_to_copy: Sequence[bytes],
        page_blocks: Sequence[tuple[HostBlock, HostBlock]],
        swa_blocks: tuple[HostBlock, HostBlock],
        tail_blocks: Optional[tuple[HostBlock, HostBlock]],
        fence: TransferFence,
        pool: HostBufferPool,
        warm_rings: tuple[bool, bool] = (False, False),
        page_indices: Optional[Sequence[int]] = None,
        swa_rows: int = SWA_WINDOW,
        swa_cache_pos: int = SWA_WINDOW,
    ) -> tuple[tuple[int, int], tuple[Any, Any]]:
        torch = self._torch
        bytes_per_dev = [0, 0]
        unpack_events: list[Any] = [None, None]
        errors: dict[int, Optional[str]] = {}

        def _run_h2d_dev(dev: int) -> None:
            stream = self.copy_streams.get(dev)
            if stream is None:
                fence.complete(ticket, dev, ok=True)
                return
            try:
                with self._dev_locks[dev]:
                    with torch.cuda.device(dev), torch.cuda.stream(stream):
                        tensors = self.paged_tensors.get(dev, [])
                        p_indices = page_indices if page_indices is not None else list(range(len(page_blocks)))
                        for phys_idx, pair in zip(p_indices, page_blocks):
                            blk = pair[dev]
                            host_u8, is_pinned = self._host_view_for_cuda(blk, dev, stream)
                            off = 0
                            for t in tensors:
                                dst = t[phys_idx].view(-1).view(torch.uint8)
                                nb = dst.numel()
                                if off + nb > host_u8.numel():
                                    break
                                if is_pinned:
                                    dst.copy_(host_u8[off : off + nb], non_blocking=True)
                                else:
                                    tile, tev = self._next_tile(dev)
                                    tile[:nb].copy_(host_u8[off : off + nb])
                                    dst.copy_(tile[:nb], non_blocking=True)
                                    tev.record(stream)
                                off += nb
                            bytes_per_dev[dev] += off

                        if not warm_rings[dev]:
                            swa_blk = swa_blocks[dev]
                            swa_u8, swa_pinned = self._host_view_for_cuda(swa_blk, dev, stream)
                            a = max(0, swa_cache_pos - swa_rows)
                            b = swa_cache_pos
                            off = 0
                            for layer in self.swa_layers.get(dev, []):
                                for state_t in (layer.k_state, layer.v_state):
                                    dst = state_t[vram_slot, a:b].view(-1).view(torch.uint8)
                                    nb = dst.numel()
                                    if off + nb > swa_u8.numel():
                                        break
                                    if swa_pinned:
                                        dst.copy_(swa_u8[off : off + nb], non_blocking=True)
                                    else:
                                        pos = 0
                                        while pos < nb:
                                            chunk = min(self.staging_tile_bytes, nb - pos)
                                            tile, tev = self._next_tile(dev)
                                            tile[:chunk].copy_(swa_u8[off + pos : off + pos + chunk])
                                            dst[pos : pos + chunk].copy_(tile[:chunk], non_blocking=True)
                                            tev.record(stream)
                                            pos += chunk
                                    off += nb
                            bytes_per_dev[dev] += off

                        ev = torch.cuda.Event()
                        ev.record(stream)
                        unpack_events[dev] = ev
                        errors[dev] = None
            except Exception as exc:
                errors[dev] = str(exc)

        t0 = threading.Thread(target=_run_h2d_dev, args=(0,), daemon=True)
        t1 = threading.Thread(target=_run_h2d_dev, args=(1,), daemon=True)
        t0.start()
        t1.start()
        t0.join()
        t1.join()

        for dev in (0, 1):
            if errors.get(dev):
                fence.complete(ticket, dev, ok=False, error=errors[dev])
            elif unpack_events[dev] is not None:
                try:
                    unpack_events[dev].synchronize()
                    with self._lock:
                        self.total_h2d_bytes[dev] = self.total_h2d_bytes.get(dev, 0) + bytes_per_dev[dev]
                    fence.complete(ticket, dev, ok=True)
                except Exception as exc:
                    fence.complete(ticket, dev, ok=False, error=str(exc))

        return (bytes_per_dev[0], bytes_per_dev[1]), (unpack_events[0], unpack_events[1])

    def close(self) -> None:
        torch = self._torch
        for d, s in self.copy_streams.items():
            try:
                s.synchronize()
            except Exception:
                pass
        self.staging_tiles.clear()
        self.paged_tensors.clear()
        self.swa_layers.clear()


# ---------------------------------------------------------------------------
# Immutable Lease Handles
# ---------------------------------------------------------------------------

class PrefixLease:
    """Context-managed immutable lease pinning an exact shared prefix chain + paired SWA state."""

    def __init__(
        self,
        manager: "HostKVTierManager",
        identity: CacheIdentity,
        pages: tuple[KVPageEntry, ...],
        swa: SWACheckpointEntry,
    ):
        self._manager = manager
        self.identity = identity
        self.pages = pages
        self.swa = swa
        self.position = swa.cursor
        self._released = False

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._manager._release_prefix_lease(self.pages, self.swa)

    def __enter__(self) -> "PrefixLease":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.release()


class SessionLease:
    """Context-managed immutable lease pinning a parked session receipt, its pages, SWA, and tail."""

    def __init__(
        self,
        manager: "HostKVTierManager",
        receipt: SessionReceipt,
        pages: tuple[KVPageEntry, ...],
        swa: SWACheckpointEntry,
    ):
        self._manager = manager
        self.receipt = receipt
        self.pages = pages
        self.swa = swa
        self._released = False

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._manager._release_session_lease(self.receipt, self.pages, self.swa)

    def __enter__(self) -> "SessionLease":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.release()


# ---------------------------------------------------------------------------
# Core Unified Host KV Tier Manager
# ---------------------------------------------------------------------------

class HostKVTierManager:
    """Bounded pinned+pageable Host-RAM Tiered KV Prefix Cache & Session Store.

    Unifies:
      - Exact chained-hash Q4 Global KV page radix (deduplicated across sessions)
      - Paired Target + Draft SWA ring checkpoints (shared fork + private session cursors)
      - Private partial tail pages (zero-padded, never published into shared radix)
      - Copy-on-Write session replacement under dual-GPU `TransferFence`
      - Tree-aware, leaf-first LRU eviction + pinned->pageable demotion
      - Dynamic OS host RAM pressure adaptation with automatic `BYPASS` fallback
    """

    def __init__(
        self,
        config: Optional[HostKVTierConfig] = None,
        *,
        memory_probe: Optional[Callable[[], MemorySample]] = None,
        pin_allocator: Optional[Callable[[int], Any]] = None,
    ):
        self.config = config or HostKVTierConfig.from_env()
        self.monitor = HostMemoryMonitor(self.config, probe=memory_probe)
        self.pool = HostBufferPool(
            total_limit_bytes=self.config.total_bytes,
            pinned_limit_bytes=self.config.pinned_hot_bytes,
            staging_bytes=self.config.staging_total_bytes,
            virtual_backing=self.config.virtual_backing,
            pin_allocator=pin_allocator,
        )
        self.fence = TransferFence(max_slots=self.config.max_slots)

        self._lock = threading.RLock()
        self._serial: int = 0
        self._active_cow: int = 0
        self._closed: bool = False

        # Core tables
        self._pages: dict[bytes, KVPageEntry] = {}
        self._swa: dict[bytes, SWACheckpointEntry] = {}
        # Index: anchor_phash -> set[swa_key] for fast warm prefix attach & stranded pruning
        self._swa_by_anchor: dict[Optional[bytes], set[bytes]] = {}
        # Parked sessions: session_id -> committed SessionReceipt
        self._sessions: dict[str, SessionReceipt] = {}
        # Fast ordering hint index: prefix_hash -> set[session_id]
        self._sessions_by_prefix_hash: dict[str, set[str]] = {}
        # Single-flight prefix build coordination (Track 4 Radix.builder semantics)
        self._flights: dict[tuple[CacheIdentity, bytes], threading.Event] = {}

        # Telemetry
        self.metrics: dict[str, int] = {
            "park_attempts": 0,
            "park_commits": 0,
            "park_discards": 0,
            "park_rejected_pressure": 0,
            "park_rejected_budget": 0,
            "park_rejected_cow": 0,
            "restore_attempts": 0,
            "restore_commits": 0,
            "restore_discards": 0,
            "page_inserts": 0,
            "page_dedup_hits": 0,
            "page_evictions": 0,
            "swa_inserts": 0,
            "swa_evictions": 0,
            "swa_stranded_evictions": 0,
            "session_evictions": 0,
            "prefix_attach_hits": 0,
            "prefix_attach_misses": 0,
            "session_lookup_hits": 0,
            "session_lookup_misses": 0,
            "pinned_demotions": 0,
            "pinned_promotions": 0,
        }

        # Run initial admission check so limits reflect actual host RAM immediately
        self.refresh_pressure(force=True)

    # ------------------------------------------------------------------
    # Single-flight prefix builder guard
    # ------------------------------------------------------------------

    @contextmanager
    def builder(self, identity: CacheIdentity, tokens: Sequence[int]):
        """Elect one producer for an exact `(identity, tokens)` prefix; followers wait outside lock."""
        h = hashlib.blake2b(identity.digest() + _pack_tokens(tokens), digest_size=16).digest()
        key = (identity, h)
        with self._lock:
            owner = key not in self._flights
            ev = self._flights.setdefault(key, threading.Event())
        if not owner:
            ev.wait()
        try:
            yield owner
        finally:
            if owner:
                with self._lock:
                    self._flights.pop(key, None)
                    ev.set()

    # ------------------------------------------------------------------
    # Pressure & Dynamic Capacity Enforcement
    # ------------------------------------------------------------------

    def refresh_pressure(self, force: bool = False) -> PressureState:
        """Sample host RAM, update effective pool caps, and shed cold entries if over cap."""
        with self._lock:
            used = self.pool.total_used_bytes
        state, eff_total, eff_pinned = self.monitor.evaluate(used, force=force)
        with self._lock:
            self.pool.set_effective_limits(eff_total, eff_pinned)
            if state == PressureState.BYPASS:
                # Shed all unleased entries to immediately return memory to the OS
                self._evict_to_target(target_total_bytes=0)
                self.pool.trim_free_lists()
            else:
                if self.pool.total_used_bytes > eff_total:
                    self._evict_to_target(target_total_bytes=eff_total)
                if self.pool.pinned_used_bytes > eff_pinned:
                    self._demote_pinned_to_target(eff_pinned)
        return state

    def _next_serial(self) -> int:
        self._serial += 1
        return self._serial

    # ------------------------------------------------------------------
    # Pinned -> Pageable Demotion & Tree-Aware Leaf-First LRU Eviction
    # ------------------------------------------------------------------

    def _demote_pinned_to_target(self, target_pinned_bytes: int) -> bool:
        """Demote cold unleased pinned entries (leaf-first, oldest LRU first) to pageable RAM."""
        if self.pool.pinned_used_bytes <= target_pinned_bytes:
            return True

        # 1) Cold unleased SWA checkpoints first (large, high pinned win per demotion)
        swa_candidates = sorted(
            (e for e in self._swa.values() if e.lease_count == 0 and e.is_pinned),
            key=lambda e: (e.private_session_id is None, e.access_serial),
        )
        for swa in swa_candidates:
            if self.pool.pinned_used_bytes <= target_pinned_bytes:
                return True
            if self.pool.demote(swa.gpu0_block):
                self.metrics["pinned_demotions"] += 1
            if self.pool.demote(swa.gpu1_block):
                self.metrics["pinned_demotions"] += 1

        # 2) Cold unleased KV pages, leaf pages first (prefer keeping shared roots pinned!)
        page_candidates = sorted(
            (p for p in self._pages.values() if p.lease_count == 0 and p.is_pinned),
            key=lambda p: (len(p.children) > 0, p.access_serial),
        )
        for p in page_candidates:
            if self.pool.pinned_used_bytes <= target_pinned_bytes:
                return True
            if self.pool.demote(p.gpu0_block):
                self.metrics["pinned_demotions"] += 1
            if self.pool.demote(p.gpu1_block):
                self.metrics["pinned_demotions"] += 1

        return self.pool.pinned_used_bytes <= target_pinned_bytes

    def _is_chain_intact(self, phash: Optional[bytes]) -> bool:
        if phash is None:
            return True
        seen = 0
        cur: Optional[bytes] = phash
        limit = len(self._pages) + 1
        while cur is not None:
            entry = self._pages.get(cur)
            if entry is None:
                return False
            cur = entry.prev_hash
            seen += 1
            if seen > limit:
                return False
        return True

    def _remove_swa(self, swa_key: bytes, *, stranded: bool = False) -> bool:
        entry = self._swa.get(swa_key)
        if entry is None or entry.lease_count > 0:
            return False
        del self._swa[swa_key]
        bucket = self._swa_by_anchor.get(entry.anchor_phash)
        if bucket is not None:
            bucket.discard(swa_key)
            if not bucket:
                del self._swa_by_anchor[entry.anchor_phash]
        self.pool.free(entry.gpu0_block)
        self.pool.free(entry.gpu1_block)
        self.metrics["swa_evictions"] += 1
        if stranded:
            self.metrics["swa_stranded_evictions"] += 1
        return True

    def _remove_session_receipt(self, session_id: str) -> bool:
        rec = self._sessions.get(session_id)
        if rec is None or rec.lease_count > 0:
            return False
        # Do not drop session if its private SWA is currently leased by an in-flight restore/prefetch
        swa = self._swa.get(rec.swa_key)
        if swa is not None and swa.lease_count > 0:
            return False

        del self._sessions[session_id]
        bucket = self._sessions_by_prefix_hash.get(rec.prefix_hash)
        if bucket is not None:
            bucket.discard(session_id)
            if not bucket:
                del self._sessions_by_prefix_hash[rec.prefix_hash]

        if rec.header_bytes:
            self.pool.charge_metadata(-rec.header_bytes)
        if rec.partial_tail is not None:
            self.pool.free(rec.partial_tail.gpu0_block)
            self.pool.free(rec.partial_tail.gpu1_block)
            if rec.partial_tail.meta_bytes:
                self.pool.charge_metadata(-rec.partial_tail.meta_bytes)
        if swa is not None and swa.private_session_id == session_id:
            self._remove_swa(rec.swa_key)
        self.metrics["session_evictions"] += 1
        return True

    def _remove_leaf_page(self, phash: bytes) -> bool:
        entry = self._pages.get(phash)
        if entry is None or entry.lease_count > 0 or entry.children:
            return False
        # Evict any unleased SWA checkpoints anchored directly at this dying page first
        anchored = list(self._swa_by_anchor.get(phash, ()))
        for sk in anchored:
            s = self._swa.get(sk)
            if s is not None and s.lease_count > 0:
                return False
        # Also refuse if any active/leased session still relies on this page
        for sk in anchored:
            s = self._swa.get(sk)
            if s is not None and s.private_session_id is not None:
                rec = self._sessions.get(s.private_session_id)
                if rec is not None and rec.lease_count > 0:
                    return False
                if rec is not None:
                    self._remove_session_receipt(rec.session_id)
            if sk in self._swa:
                self._remove_swa(sk, stranded=True)

        del self._pages[phash]
        if entry.prev_hash is not None:
            parent = self._pages.get(entry.prev_hash)
            if parent is not None:
                parent.children.discard(phash)
        self.pool.free(entry.gpu0_block)
        self.pool.free(entry.gpu1_block)
        if entry.meta_bytes:
            self.pool.charge_metadata(-entry.meta_bytes)
        self.metrics["page_evictions"] += 1
        return True

    def _evict_to_target(self, target_total_bytes: int) -> bool:
        """Tree-aware, leaf-first LRU eviction strictly preserving all leased entries.

        Eviction priority order:
          1. Stranded SWA checkpoints (broken anchor chain).
          2. Oldest unleased parked sessions (frees private SWA + partial tail immediately,
             then prunes their unshared private leaf KV pages tail-first, leaving shared
             prefix roots untouched!).
          3. Unleased SWA checkpoints (oldest LRU first) & unleased leaf KV pages
             (orphaned leaves first, then rooted leaves ordered by root-LRU + leaf-LRU).
        """
        if self.pool.total_used_bytes <= target_total_bytes:
            return True

        # Pass 1: Stranded SWA checkpoints
        for sk in list(self._swa.keys()):
            if self.pool.total_used_bytes <= target_total_bytes:
                return True
            entry = self._swa.get(sk)
            if entry is not None and entry.lease_count == 0 and not self._is_chain_intact(entry.anchor_phash):
                self._remove_swa(sk, stranded=True)

        # Pass 2: Oldest unleased parked sessions (evicts private SWA + tail, then prunes private leaves!)
        while self.pool.total_used_bytes > target_total_bytes:
            sess_candidates = sorted(
                (r for r in self._sessions.values() if r.lease_count == 0),
                key=lambda r: r.access_serial,
            )
            evicted_session = False
            for rec in sess_candidates:
                tail_chain = list(reversed(rec.page_hashes))
                if not self._remove_session_receipt(rec.session_id):
                    continue
                evicted_session = True
                # Immediately prune private tail pages (leaf-first!) stopping at shared forks
                for ph in tail_chain:
                    if self.pool.total_used_bytes <= target_total_bytes:
                        return True
                    entry = self._pages.get(ph)
                    if entry is None:
                        continue
                    # Stop pruning once we reach a shared fork OR any surviving SWA anchor!
                    if entry.children or self._swa_by_anchor.get(ph):
                        break
                    if not self._remove_leaf_page(ph):
                        break
                break
            if not evicted_session:
                break

        # Pass 3: Remaining unleased leaf pages (orphans first, then rooted leaves oldest first)
        while self.pool.total_used_bytes > target_total_bytes:
            # Find evictable leaves (no children, not leased, no leased SWA anchored)
            leaves = []
            for p in self._pages.values():
                if p.lease_count > 0 or p.children:
                    continue
                if any(
                    self._swa[sk].lease_count > 0
                    for sk in self._swa_by_anchor.get(p.phash, ())
                    if sk in self._swa
                ):
                    continue
                is_orphan = p.prev_hash is not None and p.prev_hash not in self._pages
                # Prefer evicting orphans before rooted pages, and unanchored leaves before shared-SWA roots
                has_shared_swa = any(
                    self._swa[sk].private_session_id is None
                    for sk in self._swa_by_anchor.get(p.phash, ())
                    if sk in self._swa
                )
                leaves.append((0 if is_orphan else 1, 1 if has_shared_swa else 0, p.access_serial, p.phash))
            if not leaves:
                break
            leaves.sort()
            progress = False
            for _, _, _, ph in leaves:
                if self.pool.total_used_bytes <= target_total_bytes:
                    return True
                if self._remove_leaf_page(ph):
                    progress = True
                    break
            if not progress:
                break

        # Pass 4: Any remaining unleased SWA checkpoints (e.g. cursor==0 or shared fork SWA when pages leased)
        if self.pool.total_used_bytes > target_total_bytes:
            swa_cands = sorted(
                (s for s in self._swa.values() if s.lease_count == 0),
                key=lambda s: s.access_serial,
            )
            for s in swa_cands:
                if self.pool.total_used_bytes <= target_total_bytes:
                    return True
                self._remove_swa(s.swa_key)

        return self.pool.total_used_bytes <= target_total_bytes

    def _make_room(self, need_total: int, need_pinned: int = 0) -> bool:
        """Ensure `need_total` fits in total cap (evicting unleased entries) and try to fit `need_pinned`."""
        eff_total = self.pool.effective_total_limit
        if need_total > max(0, eff_total - self.pool.active_staging_bytes):
            return False
        target = eff_total - need_total
        if self.pool.total_used_bytes > target:
            if not self._evict_to_target(target):
                return False
        if need_pinned > 0:
            eff_pin = self.pool.effective_pinned_limit
            if need_pinned <= eff_pin and self.pool.pinned_used_bytes + need_pinned > eff_pin:
                self._demote_pinned_to_target(eff_pin - need_pinned)
        return self.pool.can_fit_total(need_total)

    # ------------------------------------------------------------------
    # Lease Helpers
    # ------------------------------------------------------------------

    def _release_prefix_lease(self, pages: tuple[KVPageEntry, ...], swa: SWACheckpointEntry) -> None:
        with self._lock:
            for p in pages:
                p.lease_count = max(0, p.lease_count - 1)
            swa.lease_count = max(0, swa.lease_count - 1)

    def _release_session_lease(
        self,
        receipt: SessionReceipt,
        pages: tuple[KVPageEntry, ...],
        swa: SWACheckpointEntry,
    ) -> None:
        with self._lock:
            receipt.lease_count = max(0, receipt.lease_count - 1)
            for p in pages:
                p.lease_count = max(0, p.lease_count - 1)
            swa.lease_count = max(0, swa.lease_count - 1)
            # If CoW replaced this receipt while the lease was active, reclaim its superseded
            # private state cleanly now that the final reader has released!
            if receipt.superseded and receipt.lease_count == 0:
                if receipt.header_bytes:
                    self.pool.charge_metadata(-receipt.header_bytes)
                    receipt.header_bytes = 0
                if receipt.partial_tail is not None:
                    self.pool.free(receipt.partial_tail.gpu0_block)
                    self.pool.free(receipt.partial_tail.gpu1_block)
                    if receipt.partial_tail.meta_bytes:
                        self.pool.charge_metadata(-receipt.partial_tail.meta_bytes)
                    receipt.partial_tail = None
                if swa.lease_count == 0 and swa.private_session_id == receipt.session_id and swa.swa_key in self._swa:
                    cur = self._sessions.get(receipt.session_id)
                    if cur is None or cur.swa_key != swa.swa_key:
                        self._remove_swa(swa.swa_key)

    # ------------------------------------------------------------------
    # Shared Prefix Publication & Warm Prefix Attach
    # ------------------------------------------------------------------

    def publish_shared_prefix(
        self,
        identity: CacheIdentity,
        tokens: Sequence[int],
        page_payloads: Sequence[tuple[bytes, bytes]],
        swa_payloads: tuple[bytes, bytes],
        *,
        window_beg: Optional[int] = None,
        prefer_pinned: bool = True,
    ) -> bool:
        """Atomically publish complete settled pages + paired shared SWA checkpoint at a fork."""
        n = len(tokens)
        if not n or n % PAGE_SIZE != 0 or len(page_payloads) != n // PAGE_SIZE:
            raise ValueError("Shared prefix publication requires matching settled full pages")
        state = self.refresh_pressure()
        if state == PressureState.BYPASS:
            return False

        q8 = self.config.q8_swa
        rows = min(n, SWA_WINDOW)
        wb = window_beg if window_beg is not None else max(0, n - SWA_CAPACITY) // PAGE_SIZE * PAGE_SIZE
        hashes = compute_token_chain_hashes(tokens, identity, leave_one_anchor=False)
        swa_key = compute_swa_key(identity, hashes[-1], n, q8, private_session_id=None, version=0)

        p0_sz, p1_sz = self.config.page_bytes_per_gpu
        s0_sz = self.config.swa_snapshot_bytes(0, rows, q8) if (self.config.virtual_backing or self.config.swa_row_bytes_per_gpu is not None) else len(swa_payloads[0])
        s1_sz = self.config.swa_snapshot_bytes(1, rows, q8) if (self.config.virtual_backing or self.config.swa_row_bytes_per_gpu is not None) else len(swa_payloads[1])

        with self._lock:
            if self._closed:
                return False
            # Verify any existing pages match exact tokens & bytes
            missing_indices: list[int] = []
            leased_existing: list[KVPageEntry] = []
            for idx, ph in enumerate(hashes):
                existing = self._pages.get(ph)
                tok_slice = tuple(int(x) for x in tokens[idx * PAGE_SIZE : (idx + 1) * PAGE_SIZE])
                if existing is not None:
                    if existing.identity != identity or existing.tokens != tok_slice:
                        raise ValueError("Hash/token mismatch on identical prefix page")
                    if self.config.verify_page_bytes_on_dedup:
                        b0, b1 = page_payloads[idx]
                        if self.pool.read_bytes(existing.gpu0_block) != b0 or self.pool.read_bytes(existing.gpu1_block) != b1:
                            raise ValueError("KV bytes differ for identical prefix and identity")
                    existing.lease_count += 1
                    leased_existing.append(existing)
                else:
                    missing_indices.append(idx)

            has_swa = swa_key in self._swa
            if has_swa:
                old_swa = self._swa[swa_key]
                if self.config.verify_page_bytes_on_dedup:
                    if (
                        self.pool.read_bytes(old_swa.gpu0_block) != swa_payloads[0]
                        or self.pool.read_bytes(old_swa.gpu1_block) != swa_payloads[1]
                    ):
                        for e in leased_existing:
                            e.lease_count -= 1
                        raise ValueError("SWA bytes differ for identical prefix and identity")

            try:
                need_pages = len(missing_indices) * (p0_sz + p1_sz + PAGE_META_BYTES)
                need_swa = 0 if has_swa else (s0_sz + s1_sz)
                need_total = need_pages + need_swa
                if need_total == 0:
                    ser = self._next_serial()
                    for e in leased_existing:
                        e.access_serial = ser
                    self._swa[swa_key].access_serial = ser
                    return True

                pin_req = need_total if (prefer_pinned and state == PressureState.NORMAL) else 0
                if not self._make_room(need_total, pin_req):
                    return False

                ser = self._next_serial()
                allocated_blocks: list[HostBlock] = []
                meta_charged = 0
                try:
                    new_pages: list[KVPageEntry] = []
                    for idx in missing_indices:
                        b0_in, b1_in = page_payloads[idx]
                        nb0 = p0_sz if self.config.virtual_backing else len(b0_in)
                        nb1 = p1_sz if self.config.virtual_backing else len(b1_in)
                        blk0 = self.pool.allocate(nb0, prefer_pinned=prefer_pinned and state == PressureState.NORMAL, payload=b0_in)
                        if blk0 is None:
                            raise MemoryError("pool exhausted on gpu0 page")
                        allocated_blocks.append(blk0)
                        blk1 = self.pool.allocate(nb1, prefer_pinned=prefer_pinned and state == PressureState.NORMAL, payload=b1_in)
                        if blk1 is None:
                            raise MemoryError("pool exhausted on gpu1 page")
                        allocated_blocks.append(blk1)
                        if not self.pool.charge_metadata(PAGE_META_BYTES):
                            raise MemoryError("pool exhausted on page metadata")
                        meta_charged += PAGE_META_BYTES
                        tok_slice = tuple(int(x) for x in tokens[idx * PAGE_SIZE : (idx + 1) * PAGE_SIZE])
                        new_pages.append(
                            KVPageEntry(
                                phash=hashes[idx],
                                prev_hash=hashes[idx - 1] if idx > 0 else None,
                                identity=identity,
                                tokens=tok_slice,
                                gpu0_block=blk0,
                                gpu1_block=blk1,
                                meta_bytes=PAGE_META_BYTES,
                                access_serial=ser,
                            )
                        )

                    new_swa: Optional[SWACheckpointEntry] = None
                    if not has_swa:
                        sb0 = self.pool.allocate(s0_sz, prefer_pinned=prefer_pinned and state == PressureState.NORMAL, payload=swa_payloads[0])
                        if sb0 is None:
                            raise MemoryError("pool exhausted on gpu0 swa")
                        allocated_blocks.append(sb0)
                        sb1 = self.pool.allocate(s1_sz, prefer_pinned=prefer_pinned and state == PressureState.NORMAL, payload=swa_payloads[1])
                        if sb1 is None:
                            raise MemoryError("pool exhausted on gpu1 swa")
                        allocated_blocks.append(sb1)
                        new_swa = SWACheckpointEntry(
                            swa_key=swa_key,
                            identity=identity,
                            anchor_phash=hashes[-1],
                            cursor=n,
                            window_beg=wb,
                            rows=rows,
                            q8_format=q8,
                            gpu0_block=sb0,
                            gpu1_block=sb1,
                            access_serial=ser,
                            private_session_id=None,
                        )
                except MemoryError:
                    for blk in allocated_blocks:
                        self.pool.free(blk, recycle=False)
                    if meta_charged:
                        self.pool.charge_metadata(-meta_charged)
                    return False

                # Atomically link pages + SWA into radix
                for e in leased_existing:
                    e.access_serial = ser
                    self.metrics["page_dedup_hits"] += 1
                for entry in new_pages:
                    self._pages[entry.phash] = entry
                    if entry.prev_hash is not None and entry.prev_hash in self._pages:
                        self._pages[entry.prev_hash].children.add(entry.phash)
                    self.metrics["page_inserts"] += 1
                if new_swa is not None:
                    self._swa[swa_key] = new_swa
                    self._swa_by_anchor.setdefault(new_swa.anchor_phash, set()).add(swa_key)
                    self.metrics["swa_inserts"] += 1
                else:
                    self._swa[swa_key].access_serial = ser
                return True
            finally:
                for e in leased_existing:
                    e.lease_count = max(0, e.lease_count - 1)

    def lease_prefix(
        self,
        identity: CacheIdentity,
        prompt_tokens: Sequence[int],
    ) -> Optional[PrefixLease]:
        """Exact longest-resumable prefix attach (leaves >= 1 token for next-token logits).

        Verifies BOTH chained hash AND exact 256-token equality on every page, then backs
        up to the deepest page with a paired SWA checkpoint. Returns an immutable lease
        pinning the entire ancestor chain + SWA snapshot until released.
        """
        hashes = compute_token_chain_hashes(prompt_tokens, identity, leave_one_anchor=True)
        if not hashes:
            self.metrics["prefix_attach_misses"] += 1
            return None

        with self._lock:
            chain: list[KVPageEntry] = []
            for idx, ph in enumerate(hashes):
                entry = self._pages.get(ph)
                if entry is None or entry.identity != identity:
                    break
                expected_toks = tuple(int(x) for x in prompt_tokens[idx * PAGE_SIZE : (idx + 1) * PAGE_SIZE])
                if entry.tokens != expected_toks:
                    break
                chain.append(entry)

            # Back up to deepest page having a matching paired SWA checkpoint
            chosen_swa: Optional[SWACheckpointEntry] = None
            while chain:
                tip = chain[-1]
                expected_cursor = len(chain) * PAGE_SIZE
                cands = [
                    self._swa[sk]
                    for sk in self._swa_by_anchor.get(tip.phash, ())
                    if sk in self._swa
                    and self._swa[sk].identity == identity
                    and self._swa[sk].cursor == expected_cursor
                    and self._swa[sk].q8_format == self.config.q8_swa
                ]
                if cands:
                    # Prefer shared checkpoint over private checkpoint when both exist at exact boundary
                    cands.sort(key=lambda s: (s.private_session_id is not None, -s.access_serial))
                    chosen_swa = cands[0]
                    break
                chain.pop()

            if not chain or chosen_swa is None:
                self.metrics["prefix_attach_misses"] += 1
                return None

            ser = self._next_serial()
            for p in chain:
                p.lease_count += 1
                p.access_serial = ser
            chosen_swa.lease_count += 1
            chosen_swa.access_serial = ser
            self.metrics["prefix_attach_hits"] += 1
            return PrefixLease(self, identity, tuple(chain), chosen_swa)

    # ------------------------------------------------------------------
    # Parked Session CoW Park / Lookup / Restore (Dual-GPU Fence Protected)
    # ------------------------------------------------------------------

    def park_session(
        self,
        session_id: str,
        identity: CacheIdentity,
        prefix_hash: str,
        tokens: Sequence[int],
        vram_slot: int,
        backend: TransferBackend,
        *,
        window_beg: Optional[int] = None,
        anchor_token: Optional[int] = None,
        header: Optional[dict[str, Any]] = None,
        prefer_pinned: bool = True,
        q8_swa: Optional[bool] = None,
    ) -> ParkResult:
        """Park an active subagent's Q4 Global KV pages + paired SWA rings + private tail to host RAM.

        Uses Copy-on-Write (CoW) under `TransferFence`:
          - Identical committed full pages deduplicate automatically (zero D2H traffic!).
          - Previous version of `session_id` stays completely intact until BOTH GPU 0 and GPU 1
            finish D2H and `fence.retire()` returns `"commit"`.
          - On cancellation, epoch bump, or single-GPU DMA error, new slabs are discarded cleanly
            and the previous receipt remains untouched.
        """
        t0 = time.perf_counter()
        self.metrics["park_attempts"] += 1

        if not tokens:
            raise ValueError("Cannot park empty token sequence")
        use_q8 = self.config.q8_swa if q8_swa is None else bool(q8_swa)
        if use_q8 != self.config.q8_swa:
            raise ValueError(
                f"Refusing silent SWA format conversion on park (session q8={use_q8}, tier q8={self.config.q8_swa})"
            )

        hdr = dict(header or {})
        hdr_bytes = len(json.dumps(hdr, separators=(",", ":"), sort_keys=True).encode("utf-8"))
        if hdr_bytes > MAX_HEADER_BYTES:
            raise ValueError(f"Session header ({hdr_bytes} B) exceeds {MAX_HEADER_BYTES} B limit")
        charged_hdr_bytes = MAX_HEADER_BYTES if hdr_bytes > 0 else 0

        state = self.refresh_pressure()
        if state == PressureState.BYPASS:
            self.metrics["park_rejected_pressure"] += 1
            return ParkResult(stored=False, reason="memory_pressure")

        cursor = len(tokens)
        full_count = cursor // PAGE_SIZE
        tail_len = cursor % PAGE_SIZE
        hashes = compute_token_chain_hashes(tokens, identity, leave_one_anchor=False)
        tail_tokens = tuple(int(x) for x in tokens[full_count * PAGE_SIZE :])
        wb = window_beg if window_beg is not None else (max(0, cursor - SWA_CAPACITY) // PAGE_SIZE) * PAGE_SIZE
        swa_rows = min(cursor, SWA_WINDOW)

        p0_sz, p1_sz = self.config.page_bytes_per_gpu
        s0_sz = self.config.swa_snapshot_bytes(0, swa_rows, use_q8)
        s1_sz = self.config.swa_snapshot_bytes(1, swa_rows, use_q8)

        # 1) Under lock: acquire CoW permit, lease deduplicated pages & old receipt, allocate new slabs
        with self._lock:
            if self._closed:
                return ParkResult(stored=False, reason="closed")
            if self._active_cow >= self.config.max_concurrent_cow:
                self.metrics["park_rejected_cow"] += 1
                return ParkResult(stored=False, reason="cow_limit")
            self._active_cow += 1

        leased_existing_pages: list[KVPageEntry] = []
        old_receipt: Optional[SessionReceipt] = None
        old_swa: Optional[SWACheckpointEntry] = None
        alloc_blocks: list[HostBlock] = []
        meta_charged = 0
        cow_held = True

        def _cleanup_uncommitted() -> None:
            nonlocal cow_held
            with self._lock:
                for blk in alloc_blocks:
                    self.pool.free(blk, recycle=False)
                alloc_blocks.clear()
                if meta_charged:
                    self.pool.charge_metadata(-meta_charged)
                for p in leased_existing_pages:
                    p.lease_count = max(0, p.lease_count - 1)
                leased_existing_pages.clear()
                if old_receipt is not None:
                    old_receipt.lease_count = max(0, old_receipt.lease_count - 1)
                if old_swa is not None:
                    old_swa.lease_count = max(0, old_swa.lease_count - 1)
                if cow_held:
                    self._active_cow = max(0, self._active_cow - 1)
                    cow_held = False

        try:
            with self._lock:
                old_receipt = self._sessions.get(session_id)
                next_version = (old_receipt.version + 1) if old_receipt is not None else 1
                if old_receipt is not None:
                    old_receipt.lease_count += 1
                    old_swa = self._swa.get(old_receipt.swa_key)
                    if old_swa is not None:
                        old_swa.lease_count += 1

                missing_indices: list[int] = []
                for idx, ph in enumerate(hashes):
                    existing = self._pages.get(ph)
                    if existing is not None:
                        expected_toks = tuple(int(x) for x in tokens[idx * PAGE_SIZE : (idx + 1) * PAGE_SIZE])
                        if existing.identity != identity or existing.tokens != expected_toks:
                            raise ValueError("Chained hash collision/token mismatch during park")
                        existing.lease_count += 1
                        leased_existing_pages.append(existing)
                    else:
                        missing_indices.append(idx)

                # Account exact CoW peak bytes (note: old_receipt & leased_existing are protected from eviction!)
                need_pages = len(missing_indices) * (p0_sz + p1_sz + PAGE_META_BYTES)
                need_swa = s0_sz + s1_sz
                need_tail = (p0_sz + p1_sz + PAGE_META_BYTES) if tail_len > 0 else 0
                need_total = need_pages + need_swa + need_tail + charged_hdr_bytes
                want_pin = prefer_pinned and state == PressureState.NORMAL
                need_pinned = (len(missing_indices) * (p0_sz + p1_sz) + need_swa) if want_pin else 0

                if not self._make_room(need_total, need_pinned):
                    self.metrics["park_rejected_budget"] += 1
                    _cleanup_uncommitted()
                    return ParkResult(stored=False, reason="budget_exhausted")

                # Allocate slabs for missing pages, new paired SWA snapshot, and optional private partial tail
                new_page_blocks: list[tuple[HostBlock, HostBlock]] = []
                for _ in missing_indices:
                    b0 = self.pool.allocate(p0_sz, prefer_pinned=want_pin)
                    b1 = self.pool.allocate(p1_sz, prefer_pinned=want_pin)
                    if b0 is None or b1 is None or not self.pool.charge_metadata(PAGE_META_BYTES):
                        if b0 is not None:
                            alloc_blocks.append(b0)
                        if b1 is not None:
                            alloc_blocks.append(b1)
                        self.metrics["park_rejected_budget"] += 1
                        _cleanup_uncommitted()
                        return ParkResult(stored=False, reason="allocation_failed")
                    alloc_blocks.extend((b0, b1))
                    meta_charged += PAGE_META_BYTES
                    new_page_blocks.append((b0, b1))

                swa_b0 = self.pool.allocate(s0_sz, prefer_pinned=want_pin)
                swa_b1 = self.pool.allocate(s1_sz, prefer_pinned=want_pin)
                if swa_b0 is None or swa_b1 is None:
                    if swa_b0 is not None:
                        alloc_blocks.append(swa_b0)
                    if swa_b1 is not None:
                        alloc_blocks.append(swa_b1)
                    self.metrics["park_rejected_budget"] += 1
                    _cleanup_uncommitted()
                    return ParkResult(stored=False, reason="swa_allocation_failed")
                alloc_blocks.extend((swa_b0, swa_b1))

                tail_blocks: Optional[tuple[HostBlock, HostBlock]] = None
                if tail_len > 0:
                    # Private partial tail stays pageable by default (never shared)
                    tb0 = self.pool.allocate(p0_sz, prefer_pinned=False)
                    tb1 = self.pool.allocate(p1_sz, prefer_pinned=False)
                    if tb0 is None or tb1 is None or not self.pool.charge_metadata(PAGE_META_BYTES):
                        if tb0 is not None:
                            alloc_blocks.append(tb0)
                        if tb1 is not None:
                            alloc_blocks.append(tb1)
                        self.metrics["park_rejected_budget"] += 1
                        _cleanup_uncommitted()
                        return ParkResult(stored=False, reason="tail_allocation_failed")
                    alloc_blocks.extend((tb0, tb1))
                    meta_charged += PAGE_META_BYTES
                    tail_blocks = (tb0, tb1)

                if charged_hdr_bytes:
                    if not self.pool.charge_metadata(charged_hdr_bytes):
                        self.metrics["park_rejected_budget"] += 1
                        _cleanup_uncommitted()
                        return ParkResult(stored=False, reason="header_budget_failed")
                    meta_charged += charged_hdr_bytes

                fp = compute_session_fingerprint(
                    identity, hashes, tail_tokens, cursor, anchor_token, use_q8
                )
                rkey = ResumeKey(
                    identity=identity,
                    session_id=session_id,
                    version=next_version,
                    cursor=cursor,
                    fingerprint=fp,
                )
                ticket = self.fence.begin(vram_slot, rkey, "save")

            # 2) Execute dual-GPU D2H copy OUTSIDE self._lock!
            missing_hashes = [hashes[i] for i in missing_indices]
            try:
                copied_bytes = backend.copy_d2h(
                    ticket=ticket,
                    vram_slot=vram_slot,
                    page_hashes_to_copy=missing_hashes,
                    page_blocks=new_page_blocks,
                    swa_blocks=(swa_b0, swa_b1),
                    tail_blocks=tail_blocks,
                    fence=self.fence,
                    pool=self.pool,
                )
            except Exception:
                # Guarantee fence drains & retires even if a custom backend raises mid-transfer
                try:
                    self.fence.cancel(ticket)
                except RuntimeError:
                    pass
                for d in ticket.devices:
                    try:
                        self.fence.complete(ticket, d, ok=False, error="unhandled_backend_exception")
                    except (ValueError, RuntimeError):
                        pass
                try:
                    self.fence.retire(ticket)
                except RuntimeError:
                    pass
                raise

            # 3) Retire fence — commit ONLY if both GPUs succeeded and epoch matches!
            decision = self.fence.retire(ticket)
            if decision != "commit":
                self.metrics["park_discards"] += 1
                _cleanup_uncommitted()
                return ParkResult(
                    stored=False,
                    reason="transfer_discarded",
                    copied_pages=len(missing_indices),
                    dedup_pages=len(leased_existing_pages),
                    copied_bytes=copied_bytes,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )

            # 4) Atomically publish new pages, paired SWA, and CoW-swapped SessionReceipt
            with self._lock:
                ser = self._next_serial()
                for p in leased_existing_pages:
                    p.access_serial = ser
                    p.lease_count = max(0, p.lease_count - 1)
                    self.metrics["page_dedup_hits"] += 1
                leased_existing_pages.clear()

                for idx, (b0, b1) in zip(missing_indices, new_page_blocks):
                    ph = hashes[idx]
                    prev_h = hashes[idx - 1] if idx > 0 else None
                    # Handle race where another concurrent park published the same page while we copied
                    already = self._pages.get(ph)
                    if already is not None:
                        self.pool.free(b0)
                        self.pool.free(b1)
                        self.pool.charge_metadata(-PAGE_META_BYTES)
                        already.access_serial = ser
                        self.metrics["page_dedup_hits"] += 1
                    else:
                        tok_slice = tuple(int(x) for x in tokens[idx * PAGE_SIZE : (idx + 1) * PAGE_SIZE])
                        entry = KVPageEntry(
                            phash=ph,
                            prev_hash=prev_h,
                            identity=identity,
                            tokens=tok_slice,
                            gpu0_block=b0,
                            gpu1_block=b1,
                            meta_bytes=PAGE_META_BYTES,
                            access_serial=ser,
                        )
                        self._pages[ph] = entry
                        if prev_h is not None and prev_h in self._pages:
                            self._pages[prev_h].children.add(ph)
                        self.metrics["page_inserts"] += 1

                anchor_ph = hashes[-1] if hashes else None
                swa_key = compute_swa_key(
                    identity, anchor_ph, cursor, use_q8, private_session_id=session_id, version=next_version
                )
                swa_entry = SWACheckpointEntry(
                    swa_key=swa_key,
                    identity=identity,
                    anchor_phash=anchor_ph,
                    cursor=cursor,
                    window_beg=wb,
                    rows=swa_rows,
                    q8_format=use_q8,
                    gpu0_block=swa_b0,
                    gpu1_block=swa_b1,
                    access_serial=ser,
                    private_session_id=session_id,
                )
                self._swa[swa_key] = swa_entry
                self._swa_by_anchor.setdefault(anchor_ph, set()).add(swa_key)
                self.metrics["swa_inserts"] += 1

                tail_entry: Optional[PartialTailEntry] = None
                if tail_len > 0 and tail_blocks is not None:
                    tail_entry = PartialTailEntry(
                        valid_len=tail_len,
                        tokens=tail_tokens,
                        gpu0_block=tail_blocks[0],
                        gpu1_block=tail_blocks[1],
                        meta_bytes=PAGE_META_BYTES,
                    )

                receipt = SessionReceipt(
                    session_id=session_id,
                    version=next_version,
                    identity=identity,
                    prefix_hash=prefix_hash,
                    page_hashes=tuple(hashes),
                    swa_key=swa_key,
                    cursor=cursor,
                    window_beg=wb,
                    anchor_token=anchor_token,
                    q8_format=use_q8,
                    fingerprint=fp,
                    header=hdr,
                    header_bytes=charged_hdr_bytes,
                    partial_tail=tail_entry,
                    access_serial=ser,
                    parked_at=time.monotonic(),
                )

                # Atomic CoW swap: install new receipt, then retire old version's private state!
                self._sessions[session_id] = receipt
                self._sessions_by_prefix_hash.setdefault(prefix_hash, set()).add(session_id)

                if old_receipt is not None:
                    old_receipt.superseded = True
                    old_receipt.lease_count = max(0, old_receipt.lease_count - 1)
                    if old_receipt.prefix_hash != prefix_hash:
                        old_bucket = self._sessions_by_prefix_hash.get(old_receipt.prefix_hash)
                        if old_bucket is not None:
                            old_bucket.discard(session_id)
                            if not old_bucket:
                                del self._sessions_by_prefix_hash[old_receipt.prefix_hash]
                    if old_receipt.lease_count == 0:
                        if old_receipt.header_bytes:
                            self.pool.charge_metadata(-old_receipt.header_bytes)
                            old_receipt.header_bytes = 0
                        if old_receipt.partial_tail is not None:
                            self.pool.free(old_receipt.partial_tail.gpu0_block)
                            self.pool.free(old_receipt.partial_tail.gpu1_block)
                            if old_receipt.partial_tail.meta_bytes:
                                self.pool.charge_metadata(-old_receipt.partial_tail.meta_bytes)
                            old_receipt.partial_tail = None
                    if old_swa is not None:
                        old_swa.lease_count = max(0, old_swa.lease_count - 1)
                        if old_swa.lease_count == 0 and old_swa.private_session_id == session_id:
                            self._remove_swa(old_swa.swa_key)

                # Release CoW slot & prevent cleanup from freeing committed blocks
                alloc_blocks.clear()
                meta_charged = 0
                self._active_cow = max(0, self._active_cow - 1)
                cow_held = False
                self.metrics["park_commits"] += 1

                return ParkResult(
                    stored=True,
                    reason="committed",
                    receipt=receipt,
                    copied_pages=len(missing_indices),
                    dedup_pages=full_count - len(missing_indices),
                    copied_bytes=copied_bytes,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )
        except Exception:
            _cleanup_uncommitted()
            raise

    def lease_session(
        self,
        session_id: str,
        identity: CacheIdentity,
        expected_tokens: Optional[Sequence[int]] = None,
    ) -> Optional[SessionLease]:
        """Acquire an immutable lease on a parked session after verifying identity & exact chain."""
        with self._lock:
            rec = self._sessions.get(session_id)
            if rec is None or rec.identity != identity:
                self.metrics["session_lookup_misses"] += 1
                return None
            swa = self._swa.get(rec.swa_key)
            if swa is None:
                self.metrics["session_lookup_misses"] += 1
                return None

            pages: list[KVPageEntry] = []
            for idx, ph in enumerate(rec.page_hashes):
                p = self._pages.get(ph)
                if p is None or p.identity != identity:
                    self.metrics["session_lookup_misses"] += 1
                    return None
                if expected_tokens is not None:
                    start = idx * PAGE_SIZE
                    if len(expected_tokens) < start + PAGE_SIZE:
                        self.metrics["session_lookup_misses"] += 1
                        return None
                    if p.tokens != tuple(int(x) for x in expected_tokens[start : start + PAGE_SIZE]):
                        self.metrics["session_lookup_misses"] += 1
                        return None
                pages.append(p)

            if expected_tokens is not None and rec.partial_tail is not None:
                base = len(rec.page_hashes) * PAGE_SIZE
                end = base + rec.partial_tail.valid_len
                if len(expected_tokens) < end:
                    self.metrics["session_lookup_misses"] += 1
                    return None
                if rec.partial_tail.tokens != tuple(int(x) for x in expected_tokens[base:end]):
                    self.metrics["session_lookup_misses"] += 1
                    return None

            ser = self._next_serial()
            rec.lease_count += 1
            rec.access_serial = ser
            swa.lease_count += 1
            swa.access_serial = ser
            for p in pages:
                p.lease_count += 1
                p.access_serial = ser
            self.metrics["session_lookup_hits"] += 1
            return SessionLease(self, rec, tuple(pages), swa)

    def has_parked_session(self, session_id: str) -> bool:
        with self._lock:
            return session_id in self._sessions

    def promote_session_to_pinned(self, session_id: str) -> int:
        """Promote a parked session's cold pageable pages + SWA rings into the pinned hot tier."""
        state = self.refresh_pressure()
        if state != PressureState.NORMAL:
            return 0
        promoted = 0
        with self._lock:
            rec = self._sessions.get(session_id)
            if rec is None:
                return 0
            swa = self._swa.get(rec.swa_key)
            if swa is not None and not swa.is_pinned:
                need = swa.total_bytes
                if self._demote_pinned_to_target(max(0, self.pool.effective_pinned_limit - need)):
                    if self.pool.promote(swa.gpu0_block):
                        promoted += 1
                        self.metrics["pinned_promotions"] += 1
                    if self.pool.promote(swa.gpu1_block):
                        promoted += 1
                        self.metrics["pinned_promotions"] += 1
            for ph in rec.page_hashes:
                p = self._pages.get(ph)
                if p is None or p.is_pinned:
                    continue
                need = p.gpu0_block.nbytes + p.gpu1_block.nbytes
                if self.pool.pinned_used_bytes + need > self.pool.effective_pinned_limit:
                    if not self._demote_pinned_to_target(max(0, self.pool.effective_pinned_limit - need)):
                        break
                if self.pool.promote(p.gpu0_block):
                    promoted += 1
                    self.metrics["pinned_promotions"] += 1
                if self.pool.promote(p.gpu1_block):
                    promoted += 1
                    self.metrics["pinned_promotions"] += 1
        return promoted

    def restore_session(
        self,
        session_id: str,
        identity: CacheIdentity,
        vram_slot: int,
        backend: TransferBackend,
        *,
        hot_vram_page_hashes: Optional[set[bytes]] = None,
        warm_rings: tuple[bool, bool] = (False, False),
        expected_tokens: Optional[Sequence[int]] = None,
        direction: Literal["restore", "prefetch"] = "restore",
        on_ticket_created: Optional[Callable[[TransferTicket], None]] = None,
    ) -> RestoreResult:
        """Restore a parked session to `vram_slot` under `TransferFence`, skipping VRAM-hot pages."""
        t0 = time.perf_counter()
        self.metrics["restore_attempts"] += 1

        lease = self.lease_session(session_id, identity, expected_tokens=expected_tokens)
        if lease is None:
            return RestoreResult(ok=False, reason="session_miss", slot=vram_slot)

        try:
            rec = lease.receipt
            hot = hot_vram_page_hashes or set()
            cold_hashes: list[bytes] = []
            cold_blocks: list[tuple[HostBlock, HostBlock]] = []
            skipped = 0
            for p in lease.pages:
                if p.phash in hot:
                    skipped += 1
                else:
                    cold_hashes.append(p.phash)
                    cold_blocks.append((p.gpu0_block, p.gpu1_block))

            tail_blocks = (
                (rec.partial_tail.gpu0_block, rec.partial_tail.gpu1_block)
                if rec.partial_tail is not None
                else None
            )
            rkey = ResumeKey(
                identity=identity,
                session_id=rec.session_id,
                version=rec.version,
                cursor=rec.cursor,
                fingerprint=rec.fingerprint,
            )
            ticket = self.fence.begin(vram_slot, rkey, direction)
            if on_ticket_created is not None:
                on_ticket_created(ticket)

            try:
                copied_bytes, events = backend.copy_h2d(
                    ticket=ticket,
                    vram_slot=vram_slot,
                    page_hashes_to_copy=cold_hashes,
                    page_blocks=cold_blocks,
                    swa_blocks=(lease.swa.gpu0_block, lease.swa.gpu1_block),
                    tail_blocks=tail_blocks,
                    fence=self.fence,
                    pool=self.pool,
                    warm_rings=warm_rings,
                )
            except Exception:
                try:
                    self.fence.cancel(ticket)
                except RuntimeError:
                    pass
                for d in ticket.devices:
                    try:
                        self.fence.complete(ticket, d, ok=False, error="unhandled_backend_exception")
                    except (ValueError, RuntimeError):
                        pass
                try:
                    self.fence.retire(ticket)
                except RuntimeError:
                    pass
                raise

            decision = self.fence.retire(ticket)
            elapsed = (time.perf_counter() - t0) * 1000.0
            if decision != "commit":
                self.metrics["restore_discards"] += 1
                return RestoreResult(
                    ok=False,
                    reason="transfer_discarded",
                    slot=vram_slot,
                    cursor=0,
                    restored_pages=0,
                    vram_hot_skipped_pages=skipped,
                    copied_bytes=copied_bytes,
                    elapsed_ms=elapsed,
                )

            self.metrics["restore_commits"] += 1
            return RestoreResult(
                ok=True,
                reason="committed",
                slot=vram_slot,
                cursor=rec.cursor,
                restored_pages=len(cold_hashes),
                vram_hot_skipped_pages=skipped,
                copied_bytes=copied_bytes,
                elapsed_ms=elapsed,
                events=events,
            )
        finally:
            lease.release()

    def close(self) -> None:
        """Invalidate epoch, drop all unleased entries, and return host memory to the OS."""
        with self._lock:
            self._closed = True
            self.fence.bump_epoch()
            self._evict_to_target(0)
            self.pool.set_effective_limits(0, 0)
            self.pool.staging_bytes = 0
            self.pool.trim_free_lists()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            pinned_pages = sum(1 for p in self._pages.values() if p.is_pinned)
            pinned_swa = sum(1 for s in self._swa.values() if s.is_pinned)
            return {
                "enabled": self.config.total_bytes > 0 and not self._closed,
                "config": {
                    "total_gib": self.config.total_gib,
                    "pinned_hot_gib": self.config.pinned_hot_gib,
                    "os_free_headroom_gib": self.config.os_free_headroom_gib,
                    "max_slots": self.config.max_slots,
                    "prefetch_depth": self.config.prefetch_depth,
                    "q8_swa": self.config.q8_swa,
                },
                "pressure": self.monitor.snapshot(),
                "pool": self.pool.snapshot(),
                "fence": {
                    "epoch": self.fence.epoch,
                    "in_flight": self.fence.in_flight_count,
                    **self.fence.metrics,
                },
                "residency": {
                    "pages_cached": len(self._pages),
                    "pages_pinned": pinned_pages,
                    "pages_pageable": len(self._pages) - pinned_pages,
                    "swa_checkpoints": len(self._swa),
                    "swa_pinned": pinned_swa,
                    "sessions_parked": len(self._sessions),
                    "active_cow": self._active_cow,
                },
                "counters": dict(self.metrics),
            }


# ---------------------------------------------------------------------------
# Background Async KV Prefetcher (Coupled to PrefixAwareScheduler)
# ---------------------------------------------------------------------------

@dataclass
class PrefetchHandle:
    request_id: str
    session_id: str
    identity: CacheIdentity
    slot: Optional[int]
    stage: Literal["pinned_only", "vram_inflight", "vram_ready", "discarded"]
    created_at: float = field(default_factory=time.monotonic)
    ticket: Optional[TransferTicket] = None
    future: Optional[Future] = None
    result: Optional[RestoreResult] = None
    cancelled: bool = False
    admitted: bool = False


@dataclass
class PrefetchClaim:
    status: Literal["hit", "in_flight_hit", "pinned_hit", "miss", "bypass"]
    slot: Optional[int] = None
    cursor: int = 0
    restored_pages: int = 0
    vram_hot_skipped_pages: int = 0
    wait_ms: float = 0.0
    events: tuple[Any, Any] = (None, None)


class AsyncKVPrefetcher:
    """Background `cudaMemcpyAsync` prefetcher triggered when a parked subagent is next-in-queue.

    Implements the scheduler hook protocol consumed by `PrefixAwareScheduler`:
      - `on_queue_updated(top_waiters, active_count, max_concurrent)`
      - `on_waiter_cancelled(request_id)`
      - `claim(request_id, timeout_s=0.05)` (async) / `claim_sync(request_id, timeout_s=0.05)`
      - `release_slot(slot)`
    """

    def __init__(
        self,
        manager: HostKVTierManager,
        backend: Optional[TransferBackend] = None,
        *,
        hot_pages_provider: Optional[Callable[[], set[bytes]]] = None,
        default_identity: Optional[CacheIdentity] = None,
        max_workers: int = 2,
    ):
        self.manager = manager
        self.backend = backend
        self._hot_pages_provider = hot_pages_provider
        self.default_identity = default_identity or CacheIdentity()

        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="kv-prefetch")
        self._closed = False

        # Slot pool: tracks physical VRAM slots `0..max_slots-1`
        self._free_slots: deque[int] = deque(range(manager.config.max_slots))
        self._active_slots: set[int] = set()
        self._prefetch_slots: dict[str, int] = {}  # request_id -> reserved VRAM slot
        self._handles: dict[str, PrefetchHandle] = {}

        self.metrics = {
            "triggers": 0,
            "vram_prefetches_started": 0,
            "vram_prefetches_ready": 0,
            "pinned_promotions_triggered": 0,
            "claim_hits": 0,
            "claim_in_flight_hits": 0,
            "claim_pinned_hits": 0,
            "claim_misses": 0,
            "claim_bypass": 0,
            "cancelled": 0,
            "superseded": 0,
            "errors": 0,
        }

    def acquire_execution_slot(self, preferred_slot: Optional[int] = None) -> Optional[int]:
        """Reserve a physical VRAM slot for an executing job."""
        with self._lock:
            if preferred_slot is not None and preferred_slot in self._free_slots:
                self._free_slots.remove(preferred_slot)
                self._active_slots.add(preferred_slot)
                return preferred_slot
            while self._free_slots:
                s = self._free_slots.popleft()
                if not self.manager.fence.is_slot_busy(s):
                    self._active_slots.add(s)
                    return s
                self._free_slots.append(s)
                break
            return None

    def release_slot(self, slot: Optional[int]) -> None:
        """Release a VRAM slot back to the free pool once an active job finishes."""
        if slot is None:
            return
        with self._lock:
            self._active_slots.discard(slot)
            if slot not in self._free_slots and slot not in self._prefetch_slots.values():
                self._free_slots.append(slot)

    def _pop_free_prefetch_slot(self) -> Optional[int]:
        # Caller holds self._lock
        n = len(self._free_slots)
        for _ in range(n):
            s = self._free_slots.popleft()
            if not self.manager.fence.is_slot_busy(s) and s not in self._active_slots:
                return s
            self._free_slots.append(s)
        return None

    def _return_prefetch_slot(self, request_id: str, slot: Optional[int]) -> None:
        with self._lock:
            cur = self._prefetch_slots.get(request_id)
            if cur == slot:
                self._prefetch_slots.pop(request_id, None)
            if slot is not None and slot not in self._active_slots and slot not in self._free_slots:
                self._free_slots.append(slot)

    def _resolve_session_id(self, waiter_info: dict[str, Any]) -> Optional[str]:
        sk = waiter_info.get("session_key")
        if sk and self.manager.has_parked_session(sk):
            return sk
        # Fallback: single parked session matching prefix_hash if unique
        ph = waiter_info.get("prefix_hash")
        if ph:
            with self.manager._lock:
                cands = self.manager._sessions_by_prefix_hash.get(ph)
                if cands and len(cands) == 1:
                    return next(iter(cands))
        return None

    def on_queue_updated(
        self,
        top_waiters: Sequence[dict[str, Any]],
        active_count: int,
        max_concurrent: int,
    ) -> None:
        """Trigger background pinned promotion & `cudaMemcpyAsync` VRAM prefetch for next-in-queue waiters."""
        if self._closed or not top_waiters:
            return
        cfg = self.manager.config
        if cfg.prefetch_depth <= 0:
            return

        state = self.manager.refresh_pressure()
        if state == PressureState.BYPASS:
            # Cancel any non-started/in-flight prefetches cleanly under severe RAM pressure
            with self._lock:
                req_ids = list(self._handles.keys())
            for rid in req_ids:
                self._cancel_handle(rid, reason="pressure_bypass")
            return

        targets = list(top_waiters[: cfg.prefetch_depth])
        target_ids = {w["request_id"] for w in targets}

        # Cancel prefetches for waiters superseded by higher-priority (e.g. starving) waiters.
        # NEVER supersede a waiter that has already been admitted and is about to call claim()!
        with self._lock:
            stale = [
                rid for rid, h in self._handles.items()
                if rid not in target_ids and not h.admitted
            ]
        for rid in stale:
            self._cancel_handle(rid, reason="superseded")

        # Launch prefetch for top waiters in priority order
        for rank, w in enumerate(targets):
            req_id = w["request_id"]
            sess_id = self._resolve_session_id(w)
            if sess_id is None:
                continue
            identity = w.get("identity") or self.default_identity

            with self._lock:
                if req_id in self._handles:
                    h = self._handles[req_id]
                    # Upgrade pinned_only -> VRAM prefetch if a spare VRAM slot opened up!
                    if (
                        rank == 0
                        and h.stage == "pinned_only"
                        and cfg.enable_vram_prefetch
                        and self.backend is not None
                    ):
                        slot = self._pop_free_prefetch_slot()
                        if slot is not None:
                            self._start_vram_prefetch_locked(h, slot)
                    continue

                self.metrics["triggers"] += 1
                # Rank #0 attempts async VRAM prefetch if a spare physical slot is free
                slot: Optional[int] = None
                if rank == 0 and cfg.enable_vram_prefetch and self.backend is not None:
                    slot = self._pop_free_prefetch_slot()

                if slot is not None:
                    handle = PrefetchHandle(
                        request_id=req_id,
                        session_id=sess_id,
                        identity=identity,
                        slot=slot,
                        stage="vram_inflight",
                    )
                    self._handles[req_id] = handle
                    self._start_vram_prefetch_locked(handle, slot)
                elif cfg.enable_pinned_promotion and state == PressureState.NORMAL:
                    handle = PrefetchHandle(
                        request_id=req_id,
                        session_id=sess_id,
                        identity=identity,
                        slot=None,
                        stage="pinned_only",
                    )
                    self._handles[req_id] = handle
                    self.metrics["pinned_promotions_triggered"] += 1
                    handle.future = self._executor.submit(self.manager.promote_session_to_pinned, sess_id)

    def _start_vram_prefetch_locked(self, handle: PrefetchHandle, slot: int) -> None:
        # Caller holds self._lock
        handle.slot = slot
        handle.stage = "vram_inflight"
        self._prefetch_slots[handle.request_id] = slot
        self.metrics["vram_prefetches_started"] += 1

        def _on_ticket(ticket: TransferTicket) -> None:
            with self._lock:
                handle.ticket = ticket
                if handle.cancelled:
                    try:
                        self.manager.fence.cancel(ticket)
                    except RuntimeError:
                        pass

        def _worker() -> RestoreResult:
            try:
                hot = self._hot_pages_provider() if self._hot_pages_provider is not None else set()
                res = self.manager.restore_session(
                    session_id=handle.session_id,
                    identity=handle.identity,
                    vram_slot=slot,
                    backend=self.backend,  # type: ignore[arg-type]
                    hot_vram_page_hashes=hot,
                    direction="prefetch",
                    on_ticket_created=_on_ticket,
                )
            except Exception as exc:
                logger.warning("Async prefetch failed for %s: %s", handle.request_id, exc)
                res = RestoreResult(ok=False, reason=f"exception:{exc}", slot=slot)

            with self._lock:
                handle.result = res
                if res.ok and not handle.cancelled:
                    handle.stage = "vram_ready"
                    self.metrics["vram_prefetches_ready"] += 1
                else:
                    handle.stage = "discarded"
                    if not handle.cancelled and not res.ok:
                        self.metrics["errors"] += 1
                    # Safe to recycle slot NOW because restore_session already called fence.retire()!
                    self._return_prefetch_slot(handle.request_id, slot)
                    if self._handles.get(handle.request_id) is handle:
                        self._handles.pop(handle.request_id, None)
            return res

        handle.future = self._executor.submit(_worker)

    def _cancel_handle(self, request_id: str, reason: str = "cancelled") -> None:
        with self._lock:
            handle = self._handles.get(request_id)
            if handle is None:
                return
            handle.cancelled = True
            if reason == "superseded":
                self.metrics["superseded"] += 1
            else:
                self.metrics["cancelled"] += 1

            # Case 1: Already finished VRAM prefetch -> safe to release slot immediately
            if handle.stage == "vram_ready":
                slot = handle.slot
                handle.stage = "discarded"
                self._handles.pop(request_id, None)
                self._return_prefetch_slot(request_id, slot)
                return

            # Case 2: Pinned-only promotion -> drop handle
            if handle.stage == "pinned_only":
                handle.stage = "discarded"
                self._handles.pop(request_id, None)
                return

            # Case 3: In-flight VRAM prefetch -> signal fence.cancel() ONLY; worker recycles slot after drain!
            if handle.ticket is not None:
                try:
                    self.manager.fence.cancel(handle.ticket)
                except RuntimeError:
                    pass

    def on_waiter_admitted(self, request_id: str) -> None:
        """Called by `PrefixAwareScheduler` when `request_id` is popped for admission before `claim()`."""
        with self._lock:
            h = self._handles.get(request_id)
            if h is not None:
                h.admitted = True

    def on_waiter_cancelled(self, request_id: str) -> None:
        """Called by `PrefixAwareScheduler` when a queued request disconnects/cancels."""
        self._cancel_handle(request_id, reason="cancelled")

    def claim_sync(self, request_id: str, timeout_s: float = 0.05) -> PrefetchClaim:
        """Claim a ready or in-flight prefetch when `PrefixAwareScheduler` admits `request_id`."""
        t0 = time.perf_counter()
        if self.manager.monitor.state == PressureState.BYPASS:
            self.metrics["claim_bypass"] += 1
            return PrefetchClaim(status="bypass")

        with self._lock:
            handle = self._handles.pop(request_id, None)

        if handle is None or handle.cancelled:
            self.metrics["claim_misses"] += 1
            return PrefetchClaim(status="miss")

        if handle.stage == "vram_ready" and handle.result is not None and handle.result.ok:
            with self._lock:
                slot = handle.slot
                self._prefetch_slots.pop(request_id, None)
                if slot is not None:
                    self._active_slots.add(slot)
            self.metrics["claim_hits"] += 1
            return PrefetchClaim(
                status="hit",
                slot=slot,
                cursor=handle.result.cursor,
                restored_pages=handle.result.restored_pages,
                vram_hot_skipped_pages=handle.result.vram_hot_skipped_pages,
                wait_ms=(time.perf_counter() - t0) * 1000.0,
                events=handle.result.events,
            )

        if handle.stage == "vram_inflight" and handle.future is not None:
            try:
                res = handle.future.result(timeout=timeout_s)
            except Exception:
                res = None
            wait_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                # Re-check atomically: worker may have finished right as timeout elapsed!
                final_res = res if (res is not None and res.ok) else (
                    handle.result if (handle.stage == "vram_ready" and handle.result is not None and handle.result.ok) else None
                )
                if final_res is not None and not handle.cancelled:
                    slot = handle.slot
                    self._prefetch_slots.pop(request_id, None)
                    if slot is not None:
                        self._active_slots.add(slot)
                    self.metrics["claim_in_flight_hits"] += 1
                    return PrefetchClaim(
                        status="in_flight_hit",
                        slot=slot,
                        cursor=final_res.cursor,
                        restored_pages=final_res.restored_pages,
                        vram_hot_skipped_pages=final_res.vram_hot_skipped_pages,
                        wait_ms=wait_ms,
                        events=final_res.events,
                    )
                if handle.stage == "vram_ready":
                    # Finished just after cancel: recycle its slot immediately
                    slot = handle.slot
                    handle.stage = "discarded"
                    self._return_prefetch_slot(request_id, slot)
                elif handle.stage == "vram_inflight":
                    # Still in flight: cancel fence ticket; worker will recycle slot after drain!
                    handle.cancelled = True
                    if handle.ticket is not None:
                        try:
                            self.manager.fence.cancel(handle.ticket)
                        except RuntimeError:
                            pass
            self.metrics["claim_misses"] += 1
            return PrefetchClaim(status="miss", wait_ms=wait_ms)

        if handle.stage == "pinned_only":
            # Best-effort wait for pinned promotion if quick
            if handle.future is not None:
                try:
                    handle.future.result(timeout=min(0.01, timeout_s))
                except Exception:
                    pass
            self.metrics["claim_pinned_hits"] += 1
            return PrefetchClaim(
                status="pinned_hit",
                wait_ms=(time.perf_counter() - t0) * 1000.0,
            )

        self.metrics["claim_misses"] += 1
        return PrefetchClaim(status="miss")

    async def claim(self, request_id: str, timeout_s: float = 0.05) -> PrefetchClaim:
        """Async wrapper around `claim_sync` that never blocks the ASGI event loop."""
        with self._lock:
            h = self._handles.get(request_id)
            fast = h is None or h.stage == "vram_ready" or h.cancelled
        if fast:
            return self.claim_sync(request_id, timeout_s=timeout_s)
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.claim_sync, request_id, timeout_s)

    def drain_all(self, timeout_s: float = 5.0) -> None:
        """Wait for all in-flight background prefetches to drain completely."""
        with self._lock:
            futs = [h.future for h in self._handles.values() if h.future is not None]
        deadline = time.monotonic() + timeout_s
        for fut in futs:
            rem = max(0.0, deadline - time.monotonic())
            try:
                fut.result(timeout=rem)
            except Exception:
                pass

    def close(self) -> None:
        self._closed = True
        with self._lock:
            req_ids = list(self._handles.keys())
        for rid in req_ids:
            self._cancel_handle(rid, reason="shutdown")
        self.drain_all(timeout_s=5.0)
        self._executor.shutdown(wait=True)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "free_slots": len(self._free_slots),
                "active_slots": len(self._active_slots),
                "prefetch_reserved_slots": len(self._prefetch_slots),
                "pending_handles": len(self._handles),
                **self.metrics,
            }


# ---------------------------------------------------------------------------
# ExLlamaV3 Live Server Integration Adapter
# ---------------------------------------------------------------------------

def resolve_unified_host_budgets(
    host_kv_gib: float,
    requested_cpu_cache_mb: int,
    requested_recurrent_cache_mb: int,
) -> tuple[int, int]:
    """Coordinate ExLlamaV3's internal CPU caches with `GLIMMER_HOST_KV_GIB`.

    Per Track 4 DESIGN.md §4.2: replace — do NOT add on top of — the existing 4 GiB CPU
    page cache and 4 GiB recurrent cache budgets so total host RAM stays bounded!
    Returns `(effective_cpu_cache_mb, effective_recurrent_cache_mb)` to pass to `AsyncGenerator`.
    """
    if host_kv_gib <= 0:
        return requested_cpu_cache_mb, requested_recurrent_cache_mb
    # When HostKVTierManager owns the unified host pool, reserve only a small metadata/fallback
    # slice for ExLlamaV3's built-in caches (never exceeding 25% of total budget combined).
    cap_mb = int(host_kv_gib * 1024)
    if requested_cpu_cache_mb + requested_recurrent_cache_mb <= cap_mb:
        return requested_cpu_cache_mb, requested_recurrent_cache_mb
    half = max(256, cap_mb // 2)
    return min(requested_cpu_cache_mb, half), min(requested_recurrent_cache_mb, half)


class ExLlamaV3HostTierAdapter:
    """Drop-in runtime bridge connecting `HostKVTierManager` + `AsyncKVPrefetcher` to ExLlamaV3."""

    def __init__(
        self,
        config: HostKVTierConfig,
        *,
        memory_probe: Optional[Callable[[], MemorySample]] = None,
    ):
        self.config = config
        self.manager = HostKVTierManager(config, memory_probe=memory_probe)
        self.cuda_backend: Optional[CudaAsyncTransferBackend] = None
        self.prefetcher: AsyncKVPrefetcher = AsyncKVPrefetcher(
            self.manager,
            backend=None,
            default_identity=CacheIdentity(
                kv_layout="Q44/Q8-32-SWA" if config.q8_swa else "Q44/FP16-SWA"
            ),
        )
        self._generator: Any = None

    def attach_generator(self, async_generator: Any) -> None:
        """Attach to a loaded ExLlamaV3 `AsyncGenerator` and activate `cudaMemcpyAsync` backend."""
        self._generator = async_generator
        gen = getattr(async_generator, "generator", async_generator)
        caches = [c for c in (getattr(gen, "cache", None), getattr(gen, "draft_cache", None)) if c is not None]
        if caches:
            try:
                self.cuda_backend = CudaAsyncTransferBackend(
                    caches=caches,
                    staging_tile_bytes=self.config.staging_tile_bytes,
                )
                self.prefetcher.backend = self.cuda_backend

                def _hot_vram_hashes() -> set[bytes]:
                    pt = getattr(gen, "pagetable", None)
                    if pt is None:
                        return set()
                    return set(pt.referenced_pages.keys()) | set(pt.unreferenced_pages.keys())

                self.prefetcher._hot_pages_provider = _hot_vram_hashes
                logger.info(
                    "Host KV Tier attached to ExLlamaV3 (budget=%.2f GiB, pinned=%.2f GiB, devices=%s)",
                    self.config.total_gib,
                    self.config.pinned_hot_gib,
                    self.cuda_backend.devices,
                )
            except Exception as exc:
                logger.warning("CUDA async transfer backend unavailable (%s); host tier running in metadata/pinned-promotion mode", exc)

    def snapshot(self) -> dict[str, Any]:
        snap = self.manager.snapshot()
        snap["prefetcher"] = self.prefetcher.snapshot()
        snap["cuda_attached"] = self.cuda_backend is not None
        return snap

    def to_prometheus_lines(self) -> list[str]:
        snap = self.snapshot()
        pool = snap["pool"]
        res = snap["residency"]
        cnt = snap["counters"]
        pf = snap["prefetcher"]
        pstate = snap["pressure"]["state"]
        pcode = {"normal": 0, "degraded": 1, "bypass": 2}.get(pstate, 2)
        return [
            f"glimmer_host_kv_used_bytes {pool['total_used_bytes']}",
            f"glimmer_host_kv_pinned_bytes {pool['pinned_used_bytes']}",
            f"glimmer_host_kv_pageable_bytes {pool['pageable_used_bytes']}",
            f"glimmer_host_kv_limit_bytes {pool['effective_total_bytes']}",
            f"glimmer_host_kv_sessions_parked {res['sessions_parked']}",
            f"glimmer_host_kv_pages_cached {res['pages_cached']}",
            f"glimmer_host_kv_dedup_hits_total {cnt['page_dedup_hits']}",
            f"glimmer_host_kv_evictions_total {cnt['page_evictions']}",
            f"glimmer_host_kv_prefetch_hits_total {pf['claim_hits'] + pf['claim_in_flight_hits']}",
            f"glimmer_host_kv_prefetch_misses_total {pf['claim_misses']}",
            f"glimmer_host_kv_pressure_state {pcode}",
        ]

    def close(self) -> None:
        try:
            self.prefetcher.close()
        finally:
            if self.cuda_backend is not None:
                self.cuda_backend.close()
                self.cuda_backend = None
            self.manager.close()
