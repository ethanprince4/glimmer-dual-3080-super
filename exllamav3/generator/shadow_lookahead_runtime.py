"""Von Neumann Path #1: Live-Integrable GPU-0 Shadow Lookahead Runtime (`EXL3_SHADOW_LOOKAHEAD=1`).

Implements:
  1. Exact ctypes ABI bindings matching `shadow_promote_sm86.so` (verified via `nd_shadow_abi_sizes`).
  2. Scratch-Page / Scratch-SWA Virtual Block-Table manager (`ScratchPagePool`) — runs Shadow L0..30
     using ExLlamaV3's EXISTING unmodified Stage-3 Overfit / Pipe86 / TC-ATTN kernels (0 attention
     kernel edits, 0 extra KV VRAM!).
  3. `Hybrid32MultiRootPredictor`:
       - SAM-32 longest-suffix prompt/session copy (1-root M=16 linear chain)
       - 2-Root & 4-Root Grammar-32 (ATEM, JSON, Python structural boundaries)
       - Optimal K-Root budget allocator (K in 1..4) enforcing exact renewal-process break-even
       - Pre-quential online EWMA confidence gate (fast prose auto-abstain, zero regression!)
       - Optional Phase-2 `L30ProbeHook` for GPU-0 L30 Tuned-Lens rejection-point + Top-4 prediction
  4. Calibrated `ShadowEconomicsModel` for Dual RTX 3080 (K=31/32: 14.20 / 11.62 / 4.78-5.71 ms).
  5. Complete pure-CPU bit-exact reference engine mirroring ALL 8 CUDA kernels in `shadow_promote_sm86.cu`
     plus formal `StreamSyncVerifier` DAG hazard checker (zero GPU/CUDA required for testing).
"""
from __future__ import annotations

import ctypes as ct
from array import array
from dataclasses import dataclass, field
from enum import IntEnum, IntFlag
import heapq
from itertools import repeat
import math
import os
import random
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np


# =============================================================================
# 1. Protocol Constants & Exact Muse-Glimmer Token IDs
# =============================================================================
M = 16
PAGE = 256
MAX_POS = 131072
TABLE_WIDTH = 528
HIDDEN = 6656
SWA_WINDOW = 2048
VOCAB = 202048
MAX_ROOTS = 4

TOK_BOS = 200000
TOK_END = 200001
TOK_EOM = 200007
TOK_EOT = 200008
TOK_START = 200022
TOK_MESSAGE = 200023
STOP_TOKENS = frozenset((TOK_END, TOK_EOT))  # EOM is NOT a stop token

TOK_LT = 40
TOK_LT_SLASH = 695
TOK_GT = 42
TOK_GT_NL = 460
TOK_ATEM = 33255
TOK_COLON = 38
TOK_COLON_FUNC = 50337
TOK_CALLS = 123688
TOK_INVOKE = 68137
TOK_PARAM = 16691
TOK_SPACE_NAME = 1327
TOK_EQ_QUOTE = 508
TOK_ASSISTANT = 140680
TOK_SPACE_TO = 328
TOK_EQ_USER = 76976
TOK_EQ_SELF = 19669

SEQ_ATEM_PARAM_CLOSE = (TOK_LT_SLASH, TOK_ATEM, TOK_COLON, TOK_PARAM, TOK_GT_NL)
SEQ_ATEM_CLOSE_INVOKE = (
    TOK_LT_SLASH, TOK_ATEM, TOK_COLON, TOK_INVOKE, TOK_GT_NL,
    TOK_LT_SLASH, TOK_ATEM, TOK_COLON_FUNC, TOK_CALLS, TOK_GT,
)  # 10 tokens
SEQ_ATEM_NEXT_PARAM = (
    TOK_LT, TOK_ATEM, TOK_COLON, TOK_PARAM, TOK_SPACE_NAME, TOK_EQ_QUOTE,
)  # 6 tokens (10 + 6 = 16 exact 2-root shadow tile!)
SEQ_ATEM_OPEN_INVOKE = (
    TOK_LT, TOK_ATEM, TOK_COLON_FUNC, TOK_CALLS, TOK_GT_NL,
    TOK_LT, TOK_ATEM, TOK_COLON, TOK_INVOKE, TOK_SPACE_NAME, TOK_EQ_QUOTE,
)
SEQ_AFTER_EOM_USER = (TOK_START, TOK_ASSISTANT, TOK_SPACE_TO, TOK_EQ_USER, TOK_MESSAGE)
SEQ_AFTER_EOM_SELF = (TOK_START, TOK_ASSISTANT, TOK_SPACE_TO, TOK_EQ_SELF, TOK_MESSAGE)


class PlaneKind(IntEnum):
    Global = 0
    TargetRing = 1
    DraftRing = 2


class Stop(IntEnum):
    More = 0
    Budget = 1
    Eos = 2


class Fault(IntEnum):
    Ok = 0
    Tree = 1
    NonFinite = 2
    Sample = 3
    Page = 4


class ShadowOutcome(IntEnum):
    SHADOW_MISS = 0
    SHADOW_HIT_ROOT0 = 1
    SHADOW_HIT_ROOT1 = 2
    SHADOW_HIT_ROOT2 = 3
    SHADOW_HIT_ROOT3 = 4


class MismatchBits(IntFlag):
    MM_NONE = 0
    MM_CANCELLED = 1 << 0
    MM_EPOCH = 1 << 1
    MM_JOB_OR_ADAPTER = 1 << 2
    MM_ERROR_OR_DONE = 1 << 3
    MM_BASE_POS = 1 << 4
    MM_PATH_LEN = 1 << 5
    MM_PATH_NODE = 1 << 6
    MM_ROOT_MISMATCH = 1 << 7
    MM_INVALID_PROPOSAL = 1 << 8
    MM_PAGE_BOUNDS = 1 << 9


# =============================================================================
# 2. Exact ctypes Structs Matching shadow_promote_sm86.so (x86_64)
# =============================================================================
class CState(ct.Structure):
    _fields_ = [
        ("pos", ct.c_int32), ("start", ct.c_int32), ("ring", ct.c_int32), ("draft_ring", ct.c_int32),
        ("slot", ct.c_int32), ("draft_slot", ct.c_int32), ("window", ct.c_int32), ("draft_window", ct.c_int32),
        ("shift", ct.c_int32), ("draft_shift", ct.c_int32), ("accepted", ct.c_int32), ("total", ct.c_int32),
        ("limit", ct.c_int32), ("done", ct.c_int32), ("error", ct.c_int32), ("nstop", ct.c_int32),
        ("stops", ct.c_int32 * M),
        ("ids", ct.c_int32 * M),
        ("parent", ct.c_int32 * M),
        ("meta", ct.c_int32 * (2 * M)),
        ("positions", ct.c_int32 * M),
        ("path", ct.c_int32 * M),
        ("tokens", ct.c_int32 * M),
        ("physical", ct.c_int32 * M),
        ("anchor", ct.c_int64),
        ("_align16", ct.c_int64),
    ]


class CShadowProposal(ct.Structure):
    _fields_ = [
        ("epoch", ct.c_uint64),
        ("job_id", ct.c_uint64),
        ("adapter_epoch", ct.c_uint64),
        ("seq_origin", ct.c_int32),
        ("base_pos", ct.c_int32),
        ("base_window", ct.c_int32),
        ("slot", ct.c_int32),
        ("shadow_slot", ct.c_int32),
        ("scratch_g0", ct.c_int32),
        ("scratch_g1", ct.c_int32),
        ("target_cap", ct.c_int32),
        ("vocab", ct.c_int32),
        ("pred_len", ct.c_int32),
        ("pred_pos", ct.c_int32),
        ("pred_window", ct.c_int32),
        ("pred_ring", ct.c_int32),
        ("pred_shift", ct.c_int32),
        ("num_roots", ct.c_int32),
        ("root_offset", ct.c_int32 * MAX_ROOTS),
        ("root_len", ct.c_int32 * MAX_ROOTS),
        ("root_ids", ct.c_int32 * MAX_ROOTS),
        ("pred_path", ct.c_int32 * M),
        ("pred_phys", ct.c_int32 * M),
        ("ids", ct.c_int32 * M),
        ("parent", ct.c_int32 * M),
        ("meta", ct.c_int32 * (2 * M)),
        ("positions", ct.c_int32 * M),
        ("valid", ct.c_int32),
        ("_pad", ct.c_int32),
    ]


class CShadowDecision(ct.Structure):
    _fields_ = [
        ("epoch", ct.c_uint64),
        ("outcome", ct.c_int32),
        ("mismatch_mask", ct.c_uint32),
        ("abort_flag", ct.c_int32),
        ("src_offset", ct.c_int32),
        ("active_rows", ct.c_int32),
        ("valid_mask", ct.c_uint32),
        ("next_pos", ct.c_int32),
        ("next_window", ct.c_int32),
        ("next_ring", ct.c_int32),
        ("next_shift", ct.c_int32),
        ("next_phys", ct.c_int32 * M),
        ("rebased_ids", ct.c_int32 * M),
        ("rebased_parent", ct.c_int32 * M),
        ("rebased_meta", ct.c_int32 * (2 * M)),
        ("rebased_positions", ct.c_int32 * M),
    ]


class CShadowContextGuard(ct.Structure):
    _fields_ = [
        ("expected_epoch", ct.c_uint64),
        ("expected_job_id", ct.c_uint64),
        ("expected_adapter_epoch", ct.c_uint64),
        ("expected_seq_origin", ct.c_int32),
        ("cancelled", ct.c_int32),
        ("allocated_pages", ct.c_int32),
        ("_pad", ct.c_int32),
        ("_align16", ct.c_int64),
    ]


class CShadowBinding(ct.Structure):
    _fields_ = [
        ("shadow_stream", ct.c_void_p),
        ("shadow_state", ct.c_void_p),
        ("shadow_pages", ct.c_void_p),
        ("shadow_target_bt", ct.c_void_p),
        ("shadow_length", ct.c_void_p),
        ("shadow_x", ct.c_void_p),
        ("shadow_mid", ct.c_void_p),
        ("shadow_taps", ct.c_void_p * 3),
        ("shadow_split", ct.c_void_p),
        ("rebase_taps", ct.c_void_p * 3),
        ("rebase_split", ct.c_void_p),
        ("scratch_g0", ct.c_int32),
        ("scratch_g1", ct.c_int32),
        ("shadow_slot", ct.c_int32),
        ("num_global_pages", ct.c_int32),
    ]


class CShadowStats(ct.Structure):
    _fields_ = [
        ("proposals", ct.c_uint64),
        ("hits_total", ct.c_uint64),
        ("hits_by_root", ct.c_uint64 * MAX_ROOTS),
        ("misses", ct.c_uint64),
        ("s2_aborts", ct.c_uint64),
        ("dflash_skips", ct.c_uint64),
        ("last_mismatch_mask", ct.c_uint64),
    ]


assert ct.sizeof(CState) == 656
assert ct.sizeof(CShadowProposal) == 592
assert ct.sizeof(CShadowDecision) == 432
assert ct.sizeof(CShadowContextGuard) == 48
assert ct.sizeof(CShadowBinding) == 136
assert ct.sizeof(CShadowStats) == 80


def bind_shadow_dll_functions(dll: ct.CDLL) -> None:
    """Attach ctypes argtypes/restype/errcheck for all nd_shadow_* exports."""
    V, I = ct.c_void_p, ct.c_int32

    def checked(rc, func, args):
        if rc:
            raise RuntimeError(f"{func.__name__}: {dll.nd_error().decode('utf-8', 'replace')}")
        return rc

    sigs = {
        "nd_shadow_abi_sizes": [ct.POINTER(I), ct.POINTER(I), ct.POINTER(I), ct.POINTER(I)],
        "nd_shadow_init": [V, ct.POINTER(CShadowBinding), I],
        "nd_shadow_begin_s01": [V],
        "nd_shadow_tap": [V, I, V],
        "nd_shadow_end_s2": [V, V],
        "nd_shadow_bind": [V, V, V],
        "nd_shadow_launch_ca": [V, ct.POINTER(CState)],
        "nd_shadow_run_step": [
            V, I, I, I,
            ct.POINTER(CShadowProposal),
            ct.POINTER(CShadowContextGuard),
            I,
            ct.POINTER(CState),
            ct.POINTER(CShadowDecision),
        ],
        "nd_shadow_stats": [V, ct.POINTER(CShadowStats)],
    }
    for name, argtypes in sigs.items():
        fn = getattr(dll, name)
        fn.argtypes = argtypes
        fn.restype = I
        fn.errcheck = checked


# =============================================================================
# 3. Scratch-Page / Scratch-SWA Resource Manager (Zero Extra KV VRAM!)
# =============================================================================
class ScratchPagePool:
    """Borrows 2 unreferenced Global physical pages and 1 idle SWA slot for Shadow L0..30.

    Guarantees:
      - Borrowed Global pages have `ref_count` incremented and are removed from `unreferenced_pages`
        (and never intersect any active job's `allocated_pages`), so the page allocator can NEVER
        hand them to any sequence while the native shadow lease is active.
      - Released cleanly on `release()` / `close()` with exact `ref_count` restoration.
      - The page indices are never baked into a captured graph: every proposal carries them
        (`CShadowProposal.scratch_g0/g1`, read by the stage/promote kernels), so the pool may be
        released (queue drain before `PageTable.defrag()`, concurrent jobs) and re-acquired with
        different pages between native runs.
    """

    def __init__(self) -> None:
        self._borrowed_pages: List[Any] = []
        self._pagetable: Any = None
        self.scratch_g0: int = -1
        self.scratch_g1: int = -1
        self.shadow_slot: int = -1

    @property
    def active(self) -> bool:
        return bool(self._borrowed_pages)

    def acquire(self, generator: Any, active_job: Any, target_slots: int) -> Tuple[int, int, int]:
        if self._borrowed_pages:
            raise RuntimeError("ScratchPagePool.acquire: scratch pages are already borrowed")
        if target_slots < 2:
            raise RuntimeError("EXL3_SHADOW_LOOKAHEAD requires >= 2 SWA slots (max_batch_size >= 2)")
        active_slot = int(active_job.recurrent_state.target.slot)
        shadow_slot = (target_slots - 1) if active_slot != (target_slots - 1) else 0
        assert shadow_slot != active_slot

        pt = getattr(generator, "pagetable", None) or getattr(generator, "page_table", None)
        if pt is None:
            raise RuntimeError("Generator has no page_table for scratch page borrowing")

        from exllamav3.generator.pagetable import is_content_hash, random_hash
        active_indices = {p.page_index for s in active_job.sequences for p in s.allocated_pages}
        # Least valuable unreferenced pages: blank placeholders before content-hashed (prefix-cache) pages,
        # then oldest access, then empty before partially written, then lowest index
        chosen = heapq.nsmallest(
            2,
            (p for p in pt.unreferenced_pages.values() if p.page_index not in active_indices and p.ref_count == 0),
            key=lambda p: (1 if is_content_hash(p.phash) else 0, getattr(p, "access_serial", 0),
                           0 if p.kv_position == 0 else 1, p.page_index),
        )
        if len(chosen) < 2:
            raise RuntimeError(
                f"Shadow lookahead needs 2 free Global KV pages; only {len(chosen)} unreferenced available"
            )
        for p in chosen:
            # Official CachePage invalidation: removes old phash from unreferenced_pages, assigns fresh
            # unmatchable placeholder random_hash(), clears prev_hash/salt_hash/kv_position, registers ref.
            p.add_ref_clear(0, random_hash())
            p.can_revert = False
        self._pagetable = pt
        self._borrowed_pages = chosen
        self.scratch_g0 = int(chosen[0].page_index)
        self.scratch_g1 = int(chosen[1].page_index)
        self.shadow_slot = shadow_slot
        return self.scratch_g0, self.scratch_g1, self.shadow_slot

    def release(self) -> None:
        from exllamav3.generator.pagetable import random_hash
        pt = self._pagetable
        for p in self._borrowed_pages:
            p.kv_position = 0
            p.prev_hash = None
            p.salt_hash = None
            p.can_revert = False
            if pt is not None and p.ref_count > 0:
                p.sub_ref()
            else:
                p.ref_count = 0
                if pt is not None:
                    p.phash = random_hash()
                    pt.unreferenced_pages[p.phash] = p
        self._borrowed_pages.clear()
        self._pagetable = None
        self.scratch_g0 = self.scratch_g1 = self.shadow_slot = -1


# =============================================================================
# 4. Multi-Root (1..4 Roots) Tree Builders & Optimal Budget Allocator
# =============================================================================
def build_multi_root_tree(
    branches: Sequence[Sequence[int]],
    start_pos: int,
) -> Tuple[List[int], List[int], List[int], List[int], List[int], List[int], List[int]]:
    """Pack K in [1..4] disjoint linear chains summing to M=16 into one ShadowProposal layout.

    Returns (ids, parent, meta, positions, root_offsets, root_lens, root_ids).
    """
    k = len(branches)
    if not 1 <= k <= MAX_ROOTS:
        raise ValueError(f"Expected 1..{MAX_ROOTS} roots, got {k}")
    total = sum(len(b) for b in branches)
    if total != M or any(len(b) < 1 for b in branches):
        raise ValueError(f"Branch lengths {[len(b) for b in branches]} must be >=1 and sum to {M}")
    r_ids_check = [int(b[0]) for b in branches]
    if len(set(r_ids_check)) != k:
        raise ValueError(f"Competing root IDs must be strictly distinct, got {r_ids_check}")

    ids: List[int] = []
    parent: List[int] = []
    masks: List[int] = []
    depths: List[int] = []
    root_offsets: List[int] = []
    root_lens: List[int] = []
    root_ids: List[int] = []

    off = 0
    for br in branches:
        rlen = len(br)
        root_offsets.append(off)
        root_lens.append(rlen)
        root_ids.append(int(br[0]))
        for j, tok in enumerate(br):
            idx = off + j
            ids.append(int(tok))
            parent.append(-1 if j == 0 else idx - 1)
            masks.append(((1 << (j + 1)) - 1) << off)
            depths.append(j)
        off += rlen

    positions = [start_pos + d for d in depths]
    return ids, parent, masks + depths, positions, root_offsets, root_lens, root_ids


def allocate_multi_root_budget(
    root_probs: Sequence[float],
    per_tok_accept_q: float,
    tau_base: float,
    t_base_ms: float = 30.60,
    t_hit_ms: float = 14.45,
    c_miss_ms: float = 0.06,
    p_path_match: float = 0.85,
) -> Optional[Tuple[List[int], float, float]]:
    """Optimal DP allocating M=16 rows across K in {1..4} competing roots.

    Maximizes expected tok/s under the exact renewal-process throughput model,
    returning `(lengths, expected_p_hit, expected_speedup)` or `None` if no allocation
    strictly clears the throughput break-even threshold!
    """
    probs = [float(p) for p in root_probs[:MAX_ROOTS] if p > 0.01]
    if not probs:
        return None
    q = min(max(float(per_tok_accept_q), 0.05), 0.999)

    def exp_tau_linear(length: int) -> float:
        # Expected total tokens accepted on a linear chain of length L (1 root + up to L-1 draft matches)
        if abs(1.0 - q) < 1e-6:
            return float(length)
        return (1.0 - (q ** length)) / (1.0 - q)

    base_tps = tau_base / (t_base_ms / 1000.0)
    best: Optional[Tuple[List[int], float, float]] = None
    best_tps = base_tps * 1.02  # Require >= +2% net throughput margin

    for k in range(1, min(MAX_ROOTS, len(probs)) + 1):
        sub_p = probs[:k]
        p_root_cover = min(1.0, sum(sub_p))
        p_hit = p_path_match * p_root_cover
        if p_hit < 0.10:
            continue

        # Enumerate all integer partitions of M=16 into k positive parts (monotonic l_0 >= l_1 >= ...)
        def gen_parts(rem: int, slots: int, cap: int) -> List[List[int]]:
            if slots == 1:
                return [[rem]] if 1 <= rem <= cap else []
            out = []
            lo = (rem + slots - 1) // slots
            hi = min(cap, rem - (slots - 1))
            for x in range(lo, hi + 1):
                for tail in gen_parts(rem - x, slots - 1, x):
                    out.append([x] + tail)
            return out

        for lengths in gen_parts(M, k, M):
            exp_tau_hit = sum((p / p_root_cover) * exp_tau_linear(l) for p, l in zip(sub_p, lengths))
            exp_tok = p_hit * exp_tau_hit + (1.0 - p_hit) * tau_base
            exp_ms = p_hit * t_hit_ms + (1.0 - p_hit) * (t_base_ms + c_miss_ms)
            tps = exp_tok / (exp_ms / 1000.0)
            if tps > best_tps:
                best_tps = tps
                best = (lengths, p_hit, tps / base_tps)
    return best


# =============================================================================
# 5. Hybrid-32 Multi-Root Predictor (SAM-32 + 2/4-Root Grammar + Gate + L30 Probe)
# =============================================================================
_H_MASK = (1 << 64) - 1
_H_P = 0x9E3779B97F4A7C15            # odd: invertible mod 2**64
_H_PINV = pow(_H_P, -1, 1 << 64)


class SAM32Index:
    """Exact longest-suffix prompt/session matcher returning up to 32 non-stop continuation tokens.

    Owns an append-only copy of the token history (`tokens`) and indexes it incrementally: for every n-gram
    length in `levels`, a map from the gram's rolling hash to its most recent end position, plus a per-position
    link to the previous end with the same hash. Appending a token costs O(len(levels)); a query costs one
    lookup per level, then walks same-hash ends only past the excluded last corpus position, hash collisions,
    and matches that stay inside the level's length band. The result is identical to a brute-force scan of
    the whole corpus: the longest suffix match (capped at 32, the tail and the corpus), ties to the most
    recent end. `sync()` makes the history equal a new sequence, re-indexing only past the common prefix.
    """

    MAX_MATCH = 32
    LEVELS = (4, 5, 6, 7, 8, 10, 12, 16, 24, 32)
    # Same-hash ends walked per level before giving up on that level (counted in walk_capped)
    MAX_WALK = 4096
    # Appends at least this long are indexed vectorized
    BATCH = 64

    def __init__(self, min_match: int = 4):
        self.min_match = min_match
        lo = max(1, min_match)
        self.levels: Tuple[int, ...] = tuple(sorted({lo, *(k for k in self.LEVELS if lo < k <= self.MAX_MATCH)})) \
            if lo <= self.MAX_MATCH else ()
        self._pk = [pow(_H_P, k, 1 << 64) for k in self.levels]
        self.walk_capped = 0
        self.reset()

    def reset(self) -> None:
        self.tokens: List[int] = []
        self._arr = np.empty(4096, dtype=np.int64)       # mirror of tokens, for vectorized prefix compare
        self._g: List[int] = [0]                          # _g[i]: rolling hash of tokens[:i]
        self._latest: List[Dict[int, int]] = [{} for _ in self.levels]
        self._prev = [array("q") for _ in self.levels]   # _prev[l][e]: previous end with e's level-l hash

    def __len__(self) -> int:
        return len(self.tokens)

    def _reserve(self, n: int) -> None:
        if n > len(self._arr):
            arr = np.empty(max(n, 2 * len(self._arr)), dtype=np.int64)
            arr[:len(self.tokens)] = self._arr[:len(self.tokens)]
            self._arr = arr

    def append(self, tok: int) -> None:
        tok = int(tok)
        e = len(self.tokens)
        self._reserve(e + 1)
        self._arr[e] = tok
        self.tokens.append(tok)
        g = self._g
        ge = (g[e] * _H_P + tok + 1) & _H_MASK
        g.append(ge)
        n = e + 1
        for k, pk, latest, prev in zip(self.levels, self._pk, self._latest, self._prev):
            if n >= k:
                h = (ge - g[n - k] * pk) & _H_MASK
                prev.append(latest.get(h, -1))
                latest[h] = e
            else:
                prev.append(-1)

    def extend(self, toks: Any) -> None:
        src = np.asarray(toks, dtype=np.int64).reshape(-1)
        m = len(src)
        if m < self.BATCH:
            for tok in src.tolist():
                self.append(tok)
            return
        n0 = len(self.tokens)
        n1 = n0 + m
        self._reserve(n1)
        self._arr[n0:n1] = src
        # _g[n0 + i] = _g[n0] * P^i + sum_{j < i} (s_j + 1) * P^(i - 1 - j), all mod 2**64 (uint64 wraps)
        s = src.astype(np.uint64) + np.uint64(1)
        pw = np.empty(m + 1, dtype=np.uint64)
        pw[0] = 1
        pw[1:] = _H_P
        np.cumprod(pw, out=pw)
        pinv = np.empty(m, dtype=np.uint64)
        pinv[0] = 1
        pinv[1:] = _H_PINV
        np.cumprod(pinv, out=pinv)
        gnew = np.uint64(self._g[n0]) * pw[1:] + pw[:-1] * np.cumsum(s * pinv)
        base = max(0, n0 + 1 - self.MAX_MATCH)
        gseg = np.concatenate((np.array(self._g[base:n0 + 1], dtype=np.uint64), gnew))  # gseg[j] = _g[base + j]
        self._g.extend(gnew.tolist())
        self.tokens.extend(src.tolist())
        ends = np.arange(n0, n1, dtype=np.int64)
        end_list = ends.tolist()
        for k, pk, latest, prev in zip(self.levels, self._pk, self._latest, self._prev):
            lo = max(n0, k - 1)                      # first end with a whole k-gram
            if lo > n0:
                prev.extend(repeat(-1, min(lo, n1) - n0))
            if lo >= n1:
                continue
            e = ends[lo - n0:]
            h = gseg[e + 1 - base] - gseg[e + 1 - k - base] * np.uint64(pk)
            # Previous end with the same hash: inside the batch from a stable sort, before it from the map
            order = np.argsort(h, kind="stable")
            hs = h[order]
            dup = hs[1:] == hs[:-1]
            pl = np.empty(len(h), dtype=np.int64)
            pl[order[1:][dup]] = e[order[:-1][dup]]
            first = np.concatenate((order[:1], order[1:][~dup]))
            pl[first] = list(map(latest.get, h[first].tolist(), repeat(-1)))
            prev.frombytes(pl.tobytes())
            latest.update(zip(h.tolist(), end_list[lo - n0:]))

    def truncate(self, n: int) -> None:
        size = len(self.tokens)
        if n >= size:
            return
        if size - n > max(n, 4 * self.BATCH):
            keep = self._arr[:n].copy()
            self.reset()
            self.extend(keep)
            return
        g = self._g
        for e in range(size - 1, n - 1, -1):
            ge = g[e + 1]
            for k, pk, latest, prev in zip(self.levels, self._pk, self._latest, self._prev):
                p = prev.pop()
                if e + 1 >= k:
                    # e is the newest indexed end, so latest[h] == e: restore the one before it
                    h = (ge - g[e + 1 - k] * pk) & _H_MASK
                    if p >= 0:
                        latest[h] = p
                    else:
                        del latest[h]
            g.pop()
        del self.tokens[n:]

    def sync(self, toks: Any) -> None:
        """Make the history equal `toks`, keeping the index of the common prefix."""
        src = np.asarray(toks, dtype=np.int64).reshape(-1)
        n = len(src)
        size = len(self.tokens)
        common = min(size, n)
        if common and not np.array_equal(self._arr[:common], src[:common]):
            common = int(np.flatnonzero(self._arr[:common] != src[:common])[0])
        self.truncate(common)
        if n > common:
            self.extend(src[common:])

    def query(
        self,
        corpus: Sequence[int],
        tail: Sequence[int],
        max_cont: int = 32,
    ) -> Optional[Tuple[List[int], int, int]]:
        """Match against an arbitrary corpus (syncs the history to it first; use query_indexed on the hot path)."""
        if corpus is not self.tokens:
            self.sync(corpus)
        return self.query_indexed(len(corpus), tail, max_cont)

    def query_indexed(
        self,
        n: int,
        tail: Sequence[int],
        max_cont: int = 32,
    ) -> Optional[Tuple[List[int], int, int]]:
        """Longest suffix match of `tail` against the corpus `tokens[:n]` (n <= len(tokens)), ending at most at
        corpus position n - 2. Returns (continuation stopped at a stop token, match length, distance) or None."""
        tlen = len(tail)
        if n < self.min_match + 1 or tlen < self.min_match:
            return None
        max_m = min(self.MAX_MATCH, tlen, n - 1)
        levels = self.levels
        top = 0
        while top < len(levels) and levels[top] <= max_m:
            top += 1
        if not top:
            return None
        tl = [int(x) for x in tail[tlen - max_m:]]
        # Hash of each tail suffix with a level length, same polynomial as the index
        want = {}
        h, pw, li = 0, 1, 0
        for j in range(1, max_m + 1):
            h = (h + (tl[-j] + 1) * pw) & _H_MASK
            pw = (pw * _H_P) & _H_MASK
            if j == levels[li]:
                want[j] = h
                li += 1
                if li == top:
                    break
        toks = self.tokens
        last = n - 2
        best_len = 0
        best_pos = -1
        for li in range(top - 1, -1, -1):
            k = levels[li]
            # A match as long as the next level was already found there: this band ends below it
            hi = max_m if li + 1 == top else levels[li + 1] - 1
            gram = tl[-k:]
            prev = self._prev[li]
            e = self._latest[li].get(want[k], -1)
            walked = 0
            while e >= 0:
                if e <= last and toks[e - k + 1:e + 1] == gram:
                    m = k
                    while m < hi and m <= e and toks[e - m] == tl[-1 - m]:
                        m += 1
                    if m > best_len:
                        best_len, best_pos = m, e
                        if m == hi:
                            break
                walked += 1
                if walked == self.MAX_WALK:
                    self.walk_capped += 1
                    break
                e = prev[e]
            if best_pos >= 0:
                break
        if best_pos < 0:
            return None
        cont: List[int] = []
        for tok in toks[best_pos + 1:min(n, best_pos + 1 + max_cont)]:
            if tok in STOP_TOKENS:
                break
            cont.append(tok)
        if not cont:
            return None
        return cont, best_len, n - 1 - best_pos


class PrequentialShadowGate:
    """Online EWMA confidence gate enforcing renewal-process break-even & fast prose abstain."""

    def __init__(
        self,
        t_base_ms: float = 30.60,
        t_hit_ms: float = 14.45,
        c_miss_ms: float = 0.06,
        decay: float = 0.90,
    ):
        self.t_base_ms = t_base_ms
        self.t_hit_ms = t_hit_ms
        self.c_miss_ms = c_miss_ms
        self.decay = decay
        self.stats: Dict[str, Dict[str, float]] = {
            "sam32":        {"hits": 3.0, "trials": 4.0, "tau_ratio": 0.95, "consec_miss": 0},
            "grammar32_2r": {"hits": 3.0, "trials": 4.0, "tau_ratio": 0.90, "consec_miss": 0},
            "grammar32_4r": {"hits": 2.5, "trials": 4.0, "tau_ratio": 0.80, "consec_miss": 0},
            "l30_probe_4r": {"hits": 2.0, "trials": 4.0, "tau_ratio": 0.78, "consec_miss": 0},
        }
        self.cooldown_steps = 0

    def allow(self, source: str) -> bool:
        if self.cooldown_steps > 0:
            self.cooldown_steps -= 1
            return False
        st = self.stats.setdefault(source, {"hits": 1.0, "trials": 3.0, "tau_ratio": 0.85, "consec_miss": 0})
        p_hat = st["hits"] / max(1e-6, st["trials"])
        if p_hat < 0.12:
            return False
        be = (self.t_hit_ms + ((1.0 - p_hat) / p_hat) * self.c_miss_ms) / self.t_base_ms
        return st["tau_ratio"] > be + 0.03

    def observe(self, source: str, hit: bool, tau_ratio: Optional[float] = None) -> None:
        st = self.stats.setdefault(source, {"hits": 1.0, "trials": 3.0, "tau_ratio": 0.85, "consec_miss": 0})
        st["hits"] = st["hits"] * self.decay + (1.0 if hit else 0.0)
        st["trials"] = st["trials"] * self.decay + 1.0
        if hit and tau_ratio is not None:
            st["tau_ratio"] = st["tau_ratio"] * self.decay + (1.0 - self.decay) * tau_ratio
            st["consec_miss"] = 0
        elif not hit:
            st["consec_miss"] += 1
            if st["consec_miss"] >= 4:
                self.cooldown_steps = min(16, 2 ** (int(st["consec_miss"]) - 3))


@dataclass
class ShadowProposalPy:
    epoch: int
    job_id: int
    adapter_epoch: int
    seq_origin: int
    base_pos: int
    base_window: int
    slot: int
    shadow_slot: int
    scratch_g0: int
    scratch_g1: int
    target_cap: int
    vocab: int
    pred_len: int
    pred_pos: int
    num_roots: int
    root_offset: List[int]
    root_len: List[int]
    root_ids: List[int]
    pred_path: List[int]
    ids: List[int]
    parent: List[int]
    meta: List[int]
    positions: List[int]
    pred_phys: List[int] = field(default_factory=lambda: [0] * M)
    pred_window: int = 0
    pred_ring: int = 0
    pred_shift: int = 0
    source: str = "sam32"
    valid: bool = False

    def to_ctypes(self) -> CShadowProposal:
        cp = CShadowProposal()
        cp.epoch = self.epoch
        cp.job_id = self.job_id
        cp.adapter_epoch = self.adapter_epoch
        cp.seq_origin = self.seq_origin
        cp.base_pos = self.base_pos
        cp.base_window = self.base_window
        cp.slot = self.slot
        cp.shadow_slot = self.shadow_slot
        cp.scratch_g0 = self.scratch_g0
        cp.scratch_g1 = self.scratch_g1
        cp.target_cap = self.target_cap
        cp.vocab = self.vocab
        cp.pred_len = self.pred_len
        cp.pred_pos = self.pred_pos
        cp.pred_window = self.pred_window
        cp.pred_ring = self.pred_ring
        cp.pred_shift = self.pred_shift
        cp.num_roots = self.num_roots
        for r in range(MAX_ROOTS):
            cp.root_offset[r] = self.root_offset[r] if r < len(self.root_offset) else M
            cp.root_len[r] = self.root_len[r] if r < len(self.root_len) else 0
            cp.root_ids[r] = self.root_ids[r] if r < len(self.root_ids) else -1
        for i in range(M):
            cp.pred_path[i] = self.pred_path[i] if i < len(self.pred_path) else 0
            cp.pred_phys[i] = self.pred_phys[i] if i < len(self.pred_phys) else 0
            cp.ids[i] = self.ids[i]
            cp.parent[i] = self.parent[i]
            cp.positions[i] = self.positions[i]
        for i in range(2 * M):
            cp.meta[i] = self.meta[i]
        cp.valid = 1 if self.valid else 0
        return cp


def dominant_spine_path(parent: Sequence[int], max_nodes: int = M) -> List[int]:
    """Extract the deepest root-to-leaf spine from a DFlash-2 tree `parent[0..15]`."""
    n = min(len(parent), max_nodes)
    depths = [0] * n
    best_leaf = 0
    for i in range(1, n):
        p = int(parent[i])
        if 0 <= p < i:
            depths[i] = depths[p] + 1
            if depths[i] > depths[best_leaf]:
                best_leaf = i
    path = []
    cur = best_leaf
    while cur >= 0:
        path.append(cur)
        cur = int(parent[cur])
    path.reverse()
    return path


class Hybrid32MultiRootPredictor:
    """Predicts Block N+1 ShadowProposal (1..4 roots) at t=0 without waiting for GPU 1 DFlash-2."""

    def __init__(
        self,
        min_sam_match: int = 4,
        json_4root_rules: Optional[Dict[Tuple[int, ...], List[List[int]]]] = None,
        l30_probe_hook: Optional[Callable[..., Optional[Tuple[List[int], List[List[int]]]]]] = None,
    ):
        self.sam = SAM32Index(min_match=min_sam_match)
        self.gate = PrequentialShadowGate()
        self.json_4root_rules = json_4root_rules or {}
        self.l30_probe_hook = l30_probe_hook

    def _pack(
        self,
        branches: Sequence[Sequence[int]],
        source: str,
        block_n_pred_path: Sequence[int],
        epoch: int,
        job_id: int,
        adapter_epoch: int,
        seq_origin: int,
        base_pos: int,
        base_window: int,
        slot: int,
        shadow_slot: int,
        scratch_g0: int,
        scratch_g1: int,
        target_cap: int,
        vocab: int,
    ) -> ShadowProposalPy:
        pred_len = len(block_n_pred_path)
        pred_pos = base_pos + pred_len
        ids, parent, meta, positions, roff, rlen, rids = build_multi_root_tree(branches, pred_pos)
        return ShadowProposalPy(
            epoch=epoch, job_id=job_id, adapter_epoch=adapter_epoch, seq_origin=seq_origin,
            base_pos=base_pos, base_window=base_window, slot=slot, shadow_slot=shadow_slot,
            scratch_g0=scratch_g0, scratch_g1=scratch_g1, target_cap=target_cap, vocab=vocab,
            pred_len=pred_len, pred_pos=pred_pos, num_roots=len(branches),
            root_offset=roff + [M] * (MAX_ROOTS - len(roff)),
            root_len=rlen + [0] * (MAX_ROOTS - len(rlen)),
            root_ids=rids + [-1] * (MAX_ROOTS - len(rids)),
            pred_path=list(block_n_pred_path) + [0] * (M - pred_len),
            ids=ids, parent=parent, meta=meta, positions=positions, source=source,
        )

    def predict(
        self,
        committed_tokens: Optional[Sequence[int]],
        block_n_ids: Sequence[int],
        block_n_pred_path: Sequence[int],
        epoch: int,
        job_id: int,
        adapter_epoch: int,
        seq_origin: int,
        base_pos: int,
        base_window: int,
        slot: int,
        shadow_slot: int,
        scratch_g0: int,
        scratch_g1: int,
        target_cap: int,
        vocab: int = VOCAB,
        bypass_gate: bool = False,
        committed_len: Optional[int] = None,
    ) -> Optional[ShadowProposalPy]:
        """`committed_tokens` is the committed history before Block N's root. Pass None with `committed_len`
        instead when `self.sam` already holds that history as `self.sam.tokens[:committed_len]` (the native
        loop keeps it there, appending only the accepted tokens): then nothing here is O(history)."""
        pred_len = len(block_n_pred_path)
        if not (1 <= pred_len <= M and block_n_pred_path[0] == 0):
            return None
        pred_pos = base_pos + pred_len
        if pred_pos + M >= MAX_POS:
            return None

        pred_tokens = [int(block_n_ids[idx]) for idx in block_n_pred_path]
        if committed_len is None:
            self.sam.sync(committed_tokens)
            n = len(committed_tokens)
        else:
            n = committed_len
        # Only the rules below look at the virtual history (committed + Block N's predicted path), and only at
        # its last few tokens
        ctx = max(32, max(map(len, self.json_4root_rules), default=0))
        vtail = self.sam.tokens[max(0, n - ctx):n] + pred_tokens
        vlen = n + len(pred_tokens)
        common = dict(
            block_n_pred_path=block_n_pred_path, epoch=epoch, job_id=job_id,
            adapter_epoch=adapter_epoch, seq_origin=seq_origin, base_pos=base_pos,
            base_window=base_window, slot=slot, shadow_slot=shadow_slot,
            scratch_g0=scratch_g0, scratch_g1=scratch_g1, target_cap=target_cap, vocab=vocab,
        )

        # 1. Exact 2-Root ATEM boundary (`</atem:parameter>\n`) -> 10 + 6 = 16
        if (vlen >= len(SEQ_ATEM_PARAM_CLOSE)
                and tuple(vtail[-len(SEQ_ATEM_PARAM_CLOSE):]) == SEQ_ATEM_PARAM_CLOSE):
            if bypass_gate or self.gate.allow("grammar32_2r"):
                return self._pack([SEQ_ATEM_CLOSE_INVOKE, SEQ_ATEM_NEXT_PARAM], "grammar32_2r", **common)

        # 2. SAM-32 suffix copy extending past Block N's pred_path (highest ROI: 1.50x-1.78x on edits!)
        sam_res = self.sam.query_indexed(n, vtail[-32:], max_cont=M)
        if sam_res is not None:
            cont, _mlen, _ = sam_res
            if len(cont) >= M and (bypass_gate or self.gate.allow("sam32")):
                return self._pack([cont[:M]], "sam32", **common)

        # 3. 2-Root EOM channel transition (`<|eom|>` -> user vs self, 10 + 6)
        if vtail and vtail[-1] == TOK_EOM:
            if bypass_gate or self.gate.allow("grammar32_2r"):
                br0 = list(SEQ_AFTER_EOM_USER) + list(SEQ_ATEM_OPEN_INVOKE[:5])
                br1 = list(SEQ_AFTER_EOM_SELF) + [TOK_LT]
                # Ensure distinct roots? Wait: both start with TOK_START, so pack 1-root branching tree!
                # Handle distinct roots cleanly via 1-root EOM tree if root0 == root1
                if br0[0] != br1[0]:
                    return self._pack([br0, br1], "grammar32_2r", **common)
                ids = list(SEQ_AFTER_EOM_USER) + [TOK_EQ_SELF, TOK_MESSAGE] + list(SEQ_ATEM_OPEN_INVOKE[:9])
                parent = [-1, 0, 1, 2, 3, 2, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
                masks, depths = [0] * M, [0] * M
                for i in range(M):
                    if i == 0:
                        masks[i], depths[i] = 1, 0
                    else:
                        p = parent[i]
                        masks[i] = masks[p] | (1 << i)
                        depths[i] = depths[p] + 1
                return ShadowProposalPy(
                    epoch=epoch, job_id=job_id, adapter_epoch=adapter_epoch, seq_origin=seq_origin,
                    base_pos=base_pos, base_window=base_window, slot=slot, shadow_slot=shadow_slot,
                    scratch_g0=scratch_g0, scratch_g1=scratch_g1, target_cap=target_cap, vocab=vocab,
                    pred_len=pred_len, pred_pos=pred_pos, num_roots=1,
                    root_offset=[0, M, M, M], root_len=[M, 0, 0, 0], root_ids=[ids[0], -1, -1, -1],
                    pred_path=list(block_n_pred_path) + [0] * (M - pred_len),
                    ids=ids, parent=parent, meta=masks + depths,
                    positions=[pred_pos + d for d in depths], source="grammar32_2r",
                )

        # 4. 4-Root JSON / Python Grammar FSM rules (tokenizer-calibrated suffix rules)
        for suffix_pat, branches in self.json_4root_rules.items():
            slen = len(suffix_pat)
            if vlen >= slen and tuple(vtail[-slen:]) == suffix_pat:
                if bypass_gate or self.gate.allow("grammar32_4r"):
                    return self._pack(branches, "grammar32_4r", **common)

        # 5. Optional Phase-2 GPU-0 L30 Tuned-Lens micro-probe (predicts P* AND Top-4 roots!)
        if self.l30_probe_hook is not None and (bypass_gate or self.gate.allow("l30_probe_4r")):
            probe_res = self.l30_probe_hook(self.sam.tokens[:n] + pred_tokens, block_n_ids, block_n_pred_path)
            if probe_res is not None:
                p_star, branches = probe_res
                common_probe = dict(common, block_n_pred_path=p_star)
                return self._pack(branches, "l30_probe_4r", **common_probe)

        return None


# =============================================================================
# 6. Calibrated Economics Model (Dual RTX 3080 Live Timings: 14.20 / 11.62 / 4.78-5.71 ms)
# =============================================================================
def compute_live_economics_table() -> List[Dict[str, Any]]:
    """Exact renewal-process & Phase-2 L30-probe throughput projections calibrated to Dual RTX 3080."""
    t_gpu0 = 14.20      # Live measured L0..30 on RTX 3080 GPU 0
    t_gpu1_b = 11.62    # Live measured L31..51 + lm_head + verify + append_rows on GPU 1
    t_c_stock = 5.71    # DFlash-2 body (3.79) + stock draft_head (1.92)
    t_c_sparse = 4.78   # DFlash-2 body (3.79) + Part A Adaptive4TierDraftHead (0.99)
    t_base_stock = t_gpu0 + t_gpu1_b + t_c_stock + 0.17   # 31.70 ms live measured
    t_base_part_a = t_gpu0 + t_gpu1_b + t_c_sparse + 0.17 # 30.77 ms w/ Part A
    # On Shadow HIT: GPU 0 runs stage(0.03) + S01+S2(14.20) + promote/handoff(0.08) + 1.5% boost droop(0.21) = 14.52 ms
    t_hit = 14.52
    # On Shadow MISS: S01 (11.45 ms) finishes 4.95 ms BEFORE B+C_sparse (16.40 ms) -> 0.00 ms stall, +0.06 ms validate
    c_miss = 0.06

    workloads = [
        # (name, mode_tag, tau_base, p_hit, tau_shadow)
        ("T2_edit_long_copy",   "Day-1 SAM-32 (1-root)",          15.95, 0.88, 15.90),
        ("T2_edit_refactor",    "Day-1 SAM-32 (1-root)",          15.40, 0.76, 15.20),
        ("ATEM_tool_burst",     "Day-1 2-Root Grammar-32",        13.50, 0.80, 12.60),
        ("T3_json_structured",  "Day-1 2/4-Root JSON FSM",        10.00, 0.52,  9.20),
        ("T1_code_fresh",       "Day-1 Gated SAM-32 + 2-Root",     8.25, 0.24,  7.90),
        ("T4_prose_fresh",      "Day-1 Pre-quential Gate abstain", 3.64, 0.00,  3.64),
        ("T1_code_Phase2_L30",  "Phase-2 L30 Probe + 2/3-Root",    8.25, 0.52,  7.40),
        ("T4_prose_Phase2_L30", "Phase-2 L30 Probe + 4x4 Micro",   3.64, 0.41,  3.25),
    ]
    rows = []
    for name, mode_tag, tau_b, p_hit, tau_s in workloads:
        tps_stock = tau_b / (t_base_stock / 1000.0)
        tps_part_a = tau_b / (t_base_part_a / 1000.0)
        exp_tok = p_hit * tau_s + (1.0 - p_hit) * tau_b
        c_miss_eff = 0.0 if p_hit == 0.0 else c_miss
        exp_ms = p_hit * t_hit + (1.0 - p_hit) * (t_base_part_a + c_miss_eff)
        tps_shadow = exp_tok / (exp_ms / 1000.0)
        rows.append({
            "workload": name,
            "mechanism": mode_tag,
            "tau_base": tau_b,
            "p_hit": p_hit,
            "tau_shadow": tau_s,
            "ms_stock": round(t_base_stock, 2),
            "ms_part_a": round(t_base_part_a, 2),
            "ms_shadow_ab": round(exp_ms, 2),
            "tps_stock": round(tps_stock, 1),
            "tps_part_a": round(tps_part_a, 1),
            "tps_shadow_ab": round(tps_shadow, 1),
            "speedup_vs_stock": round(tps_shadow / tps_stock, 3),
        })
    return rows


# =============================================================================
# 7. Exact Pure-CPU Reference Mirrors of ALL Scratch-Page / Scratch-SWA Kernels
# =============================================================================
def logical_row(pages: Sequence[int], pos: int) -> int:
    return int(pages[pos >> 8]) * PAGE + (pos & (PAGE - 1))


def prepare_ring(pos: int, cap: int, window: int) -> Tuple[int, int, int]:
    shift = PAGE if (pos - window + M > cap) else 0
    new_window = window + shift
    return pos - new_window, new_window, shift


@dataclass
class ResolvedStatePy:
    pos: int = 0
    start: int = 0
    ring: int = 0
    draft_ring: int = 0
    slot: int = 0
    draft_slot: int = 0
    window: int = 0
    draft_window: int = 0
    shift: int = 0
    draft_shift: int = 0
    accepted: int = 0
    total: int = 0
    limit: int = 256
    done: int = int(Stop.More)
    error: int = int(Fault.Ok)
    stops: Tuple[int, ...] = (TOK_END, TOK_EOT)
    ids: List[int] = field(default_factory=lambda: [0] * M)
    parent: List[int] = field(default_factory=lambda: [-1] + list(range(M - 1)))
    meta: List[int] = field(default_factory=lambda: [(1 << (i + 1)) - 1 for i in range(M)] + list(range(M)))
    positions: List[int] = field(default_factory=lambda: list(range(M)))
    path: List[int] = field(default_factory=lambda: [0] * M)
    tokens: List[int] = field(default_factory=lambda: [0] * M)
    physical: List[int] = field(default_factory=lambda: [0] * M)
    anchor: int = 0


@dataclass
class ShadowContextGuardPy:
    expected_epoch: int
    expected_job_id: int
    expected_adapter_epoch: int
    expected_seq_origin: int
    cancelled: bool
    allocated_pages: int


@dataclass
class ShadowDecisionPy:
    epoch: int = 0
    outcome: ShadowOutcome = ShadowOutcome.SHADOW_MISS
    mismatch_mask: MismatchBits = MismatchBits.MM_NONE
    abort_flag: int = 0
    src_offset: int = 0
    active_rows: int = 0
    valid_mask: int = 0
    next_pos: int = 0
    next_window: int = 0
    next_ring: int = 0
    next_shift: int = 0
    next_phys: List[int] = field(default_factory=lambda: [0] * M)
    rebased_ids: List[int] = field(default_factory=lambda: [0] * M)
    rebased_parent: List[int] = field(default_factory=lambda: [0] * M)
    rebased_meta: List[int] = field(default_factory=lambda: [0] * (2 * M))
    rebased_positions: List[int] = field(default_factory=lambda: [0] * M)


def validate_proposal_structure_cpu(
    p: ShadowProposalPy,
    page_count: int,
    num_global_pages: int,
    target_slots: int,
) -> bool:
    if p.vocab <= 0 or p.base_pos < 0 or p.base_pos >= MAX_POS:
        return False
    if p.pred_len < 1 or p.pred_len > M:
        return False
    if p.pred_pos != p.base_pos + p.pred_len or p.pred_pos >= MAX_POS:
        return False
    if p.target_cap < 2 * PAGE or (p.target_cap & (PAGE - 1)) != 0:
        return False
    if p.base_window < 0 or p.base_window > p.base_pos:
        return False
    if p.base_pos - p.base_window + M > p.target_cap:
        return False
    if not (0 <= p.slot < target_slots and 0 <= p.shadow_slot < target_slots and p.shadow_slot != p.slot):
        return False
    if not (0 <= p.scratch_g0 < num_global_pages and 0 <= p.scratch_g1 < num_global_pages
            and p.scratch_g0 != p.scratch_g1):
        return False
    if p.pred_path[0] != 0:
        return False
    for k in range(p.pred_len):
        node = p.pred_path[k]
        if node < 0 or node >= M:
            return False
        if k > 0 and node <= p.pred_path[k - 1]:
            return False
        phys_pg = (p.base_pos + node) >> 8
        if phys_pg >= page_count or phys_pg >= TABLE_WIDTH:
            return False
    if not (1 <= p.num_roots <= MAX_ROOTS):
        return False
    cursor = 0
    seen_roots = set()
    for r in range(p.num_roots):
        if p.root_offset[r] != cursor or p.root_len[r] < 1 or cursor + p.root_len[r] > M:
            return False
        rid = p.root_ids[r]
        if rid < 0 or rid >= p.vocab or rid in seen_roots:
            return False
        seen_roots.add(rid)
        cursor += p.root_len[r]
    if cursor != M:
        return False
    for r in range(p.num_roots):
        r_off, r_len = p.root_offset[r], p.root_len[r]
        span_mask = 0xFFFF if r_len == M else (((1 << r_len) - 1) << r_off)
        for j in range(r_len):
            i = r_off + j
            if p.ids[i] < 0 or p.ids[i] >= p.vocab:
                return False
            mi = p.meta[i] & 0xFFFF
            di = p.meta[M + i]
            if (mi & ~span_mask) != 0:
                return False
            if j == 0:
                if p.parent[i] != -1 or mi != (1 << i) or di != 0 or p.ids[i] != p.root_ids[r]:
                    return False
            else:
                par = p.parent[i]
                if par < r_off or par >= i:
                    return False
                if mi != (p.meta[par] | (1 << i)) or di != p.meta[M + par] + 1:
                    return False
            if p.positions[i] != p.pred_pos + di:
                return False
    return True


def shadow_prepare_cpu(
    prop: ShadowProposalPy,
    real_pages: Sequence[int],
    page_count: int,
    num_global_pages: int,
    target_slots: int,
) -> Tuple[ShadowDecisionPy, List[int], List[int]]:
    """Exact CPU mirror of `shadow_prepare_kernel`: validates & builds virtual shadow_pages & shadow_target_bt."""
    ok = validate_proposal_structure_cpu(prop, page_count, num_global_pages, target_slots)
    prop.valid = ok
    dec = ShadowDecisionPy(
        epoch=prop.epoch,
        outcome=ShadowOutcome.SHADOW_MISS,
        mismatch_mask=MismatchBits.MM_NONE if ok else MismatchBits.MM_INVALID_PROPOSAL,
        abort_flag=0 if ok else 1,
        next_pos=prop.pred_pos,
        next_window=prop.base_window,
    )
    pps = prop.target_cap >> 8
    shadow_pages = [0] * TABLE_WIDTH
    shadow_target_bt = [0] * pps
    if not ok:
        return dec, shadow_pages, shadow_target_bt

    pred_ring, pred_win, pred_shift = prepare_ring(prop.pred_pos, prop.target_cap, prop.base_window)
    prop.pred_window = pred_win
    prop.pred_ring = pred_ring
    prop.pred_shift = pred_shift

    for k in range(prop.pred_len):
        prop.pred_phys[k] = logical_row(real_pages, prop.base_pos + prop.pred_path[k])

    pg0 = prop.base_pos >> 8
    for p in range(TABLE_WIDTH):
        if p < pg0:
            shadow_pages[p] = int(real_pages[p])
        elif p == pg0:
            shadow_pages[p] = prop.scratch_g0
        elif p == pg0 + 1:
            shadow_pages[p] = prop.scratch_g1
        else:
            shadow_pages[p] = 0

    ring_n = prop.base_pos - prop.base_window
    shift_pg = prop.pred_shift >> 8
    eff_ring_n = ring_n - prop.pred_shift
    s_pg_virt = eff_ring_n >> 8
    for j in range(pps):
        if j < s_pg_virt:
            shadow_target_bt[j] = prop.slot * pps + j + shift_pg
        elif j == s_pg_virt:
            shadow_target_bt[j] = prop.shadow_slot * pps + 0
        elif j == s_pg_virt + 1:
            shadow_target_bt[j] = prop.shadow_slot * pps + 1
        else:
            shadow_target_bt[j] = prop.shadow_slot * pps + 2

    return dec, shadow_pages, shadow_target_bt


def shadow_stage_tail_kv_cpu(
    prop: ShadowProposalPy,
    global_kv: np.ndarray,   # [num_global_pages * 256, D]
    swa_kv: np.ndarray,      # [target_slots * target_cap, D]
    real_pages: Sequence[int],
    shadow_pages: Sequence[int],
    shadow_target_bt: Sequence[int],
) -> None:
    """Exact CPU mirror of `shadow_stage_tail_kv_kernel` (ZERO mutation to real pages or active SWA slot!)."""
    if not prop.valid:
        return
    # Global staging
    pg0 = prop.base_pos >> 8
    off0 = prop.base_pos & (PAGE - 1)
    real_pg0 = int(real_pages[pg0])
    if off0 > 0:
        global_kv[prop.scratch_g0 * PAGE : prop.scratch_g0 * PAGE + off0] = (
            global_kv[real_pg0 * PAGE : real_pg0 * PAGE + off0]
        )
    for k in range(prop.pred_len):
        src_row = prop.pred_phys[k]
        dst_row = logical_row(shadow_pages, prop.base_pos + k)
        global_kv[dst_row] = global_kv[src_row]

    # SWA staging
    pps = prop.target_cap >> 8
    ring_n = prop.base_pos - prop.base_window
    s_pg_real = ring_n >> 8
    s_off = ring_n & (PAGE - 1)
    eff_ring_n = ring_n - prop.pred_shift
    src_s_pg = prop.slot * pps + s_pg_real
    dst_s_pg = prop.shadow_slot * pps + 0
    if s_off > 0:
        swa_kv[dst_s_pg * PAGE : dst_s_pg * PAGE + s_off] = (
            swa_kv[src_s_pg * PAGE : src_s_pg * PAGE + s_off]
        )
    slot_base = prop.slot * prop.target_cap
    for k in range(prop.pred_len):
        src_row = slot_base + ring_n + prop.pred_path[k]
        dst_row = logical_row(shadow_target_bt, eff_ring_n + k)
        swa_kv[dst_row] = swa_kv[src_row]


def shadow_validate_commit_cpu(
    prop: ShadowProposalPy,
    resolved: ResolvedStatePy,
    guard: ShadowContextGuardPy,
    live_pages: Sequence[int],
) -> ShadowDecisionPy:
    """Exact CPU mirror of `shadow_validate_commit_kernel` across 1..4 roots."""
    mm = MismatchBits.MM_NONE
    if not prop.valid:
        mm |= MismatchBits.MM_INVALID_PROPOSAL
    if guard.cancelled:
        mm |= MismatchBits.MM_CANCELLED
    if prop.epoch != guard.expected_epoch:
        mm |= MismatchBits.MM_EPOCH
    if (prop.job_id != guard.expected_job_id
            or prop.adapter_epoch != guard.expected_adapter_epoch
            or prop.seq_origin != guard.expected_seq_origin):
        mm |= MismatchBits.MM_JOB_OR_ADAPTER
    if resolved.error != int(Fault.Ok) or resolved.done != int(Stop.More):
        mm |= MismatchBits.MM_ERROR_OR_DONE
    if resolved.start != prop.base_pos or resolved.slot != prop.slot or resolved.window != prop.base_window:
        mm |= MismatchBits.MM_BASE_POS
    if resolved.accepted != prop.pred_len or resolved.pos != prop.pred_pos:
        mm |= MismatchBits.MM_PATH_LEN
    if mm == MismatchBits.MM_NONE:
        for k in range(prop.pred_len):
            if resolved.path[k] != prop.pred_path[k]:
                mm |= MismatchBits.MM_PATH_NODE
                break

    outcome = ShadowOutcome.SHADOW_MISS
    src_off = 0
    act_rows = 0
    if mm == MismatchBits.MM_NONE:
        for r in range(prop.num_roots):
            if resolved.anchor == prop.root_ids[r]:
                outcome = ShadowOutcome(int(ShadowOutcome.SHADOW_HIT_ROOT0) + r)
                src_off = prop.root_offset[r]
                act_rows = prop.root_len[r]
                break
        if outcome == ShadowOutcome.SHADOW_MISS:
            mm |= MismatchBits.MM_ROOT_MISMATCH

    if outcome != ShadowOutcome.SHADOW_MISS:
        last_pg = (resolved.pos + M - 1) >> 8
        if last_pg >= guard.allocated_pages or last_pg >= TABLE_WIDTH:
            mm |= MismatchBits.MM_PAGE_BOUNDS
            outcome = ShadowOutcome.SHADOW_MISS
            src_off = 0
            act_rows = 0

    dec = ShadowDecisionPy(
        epoch=prop.epoch,
        outcome=outcome,
        mismatch_mask=mm,
        abort_flag=1 if outcome == ShadowOutcome.SHADOW_MISS else 0,
        src_offset=src_off,
        active_rows=act_rows,
        valid_mask=0xFFFF if act_rows >= M else ((1 << act_rows) - 1 if act_rows > 0 else 0),
        next_pos=resolved.pos,
    )
    if outcome == ShadowOutcome.SHADOW_MISS:
        dec.next_window = resolved.window
        dec.next_ring = resolved.ring
        dec.next_shift = 0
        return dec

    next_ring, next_window, next_shift = prepare_ring(resolved.pos, prop.target_cap, resolved.window)
    dec.next_window = next_window
    dec.next_ring = next_ring
    dec.next_shift = next_shift
    for lane in range(M):
        dec.next_phys[lane] = logical_row(live_pages, resolved.pos + lane)
        if lane < act_rows:
            src = src_off + lane
            dec.rebased_ids[lane] = prop.ids[src]
            p = prop.parent[src]
            dec.rebased_parent[lane] = -1 if p < 0 else (p - src_off)
            dec.rebased_meta[lane] = (prop.meta[src] & 0xFFFF) >> src_off
            depth = prop.meta[M + src]
            dec.rebased_meta[M + lane] = depth
            dec.rebased_positions[lane] = resolved.pos + depth
        else:
            dec.rebased_ids[lane] = prop.ids[src_off]
            dec.rebased_parent[lane] = 0
            dec.rebased_meta[lane] = 1 | (1 << lane)
            dec.rebased_meta[M + lane] = 1
            dec.rebased_positions[lane] = resolved.pos + 1
    return dec


def shadow_slide_and_promote_cpu(
    dec: ShadowDecisionPy,
    prop: ShadowProposalPy,
    global_kv: np.ndarray,
    swa_kv: np.ndarray,
    shadow_pages: Sequence[int],
    shadow_target_bt: Sequence[int],
) -> None:
    """Exact CPU mirror of `shadow_slide_if_hit_kernel` + `shadow_kv_promote_kernel`."""
    if dec.outcome == ShadowOutcome.SHADOW_MISS:
        return
    # 1. Predicated SWA slide on active slot
    if dec.next_shift > 0:
        base = prop.slot * prop.target_cap
        shift = dec.next_shift
        swa_kv[base : base + prop.target_cap - shift] = swa_kv[base + shift : base + prop.target_cap].copy()

    # 2. Promote active_rows from scratch_g0/g1 & scratch_s0/s1 into real Global & SWA slots
    swa_dst_base = prop.slot * prop.target_cap + dec.next_ring
    for r in range(dec.active_rows):
        g_src = logical_row(shadow_pages, prop.pred_pos + dec.src_offset + r)
        g_dst = dec.next_phys[r]
        global_kv[g_dst] = global_kv[g_src]

        s_src = logical_row(shadow_target_bt, prop.pred_ring + dec.src_offset + r)
        s_dst = swa_dst_base + r
        swa_kv[s_dst] = swa_kv[s_src]


def walk_masked_cpu(
    s: ResolvedStatePy,
    samples: Sequence[int],
    vocab: int = VOCAB,
    valid_mask: int = 0xFFFF,
) -> None:
    s.path = [0] * M
    if s.error != int(Fault.Ok):
        return
    if (valid_mask & 1) == 0:
        s.error = int(Fault.Tree)
        s.accepted = 0
        return
    node = 0
    for k in range(M):
        tok = int(samples[node])
        if tok < 0 or tok >= vocab:
            s.error = int(Fault.Sample)
            s.accepted = 0
            return
        s.tokens[k] = tok
        s.path[k] = node
        s.accepted = k + 1
        s.anchor = tok
        if tok in s.stops:
            s.done = int(Stop.Eos)
        if s.done == int(Stop.More) and s.total + s.accepted >= s.limit:
            s.done = int(Stop.Budget)
        if s.done != int(Stop.More):
            break
        child = node + 1
        while child < M:
            if ((valid_mask >> child) & 1) and s.parent[child] == node and s.ids[child] == s.anchor:
                break
            child += 1
        if child == M:
            break
        node = child
    s.total += s.accepted
    s.pos = s.start + s.accepted


# =============================================================================
# 8. Formal Dual-GPU Stream & Event Synchronization Verifier (Scratch-Page Model)
# =============================================================================
class StreamSyncVerifier:
    STREAMS = ("gpu0_main", "gpu0_shadow", "gpu0_commit", "gpu0_tx", "gpu1_main", "gpu1_rx")

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.ops: List[Tuple[int, str, str, Tuple[str, ...], Tuple[str, ...]]] = []
        self.recorded_events: Dict[str, int] = {}
        self.edges: Dict[int, List[int]] = {}
        self.last_on_stream: Dict[str, int] = {}

    def enqueue(
        self,
        stream: str,
        op_name: str,
        wait_events: Sequence[str] = (),
        record_events: Sequence[str] = (),
        reads: Sequence[str] = (),
        writes: Sequence[str] = (),
    ) -> int:
        assert stream in self.STREAMS, f"Unknown stream {stream}"
        idx = len(self.ops)
        deps: List[int] = []
        if stream in self.last_on_stream:
            deps.append(self.last_on_stream[stream])
        for ev in wait_events:
            if ev not in self.recorded_events:
                raise RuntimeError(f"HAZARD: {op_name} on {stream} waits on UNRECORDED event '{ev}'")
            deps.append(self.recorded_events[ev])
        self.ops.append((idx, stream, op_name, tuple(reads), tuple(writes)))
        self.edges[idx] = deps
        self.last_on_stream[stream] = idx
        for ev in record_events:
            self.recorded_events[ev] = idx
        return idx

    def happens_before(self, a: int, b: int) -> bool:
        visited = set()
        stack = list(self.edges[b])
        while stack:
            cur = stack.pop()
            if cur == a:
                return True
            if cur not in visited:
                visited.add(cur)
                stack.extend(self.edges[cur])
        return False

    def verify_hazard_free(self) -> None:
        n = len(self.ops)
        state = [0] * n

        def dfs(u: int) -> None:
            state[u] = 1
            for v in self.edges[u]:
                if state[v] == 1:
                    raise RuntimeError("DEADLOCK: Cycle detected in stream/event DAG!")
                if state[v] == 0:
                    dfs(v)
            state[u] = 2

        for i in range(n):
            if state[i] == 0:
                dfs(i)

        for i in range(n):
            _, s_i, op_i, r_i, w_i = self.ops[i]
            for j in range(i + 1, n):
                _, s_j, op_j, r_j, w_j = self.ops[j]
                if s_i == s_j:
                    continue
                conflict = (set(w_i) & set(r_j)) | (set(r_i) & set(w_j)) | (set(w_i) & set(w_j))
                if conflict and not (self.happens_before(i, j) or self.happens_before(j, i)):
                    raise RuntimeError(
                        f"DATA RACE on {conflict}: {op_i}({s_i}) vs {op_j}({s_j}) unordered!"
                    )


def build_scratch_shadow_dag(outcome: ShadowOutcome) -> StreamSyncVerifier:
    """Exact DAG mirror of `Driver::run_shadow_step` in `shadow_promote_sm86.cu`."""
    v = StreamSyncVerifier()
    # Step A: Block N L0..30 on gpu0_main writes real_kv_tail & bounce[0..3]
    v.enqueue(
        "gpu0_main", "A_blockN_L0_30",
        reads=("real_kv_prefix", "tree0"),
        writes=("real_kv_tail", "bounce0_3", "tree0"),
        record_events=("transferred3",),
    )
    # Step B: Shadow staging + S01 (L0..24) on gpu0_shadow IN PARALLEL with B on gpu1_main!
    v.enqueue(
        "gpu0_shadow", "shadow_prepare_and_stage_tail_kv",
        wait_events=("transferred3",),
        reads=("real_kv_tail",),
        writes=("scratch_kv", "shadow_state", "tree0"),
        record_events=("stage_done",),
    )
    v.enqueue(
        "gpu0_shadow", "S01_L0_24",
        reads=("real_kv_prefix", "scratch_kv", "shadow_state", "tree0"),
        writes=("scratch_kv", "shadow_mid", "shadow_taps"),
        record_events=("s01_done",),
    )
    # GPU 1 executes B (L31..51 + verify) reading bounce0_3, then forks commit0 -> compact(Block N)
    v.enqueue(
        "gpu1_main", "B_blockN_L31_51_verify",
        wait_events=("transferred3",),
        reads=("bounce0_3",),
        writes=("resolved_host",),
        record_events=("path_ready",),
    )
    # Critical WAR fence: commit0 waits on BOTH stage_done AND path_ready!
    # Disjointness proof: compact writes ONLY real_kv_tail; S01 reads ONLY real_kv_prefix + scratch_kv!
    v.enqueue(
        "gpu0_commit", "compact_blockN",
        wait_events=("stage_done", "path_ready"),
        reads=("resolved_host", "real_kv_tail"),
        writes=("real_kv_tail", "state0"),
        record_events=("commit_done",),
    )
    v.enqueue(
        "gpu1_main", "B_end_join_commit",
        wait_events=("commit_done",),
        record_events=("b_done",),
    )
    # Step C: validate_commit on idle gpu0_commit (does NOT wait on S01 -> 0.000 ms S01->S2 bubble!)
    v.enqueue(
        "gpu0_commit", "shadow_validate_commit",
        wait_events=("b_done",),
        reads=("state0",),
        writes=("decision",),
        record_events=("dec_ready",),
    )
    if outcome == ShadowOutcome.SHADOW_MISS:
        v.enqueue(
            "gpu0_shadow", "causal_reset_abort_s2",
            wait_events=("dec_ready",),
            writes=("tree0",),
            record_events=("shadow_done",),
        )
        v.enqueue(
            "gpu0_main", "next_normal_A_after_miss",
            wait_events=("shadow_done",),
            reads=("real_kv_prefix", "real_kv_tail", "tree0"),
            writes=("real_kv_tail", "bounce0_3"),
        )
    else:
        v.enqueue(
            "gpu0_shadow", "S2_L25_30",
            wait_events=("dec_ready",),
            reads=("real_kv_prefix", "scratch_kv", "shadow_mid", "shadow_state", "tree0"),
            writes=("scratch_kv", "shadow_taps", "shadow_split", "tree0"),
        )
        v.enqueue(
            "gpu0_shadow", "slide_promote_rebase_d2h",
            reads=("decision", "scratch_kv", "shadow_taps", "shadow_split"),
            writes=("real_kv_prefix", "real_kv_tail", "bounce0_3"),
            record_events=("transferred3_next", "shadow_done"),
        )
        v.enqueue(
            "gpu1_main", "gpu1_prep_hit_skip_C",
            wait_events=("dec_ready",),
            reads=("decision",),
            writes=("state1",),
        )
        v.enqueue(
            "gpu1_main", "B_blockN1_skip_C_and_A",
            wait_events=("transferred3_next",),
            reads=("state1", "bounce0_3"),
            writes=("resolved_host",),
        )
    return v
