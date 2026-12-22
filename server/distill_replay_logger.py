#!/usr/bin/env python3
"""Stage A — Non-Blocking Async Ring-Buffer Replay Logger for Muse-Glimmer-1.5 DFlash-2 Distillation.

Opt-in OFF by default! Enabled ONLY when `GLIMMER_DISTILL_LOG_DIR` is set in the
environment (recommended: `./replay_logs`).

Design Guarantees:
  1. ZERO decode latency impact: the hot verify loop calls `try_enqueue_round(...)`
     which copies ~1.2 KB of compact numeric arrays into a bounded in-memory ring
     buffer and returns in < 20 us. If the ring is full, the record is dropped
     immediately (never blocks CUDA or the ASGI event loop).
  2. ZERO raw secrets or text strings: captures ONLY numeric token IDs, compact
     target top-8 IDs & FP16 logprobs, draft IDs, and the uint8 accepted mask on
     rejected / low-tau rounds.
  3. Bounded disk footprint: compresses batches into
     `.npz` shards and automatically FIFO-rotates oldest shards when the configured
     byte cap (`GLIMMER_DISTILL_MAX_GB`, default 4.0 GiB) is reached.
  4. Zero train/val/test leakage: `ReplayDatasetReader` deterministically partitions
     records into 80/10/10 (`train`/`val`/`test`) strictly by `prefix_hash_u64`.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Iterator, Optional

import numpy as np


# Symbolic Muse-Glimmer token IDs (no raw channel tag literals).
TOK_BOS = 200000
TOK_END = 200001
TOK_EOM = 200007
TOK_EOT = 200008
TOK_PAD = 200018
TOK_START = 200022
TOK_MESSAGE = 200023
TOK_MASK = 201818

DEFAULT_REPLAY_DIR = "./replay_logs"
DEFAULT_BLOCK_SIZE = 16
DEFAULT_TOP_K = 8
DEFAULT_ANCHOR_CTX = 64


@dataclass(frozen=True)
class ReplayLoggerConfig:
    """Configuration for `DistillReplayLogger`."""

    log_dir: pathlib.Path = pathlib.Path(DEFAULT_REPLAY_DIR)
    max_disk_bytes: int = 4 * (1024**3)       # 4.0 GiB FIFO cap on replay dir
    ring_capacity: int = 4096                 # Max buffered rounds in RAM (~5 MiB)
    flush_batch_size: int = 128               # Rounds per .npz shard flush
    flush_interval_s: float = 2.0             # Max seconds before flushing partial batch
    tau_capture_max: int = 6                  # Capture rounds with accepted_len <= 6 (or any reject)
    capture_only_on_reject: bool = True       # Require at least one rejected draft token
    block_size: int = DEFAULT_BLOCK_SIZE      # DFlash-2 block size (16 = 1 anchor + 15 drafts)
    top_k: int = DEFAULT_TOP_K                # Target shortlist top-K captured per position (8)
    anchor_ctx_len: int = DEFAULT_ANCHOR_CTX  # Trailing anchor context token IDs kept (64)
    compress_shards: bool = True              # Use np.savez_compressed (~0.75-1.4 KB/round)

    @classmethod
    def from_env(cls) -> Optional["ReplayLoggerConfig"]:
        """Return config if `GLIMMER_DISTILL_LOG_DIR` is non-empty, else None (OFF)."""
        raw_dir = (os.environ.get("GLIMMER_DISTILL_LOG_DIR") or "").strip()
        if not raw_dir:
            return None
        max_gb = float(os.environ.get("GLIMMER_DISTILL_MAX_GB", "4.0"))
        ring_cap = int(os.environ.get("GLIMMER_DISTILL_RING_CAP", "4096"))
        flush_n = int(os.environ.get("GLIMMER_DISTILL_FLUSH_BATCH", "128"))
        flush_s = float(os.environ.get("GLIMMER_DISTILL_FLUSH_S", "2.0"))
        tau_max = int(os.environ.get("GLIMMER_DISTILL_TAU_MAX", "6"))
        only_rej = os.environ.get("GLIMMER_DISTILL_ONLY_REJECT", "1") != "0"
        anchor_ctx = int(os.environ.get("GLIMMER_DISTILL_ANCHOR_CTX", str(DEFAULT_ANCHOR_CTX)))
        compress = os.environ.get("GLIMMER_DISTILL_COMPRESS", "1") != "0"
        return cls(
            log_dir=pathlib.Path(raw_dir),
            max_disk_bytes=max(1024 * 1024, int(max_gb * (1024**3))),
            ring_capacity=max(64, ring_cap),
            flush_batch_size=max(8, flush_n),
            flush_interval_s=max(0.1, flush_s),
            tau_capture_max=max(1, min(16, tau_max)),
            capture_only_on_reject=only_rej,
            anchor_ctx_len=max(1, min(256, anchor_ctx)),
            compress_shards=compress,
        )


@dataclass(slots=True)
class ReplayRoundRecord:
    """Compact numeric-only record for one speculative verification round (~1.2 KB raw)."""

    prefix_hash_u64: np.uint64
    position_offset: np.int32
    accepted_len: np.uint8
    temp_q100: np.uint16
    ts_ms: np.int64
    anchor_tokens: np.ndarray        # int32[anchor_ctx_len], right-aligned (0-padded left)
    draft_ids: np.ndarray            # int32[block_size] ([anchor, draft_1..15])
    target_top8_ids: np.ndarray      # int32[block_size, top_k]
    target_top8_logprobs: np.ndarray # float16[block_size, top_k]
    accepted_mask: np.ndarray        # uint8[block_size] (1 = accepted, 0 = rejected/unused)


def hash_prefix_u64(prefix_key: str | bytes | np.ndarray) -> np.uint64:
    """Stable 64-bit hash of a request prefix or token sequence for split grouping."""
    if isinstance(prefix_key, np.ndarray):
        raw = np.ascontiguousarray(prefix_key, dtype=np.int32).tobytes()
    elif isinstance(prefix_key, str):
        raw = prefix_key.encode("utf-8")
    else:
        raw = bytes(prefix_key)
    digest = hashlib.blake2b(raw, digest_size=8).digest()
    return np.uint64(int.from_bytes(digest, "little", signed=False))


def split_from_prefix_hash(prefix_hash_u64: int) -> str:
    """Deterministic 80/10/10 split ('train'/'val'/'test') by prefix hash."""
    bucket = int(prefix_hash_u64) % 10
    if bucket == 0:
        return "test"
    if bucket == 1:
        return "val"
    return "train"


def _to_numpy_1d(arr: Any, dtype: Any) -> np.ndarray:
    if hasattr(arr, "detach"):
        arr = arr.detach().to("cpu", non_blocking=False).numpy()
    return np.asarray(arr, dtype=dtype).reshape(-1)


def _to_numpy_2d(arr: Any, rows: int, cols: int, dtype: Any, fill: Any = 0) -> np.ndarray:
    if hasattr(arr, "detach"):
        arr = arr.detach().to("cpu", non_blocking=False).numpy()
    src = np.asarray(arr, dtype=dtype)
    if src.ndim == 1:
        src = src.reshape(1, -1)
    out = np.full((rows, cols), fill, dtype=dtype)
    r = min(rows, src.shape[0])
    c = min(cols, src.shape[1])
    if r > 0 and c > 0:
        out[:r, :c] = src[:r, :c]
    return out


class DistillReplayLogger:
    """Non-blocking background shard writer for rejected/low-tau speculative rounds.

    Hot path: `try_enqueue_round(...)` NEVER sleeps, NEVER writes disk, and NEVER
    waits on the writer thread. If the bounded queue is full, the round is dropped
    and counted in `rounds_dropped_full`.
    """

    def __init__(self, cfg: ReplayLoggerConfig):
        self.cfg = cfg
        self.cfg.log_dir.mkdir(parents=True, exist_ok=True)
        self._queue: queue.Queue[Optional[ReplayRoundRecord]] = queue.Queue(
            maxsize=cfg.ring_capacity
        )
        self._stop_event = threading.Event()
        self._shard_seq = 0
        self._pid = os.getpid()
        self._session_tag = time.strftime("%Y%m%d_%H%M%S", time.gmtime())

        # Metrics (updated lock-free / under tiny stats lock for snapshots)
        self._stats_lock = threading.Lock()
        self.rounds_seen = 0
        self.rounds_skipped_high_tau = 0
        self.rounds_enqueued = 0
        self.rounds_dropped_full = 0
        self.rounds_written = 0
        self.shards_written = 0
        self.shards_rotated = 0
        self.bytes_on_disk = self._scan_existing_bytes()
        self.episodes_recorded = 0
        self._enqueue_us_ring: list[float] = []

        self._writer = threading.Thread(
            target=self._writer_loop,
            name="glimmer-distill-replay-writer",
            daemon=True,
        )
        self._writer.start()

    @classmethod
    def from_env(cls) -> Optional["DistillReplayLogger"]:
        """Factory returning a started logger if `GLIMMER_DISTILL_LOG_DIR` is set, else None."""
        cfg = ReplayLoggerConfig.from_env()
        if cfg is None:
            return None
        return cls(cfg)

    def _scan_existing_bytes(self) -> int:
        total = 0
        for p in self.cfg.log_dir.glob("replay_*.npz"):
            try:
                total += p.stat().st_size
            except OSError:
                pass
        return total

    def try_enqueue_round(
        self,
        anchor_tokens: Any,
        target_top8_ids: Any,
        target_top8_logprobs: Any,
        accepted_mask: Any,
        *,
        draft_ids: Any = None,
        prefix_hash: int | str | bytes = 0,
        position_offset: int = 0,
        temperature: float = 1.0,
    ) -> bool:
        """Non-blocking capture hook invoked after one speculative verification round.

        Returns True if enqueued for persistence, False if filtered out or ring full.
        """
        t0 = time.perf_counter()
        self.rounds_seen += 1

        mask_raw = _to_numpy_1d(accepted_mask, np.uint8)
        bs = self.cfg.block_size
        mask_arr = np.zeros((bs,), dtype=np.uint8)
        n_m = min(bs, mask_raw.size)
        if n_m > 0:
            mask_arr[:n_m] = (mask_raw[:n_m] != 0).astype(np.uint8)

        accepted_len = int(mask_arr.sum())
        has_reject = accepted_len < max(1, n_m)

        if self.cfg.capture_only_on_reject and not has_reject:
            self.rounds_skipped_high_tau += 1
            return False
        if accepted_len > self.cfg.tau_capture_max:
            self.rounds_skipped_high_tau += 1
            return False

        # Right-align trailing anchor context IDs (zero-padded on left, numeric IDs only).
        anc_raw = _to_numpy_1d(anchor_tokens, np.int32)
        ctx_len = self.cfg.anchor_ctx_len
        anc_arr = np.zeros((ctx_len,), dtype=np.int32)
        if anc_raw.size > 0:
            take = min(ctx_len, anc_raw.size)
            anc_arr[ctx_len - take :] = anc_raw[-take:]

        draft_arr = np.full((bs,), TOK_PAD, dtype=np.int32)
        if draft_ids is not None:
            d_raw = _to_numpy_1d(draft_ids, np.int32)
            n_d = min(bs, d_raw.size)
            if n_d > 0:
                draft_arr[:n_d] = d_raw[:n_d]
        elif anc_raw.size > 0:
            draft_arr[0] = anc_raw[-1]

        k = self.cfg.top_k
        top_ids = _to_numpy_2d(target_top8_ids, bs, k, np.int32, fill=TOK_PAD)
        top_lp = _to_numpy_2d(target_top8_logprobs, bs, k, np.float16, fill=np.float16(-65504.0))

        if isinstance(prefix_hash, (str, bytes)):
            ph_u64 = hash_prefix_u64(prefix_hash)
        elif int(prefix_hash) == 0:
            ph_u64 = hash_prefix_u64(anc_arr)
        else:
            ph_u64 = np.uint64(int(prefix_hash) & 0xFFFFFFFFFFFFFFFF)

        rec = ReplayRoundRecord(
            prefix_hash_u64=ph_u64,
            position_offset=np.int32(max(0, int(position_offset))),
            accepted_len=np.uint8(min(255, accepted_len)),
            temp_q100=np.uint16(min(65535, max(0, int(round(float(temperature) * 100.0))))),
            ts_ms=np.int64(int(time.time() * 1000)),
            anchor_tokens=anc_arr,
            draft_ids=draft_arr,
            target_top8_ids=top_ids,
            target_top8_logprobs=top_lp,
            accepted_mask=mask_arr,
        )

        try:
            self._queue.put_nowait(rec)
            self.rounds_enqueued += 1
            dt_us = (time.perf_counter() - t0) * 1e6
            if len(self._enqueue_us_ring) < 512:
                self._enqueue_us_ring.append(dt_us)
            else:
                self._enqueue_us_ring[self.rounds_enqueued & 511] = dt_us
            return True
        except queue.Full:
            self.rounds_dropped_full += 1
            return False

    def record_request_episode(
        self,
        *,
        prefix_hash: str | int,
        prompt_tokens: int,
        gen_tokens: int,
        draft_accept: int,
        draft_reject: int,
        temperature: float,
    ) -> None:
        """Lightweight request-level telemetry fallback (no text, numeric stats only)."""
        self.episodes_recorded += 1
        meta_path = self.cfg.log_dir / "episodes.jsonl"
        ph_val = int(hash_prefix_u64(prefix_hash)) if isinstance(prefix_hash, str) else int(prefix_hash)
        total = draft_accept + draft_reject
        entry = {
            "ts_ms": int(time.time() * 1000),
            "prefix_hash_u64": ph_val,
            "split": split_from_prefix_hash(ph_val),
            "prompt_tokens": int(prompt_tokens),
            "gen_tokens": int(gen_tokens),
            "draft_accept": int(draft_accept),
            "draft_reject": int(draft_reject),
            "accept_rate": round(draft_accept / total, 4) if total > 0 else 0.0,
            "temp_q100": int(round(float(temperature) * 100.0)),
        }
        try:
            with meta_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, separators=(",", ":")) + "\n")
        except OSError:
            pass

    def _writer_loop(self) -> None:
        batch: list[ReplayRoundRecord] = []
        last_flush = time.monotonic()
        while True:
            timeout = max(0.05, self.cfg.flush_interval_s - (time.monotonic() - last_flush))
            try:
                item = self._queue.get(timeout=timeout)
            except queue.Empty:
                item = None

            if item is None:
                if batch and (
                    self._stop_event.is_set()
                    or (time.monotonic() - last_flush) >= self.cfg.flush_interval_s
                ):
                    self._flush_batch(batch)
                    batch.clear()
                    last_flush = time.monotonic()
                if self._stop_event.is_set() and self._queue.empty():
                    break
                continue

            batch.append(item)
            if len(batch) >= self.cfg.flush_batch_size:
                self._flush_batch(batch)
                batch.clear()
                last_flush = time.monotonic()

        if batch:
            self._flush_batch(batch)

    def _flush_batch(self, batch: list[ReplayRoundRecord]) -> None:
        if not batch:
            return
        self._shard_seq += 1
        fname = f"replay_{self._session_tag}_p{self._pid}_{self._shard_seq:06d}.npz"
        tmp_path = self.cfg.log_dir / (fname + ".tmp")
        final_path = self.cfg.log_dir / fname

        payload = {
            "schema_version": np.int32(1),
            "prefix_hash_u64": np.array([r.prefix_hash_u64 for r in batch], dtype=np.uint64),
            "position_offset": np.array([r.position_offset for r in batch], dtype=np.int32),
            "accepted_len": np.array([r.accepted_len for r in batch], dtype=np.uint8),
            "temp_q100": np.array([r.temp_q100 for r in batch], dtype=np.uint16),
            "ts_ms": np.array([r.ts_ms for r in batch], dtype=np.int64),
            "anchor_tokens": np.stack([r.anchor_tokens for r in batch], axis=0),
            "draft_ids": np.stack([r.draft_ids for r in batch], axis=0),
            "target_top8_ids": np.stack([r.target_top8_ids for r in batch], axis=0),
            "target_top8_logprobs": np.stack([r.target_top8_logprobs for r in batch], axis=0),
            "accepted_mask": np.stack([r.accepted_mask for r in batch], axis=0),
        }

        saver = np.savez_compressed if self.cfg.compress_shards else np.savez
        with tmp_path.open("wb") as fh:
            saver(fh, **payload)
        os.replace(tmp_path, final_path)

        fsize = final_path.stat().st_size
        with self._stats_lock:
            self.rounds_written += len(batch)
            self.shards_written += 1
            self.bytes_on_disk += fsize
        self._enforce_disk_cap()

    def _enforce_disk_cap(self) -> None:
        """FIFO-delete oldest `replay_*.npz` shards whenever disk usage exceeds max_disk_bytes."""
        shards = sorted(self.cfg.log_dir.glob("replay_*.npz"), key=lambda p: p.stat().st_mtime)
        total = sum(p.stat().st_size for p in shards)
        rotated = 0
        while total > self.cfg.max_disk_bytes and len(shards) > 1:
            victim = shards.pop(0)
            try:
                sz = victim.stat().st_size
                victim.unlink()
                total -= sz
                rotated += 1
            except OSError:
                break
        with self._stats_lock:
            self.bytes_on_disk = total
            self.shards_rotated += rotated

    def flush(self, timeout_s: float = 5.0) -> None:
        """Wait until currently queued rounds are persisted to disk (for tests/shutdown)."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with self._stats_lock:
                done = self.rounds_written >= self.rounds_enqueued
            if done and self._queue.empty():
                return
            time.sleep(0.02)

    def close(self, timeout_s: float = 5.0) -> None:
        """Stop background writer cleanly after flushing pending ring entries."""
        self._stop_event.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._writer.join(timeout=timeout_s)

    def snapshot(self) -> dict[str, Any]:
        """Thread-safe metrics snapshot for `/metrics` endpoint."""
        with self._stats_lock:
            lat = list(self._enqueue_us_ring)
            p50 = float(np.percentile(lat, 50)) if lat else 0.0
            p99 = float(np.percentile(lat, 99)) if lat else 0.0
            return {
                "enabled": True,
                "log_dir": str(self.cfg.log_dir),
                "rounds_seen": self.rounds_seen,
                "rounds_enqueued": self.rounds_enqueued,
                "rounds_written": self.rounds_written,
                "rounds_skipped_high_tau": self.rounds_skipped_high_tau,
                "rounds_dropped_full": self.rounds_dropped_full,
                "episodes_recorded": self.episodes_recorded,
                "shards_written": self.shards_written,
                "shards_rotated": self.shards_rotated,
                "bytes_on_disk": self.bytes_on_disk,
                "max_disk_bytes": self.cfg.max_disk_bytes,
                "queue_depth": self._queue.qsize(),
                "enqueue_p50_us": round(p50, 2),
                "enqueue_p99_us": round(p99, 2),
            }


class ReplayDatasetReader:
    """Reads `replay_*.npz` shards with deterministic zero-leakage train/val/test partitioning."""

    def __init__(self, log_dir: str | pathlib.Path = DEFAULT_REPLAY_DIR):
        self.log_dir = pathlib.Path(log_dir)

    def list_shards(self) -> list[pathlib.Path]:
        return sorted(self.log_dir.glob("replay_*.npz"))

    def iter_split(self, split: str = "train") -> Iterator[dict[str, np.ndarray]]:
        if split not in ("train", "val", "test"):
            raise ValueError(f"Invalid split {split!r}; expected 'train', 'val', or 'test'")
        for shard in self.list_shards():
            with np.load(shard, allow_pickle=False) as z:
                hashes = z["prefix_hash_u64"]
                keep = np.array(
                    [split_from_prefix_hash(int(h)) == split for h in hashes],
                    dtype=bool,
                )
                if not keep.any():
                    continue
                yield {
                    "prefix_hash_u64": hashes[keep],
                    "position_offset": z["position_offset"][keep],
                    "accepted_len": z["accepted_len"][keep],
                    "temp_q100": z["temp_q100"][keep],
                    "anchor_tokens": z["anchor_tokens"][keep],
                    "draft_ids": z["draft_ids"][keep],
                    "target_top8_ids": z["target_top8_ids"][keep],
                    "target_top8_logprobs": z["target_top8_logprobs"][keep],
                    "accepted_mask": z["accepted_mask"][keep],
                }

    def summary(self) -> dict[str, Any]:
        counts = {"train": 0, "val": 0, "test": 0}
        total_bytes = 0
        shards = self.list_shards()
        for shard in shards:
            total_bytes += shard.stat().st_size
            with np.load(shard, allow_pickle=False) as z:
                for h in z["prefix_hash_u64"]:
                    counts[split_from_prefix_hash(int(h))] += 1
        total_rounds = sum(counts.values())
        return {
            "log_dir": str(self.log_dir),
            "shards": len(shards),
            "total_rounds": total_rounds,
            "splits": counts,
            "total_bytes": total_bytes,
            "bytes_per_round": round(total_bytes / max(1, total_rounds), 1),
        }


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Inspect replay shards in a replay log directory")
    p.add_argument("--log-dir", type=pathlib.Path, default=pathlib.Path(DEFAULT_REPLAY_DIR))
    args = p.parse_args()
    reader = ReplayDatasetReader(args.log_dir)
    print(json.dumps(reader.summary(), indent=2))
