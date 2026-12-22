"""Smart Prefix-Aware Multi-Agent Scheduler for ExLlamaV3 + DFlash-2 Tree-16.

Supports three benchmarkable scheduling policies selected via `GLIMMER_SCHEDULER_MODE`:

1. `tree16_priority`:
   Strictly caps active GPU decode concurrency at `bsz = 1` so `EXL3_DFLASH2_TREE=16`
   stays active on 100% of decode steps (~260-307 tok/s!). Orders waiting agents
   by:
     - Anti-starvation aging (any request waiting >= `starve_after_s` goes first)
     - Prefix locality bonus (matching the hot KV prefix hash of the last job)
     - Short-turn fast lane (smaller requested `max_tokens` / prompt delta)
     - Arrival order tie-breaker

2. `adaptive` (recommended production default):
   Runs `bsz = 1` (full `tree-16` speed!) for single-agent traffic and rapid
   short tool-call turns. Automatically opens the admission gate up to
   `max_concurrent` (default 5) when a waiting agent has waited longer than
   `batch_promote_wait_ms` (meaning the active job is a long code/prose
   generation) OR when queue depth reaches `batch_promote_depth` (default 3).
   As soon as the burst drains back to `active == 1`, ExLlamaV3 automatically
   re-engages `EXL3_DFLASH2_TREE=16` on the very next decode step!

3. `continuous_batch`:
   Immediately admits up to `max_concurrent` (default 5) concurrent jobs into
   ExLlamaV3's `AsyncGenerator` continuous batcher (for A/B benchmarking or
   unpatched stock ExLlamaV3 wheels without `tree-16`).

4. `packed_fleet`:
   Immediately admits up to `max_concurrent` jobs. Burst coalescing
   (`GLIMMER_BURST_COALESCE_MS`, default 8 ms, 0 = off): while at least one job
   is already active, a new arrival is held up to that long (from the oldest
   held arrival) so a burst of subagent requests enters the generator together
   instead of one transition per request. An idle server admits with zero delay,
   and the hold ends early once the held arrivals fill every free slot.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Optional


VALID_SCHEDULER_MODES = ("adaptive", "tree16_priority", "continuous_batch", "packed_fleet")

DEFAULT_BURST_COALESCE_MS = 8.0
# Timers may fire marginally early against time.monotonic() (uvloop keeps a cached millisecond clock); a remaining
# hold below this is treated as expired instead of re-arming a sub-millisecond timer
_BURST_HOLD_EPSILON_S = 0.0005


def _env_burst_coalesce_ms() -> float:
    raw = os.environ.get("GLIMMER_BURST_COALESCE_MS", "").strip()
    if not raw:
        return DEFAULT_BURST_COALESCE_MS
    try:
        return max(0.0, float(raw))
    except ValueError:
        return DEFAULT_BURST_COALESCE_MS


def compute_prefix_hash(prompt_text: str, prefix_chars: int = 16384) -> str:
    """Fast 64-bit prefix fingerprint covering the shared OMP system prompt + tool schemas.

    Stops right before the first `<|start|>user<|message|>` turn so concurrent agents
    sharing identical system prompts & tool definitions hash identically regardless of
    prompt length.
    """
    user_marker = "<|start|>user<|message|>"
    cut = prompt_text.find(user_marker)
    if cut >= 0:
        end = min(cut + len(user_marker), prefix_chars)
    else:
        end = min(len(prompt_text), prefix_chars)
    sample = prompt_text[:end].encode("utf-8", errors="ignore")
    return hashlib.blake2b(sample, digest_size=8).hexdigest()


@dataclass
class _Waiter:
    request_id: str
    prefix_hash: str
    prompt_tokens: int
    max_tokens: int
    enqueued_at: float
    session_key: Optional[str] = None
    event: asyncio.Event = field(default_factory=asyncio.Event)
    admitted: bool = False
    cancelled: bool = False


class PrefixAwareScheduler:
    """Async admission controller sitting directly in front of ExLlamaV3 `AsyncGenerator`."""

    def __init__(
        self,
        mode: str = "adaptive",
        max_concurrent: int = 5,
        batch_promote_wait_ms: float = 1200.0,
        batch_promote_depth: int = 3,
        starve_after_s: float = 6.0,
        prefetch_hook: Optional[Any] = None,
        burst_coalesce_ms: Optional[float] = None,
    ):
        if mode not in VALID_SCHEDULER_MODES:
            raise ValueError(f"Invalid scheduler mode {mode!r}; expected one of {VALID_SCHEDULER_MODES}")
        self.mode = mode
        self.max_concurrent = max(1, int(max_concurrent))
        self.batch_promote_wait_ms = max(0.0, float(batch_promote_wait_ms))
        self.batch_promote_depth = max(1, int(batch_promote_depth))
        self.starve_after_s = max(0.5, float(starve_after_s))
        if burst_coalesce_ms is None:
            burst_coalesce_ms = _env_burst_coalesce_ms()
        self.burst_coalesce_ms = max(0.0, float(burst_coalesce_ms))

        self._active_count = 0
        self._waiters: list[_Waiter] = []
        self._last_prefix_hash: Optional[str] = None
        self._promote_timer_task: Optional[asyncio.Task] = None
        self._prefetch_hook: Optional[Any] = prefetch_hook
        self._burst_timer: Optional[asyncio.TimerHandle] = None

        # Telemetry counters
        self.total_admitted = 0
        self.total_cancelled_while_queued = 0
        self.total_tree16_slots = 0
        self.total_batched_slots = 0
        self.total_packed_tree_slots = 0
        self.total_prefetch_triggers = 0
        self.total_prefetch_hits = 0
        self.total_prefetch_misses = 0
        self.total_queue_wait_s = 0.0
        self.max_queue_wait_s = 0.0
        self.peak_active = 0
        self.peak_queue_depth = 0
        self.total_burst_holds = 0

    @property
    def active_count(self) -> int:
        return self._active_count

    @property
    def queue_depth(self) -> int:
        return len(self._waiters)

    def set_prefetch_hook(self, hook: Optional[Any]) -> None:
        """Attach or detach an optional host-KV async prefetcher hook."""
        self._prefetch_hook = hook

    def peek_next_waiters(self, limit: int = 2) -> list[dict[str, Any]]:
        """Return top-`limit` queued waiters in exact scheduler priority order."""
        if limit <= 0 or not self._waiters:
            return []
        now = time.monotonic()
        live = [w for w in self._waiters if not w.cancelled]
        live.sort(key=lambda w: self._score_waiter(w, now))
        return [
            {
                "request_id": w.request_id,
                "prefix_hash": w.prefix_hash,
                "session_key": w.session_key,
                "prompt_tokens": w.prompt_tokens,
                "max_tokens": w.max_tokens,
            }
            for w in live[:limit]
        ]

    def _notify_prefetch_hook(self, now: float) -> None:
        hook = self._prefetch_hook
        if hook is None or not self._waiters:
            return
        try:
            ranked = sorted(self._waiters, key=lambda w: self._score_waiter(w, now))
            top = [
                {
                    "request_id": w.request_id,
                    "prefix_hash": w.prefix_hash,
                    "session_key": w.session_key,
                    "prompt_tokens": w.prompt_tokens,
                    "max_tokens": w.max_tokens,
                }
                for w in ranked
            ]
            hook.on_queue_updated(top, self._active_count, self.max_concurrent)
            self.total_prefetch_triggers += 1
        except Exception:
            pass

    def _effective_concurrency_limit(self, now: float) -> int:
        if self.mode == "tree16_priority":
            return 1
        if self.mode in ("continuous_batch", "packed_fleet"):
            return self.max_concurrent

        # Adaptive mode:
        # Stay at bsz=1 (Tree-16) unless:
        #   - we are already in a batched burst (`active_count > 1`), OR
        #   - enough agents piled up (`active_count + queue_depth > batch_promote_depth` or `queue_depth >= batch_promote_depth`), OR
        #   - oldest waiter has waited past `batch_promote_wait_ms`
        if not self._waiters:
            return 1
        if self._active_count > 1:
            return self.max_concurrent
        if len(self._waiters) >= self.batch_promote_depth:
            return self.max_concurrent
        oldest_wait_ms = max((now - w.enqueued_at) * 1000.0 for w in self._waiters)
        if oldest_wait_ms >= self.batch_promote_wait_ms:
            return self.max_concurrent
        return 1

    def _score_waiter(self, w: _Waiter, now: float) -> tuple[int, float, int, float]:
        """Lower tuple sorts FIRST (higher priority)."""
        wait_s = now - w.enqueued_at
        # 1) Anti-starvation lane: any request waiting past `starve_after_s` wins immediately
        starving = 0 if wait_s >= self.starve_after_s else 1
        if starving == 0:
            return (0, w.enqueued_at, 0, w.enqueued_at)

        # 2) Prefix locality: matching the hot KV prefix gets a modest boost
        prefix_miss = 0 if (self._last_prefix_hash and w.prefix_hash == self._last_prefix_hash) else 1

        # 3) Short-turn fast lane: prioritize small `max_tokens` (quick tool calls)
        #    discounted by wait time so larger requests steadily advance
        effective_cost = (min(w.max_tokens, 8192) / 1024.0) - (wait_s * 2.0)

        return (1, prefix_miss * 1.5 + effective_cost, w.prompt_tokens, w.enqueued_at)

    def _schedule_promote_wakeup(self, now: float) -> None:
        if self.mode != "adaptive" or not self._waiters or self._active_count >= self.max_concurrent:
            return
        if self._promote_timer_task is not None and not self._promote_timer_task.done():
            return

        oldest_enqueued = min(w.enqueued_at for w in self._waiters)
        remaining_s = max(0.0, (self.batch_promote_wait_ms / 1000.0) - (now - oldest_enqueued))

        async def _wakeup():
            try:
                await asyncio.sleep(remaining_s + 0.005)
                # Clear handle BEFORE _dispatch() so if timer woke slightly early
                # due to OS clock jitter, _dispatch() can reschedule cleanly.
                self._promote_timer_task = None
                self._dispatch()
            except asyncio.CancelledError:
                pass

        self._promote_timer_task = asyncio.create_task(_wakeup())

    def _cancel_promote_wakeup(self) -> None:
        if self._promote_timer_task is not None and not self._promote_timer_task.done():
            self._promote_timer_task.cancel()
        self._promote_timer_task = None

    def _burst_hold_s(self, now: float, limit: int) -> float:
        """Seconds to keep holding queued arrivals so a packed_fleet burst is admitted together (0 = admit now)."""
        if self.burst_coalesce_ms <= 0.0 or self.mode != "packed_fleet" or self._active_count < 1:
            return 0.0
        free = limit - self._active_count
        if free <= 0 or len(self._waiters) >= free:
            # Nothing could be admitted anyway, or the held arrivals already fill every free slot
            return 0.0
        oldest = min(w.enqueued_at for w in self._waiters)
        remaining = self.burst_coalesce_ms / 1000.0 - (now - oldest)
        return remaining if remaining > _BURST_HOLD_EPSILON_S else 0.0

    def _schedule_burst_wakeup(self, delay_s: float) -> bool:
        if self._burst_timer is not None:
            return True
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return False
        self._burst_timer = loop.call_later(delay_s, self._on_burst_timer)
        self.total_burst_holds += 1
        return True

    def _on_burst_timer(self) -> None:
        self._burst_timer = None
        self._dispatch()

    def _cancel_burst_wakeup(self) -> None:
        if self._burst_timer is not None:
            self._burst_timer.cancel()
            self._burst_timer = None

    def _dispatch(self) -> None:
        now = time.monotonic()
        # Prune any cancelled waiters first
        self._waiters = [w for w in self._waiters if not w.cancelled]
        if not self._waiters:
            self._cancel_promote_wakeup()
            self._cancel_burst_wakeup()
            return

        limit = self._effective_concurrency_limit(now)
        hold_s = self._burst_hold_s(now, limit)
        if hold_s > 0.0 and self._schedule_burst_wakeup(hold_s):
            # Held arrivals are still next in line: let the host-KV prefetcher work on them during the hold
            self._notify_prefetch_hook(now)
            return
        self._cancel_burst_wakeup()
        while self._waiters and self._active_count < limit:
            best_idx = min(range(len(self._waiters)), key=lambda i: self._score_waiter(self._waiters[i], now))
            waiter = self._waiters.pop(best_idx)
            self._active_count += 1
            self.total_admitted += 1
            if self._active_count == 1:
                self.total_tree16_slots += 1
            else:
                self.total_batched_slots += 1
            if self.mode == "packed_fleet":
                self.total_packed_tree_slots += 1
            if self._active_count > self.peak_active:
                self.peak_active = self._active_count
            wait_s = max(0.0, now - waiter.enqueued_at)
            self.total_queue_wait_s += wait_s
            if wait_s > self.max_queue_wait_s:
                self.max_queue_wait_s = wait_s
            waiter.admitted = True
            if self._prefetch_hook is not None and hasattr(self._prefetch_hook, "on_waiter_admitted"):
                try:
                    self._prefetch_hook.on_waiter_admitted(waiter.request_id)
                except Exception:
                    pass
            waiter.event.set()
            # Re-evaluate limit after admitting one (queue depth shrank)
            limit = self._effective_concurrency_limit(now)

        if self._waiters:
            self._schedule_promote_wakeup(now)
            self._notify_prefetch_hook(now)
        else:
            self._cancel_promote_wakeup()

    @asynccontextmanager
    async def acquire(
        self,
        request_id: str,
        prefix_hash: str,
        prompt_tokens: int,
        max_tokens: int,
        session_key: Optional[str] = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Acquire an execution slot; yields admission metadata (`queue_wait_ms`, `admitted_batch_size`, `tree16_eligible`)."""
        now = time.monotonic()
        waiter = _Waiter(
            request_id=request_id,
            prefix_hash=prefix_hash,
            prompt_tokens=prompt_tokens,
            max_tokens=max_tokens,
            enqueued_at=now,
            session_key=session_key,
        )

        self._waiters.append(waiter)
        if len(self._waiters) > self.peak_queue_depth:
            self.peak_queue_depth = len(self._waiters)
        self._dispatch()

        try:
            if not waiter.admitted:
                await waiter.event.wait()
        except BaseException:
            # Client disconnected / cancelled before admission
            waiter.cancelled = True
            if waiter in self._waiters:
                self._waiters.remove(waiter)
            if self._prefetch_hook is not None:
                try:
                    self._prefetch_hook.on_waiter_cancelled(request_id)
                except Exception:
                    pass
            if not waiter.admitted:
                self.total_cancelled_while_queued += 1
                self._dispatch()
            else:
                self._release(prefix_hash)
            raise

        claimed_slot: Optional[int] = None
        prefetch_status: Optional[str] = None
        hook = self._prefetch_hook
        if hook is not None:
            try:
                if hasattr(hook, "claim"):
                    claim = await hook.claim(request_id)
                else:
                    claim = hook.claim_sync(request_id)
                prefetch_status = getattr(claim, "status", "miss")
                claimed_slot = getattr(claim, "slot", None)
                if prefetch_status in ("hit", "in_flight_hit", "pinned_hit"):
                    self.total_prefetch_hits += 1
                else:
                    self.total_prefetch_misses += 1
            except Exception:
                prefetch_status = "error"

        queue_wait_ms = (time.monotonic() - now) * 1000.0
        meta: dict[str, Any] = {
            "queue_wait_ms": round(queue_wait_ms, 2),
            "admitted_batch_size": self._active_count,
            "tree16_eligible": self._active_count == 1,
            "packed_tree_eligible": self.mode == "packed_fleet" and self._active_count <= self.max_concurrent,
        }
        if prefetch_status is not None:
            meta["prefetch_status"] = prefetch_status
            meta["prefetch_slot"] = claimed_slot
        try:
            yield meta
        finally:
            if hook is not None and claimed_slot is not None:
                try:
                    hook.release_slot(claimed_slot)
                except Exception:
                    pass
            self._release(prefix_hash)

    def _release(self, prefix_hash: str) -> None:
        self._active_count = max(0, self._active_count - 1)
        self._last_prefix_hash = prefix_hash
        self._dispatch()

    def snapshot(self) -> dict[str, object]:
        avg_wait_ms = (
            (self.total_queue_wait_s / self.total_admitted) * 1000.0 if self.total_admitted > 0 else 0.0
        )
        return {
            "mode": self.mode,
            "max_concurrent": self.max_concurrent,
            "batch_promote_wait_ms": self.batch_promote_wait_ms,
            "batch_promote_depth": self.batch_promote_depth,
            "active_jobs": self._active_count,
            "queued_jobs": len(self._waiters),
            "peak_active_jobs": self.peak_active,
            "peak_queue_depth": self.peak_queue_depth,
            "total_admitted": self.total_admitted,
            "total_tree16_slots": self.total_tree16_slots,
            "total_batched_slots": self.total_batched_slots,
            "total_packed_tree_slots": self.total_packed_tree_slots,
            "total_cancelled_while_queued": self.total_cancelled_while_queued,
            "total_prefetch_triggers": self.total_prefetch_triggers,
            "total_prefetch_hits": self.total_prefetch_hits,
            "total_prefetch_misses": self.total_prefetch_misses,
            "prefetch_hook_attached": self._prefetch_hook is not None,
            "avg_queue_wait_ms": round(avg_wait_ms, 2),
            "max_queue_wait_ms": round(self.max_queue_wait_s * 1000.0, 2),
            "burst_coalesce_ms": self.burst_coalesce_ms,
            "total_burst_holds": self.total_burst_holds,
        }
