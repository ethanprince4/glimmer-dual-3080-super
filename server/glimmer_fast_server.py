#!/usr/bin/env python3
"""glimmer_fast_server.py — Ultra-Lean Native OpenAI Server directly on ExLlamaV3.

Purpose-built for Meta Muse-Glimmer-1.5-30B (EXL3 4.0bpw + Aktor DFlash-2
4.0bpw-mixed) serving Oh My Pi (`omp`, `omp_worker`, `omp_refine_worker`) and
T3 Code across up to 5 concurrent agents on 2x RTX 3080 (20 GiB VRAM).

Highlights:
  - Zero FastAPI / Pydantic per-chunk overhead (pure Starlette + ASGI + optional orjson).
  - Exact Muse-Glimmer-1.5 Jinja2 template (`reasoning_effort` defaults to `medium` = 32,
    overridable per request via `reasoning_effort`, `reasoning.effort`, or
    `chat_template_kwargs.reasoning_effort`).
  - Schema-aware incremental ATEM tool-call delta streamer (fixes TabbyAPI's
    schema-blind JSON coercion bug and streams `write_file` / `edit_file` live).
  - Smart Prefix-Aware Multi-Agent Scheduler (`adaptive` | `tree16_priority` |
    `continuous_batch`) preserving `EXL3_DFLASH2_TREE=16` (~260-307 tok/s) on
    short tool-call turns while batching overlapping long generations.
  - SWA recurrent checkpointing at 2048-token intervals (`recurrent_checkpoint_interval_pp=2048`)
    + optional pinned host RAM KV tier (`cpu_cache_size`) for ~95-99% prefix-cache
    reuse across 5 concurrent OMP agents sharing system prompts & tool schemas.
  - Endpoints: `/health`, `/v1/models`, `/v1/chat/completions`, `/metrics`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import pathlib
import sys
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace as _dc_replace
from typing import Any, AsyncIterator, Optional, Protocol

# Enable ExLlamaV3 sm_86 / DFlash-2 Tree-16 optimizations BEFORE importing torch/exllamav3.
# Safely ignored on stock unpatched wheels; auto-activates on patched builds.
os.environ.setdefault("EXL3_REG_M16", "1")
os.environ.setdefault("EXL3_DFLASH2_RAW_HEAD", "1")
os.environ.setdefault("EXL3_DFLASH2_TREE", "16")

from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from starlette.routing import Route

from glimmer_parser import (
    EVENT_CONTENT,
    EVENT_REASONING,
    EVENT_TOOL_DELTA,
    GlimmerStreamParser,
)
from glimmer_scheduler import (
    VALID_SCHEDULER_MODES,
    PrefixAwareScheduler,
    compute_prefix_hash,
)
from glimmer_template import GlimmerTemplateRenderer


try:
    import orjson as _orjson

    # Non-str keys and numpy values serialize like the stdlib encoder would; anything orjson still rejects (e.g. ints
    # beyond 64 bits) falls back to the stdlib encoder rather than failing the response
    _ORJSON_OPTS = _orjson.OPT_NON_STR_KEYS | _orjson.OPT_SERIALIZE_NUMPY

    def _json_dumps_bytes(obj: Any) -> bytes:
        try:
            return _orjson.dumps(obj, option=_ORJSON_OPTS)
        except TypeError:
            return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    def _json_dumps(obj: Any) -> str:
        return _json_dumps_bytes(obj).decode("utf-8")

except ImportError:
    _orjson = None

    def _json_dumps(obj: Any) -> str:
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))

    def _json_dumps_bytes(obj: Any) -> bytes:
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


# Starlette's request.is_disconnected() costs a receive() round trip; while streaming, poll it at most this often
_DISCONNECT_CHECK_S = max(0.0, float(os.environ.get("GLIMMER_DISCONNECT_CHECK_MS", "50"))) / 1000.0


logger = logging.getLogger("glimmer_fast_server")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class ServerConfig:
    model_dir: str = ""
    draft_model_dir: Optional[str] = None
    model_alias: str = "local-glimmer-1.5"
    host: str = "0.0.0.0"
    port: int = 18085

    # Context & KV cache (2x RTX 3080 20 GiB friendly defaults)
    max_seq_len: int = 65536
    cache_size: int = 131072          # Shared paged KV pool across all 5 agents (Q4,4)
    cache_mode: str = "4,4"           # K bits, V bits ("4,4", "6,6", "8,8", "FP16")
    draft_cache_mode: str = "4,4"
    chunk_size: int = 4096
    shared_chunk_size: int = int(os.environ.get('GLIMMER_SHARED_CHUNK_SIZE', '2048'))
    prefill_cooldown: int = int(os.environ.get('GLIMMER_PREFILL_COOLDOWN', '0'))
    max_rq_tokens: int = 2048

    # Multi-agent prefix-cache & SWA recurrent checkpointing
    recurrent_checkpoint_interval: int = 2048
    recurrent_checkpoint_interval_pp: int = 2048  # CRITICAL: avoids 32K default miss on 8-16K OMP system prompts!
    recurrent_cache_mb: int = 4096
    cpu_cache_mb: int = 4096          # 2nd-tier pinned system RAM KV page cache (0 to disable)
    host_kv_gib: float = 0.0          # Opt-in unified Track 4 Host KV tier (GLIMMER_HOST_KV_TIER=1 / GLIMMER_HOST_KV_GIB=8)
    host_kv_pinned_gib: float = 2.0   # Hot pinned sub-tier cap (GiB, hard-capped <= 10.0 GiB)
    host_kv_headroom_gib: float = 8.0 # Minimum free host RAM headroom before pressure fallback (GiB)
    host_kv_prefetch_depth: int = 2   # Number of next-in-queue waiters to stage/prefetch

    # Multi-GPU layer split (pipeline split keeps loaded_tp=False -> Tree-16 compatible!)
    gpu_split: Optional[list[float]] = None       # Explicit splits opt out of the Dual-3080 profile
    draft_gpu_split: Optional[list[float]] = None
    autosplit_reserve_mb: list[int] = field(default_factory=lambda: [384])

    # DFlash-2 settings
    draft_num_tokens: Optional[int] = None        # None -> DFlash-2 native 15 (block_size=16)
    dynamic_draft_tokens: bool = False            # MUST stay False for EXL3_DFLASH2_TREE=16!
    packed_tree_rows: int = 0                     # 0=off, 15/16 (M<=16 reg_m16), 30/32 (wide 5-slot)

    # Scheduler settings
    scheduler_mode: str = "adaptive"              # adaptive | tree16_priority | continuous_batch | packed_fleet
    max_concurrent: int = 5
    batch_promote_wait_ms: float = 1200.0
    batch_promote_depth: int = 3
    starve_after_s: float = 6.0

    # Muse-Glimmer-1.5 defaults (Meta generation_config.json + snappy medium effort)
    default_reasoning_effort: str = "medium"
    default_max_tokens: int = 8192
    default_temperature: float = 1.0
    default_top_p: float = 0.95
    default_top_k: int = 64
    default_min_p: float = 0.0
    stop_on_loop: bool = True
    warmup: bool = True

    # Opt-in self-distillation replay logger (OFF by default unless GLIMMER_DISTILL_LOG_DIR is set)
    distill_log_dir: Optional[str] = None


# Safe pinned host-RAM ceiling for 32 GiB host (prevents OS pagefile/OOM pressure)
MAX_SAFE_HOST_KV_PINNED_GIB = 10.0


def _opt_tree_enabled() -> bool:
    return (
        os.environ.get("EXL3_OPT_TREE", "0").strip().lower() not in ("0", "", "false", "no", "off")
        or os.environ.get("EXL3_DFLASH2_OPT_TREE", "0").strip().lower() not in ("0", "", "false", "no", "off")
    )


def _token_bank_enabled() -> bool:
    return (
        bool(os.environ.get("EXL3_TOKEN_BANK_PATH", "").strip())
        and os.environ.get("EXL3_OPT_TOKEN_BANK", "1").strip().lower() not in ("0", "", "false", "no", "off")
    )


# ---------------------------------------------------------------------------
# Metrics Tracker
# ---------------------------------------------------------------------------

@dataclass
class RequestMetric:
    ts: float
    prompt_tokens: int
    cached_tokens: int
    gen_tokens: int
    prefill_s: float
    gen_s: float
    queue_wait_ms: float
    draft_accept: int
    draft_reject: int
    admitted_bsz: int
    finish_reason: str


class MetricsCollector:
    """Thread/task-safe rolling & lifetime metrics for `/metrics`."""

    def __init__(self, window_size: int = 50):
        self.started_at = time.time()
        self._window: deque[RequestMetric] = deque(maxlen=window_size)
        self.requests_total = 0
        self.requests_errors = 0
        self.requests_cancelled = 0
        self.prompt_tokens_total = 0
        self.cached_tokens_total = 0
        self.gen_tokens_total = 0
        self.prefill_s_total = 0.0
        self.gen_s_total = 0.0
        self.draft_accept_total = 0
        self.draft_reject_total = 0

    def record(self, m: RequestMetric) -> None:
        self._window.append(m)
        self.requests_total += 1
        self.prompt_tokens_total += m.prompt_tokens
        self.cached_tokens_total += m.cached_tokens
        self.gen_tokens_total += m.gen_tokens
        self.prefill_s_total += m.prefill_s
        self.gen_s_total += m.gen_s
        self.draft_accept_total += m.draft_accept
        self.draft_reject_total += m.draft_reject

    def record_error(self) -> None:
        self.requests_errors += 1

    def record_cancel(self) -> None:
        self.requests_cancelled += 1

    def snapshot(
        self,
        scheduler_snap: dict[str, Any],
        cache_stats: dict[str, Any],
        vram_gpus: list[dict[str, Any]],
        extra: Optional[dict[str, Any]] = None,
        host_kv_stats: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        w_gen = sum(m.gen_tokens for m in self._window)
        w_gen_s = sum(m.gen_s for m in self._window)
        w_uncached = sum(max(0, m.prompt_tokens - m.cached_tokens) for m in self._window)
        w_prefill_s = sum(m.prefill_s for m in self._window)
        w_prompt = sum(m.prompt_tokens for m in self._window)
        w_cached = sum(m.cached_tokens for m in self._window)
        w_accept = sum(m.draft_accept for m in self._window)
        w_reject = sum(m.draft_reject for m in self._window)

        live_decode_tps = (w_gen / w_gen_s) if w_gen_s > 0 else 0.0
        lifetime_decode_tps = (self.gen_tokens_total / self.gen_s_total) if self.gen_s_total > 0 else 0.0
        live_prefill_tps = (w_uncached / w_prefill_s) if w_prefill_s > 0 else 0.0
        live_cache_hit = (w_cached / w_prompt) if w_prompt > 0 else 0.0
        lifetime_cache_hit = (
            self.cached_tokens_total / self.prompt_tokens_total if self.prompt_tokens_total > 0 else 0.0
        )

        w_draft_total = w_accept + w_reject
        live_draft_accept_rate = (w_accept / w_draft_total) if w_draft_total > 0 else 0.0
        life_draft_total = self.draft_accept_total + self.draft_reject_total
        life_draft_accept_rate = (
            self.draft_accept_total / life_draft_total if life_draft_total > 0 else 0.0
        )

        # Estimate tokens per verification step: each round yields 1 target token + accepted drafts.
        # In ExLlamaV3, every non-EOS draft round produces 1 rejected token (unless all 15 accepted);
        # so accepted / max(1, rejected) + 1 approximates mean tokens accepted per step when accept > 0.
        data: dict[str, Any] = {
            "uptime_s": round(time.time() - self.started_at, 1),
            "requests": {
                "total": self.requests_total,
                "errors": self.requests_errors,
                "cancelled": self.requests_cancelled,
            },
            "throughput": {
                "live_decode_tok_s": round(live_decode_tps, 2),
                "lifetime_decode_tok_s": round(lifetime_decode_tps, 2),
                "live_prefill_tok_s": round(live_prefill_tps, 2),
                "gen_tokens_total": self.gen_tokens_total,
                "prompt_tokens_total": self.prompt_tokens_total,
            },
            "speculative_decoding": {
                "live_draft_accept_rate": round(live_draft_accept_rate, 4),
                "lifetime_draft_accept_rate": round(life_draft_accept_rate, 4),
                "live_draft_accepted": w_accept,
                "live_draft_rejected": w_reject,
                "lifetime_draft_accepted": self.draft_accept_total,
                "lifetime_draft_rejected": self.draft_reject_total,
                "exl3_reg_m16": os.environ.get("EXL3_REG_M16", "0"),
                "exl3_dflash2_raw_head": os.environ.get("EXL3_DFLASH2_RAW_HEAD", "0"),
                "exl3_dflash2_tree": os.environ.get("EXL3_DFLASH2_TREE", "0"),
                "exl3_opt_tree": "1" if _opt_tree_enabled() else "0",
                "exl3_token_bank_enabled": _token_bank_enabled(),
                "exl3_packed_tree_rows": os.environ.get("EXL3_PACKED_TREE_ROWS", "0"),
            },
            "prefix_cache": {
                "live_hit_rate": round(live_cache_hit, 4),
                "lifetime_hit_rate": round(lifetime_cache_hit, 4),
                "cached_tokens_total": self.cached_tokens_total,
                "engine_stats": cache_stats,
            },
            "scheduler": scheduler_snap,
            "vram_gpus": vram_gpus,
        }
        if extra:
            data["engine"] = extra
        if host_kv_stats is not None:
            data["host_kv_tier"] = host_kv_stats
        return data

    def to_prometheus(self, snap: dict[str, Any]) -> str:
        t = snap["throughput"]
        sd = snap["speculative_decoding"]
        pc = snap["prefix_cache"]
        sc = snap["scheduler"]
        cs = pc.get("engine_stats") or {}
        lines = [
            f"glimmer_uptime_seconds {snap['uptime_s']}",
            f"glimmer_requests_total {snap['requests']['total']}",
            f"glimmer_requests_errors_total {snap['requests']['errors']}",
            f"glimmer_requests_cancelled_total {snap['requests']['cancelled']}",
            f"glimmer_decode_tokens_per_second {t['live_decode_tok_s']}",
            f"glimmer_prefill_tokens_per_second {t['live_prefill_tok_s']}",
            f"glimmer_generated_tokens_total {t['gen_tokens_total']}",
            f"glimmer_prompt_tokens_total {t['prompt_tokens_total']}",
            f"glimmer_draft_accept_rate {sd['live_draft_accept_rate']}",
            f"glimmer_draft_accepted_total {sd['lifetime_draft_accepted']}",
            f"glimmer_draft_rejected_total {sd['lifetime_draft_rejected']}",
            f"glimmer_prefix_cache_hit_rate {pc['live_hit_rate']}",
            f"glimmer_kv_used_tokens {cs.get('used_tokens', 0)}",
            f"glimmer_kv_cached_tokens {cs.get('cached_tokens', 0)}",
            f"glimmer_kv_free_tokens {cs.get('free_tokens', 0)}",
            f"glimmer_kv_max_tokens {cs.get('max_tokens', 0)}",
            f"glimmer_kv_tier_cached_tokens {cs.get('tier_cached_tokens', 0)}",
            f"glimmer_scheduler_active_jobs {sc['active_jobs']}",
            f"glimmer_scheduler_queued_jobs {sc['queued_jobs']}",
            f"glimmer_scheduler_avg_queue_wait_ms {sc['avg_queue_wait_ms']}",
            f"glimmer_scheduler_tree16_slots_total {sc['total_tree16_slots']}",
            f"glimmer_scheduler_batched_slots_total {sc['total_batched_slots']}",
            f"glimmer_scheduler_packed_tree_slots_total {sc.get('total_packed_tree_slots', 0)}",
            f"glimmer_scheduler_prefetch_hits_total {sc.get('total_prefetch_hits', 0)}",
            f"glimmer_scheduler_prefetch_misses_total {sc.get('total_prefetch_misses', 0)}",
            f"glimmer_packed_tree_rows {int(sd.get('exl3_packed_tree_rows', '0') or 0)}",
        ]
        hkv = snap.get("host_kv_tier")
        if isinstance(hkv, dict):
            pool = hkv.get("pool") or {}
            res = hkv.get("residency") or {}
            cnt = hkv.get("counters") or {}
            pf = hkv.get("prefetcher") or {}
            pstate = (hkv.get("pressure") or {}).get("state", "bypass")
            pcode = {"normal": 0, "degraded": 1, "bypass": 2}.get(pstate, 2)
            lines.extend(
                [
                    f"glimmer_host_kv_used_bytes {pool.get('total_used_bytes', 0)}",
                    f"glimmer_host_kv_pinned_bytes {pool.get('pinned_used_bytes', 0)}",
                    f"glimmer_host_kv_pageable_bytes {pool.get('pageable_used_bytes', 0)}",
                    f"glimmer_host_kv_limit_bytes {pool.get('effective_total_bytes', 0)}",
                    f"glimmer_host_kv_sessions_parked {res.get('sessions_parked', 0)}",
                    f"glimmer_host_kv_pages_cached {res.get('pages_cached', 0)}",
                    f"glimmer_host_kv_dedup_hits_total {cnt.get('page_dedup_hits', 0)}",
                    f"glimmer_host_kv_evictions_total {cnt.get('page_evictions', 0)}",
                    f"glimmer_host_kv_prefetch_hits_total {pf.get('claim_hits', 0) + pf.get('claim_in_flight_hits', 0)}",
                    f"glimmer_host_kv_prefetch_misses_total {pf.get('claim_misses', 0)}",
                    f"glimmer_host_kv_pressure_state {pcode}",
                ]
            )
        for gpu in snap.get("vram_gpus", []):
            idx = gpu["device"]
            lines.append(f'glimmer_vram_allocated_bytes{{gpu="{idx}"}} {gpu["allocated_bytes"]}')
            lines.append(f'glimmer_vram_reserved_bytes{{gpu="{idx}"}} {gpu["reserved_bytes"]}')
            lines.append(f'glimmer_vram_free_bytes{{gpu="{idx}"}} {gpu["free_bytes"]}')
            lines.append(f'glimmer_vram_total_bytes{{gpu="{idx}"}} {gpu["total_bytes"]}')
        return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Engine Abstraction (Allows Real ExLlamaV3 Engine + Pure-CPU Test Engine)
# ---------------------------------------------------------------------------

class GenerationStream(Protocol):
    def __aiter__(self) -> AsyncIterator[dict[str, Any]]: ...
    async def cancel(self) -> None: ...


class InferenceBackend(Protocol):
    template_renderer: GlimmerTemplateRenderer
    model_aliases: list[str]
    loaded: bool

    async def startup(self) -> None: ...
    async def shutdown(self) -> None: ...
    def encode_prompt(self, prompt: str) -> tuple[Any, int]: ...
    def start_job(
        self,
        input_ids: Any,
        max_new_tokens: int,
        sampling: dict[str, Any],
        stop_strings: list[str],
        seed: Optional[int],
        cache_salt: Optional[str],
    ) -> GenerationStream: ...
    def get_cache_stats(self) -> dict[str, Any]: ...
    def get_vram_stats(self) -> list[dict[str, Any]]: ...
    def get_engine_info(self) -> dict[str, Any]: ...


# ---------------------------------------------------------------------------
# Native ExLlamaV3 Engine Backend
# ---------------------------------------------------------------------------

def _align_up_256(n: int) -> int:
    return ((max(256, int(n)) + 255) // 256) * 256


def _parse_cache_mode(mode: str) -> Optional[tuple[int, int]]:
    m = mode.strip().upper()
    if m in ("FP16", "BF16", "NONE"):
        return None
    if m == "Q4":
        return (4, 4)
    if m == "Q6":
        return (6, 6)
    if m == "Q8":
        return (8, 8)
    parts = [p.strip() for p in m.split(",")]
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        return (int(parts[0]), int(parts[1]))
    raise ValueError(f"Unsupported cache_mode {mode!r}; expected '4,4', '6,6', '8,8', or 'FP16'")


PACKED_TREE_ROW_CHOICES = (0, 15, 16, 30, 32, 48, 60, 64)


def resolve_load(cfg: ServerConfig):
    """Resolve this before importing torch; the generator must share the exact loader geometry."""
    if cfg.packed_tree_rows not in PACKED_TREE_ROW_CHOICES:
        raise ValueError(f"packed_tree_rows must be one of {PACKED_TREE_ROW_CHOICES}")
    if cfg.packed_tree_rows:
        os.environ["EXL3_PACKED_TREE_ROWS"] = str(cfg.packed_tree_rows)
    pool = _align_up_256(max(cfg.cache_size, cfg.max_seq_len))
    chunk = _align_up_256(cfg.chunk_size)
    mode = os.getenv("GLIMMER_DIRECT_LOADER", "1")
    if mode not in ("0", "1"):
        raise ValueError("GLIMMER_DIRECT_LOADER must be 0 or 1")
    direct = mode == "1" and cfg.draft_model_dir and not (cfg.gpu_split or cfg.draft_gpu_split)
    if not direct:
        return pool, chunk, None
    from direct_loader_glimmer3080 import configure_glimmer3080_env, direct_profile
    options = direct_profile(pool, chunk, cfg.max_concurrent, _parse_cache_mode(cfg.cache_mode))
    chunk = options["max_chunk_size"]
    os.environ["EXL3_DFLASH2_HOST_CB"] = "1"
    os.environ["EXL3_PREFILL_SUB_CHUNK"] = str(chunk)
    configure_glimmer3080_env(prefill_sub_chunk=chunk)
    return pool, chunk, options


class ExLlamaV3Backend:
    """Direct zero-bloat wrapper around ExLlamaV3 `Model` + `Cache` + `AsyncGenerator`."""

    def __init__(self, cfg: ServerConfig):
        self.cfg = cfg
        self.loaded = False
        self.model = None
        self.config = None
        self.tokenizer = None
        self.cache = None
        self.draft_model = None
        self.draft_config = None
        self.draft_cache = None
        self.generator = None
        self.eos_token_ids: list[int] = [200001, 200008]
        self.tree16_patched: bool = False
        self.packed_tree_patched: bool = False
        self.opt_tree_patched: bool = False
        self.direct_options = None
        self.host_kv_adapter: Optional[Any] = None

        model_path = pathlib.Path(cfg.model_dir)
        self.template_renderer = GlimmerTemplateRenderer.from_model_dir(
            model_path,
            default_reasoning_effort=cfg.default_reasoning_effort,
        )
        aliases = [cfg.model_alias]
        if model_path.name and model_path.name not in aliases:
            aliases.append(model_path.name)
        self.model_aliases = aliases

    async def startup(self) -> None:
        cache_size, chunk_size, self.direct_options = resolve_load(self.cfg)
        import inspect
        import torch
        from exllamav3 import (
            AsyncGenerator,
            Cache,
            CacheLayer_quant,
            Config,
            Model,
            Tokenizer,
        )
        from exllamav3.generator import generator as _gen_mod

        try:
            self.tree16_patched = "EXL3_DFLASH2_TREE" in inspect.getsource(
                _gen_mod.Generator.iterate_draftmodel_dflash_gen
            )
        except Exception:
            self.tree16_patched = False
        try:
            import importlib.util
            self.packed_tree_patched = importlib.util.find_spec("exllamav3.generator.packed_tree") is not None
            self.opt_tree_patched = importlib.util.find_spec("exllamav3.generator.glimmer_prior") is not None
        except Exception:
            self.packed_tree_patched = False
            self.opt_tree_patched = False
        t0 = time.perf_counter()

        model_path = pathlib.Path(self.cfg.model_dir).resolve()
        logger.info("Loading Muse-Glimmer-1.5 config & tokenizer from %s", model_path)
        self.config = Config.from_directory(str(model_path))
        self.model = Model.from_config(self.config)
        self.tokenizer = Tokenizer.from_config(self.config)

        # Resolve EOS tokens from generation_config.json + model config + tokenizer
        eos_ids: set[int] = set()
        gen_cfg_path = model_path / "generation_config.json"
        if gen_cfg_path.exists():
            gcfg = json.loads(gen_cfg_path.read_text(encoding="utf-8"))
            raw_eos = gcfg.get("eos_token_id")
            if isinstance(raw_eos, int):
                eos_ids.add(raw_eos)
            elif isinstance(raw_eos, list):
                eos_ids.update(int(x) for x in raw_eos)
        if getattr(self.config, "eos_token_id_list", None):
            eos_ids.update(int(x) for x in self.config.eos_token_id_list)
        if self.tokenizer.eos_token_id is not None:
            eos_ids.add(int(self.tokenizer.eos_token_id))
        # Ensure <|eot|> (200008) and <|end_of_text|> (200001) are included, and <|eom|> (200007) is NOT!
        eot_id = self.tokenizer.single_id("<|eot|>")
        if eot_id is not None:
            eos_ids.add(int(eot_id))
        eom_id = self.tokenizer.single_id("<|eom|>")
        if eom_id is not None:
            eos_ids.discard(int(eom_id))
        self.eos_token_ids = sorted(eos_ids)
        logger.info("Resolved EOS token IDs: %s (eom_id=%s excluded)", self.eos_token_ids, eom_id)

        # Optional DFlash-2 draft model
        draft_tokens = 0
        if self.cfg.draft_model_dir:
            draft_path = pathlib.Path(self.cfg.draft_model_dir).resolve()
            logger.info("Preparing DFlash-2 draft model from %s", draft_path)
            self.draft_config = Config.from_directory(str(draft_path))
            self.draft_model = Model.from_config(self.draft_config)
            default_draft_size = self.draft_model.caps.get("default_draft_size", 15)
            draft_tokens = self.cfg.draft_num_tokens or default_draft_size

        # Align cache & chunk dimensions to PAGE_SIZE=256
        shared_chunk_size = min(chunk_size, _align_up_256(self.cfg.shared_chunk_size))
        ckpt_int = _align_up_256(self.cfg.recurrent_checkpoint_interval)
        ckpt_pp = _align_up_256(self.cfg.recurrent_checkpoint_interval_pp)

        cache_kwargs = {
            "max_batch_size": self.cfg.max_concurrent,
            "max_history": draft_tokens,
            "recurrent_dtype": torch.half,
        }

        main_bits = _parse_cache_mode(self.cfg.cache_mode)
        if main_bits:
            self.cache = Cache(
                self.model,
                max_num_tokens=cache_size,
                layer_type=CacheLayer_quant,
                k_bits=main_bits[0],
                v_bits=main_bits[1],
                **cache_kwargs,
            )
        else:
            self.cache = Cache(self.model, max_num_tokens=cache_size, **cache_kwargs)

        if self.draft_model is not None:
            draft_bits = _parse_cache_mode(self.cfg.draft_cache_mode)
            if draft_bits:
                self.draft_cache = Cache(
                    self.draft_model,
                    max_num_tokens=cache_size,
                    layer_type=CacheLayer_quant,
                    k_bits=draft_bits[0],
                    v_bits=draft_bits[1],
                    **cache_kwargs,
                )
            else:
                self.draft_cache = Cache(self.draft_model, max_num_tokens=cache_size, **cache_kwargs)

        # Load weights (layer-split across GPUs, NEVER tensor-parallel so Tree-16 stays enabled!)
        reserve_gb = [mb / 1024.0 for mb in self.cfg.autosplit_reserve_mb]

        @torch.inference_mode()
        def _load_sync():
            if self.direct_options is not None:
                from direct_loader_glimmer3080 import load_glimmer_dual3080
                logger.info("Direct K=31; shared pool=%d, chunk=%d", cache_size, chunk_size)
                # Never autosplit on a partially initialized cache or closed safetensors collection.
                rep = load_glimmer_dual3080(self.model, self.draft_model, **self.direct_options)
                logger.info("Direct load complete: %s", rep)
            else:
                if self.draft_model is not None and not self.draft_model.caps.get("load_with_target"):
                    logger.info("Loading draft model weights...")
                    for _ in self.draft_model.load_gen(
                        reserve_per_device=None if (self.cfg.gpu_split or self.cfg.draft_gpu_split) else reserve_gb,
                        use_per_device=self.cfg.draft_gpu_split or None,
                    ):
                        pass

                logger.info("Loading target model weights (cache_size=%d, cache_mode=%s)...", cache_size, self.cfg.cache_mode)
                for _ in self.model.load_gen(
                    tensor_p=False,
                    reserve_per_device=None if self.cfg.gpu_split else reserve_gb,
                    use_per_device=self.cfg.gpu_split or None,
                    max_chunk_size=chunk_size,
                    max_batch_size=self.cfg.max_concurrent,
                    draft_model=self.draft_model,
                ):
                    pass

            if self.cfg.warmup:
                logger.info("Running ExLlamaV3 kernel warmup passes...")
                failures = self.model.warmup(
                    cache=self.cache,
                    max_chunk_size=chunk_size,
                    max_batch_size=self.cfg.max_concurrent,
                    max_q_len=max(8, draft_tokens + 1),
                )
                if failures:
                    logger.warning("Warmup reported %d skipped pass(es): %s", len(failures), failures)

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, _load_sync)

        eff_cpu_mb = self.cfg.cpu_cache_mb
        eff_rec_mb = self.cfg.recurrent_cache_mb
        if self.cfg.host_kv_gib > 0:
            from host_kv_tier import ExLlamaV3HostTierAdapter, HostKVTierConfig, resolve_unified_host_budgets

            eff_cpu_mb, eff_rec_mb = resolve_unified_host_budgets(
                self.cfg.host_kv_gib,
                self.cfg.cpu_cache_mb,
                self.cfg.recurrent_cache_mb,
            )

        self.generator = AsyncGenerator(
            model=self.model,
            cache=self.cache,
            draft_model=self.draft_model,
            draft_cache=self.draft_cache,
            tokenizer=self.tokenizer,
            max_batch_size=self.cfg.max_concurrent,
            max_chunk_size=chunk_size,
            shared_chunk_size=shared_chunk_size,
            prefill_cooldown=self.cfg.prefill_cooldown,
            num_draft_tokens=self.cfg.draft_num_tokens,
            dynamic_draft_tokens=self.cfg.dynamic_draft_tokens,
            recurrent_checkpoint_interval=ckpt_int,
            recurrent_checkpoint_interval_pp=ckpt_pp,
            recurrent_cache_size=eff_rec_mb * 1024 * 1024,
            cpu_cache_size=eff_cpu_mb * 1024 * 1024,
        )
        if self.cfg.host_kv_gib > 0:
            pinned_gib = min(float(self.cfg.host_kv_pinned_gib), MAX_SAFE_HOST_KV_PINNED_GIB)
            if pinned_gib < float(self.cfg.host_kv_pinned_gib):
                logger.warning(
                    "Clamping host_kv_pinned_gib from %.2f GiB to safe cap %.2f GiB",
                    self.cfg.host_kv_pinned_gib,
                    pinned_gib,
                )
            ht_cfg = HostKVTierConfig.from_env(
                default_total_gib=self.cfg.host_kv_gib,
                total_gib=self.cfg.host_kv_gib,
                pinned_hot_gib=pinned_gib,
                os_free_headroom_gib=self.cfg.host_kv_headroom_gib,
                max_slots=self.cfg.max_concurrent,
                prefetch_depth=self.cfg.host_kv_prefetch_depth,
            )
            self.host_kv_adapter = ExLlamaV3HostTierAdapter(ht_cfg)
            self.host_kv_adapter.attach_generator(self.generator)
        self.loaded = True
        logger.info(
            "ExLlamaV3 ready in %.2fs | cache=%d (%s) | draft=%s | tree16_patched=%s | opt_tree_patched=%s | scheduler=%s",
            time.perf_counter() - t0,
            cache_size,
            self.cfg.cache_mode,
            bool(self.draft_model),
            self.tree16_patched,
            self.opt_tree_patched,
            self.cfg.scheduler_mode,
        )

    def attach_distill_replay_hook(self, replay_logger: Any) -> None:
        """Attach non-blocking verify-round hook if generator supports per-round callbacks."""
        if self.generator is None or replay_logger is None:
            return
        gen = getattr(self.generator, "generator", None)
        if gen is not None:
            setattr(gen, "_distill_round_hook", replay_logger.try_enqueue_round)

    async def shutdown(self) -> None:
        self.loaded = False
        if self.host_kv_adapter is not None:
            try:
                self.host_kv_adapter.close()
            finally:
                self.host_kv_adapter = None
        if self.generator is not None:
            await self.generator.close()
            self.generator = None
        if self.model is not None:
            self.model.unload()
            self.model = None
        if self.draft_model is not None:
            self.draft_model.unload()
            self.draft_model = None

    def encode_prompt(self, prompt: str) -> tuple[Any, int]:
        ids = self.template_renderer.encode_cached(prompt, self.tokenizer.encode, add_bos=False)
        return ids, int(ids.shape[-1])

    def _build_sampler(self, sampling: dict[str, Any]):
        from exllamav3.generator.sampler import ComboSampler, GreedySampler

        temp = float(sampling.get("temperature", self.cfg.default_temperature))
        top_p = float(sampling.get("top_p", self.cfg.default_top_p))
        top_k = int(sampling.get("top_k", self.cfg.default_top_k))
        min_p = float(sampling.get("min_p", self.cfg.default_min_p))
        rep_p = float(sampling.get("repetition_penalty", 1.0))
        pres_p = float(sampling.get("presence_penalty", 0.0))
        freq_p = float(sampling.get("frequency_penalty", 0.0))

        # Pure greedy fast-path
        if (temp <= 0.0 or top_k == 1) and rep_p == 1.0 and pres_p == 0.0 and freq_p == 0.0:
            return GreedySampler()

        # ComboSampler collapses neutral penalty steps to SS_NoOp so reqs_past_ids=False
        # and ExLlamaV3 runs the single fused CUDA sampling kernel!
        return ComboSampler(
            temperature=max(0.0, temp),
            min_p=max(0.0, min_p),
            top_k=max(0, top_k),
            top_p=min(1.0, max(0.0, top_p)),
            rep_p=rep_p,
            pres_p=pres_p,
            freq_p=freq_p,
        )

    def start_job(
        self,
        input_ids: Any,
        max_new_tokens: int,
        sampling: dict[str, Any],
        stop_strings: list[str],
        seed: Optional[int],
        cache_salt: Optional[str],
    ) -> GenerationStream:
        from exllamav3 import AsyncJob

        sampler = self._build_sampler(sampling)
        stop_conditions: list[Any] = list(self.eos_token_ids)
        for s in stop_strings:
            if s and s not in stop_conditions:
                stop_conditions.append(s)

        max_rq = self.cfg.max_rq_tokens if (self.cfg.max_rq_tokens and max_new_tokens > self.cfg.max_rq_tokens) else None

        extra: dict[str, Any] = {}
        if _opt_tree_enabled():
            try:
                from glimmer_parser import extract_tool_param_schemas
                from exllamav3.generator.glimmer_prior import for_job
            except ImportError as exc:
                logger.warning(
                    "EXL3_OPT_TREE enabled but exllamav3.generator.glimmer_prior unavailable (%s); continuing without schema prior",
                    exc,
                )
            else:
                tools = sampling.get("_tree_tools")
                extra["opt_tree_policy"] = for_job(
                    self.tokenizer,
                    input_ids,
                    tools,
                    extract_tool_param_schemas(tools),
                    sampling.get("_tree_prefer"),
                    recycle=os.environ.get("EXL3_TREE_RECYCLE", "1") != "0",
                    enable_grammar=os.environ.get("EXL3_OPT_GRAMMAR", "1") != "0",
                    enable_calib=os.environ.get("EXL3_OPT_CALIB", "1") != "0",
                )

        return AsyncJob(
            self.generator,
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            sampler=sampler,
            seed=seed,
            stop_conditions=stop_conditions,
            decode_special_tokens=True,  # REQUIRED so GlimmerStreamParser sees <|message|>, <|eom|>, <|start|>!
            max_rq_tokens=max_rq,
            stop_on_loop=self.cfg.stop_on_loop,
            cache_salt=cache_salt,
            **extra,
        )

    def get_cache_stats(self) -> dict[str, Any]:
        if self.generator is None:
            return {}
        return self.generator.generator.get_cache_stats()

    async def run_on_gpu_thread(self, fn: Any) -> Any:
        """Run fn on the thread that owns the generator (CUDA calls and generator reads from request handlers)."""
        gen = self.generator
        if gen is None or not hasattr(gen, "call"):
            return fn()
        return await gen.call(fn)

    def get_vram_stats(self) -> list[dict[str, Any]]:
        try:
            import torch
            if not torch.cuda.is_available():
                return []
            out = []
            for idx in range(torch.cuda.device_count()):
                free_b, total_b = torch.cuda.mem_get_info(idx)
                alloc_b = torch.cuda.memory_allocated(idx)
                res_b = torch.cuda.memory_reserved(idx)
                out.append(
                    {
                        "device": idx,
                        "name": torch.cuda.get_device_name(idx),
                        "allocated_bytes": int(alloc_b),
                        "reserved_bytes": int(res_b),
                        "free_bytes": int(free_b),
                        "total_bytes": int(total_b),
                        "used_gb": round((total_b - free_b) / (1024**3), 2),
                        "allocated_gb": round(alloc_b / (1024**3), 2),
                        "free_gb": round(free_b / (1024**3), 2),
                        "total_gb": round(total_b / (1024**3), 2),
                    }
                )
            return out
        except Exception:
            return []

    def get_engine_info(self) -> dict[str, Any]:
        return {
            "backend": "exllamav3-native",
            "model_dir": str(self.cfg.model_dir),
            "draft_model_dir": str(self.cfg.draft_model_dir) if self.cfg.draft_model_dir else None,
            "model_aliases": self.model_aliases,
            "max_seq_len": self.cfg.max_seq_len,
            "cache_size": self.cfg.cache_size,
            "direct_loader": self.direct_options,
            "cache_mode": self.cfg.cache_mode,
            "default_reasoning_effort": self.cfg.default_reasoning_effort,
            "tree16_patched": self.tree16_patched,
            "opt_tree_patched": self.opt_tree_patched,
            "packed_tree_patched": self.packed_tree_patched,
            "packed_tree_rows": int(os.environ.get("EXL3_PACKED_TREE_ROWS", "0") or 0),
            "host_kv_gib": self.cfg.host_kv_gib,
            "host_kv_pinned_gib": min(self.cfg.host_kv_pinned_gib, MAX_SAFE_HOST_KV_PINNED_GIB) if self.cfg.host_kv_gib > 0 else 0.0,
            "host_kv_enabled": self.host_kv_adapter is not None,
            "token_bank_path": os.environ.get("EXL3_TOKEN_BANK_PATH", "").strip() or None,
            "token_bank_enabled": _token_bank_enabled(),
            "distill_replay_enabled": bool((self.cfg.distill_log_dir or os.environ.get("GLIMMER_DISTILL_LOG_DIR") or "").strip()),
            "dynamic_draft_tokens": self.cfg.dynamic_draft_tokens,
            "recurrent_checkpoint_interval_pp": self.cfg.recurrent_checkpoint_interval_pp,
            "json_encoder": "orjson" if _orjson is not None else "stdlib",
        }


# ---------------------------------------------------------------------------
# OpenAI Response / SSE Helpers
# ---------------------------------------------------------------------------

def _map_finish_reason(eos_reason: Optional[str], has_tool_calls: bool) -> str:
    if eos_reason == "max_new_tokens":
        return "length"
    if eos_reason == "loop_detected":
        return "repetition"
    if has_tool_calls:
        return "tool_calls"
    return "stop"


def _build_usage_and_timings(
    prompt_tokens: int,
    cached_tokens: int,
    gen_tokens: int,
    reasoning_tokens: int,
    prefill_s: float,
    gen_s: float,
    draft_accept: int,
    draft_reject: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    cached_n = min(prompt_tokens, max(0, int(round(cached_tokens))))
    uncached_n = max(0, prompt_tokens - cached_n)
    usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": gen_tokens,
        "total_tokens": prompt_tokens + gen_tokens,
        "prompt_tokens_details": {
            "cached_tokens": cached_n,
        },
        "completion_tokens_details": {
            "reasoning_tokens": reasoning_tokens,
            "accepted_prediction_tokens": draft_accept,
            "rejected_prediction_tokens": draft_reject,
        },
    }
    prefill_ms = prefill_s * 1000.0
    gen_ms = gen_s * 1000.0
    timings: dict[str, Any] = {
        "cache_n": cached_n,
        "prompt_n": uncached_n,
        "prompt_ms": round(prefill_ms, 2),
        "prompt_per_token_ms": round(prefill_ms / uncached_n, 4) if uncached_n > 0 else 0.0,
        "prompt_per_second": round(uncached_n / prefill_s, 2) if prefill_s > 0 else 0.0,
        "predicted_n": gen_tokens,
        "predicted_ms": round(gen_ms, 2),
        "predicted_per_token_ms": round(gen_ms / gen_tokens, 4) if gen_tokens > 0 else 0.0,
        "predicted_per_second": round(gen_tokens / gen_s, 2) if gen_s > 0 else 0.0,
    }
    if draft_accept + draft_reject > 0:
        timings["draft_n"] = draft_accept + draft_reject
        timings["draft_n_accepted"] = draft_accept
    return usage, timings


def _sse_frame(payload: dict[str, Any]) -> bytes:
    return b"data: " + _json_dumps_bytes(payload) + b"\n\n"


def _iter_result_batches(job: Any) -> AsyncIterator[list[dict[str, Any]]]:
    """Every result available at once (one generator round) as one list; one-result lists for plain streams."""
    batches = getattr(job, "iter_batches", None)
    if batches is not None:
        return batches()
    return _single_result_batches(job)


async def _single_result_batches(job: Any) -> AsyncIterator[list[dict[str, Any]]]:
    async for result in job:
        yield [result]


def _collect_batch(batch: list[dict[str, Any]]) -> tuple[str, int, int, Optional[dict[str, Any]]]:
    """Fold a batch of generator results: (joined text, token count, tokens that carried text, EOS result or None).
    Prefill results are skipped; the batch ends at the EOS result."""
    texts: list[str] = []
    n_toks = 0
    n_text_toks = 0
    final: Optional[dict[str, Any]] = None
    for result in batch:
        if result.get("stage") == "prefill":
            continue
        tok = result.get("token_ids")
        if hasattr(tok, "numel"):
            n = int(tok.numel())
        elif isinstance(tok, (list, tuple)):
            n = len(tok)
        else:
            n = 0
        n_toks += n
        text = result.get("text")
        if text:
            texts.append(text)
            n_text_toks += n
        if result.get("eos"):
            final = result
            break
    return "".join(texts), n_toks, n_text_toks, final


def _extract_stop_strings(raw_stop: Any) -> list[str]:
    if isinstance(raw_stop, str):
        return [raw_stop] if raw_stop else []
    if isinstance(raw_stop, list):
        return [str(s) for s in raw_stop if isinstance(s, str) and s]
    return []


def _resolve_max_tokens(body: dict[str, Any], prompt_tokens: int, cfg: ServerConfig) -> int:
    # Support both OpenAI `max_completion_tokens` and legacy `max_tokens` (OMP sends `max_tokens`).
    raw = body.get("max_completion_tokens")
    if raw is None:
        raw = body.get("max_tokens")
    room = max(0, cfg.max_seq_len - prompt_tokens - 1)
    if room <= 0:
        return 0
    if raw is None:
        return min(cfg.default_max_tokens, room)
    req_max = int(raw)
    if req_max <= 0:
        return min(cfg.default_max_tokens, room)
    return min(req_max, room)


def _extract_sampling_params(body: dict[str, Any], cfg: ServerConfig) -> dict[str, Any]:
    out = {
        "temperature": cfg.default_temperature,
        "top_p": cfg.default_top_p,
        "top_k": cfg.default_top_k,
        "min_p": cfg.default_min_p,
        "repetition_penalty": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
    }
    for key in out:
        if body.get(key) is not None:
            out[key] = body[key]
    return out


# ---------------------------------------------------------------------------
# Starlette ASGI Application Factory
# ---------------------------------------------------------------------------

def create_app(
    cfg: ServerConfig,
    backend: Optional[InferenceBackend] = None,
) -> Starlette:
    engine: InferenceBackend = backend if backend is not None else ExLlamaV3Backend(cfg)
    scheduler = PrefixAwareScheduler(
        mode=cfg.scheduler_mode,
        max_concurrent=cfg.max_concurrent,
        batch_promote_wait_ms=cfg.batch_promote_wait_ms,
        batch_promote_depth=cfg.batch_promote_depth,
        starve_after_s=cfg.starve_after_s,
    )
    metrics = MetricsCollector()
    replay_logger: Any = None
    _distill_dir = (cfg.distill_log_dir or os.environ.get("GLIMMER_DISTILL_LOG_DIR") or "").strip()
    if _distill_dir:
        try:
            from distill_replay_logger import DistillReplayLogger, ReplayLoggerConfig

            _rcfg = ReplayLoggerConfig.from_env()
            if _rcfg is None:
                _rcfg = ReplayLoggerConfig(log_dir=pathlib.Path(_distill_dir))
            elif cfg.distill_log_dir and cfg.distill_log_dir.strip():
                _rcfg = _dc_replace(_rcfg, log_dir=pathlib.Path(cfg.distill_log_dir.strip()))
            replay_logger = DistillReplayLogger(_rcfg)
            logger.info("Opt-in distillation replay logger ENABLED -> %s", _rcfg.log_dir)
        except Exception as _exc:
            logger.warning("Failed to initialize opt-in distillation replay logger (%s); continuing OFF", _exc)
            replay_logger = None

    def _get_host_kv_adapter() -> Optional[Any]:
        return getattr(engine, "host_kv_adapter", None)

    initial_adapter = _get_host_kv_adapter()
    if initial_adapter is not None:
        scheduler.set_prefetch_hook(initial_adapter.prefetcher)

    async def _engine_stats(fn: Any) -> Any:
        runner = getattr(engine, "run_on_gpu_thread", None)
        return await runner(fn) if runner is not None else fn()

    async def health(request: Request) -> Response:
        sched = scheduler.snapshot()
        vram = await _engine_stats(engine.get_vram_stats)
        adapter = _get_host_kv_adapter()
        status_code = 200 if engine.loaded else 503
        return JSONResponse(
            {
                "status": "ok" if engine.loaded else "loading",
                "model": cfg.model_alias,
                "loaded": engine.loaded,
                "active_jobs": sched["active_jobs"],
                "queued_jobs": sched["queued_jobs"],
                "scheduler_mode": cfg.scheduler_mode,
                "packed_tree_rows": int(os.environ.get("EXL3_PACKED_TREE_ROWS", "0") or 0),
                "opt_tree_enabled": _opt_tree_enabled(),
                "token_bank_enabled": _token_bank_enabled(),
                "distill_replay_enabled": replay_logger is not None,
                "host_kv_tier_enabled": adapter is not None,
                "host_kv_pressure": adapter.manager.monitor.state.value if adapter is not None else "disabled",
                "default_reasoning_effort": cfg.default_reasoning_effort,
                "vram_gb": [g["used_gb"] for g in vram],
            },
            status_code=status_code,
        )

    async def list_models(request: Request) -> Response:
        created = int(metrics.started_at)
        data = [
            {
                "id": alias,
                "object": "model",
                "created": created,
                "owned_by": "local-exllamav3",
                "context_window": cfg.max_seq_len,
                "max_model_len": cfg.max_seq_len,
            }
            for alias in engine.model_aliases
        ]
        return JSONResponse({"object": "list", "data": data})

    async def metrics_endpoint(request: Request) -> Response:
        adapter = _get_host_kv_adapter()
        snap = metrics.snapshot(
            scheduler_snap=scheduler.snapshot(),
            cache_stats=await _engine_stats(engine.get_cache_stats),
            vram_gpus=await _engine_stats(engine.get_vram_stats),
            extra=engine.get_engine_info(),
            host_kv_stats=adapter.snapshot() if adapter is not None else None,
        )
        snap["distill_replay"] = (
            replay_logger.snapshot() if replay_logger is not None else {"enabled": False}
        )
        fmt = (request.query_params.get("format") or "").lower()
        if fmt in ("prom", "prometheus", "text"):
            return PlainTextResponse(metrics.to_prometheus(snap), media_type="text/plain; version=0.0.4")
        return Response(_json_dumps_bytes(snap), media_type="application/json")

    async def chat_completions(request: Request) -> Response:
        if not engine.loaded:
            return JSONResponse(
                {"error": {"message": "Model is still loading.", "type": "service_unavailable", "code": 503}},
                status_code=503,
            )

        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("Request body must be a JSON object.")
        except Exception as exc:
            return JSONResponse(
                {"error": {"message": f"Invalid JSON body: {exc}", "type": "invalid_request_error", "code": 400}},
                status_code=400,
            )

        # Render prompt via exact Muse-Glimmer-1.5 Jinja template
        try:
            prompt, render_meta = engine.template_renderer.render_request(body)
        except Exception as exc:
            return JSONResponse(
                {"error": {"message": f"Template error: {exc}", "type": "invalid_request_error", "code": 400}},
                status_code=400,
            )

        # Encode prompt (cached LRU) & check context length BEFORE committing HTTP 200 SSE
        try:
            input_ids, prompt_tokens = engine.encode_prompt(prompt)
        except Exception as exc:
            return JSONResponse(
                {"error": {"message": f"Tokenization error: {exc}", "type": "invalid_request_error", "code": 400}},
                status_code=400,
            )

        max_new_tokens = _resolve_max_tokens(body, prompt_tokens, cfg)
        if max_new_tokens <= 0:
            return JSONResponse(
                {
                    "error": {
                        "message": f"Prompt length ({prompt_tokens}) exceeds max_seq_len ({cfg.max_seq_len}).",
                        "type": "invalid_request_error",
                        "code": "context_length_exceeded",
                    }
                },
                status_code=400,
            )

        stream_flag = bool(body.get("stream", False))
        stream_opts = body.get("stream_options") or {}
        include_usage = bool(stream_opts.get("include_usage", False)) if isinstance(stream_opts, dict) else False
        response_model = str(body.get("model") or cfg.model_alias)
        request_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        sampling = _extract_sampling_params(body, cfg)
        stop_strings = _extract_stop_strings(body.get("stop"))
        seed = int(body["seed"]) if body.get("seed") is not None else None
        cache_salt = body.get("cache_salt")
        tools = body.get("tools") if body.get("tool_choice") != "none" else None
        if _opt_tree_enabled():
            sampling["_tree_tools"] = tools
            sampling["_tree_prefer"] = render_meta.get("forced_tool_name")
        prefix_hash = compute_prefix_hash(prompt)
        session_key = (
            body.get("session_id")
            or request.headers.get("x-session-id")
            or (f"{cache_salt}:{prefix_hash}" if cache_salt else None)
        )

        # If continuing a final assistant message, initialize parser mode cleanly
        start_mode = GlimmerStreamParser._MODE_HEADER
        if render_meta.get("continue_final_message"):
            last_msg = body["messages"][-1]
            if last_msg.get("role") == "assistant":
                if last_msg.get("reasoning_content") and not last_msg.get("content"):
                    start_mode = GlimmerStreamParser._MODE_REASONING
                else:
                    start_mode = GlimmerStreamParser._MODE_CONTENT

        if stream_flag:
            async def sse_generator() -> AsyncIterator[bytes]:
                parser = GlimmerStreamParser(tools=tools, start_mode=start_mode)
                sent_role = False
                job: Optional[GenerationStream] = None
                gen_tokens = 0
                reasoning_tokens = 0
                cached_tokens = 0
                prefill_s = 0.0
                gen_s = 0.0
                draft_accept = 0
                draft_reject = 0
                eos_reason: Optional[str] = None
                t_start = time.perf_counter()

                # Every delta chunk shares this envelope; serialize it once per request
                chunk_head = (
                    b"data: "
                    + _json_dumps_bytes(
                        {
                            "id": request_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": response_model,
                        }
                    )[:-1]
                    + b',"choices":[{"index":0,"delta":'
                )
                chunk_tail = b',"finish_reason":null}]}\n\n'

                def _make_delta_frames(events: list[tuple[str, Any]]) -> bytes:
                    """One SSE frame per parser event (the parser already merges same-kind runs), joined into a
                    single body so a whole generator round goes out in one ASGI send."""
                    nonlocal sent_role
                    parts: list[bytes] = []
                    for kind, payload in events:
                        if kind == EVENT_REASONING:
                            delta: dict[str, Any] = {"reasoning_content": payload}
                        elif kind == EVENT_CONTENT:
                            delta = {"content": payload}
                        elif kind == EVENT_TOOL_DELTA:
                            delta = {"tool_calls": payload}
                        else:
                            continue
                        if not sent_role:
                            delta = {"role": "assistant", **delta}
                            sent_role = True
                        parts.append(chunk_head)
                        parts.append(_json_dumps_bytes(delta))
                        parts.append(chunk_tail)
                    return b"".join(parts)

                try:
                    async with scheduler.acquire(
                        request_id=request_id,
                        prefix_hash=prefix_hash,
                        prompt_tokens=prompt_tokens,
                        max_tokens=max_new_tokens,
                        session_key=session_key,
                    ) as admit_meta:
                        if await request.is_disconnected():
                            metrics.record_cancel()
                            return

                        job = engine.start_job(
                            input_ids=input_ids,
                            max_new_tokens=max_new_tokens,
                            sampling=sampling,
                            stop_strings=stop_strings,
                            seed=seed,
                            cache_salt=cache_salt,
                        )

                        next_disconnect_check = 0.0
                        async for batch in _iter_result_batches(job):
                            now = time.perf_counter()
                            if now >= next_disconnect_check:
                                next_disconnect_check = now + _DISCONNECT_CHECK_S
                                if await request.is_disconnected():
                                    await job.cancel()
                                    metrics.record_cancel()
                                    return

                            text, n_toks, n_text_toks, final = _collect_batch(batch)
                            gen_tokens += n_toks
                            if text:
                                was_reasoning = parser.in_reasoning
                                events = parser.feed(text)
                                if was_reasoning or parser.in_reasoning:
                                    reasoning_tokens += n_text_toks
                                if events:
                                    body = _make_delta_frames(events)
                                    if body:
                                        yield body

                            if final is not None:
                                eos_reason = final.get("eos_reason")
                                cached_tokens = int(round(final.get("cached_tokens") or 0))
                                gen_tokens = int(final.get("new_tokens") or gen_tokens)
                                prefill_s = float(final.get("time_prefill") or 0.0)
                                gen_s = float(final.get("time_generate") or max(1e-6, time.perf_counter() - t_start))
                                draft_accept = int(final.get("accepted_draft_tokens") or 0)
                                draft_reject = int(final.get("rejected_draft_tokens") or 0)
                                break

                        # Flush remaining parser state before finish_reason
                        tail = _make_delta_frames(parser.finish())
                        if tail:
                            yield tail

                        finish_reason = _map_finish_reason(eos_reason, parser.has_tool_calls)
                        finish_choice: dict[str, Any] = {
                            "index": 0,
                            "delta": {},
                            "finish_reason": finish_reason,
                        }
                        if finish_reason == "repetition":
                            finish_choice["stop_reason"] = "repetition_detected"

                        yield _sse_frame(
                            {
                                "id": request_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": response_model,
                                "choices": [finish_choice],
                            }
                        )

                        usage, timings = _build_usage_and_timings(
                            prompt_tokens=prompt_tokens,
                            cached_tokens=cached_tokens,
                            gen_tokens=gen_tokens,
                            reasoning_tokens=reasoning_tokens,
                            prefill_s=prefill_s,
                            gen_s=gen_s,
                            draft_accept=draft_accept,
                            draft_reject=draft_reject,
                        )
                        if include_usage:
                            yield _sse_frame(
                                {
                                    "id": request_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": response_model,
                                    "choices": [],
                                    "usage": usage,
                                    "timings": timings,
                                }
                            )

                        yield b"data: [DONE]\n\n"

                        metrics.record(
                            RequestMetric(
                                ts=time.time(),
                                prompt_tokens=prompt_tokens,
                                cached_tokens=cached_tokens,
                                gen_tokens=gen_tokens,
                                prefill_s=prefill_s,
                                gen_s=gen_s,
                                queue_wait_ms=float(admit_meta["queue_wait_ms"]),
                                draft_accept=draft_accept,
                                draft_reject=draft_reject,
                                admitted_bsz=int(admit_meta["admitted_batch_size"]),
                                finish_reason=finish_reason,
                            )
                        )
                        if replay_logger is not None:
                            replay_logger.record_request_episode(
                                prefix_hash=prefix_hash,
                                prompt_tokens=prompt_tokens,
                                gen_tokens=gen_tokens,
                                draft_accept=draft_accept,
                                draft_reject=draft_reject,
                                temperature=float(sampling.get("temperature", cfg.default_temperature)),
                            )
                except asyncio.CancelledError:
                    metrics.record_cancel()
                    if job is not None:
                        await job.cancel()
                    raise
                except Exception as exc:
                    metrics.record_error()
                    logger.exception("Error during streaming completion %s", request_id)
                    if job is not None:
                        try:
                            await job.cancel()
                        except Exception:
                            pass
                    yield _sse_frame(
                        {
                            "error": {
                                "message": str(exc),
                                "type": "server_error",
                                "code": 500,
                            }
                        }
                    )
                    yield b"data: [DONE]\n\n"

            return StreamingResponse(
                sse_generator(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

        # Non-streaming path (`stream: false`)
        parser = GlimmerStreamParser(tools=tools, start_mode=start_mode)
        job: Optional[GenerationStream] = None
        gen_tokens = 0
        reasoning_tokens = 0
        cached_tokens = 0
        prefill_s = 0.0
        gen_s = 0.0
        draft_accept = 0
        draft_reject = 0
        eos_reason: Optional[str] = None
        t_start = time.perf_counter()

        try:
            async with scheduler.acquire(
                request_id=request_id,
                prefix_hash=prefix_hash,
                prompt_tokens=prompt_tokens,
                max_tokens=max_new_tokens,
                session_key=session_key,
            ) as admit_meta:
                job = engine.start_job(
                    input_ids=input_ids,
                    max_new_tokens=max_new_tokens,
                    sampling=sampling,
                    stop_strings=stop_strings,
                    seed=seed,
                    cache_salt=cache_salt,
                )
                next_disconnect_check = 0.0
                async for batch in _iter_result_batches(job):
                    now = time.perf_counter()
                    if now >= next_disconnect_check:
                        next_disconnect_check = now + _DISCONNECT_CHECK_S
                        if await request.is_disconnected():
                            await job.cancel()
                            metrics.record_cancel()
                            return Response(status_code=499)

                    text, n_toks, n_text_toks, final = _collect_batch(batch)
                    gen_tokens += n_toks
                    if text:
                        was_reasoning = parser.in_reasoning
                        parser.feed(text)
                        if was_reasoning or parser.in_reasoning:
                            reasoning_tokens += n_text_toks

                    if final is not None:
                        eos_reason = final.get("eos_reason")
                        cached_tokens = int(round(final.get("cached_tokens") or 0))
                        gen_tokens = int(final.get("new_tokens") or gen_tokens)
                        prefill_s = float(final.get("time_prefill") or 0.0)
                        gen_s = float(final.get("time_generate") or max(1e-6, time.perf_counter() - t_start))
                        draft_accept = int(final.get("accepted_draft_tokens") or 0)
                        draft_reject = int(final.get("rejected_draft_tokens") or 0)
                        break

                parser.finish()
                finish_reason = _map_finish_reason(eos_reason, parser.has_tool_calls)
                usage, timings = _build_usage_and_timings(
                    prompt_tokens=prompt_tokens,
                    cached_tokens=cached_tokens,
                    gen_tokens=gen_tokens,
                    reasoning_tokens=reasoning_tokens,
                    prefill_s=prefill_s,
                    gen_s=gen_s,
                    draft_accept=draft_accept,
                    draft_reject=draft_reject,
                )

                message: dict[str, Any] = {
                    "role": "assistant",
                    "content": parser.full_content() or None,
                }
                reasoning_str = parser.full_reasoning()
                if reasoning_str:
                    message["reasoning_content"] = reasoning_str
                if parser.completed_tool_calls:
                    message["tool_calls"] = [tc.to_openai_dict() for tc in parser.completed_tool_calls]

                choice_obj: dict[str, Any] = {
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason,
                }
                if finish_reason == "repetition":
                    choice_obj["stop_reason"] = "repetition_detected"

                payload = {
                    "id": request_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": response_model,
                    "choices": [choice_obj],
                    "usage": usage,
                    "timings": timings,
                }

                metrics.record(
                    RequestMetric(
                        ts=time.time(),
                        prompt_tokens=prompt_tokens,
                        cached_tokens=cached_tokens,
                        gen_tokens=gen_tokens,
                        prefill_s=prefill_s,
                        gen_s=gen_s,
                        queue_wait_ms=float(admit_meta["queue_wait_ms"]),
                        draft_accept=draft_accept,
                        draft_reject=draft_reject,
                        admitted_bsz=int(admit_meta["admitted_batch_size"]),
                        finish_reason=finish_reason,
                    )
                )
                if replay_logger is not None:
                    replay_logger.record_request_episode(
                        prefix_hash=prefix_hash,
                        prompt_tokens=prompt_tokens,
                        gen_tokens=gen_tokens,
                        draft_accept=draft_accept,
                        draft_reject=draft_reject,
                        temperature=float(sampling.get("temperature", cfg.default_temperature)),
                    )
                return Response(_json_dumps_bytes(payload), media_type="application/json")

        except asyncio.CancelledError:
            metrics.record_cancel()
            if job is not None:
                await job.cancel()
            raise
        except Exception as exc:
            metrics.record_error()
            logger.exception("Error during non-streaming completion %s", request_id)
            if job is not None:
                try:
                    await job.cancel()
                except Exception:
                    pass
            return JSONResponse(
                {"error": {"message": str(exc), "type": "server_error", "code": 500}},
                status_code=500,
            )

    @asynccontextmanager
    async def lifespan(_app: Starlette):
        await engine.startup()
        adapter = _get_host_kv_adapter()
        if adapter is not None:
            scheduler.set_prefetch_hook(adapter.prefetcher)
            _app.state.host_kv_adapter = adapter
        if replay_logger is not None and hasattr(engine, "attach_distill_replay_hook"):
            engine.attach_distill_replay_hook(replay_logger)
        try:
            yield
        finally:
            scheduler.set_prefetch_hook(None)
            if replay_logger is not None:
                try:
                    replay_logger.close()
                except Exception:
                    logger.exception("Error closing distillation replay logger")
            await engine.shutdown()

    app = Starlette(
        routes=[
            Route("/health", health, methods=["GET"]),
            Route("/v1/models", list_models, methods=["GET"]),
            Route("/v1/chat/completions", chat_completions, methods=["POST"]),
            Route("/metrics", metrics_endpoint, methods=["GET"]),
        ],
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.engine = engine
    app.state.scheduler = scheduler
    app.state.metrics = metrics
    app.state.host_kv_adapter = initial_adapter
    app.state.replay_logger = replay_logger
    return app


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def _parse_float_list(raw: Optional[str]) -> Optional[list[float]]:
    if not raw:
        return None
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_int_list(raw: Optional[str], default: list[int]) -> list[int]:
    if not raw:
        return default
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    return vals or default


def parse_args(argv: Optional[list[str]] = None) -> ServerConfig:
    p = argparse.ArgumentParser(
        description="glimmer_fast_server.py — Ultra-Lean Native ExLlamaV3 OpenAI Server for Muse-Glimmer-1.5"
    )
    p.add_argument("--model-dir", default=os.environ.get("GLIMMER_MODEL_DIR", ""), required=not os.environ.get("GLIMMER_MODEL_DIR"))
    p.add_argument("--draft-model-dir", default=os.environ.get("GLIMMER_DRAFT_MODEL_DIR"))
    p.add_argument("--model-alias", default=os.environ.get("GLIMMER_MODEL_ALIAS", "local-glimmer-1.5"))
    p.add_argument("--host", default=os.environ.get("GLIMMER_HOST", "0.0.0.0"))
    p.add_argument("--port", type=int, default=int(os.environ.get("GLIMMER_PORT", "18085")))

    p.add_argument("--max-seq-len", type=int, default=int(os.environ.get("GLIMMER_MAX_SEQ_LEN", "65536")))
    p.add_argument("--cache-size", type=int, default=int(os.environ.get("GLIMMER_CACHE_SIZE", "131072")))
    p.add_argument("--cache-mode", default=os.environ.get("GLIMMER_CACHE_MODE", "4,4"))
    p.add_argument("--draft-cache-mode", default=os.environ.get("GLIMMER_DRAFT_CACHE_MODE", "4,4"))
    p.add_argument("--chunk-size", type=int, default=int(os.environ.get("GLIMMER_CHUNK_SIZE", "4096")))
    p.add_argument("--shared-chunk-size", type=int, default=int(os.environ.get("GLIMMER_SHARED_CHUNK_SIZE", "1024")))
    p.add_argument("--max-rq-tokens", type=int, default=int(os.environ.get("GLIMMER_MAX_RQ_TOKENS", "2048")))

    p.add_argument("--recurrent-ckpt", type=int, default=int(os.environ.get("GLIMMER_RECURRENT_CKPT", "2048")))
    p.add_argument("--recurrent-ckpt-pp", type=int, default=int(os.environ.get("GLIMMER_RECURRENT_CKPT_PP", "2048")))
    p.add_argument("--recurrent-cache-mb", type=int, default=int(os.environ.get("GLIMMER_RECURRENT_CACHE_MB", "4096")))
    p.add_argument("--cpu-cache-mb", type=int, default=int(os.environ.get("GLIMMER_CPU_CACHE_MB", "4096")))
    _hkv_tier_env = os.environ.get("GLIMMER_HOST_KV_TIER", "").strip().lower()
    _hkv_gib_env = os.environ.get("GLIMMER_HOST_KV_GIB", "").strip()
    if _hkv_tier_env in ("0", "false", "no", "off"):
        _default_host_kv_gib = 0.0
    elif _hkv_gib_env:
        _default_host_kv_gib = float(_hkv_gib_env)
    elif _hkv_tier_env in ("1", "true", "yes", "on"):
        _default_host_kv_gib = 8.0
    else:
        _default_host_kv_gib = 0.0

    p.add_argument("--host-kv-gib", type=float, default=_default_host_kv_gib)
    p.add_argument("--host-kv-pinned-gib", type=float, default=float(os.environ.get("GLIMMER_HOST_KV_PINNED_GIB", "2")))
    p.add_argument("--host-kv-headroom-gib", type=float, default=float(os.environ.get("GLIMMER_HOST_KV_HEADROOM_GIB", "8")))
    p.add_argument("--host-kv-prefetch-depth", type=int, default=int(os.environ.get("GLIMMER_HOST_KV_PREFETCH_DEPTH", "2")))

    p.add_argument("--gpu-split", default=os.environ.get("GLIMMER_GPU_SPLIT"), help="Comma-separated GiB per GPU, e.g. 9.2,9.2")
    p.add_argument("--draft-gpu-split", default=os.environ.get("GLIMMER_DRAFT_GPU_SPLIT"))
    p.add_argument("--autosplit-reserve-mb", default=os.environ.get("GLIMMER_AUTOSPLIT_RESERVE_MB", "384"))

    p.add_argument("--draft-num-tokens", type=int, default=int(os.environ["GLIMMER_DRAFT_NUM_TOKENS"]) if os.environ.get("GLIMMER_DRAFT_NUM_TOKENS") else None)
    p.add_argument(
        "--packed-tree-rows",
        type=int,
        choices=PACKED_TREE_ROW_CHOICES,
        default=int(os.environ.get("EXL3_PACKED_TREE_ROWS", "0")),
    )
    p.add_argument(
        "--scheduler-mode",
        choices=VALID_SCHEDULER_MODES,
        default=os.environ.get("GLIMMER_SCHEDULER_MODE"),
    )
    p.add_argument("--max-concurrent", type=int, default=int(os.environ.get("GLIMMER_MAX_CONCURRENT", "5")))
    p.add_argument("--batch-promote-wait-ms", type=float, default=float(os.environ.get("GLIMMER_BATCH_PROMOTE_WAIT_MS", "1200")))
    p.add_argument("--batch-promote-depth", type=int, default=int(os.environ.get("GLIMMER_BATCH_PROMOTE_DEPTH", "3")))

    p.add_argument("--default-reasoning-effort", default=os.environ.get("GLIMMER_DEFAULT_REASONING_EFFORT", "medium"))
    p.add_argument("--default-max-tokens", type=int, default=int(os.environ.get("GLIMMER_DEFAULT_MAX_TOKENS", "8192")))
    p.add_argument("--no-warmup", action="store_true", default=os.environ.get("GLIMMER_NO_WARMUP", "0") == "1")
    p.add_argument("--no-loop-detect", action="store_true")
    p.add_argument("--log-level", default=os.environ.get("GLIMMER_LOG_LEVEL", "INFO"))
    p.add_argument(
        "--distill-log-dir",
        default=os.environ.get("GLIMMER_DISTILL_LOG_DIR"),
        help="Opt-in replay log directory (e.g. ./replay_logs). Unset = OFF.",
    )

    args = p.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    pinned_gib = min(float(args.host_kv_pinned_gib), MAX_SAFE_HOST_KV_PINNED_GIB)
    if pinned_gib < float(args.host_kv_pinned_gib):
        logger.warning(
            "Clamping --host-kv-pinned-gib from %.2f GiB to safe ceiling %.2f GiB",
            args.host_kv_pinned_gib,
            pinned_gib,
        )
    return ServerConfig(
        model_dir=args.model_dir,
        draft_model_dir=args.draft_model_dir,
        model_alias=args.model_alias,
        host=args.host,
        port=args.port,
        max_seq_len=args.max_seq_len,
        cache_size=args.cache_size,
        cache_mode=args.cache_mode,
        draft_cache_mode=args.draft_cache_mode,
        chunk_size=args.chunk_size,
        shared_chunk_size=args.shared_chunk_size,
        max_rq_tokens=args.max_rq_tokens,
        recurrent_checkpoint_interval=args.recurrent_ckpt,
        recurrent_checkpoint_interval_pp=args.recurrent_ckpt_pp,
        recurrent_cache_mb=args.recurrent_cache_mb,
        cpu_cache_mb=args.cpu_cache_mb,
        host_kv_gib=args.host_kv_gib,
        host_kv_pinned_gib=pinned_gib,
        host_kv_headroom_gib=args.host_kv_headroom_gib,
        host_kv_prefetch_depth=args.host_kv_prefetch_depth,
        gpu_split=_parse_float_list(args.gpu_split),
        draft_gpu_split=_parse_float_list(args.draft_gpu_split),
        autosplit_reserve_mb=_parse_int_list(args.autosplit_reserve_mb, [384]),
        draft_num_tokens=args.draft_num_tokens,
        packed_tree_rows=args.packed_tree_rows,
        scheduler_mode=args.scheduler_mode or ("packed_fleet" if args.packed_tree_rows else "adaptive"),
        max_concurrent=args.max_concurrent,
        batch_promote_wait_ms=args.batch_promote_wait_ms,
        batch_promote_depth=args.batch_promote_depth,
        default_reasoning_effort=args.default_reasoning_effort,
        default_max_tokens=args.default_max_tokens,
        stop_on_loop=not args.no_loop_detect,
        warmup=not args.no_warmup,
        distill_log_dir=args.distill_log_dir,
    )


def main() -> None:
    import uvicorn

    cfg = parse_args()
    app = create_app(cfg)
    uvicorn_opts: dict[str, Any] = {}
    try:
        import uvloop  # noqa: F401

        uvicorn_opts["loop"] = "uvloop"
    except ImportError:
        logger.warning("uvloop not installed; using the asyncio event loop")
    try:
        import httptools  # noqa: F401

        uvicorn_opts["http"] = "httptools"
    except ImportError:
        logger.warning("httptools not installed; using the h11 HTTP parser")
    if _orjson is None:
        logger.warning("orjson not installed; SSE/JSON encoding uses the stdlib json module")
    logger.info(
        "HTTP stack: loop=%s http=%s json=%s",
        uvicorn_opts.get("loop", "asyncio"),
        uvicorn_opts.get("http", "h11"),
        "orjson" if _orjson is not None else "stdlib",
    )
    uvicorn.run(
        app,
        host=cfg.host,
        port=cfg.port,
        log_level="warning",
        access_log=False,
        timeout_keep_alive=60,
        **uvicorn_opts,
    )


if __name__ == "__main__":
    main()
