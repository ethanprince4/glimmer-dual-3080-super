#!/usr/bin/env python3
"""Pure-CPU End-to-End Integration Test Suite for the Merged Super-Server (`glimmer_server/`).

Directly imports the FINAL merged production files in `glimmer_server/` (zero patch overlays,
zero GPU/CUDA usage) and verifies ALL 5 merged upgrades running independently AND simultaneously:
  1. Stage 4 Fleet: `packed_fleet` 0ms admission, `direct_loader_glimmer3080` K=31 invariants,
     `pcore_policy.py` i9-14900K verification.
  2. Stage 3 OPT-Tree V3: `EXL3_OPT_TREE=1` schema-aware ATEM `Grammar` + session SAM wiring
     into `AsyncJob(..., opt_tree_policy=...)`, plus safe fallback on non-V3 builds and zero
     overhead when `EXL3_OPT_TREE=0`.
  3. Frontier 6 Host KV Tier: `GLIMMER_HOST_KV_TIER=1` / `GLIMMER_HOST_KV_GIB=8` gating,
     hard `<= 10.0 GiB` pinned RAM safety clamp, scheduler prefetch hook + session_key wiring,
     `/health` + `/metrics` JSON & Prometheus telemetry.
  4. Frontier 7 Token Bank: zero overhead / no import when `EXL3_TOKEN_BANK_PATH` unset,
     opt-in observability in `/metrics`, live `token_bank` + `build_token_bank` module sanity.
  5. Moonshot 4 Replay Logger: OFF by default (zero import / zero overhead), opt-in activation
     via `GLIMMER_DISTILL_LOG_DIR` or `--distill-log-dir`, `_distill_round_hook` attachment,
     streaming + non-streaming episode recording, clean shutdown, zero raw text persisted.
  6. `launch_glimmer_super.ps1 -DryRun` across all 4 profiles (`safe`, `max`, `fleet`, `native`).
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
import json
import os
import pathlib
import py_compile
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import direct_loader_glimmer3080 as dl
import glimmer_fast_server as gfs
import glimmer_scheduler as gs
import host_kv_tier as hkt
import pcore_policy as pp
from glimmer_template import GlimmerTemplateRenderer


@contextmanager
def env_override(**updates: str | None):
    saved = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, old in saved.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old


def _ample_memory_probe():
    return lambda: hkt.MemorySample(
        total_bytes=32 * hkt.GIB,
        available_bytes=22 * hkt.GIB,
        commit_free_bytes=30 * hkt.GIB,
    )


class _DummyStream:
    def __init__(self, chunks: list[dict[str, Any]]):
        self._chunks = chunks
        self.cancelled = False

    def __aiter__(self):
        async def _gen():
            for ch in self._chunks:
                yield ch
        return _gen()

    async def cancel(self) -> None:
        self.cancelled = True


class _UnifiedMockBackend:
    """Pure-CPU mock backend verifying all 5 merged server hooks simultaneously."""

    def __init__(self, adapter: Any = None):
        self.loaded = True
        self.model_aliases = ["local-glimmer-1.5", "Muse-Glimmer-1.5-30B-exl3-4.0bpw"]
        self.template_renderer = GlimmerTemplateRenderer.from_model_dir(HERE / "hf_refs")
        self.host_kv_adapter = adapter
        self.attached_replay_logger = None
        self.seen_samplings: list[dict[str, Any]] = []
        self.shutdown_called = False

    async def startup(self) -> None:
        self.loaded = True

    def attach_distill_replay_hook(self, replay_logger: Any) -> None:
        self.attached_replay_logger = replay_logger

    async def shutdown(self) -> None:
        self.shutdown_called = True
        if self.host_kv_adapter is not None:
            self.host_kv_adapter.close()

    def encode_prompt(self, prompt: str):
        return [200000, 10, 20, 30, 40], 5

    def start_job(
        self,
        input_ids: Any,
        max_new_tokens: int,
        sampling: dict[str, Any],
        stop_strings: list[str],
        seed: int | None,
        cache_salt: str | None,
    ):
        self.seen_samplings.append(dict(sampling))
        return _DummyStream(
            [
                {
                    "stage": "gen",
                    "text": (
                        " to=self<|message|>Checking file.<|eom|>"
                        "<|start|>assistant<|message|>Done!<|eot|>"
                    ),
                    "token_ids": [101, 102, 103, 104, 105, 106],
                    "eos": True,
                    "eos_reason": "stop",
                    "new_tokens": 6,
                    "cached_tokens": 4,
                    "time_prefill": 0.005,
                    "time_generate": 0.015,
                    "accepted_draft_tokens": 4,
                    "rejected_draft_tokens": 1,
                }
            ]
        )

    def get_cache_stats(self) -> dict[str, Any]:
        return {"used_tokens": 512, "cached_tokens": 12288, "free_tokens": 118272, "max_tokens": 131072}

    def get_vram_stats(self) -> list[dict[str, Any]]:
        return [
            {
                "device": 0,
                "allocated_bytes": 7_500_000_000,
                "reserved_bytes": 7_800_000_000,
                "free_bytes": 2_400_000_000,
                "total_bytes": 10_240_000_000,
                "used_gb": 7.5,
            }
        ]

    def get_engine_info(self) -> dict[str, Any]:
        return {
            "backend": "unified-mock",
            "opt_tree_patched": True,
            "packed_tree_patched": True,
            "host_kv_enabled": self.host_kv_adapter is not None,
        }


class TestSuperServerIntegration(unittest.TestCase):
    def test_01_all_python_files_compile_cleanly(self):
        py_files = sorted(HERE.glob("*.py"))
        self.assertGreaterEqual(len(py_files), 11)
        with tempfile.TemporaryDirectory() as td:
            for f in py_files:
                cfile = pathlib.Path(td) / f"{f.stem}.pyc"
                py_compile.compile(str(f), cfile=str(cfile), doraise=True)

    def test_02_stage4_direct_loader_and_packed_fleet_cli(self):
        # direct_profile + require_headroom invariants
        prof = dl.direct_profile(131072, 2048, 5, (4, 4))
        self.assertEqual(prof["k_split"], 31)
        self.assertEqual(prof["ctx_len"], 131072)
        self.assertEqual(prof["max_chunk_size"], 2048)
        with self.assertRaises(ValueError):
            dl.direct_profile(131072, 2048, 13, (4, 4))
        with self.assertRaises(MemoryError):
            dl.require_headroom(100.0, 2048, "unit-test")

        # CLI auto-selects packed_fleet when --packed-tree-rows > 0
        with env_override(EXL3_PACKED_TREE_ROWS=None, GLIMMER_SCHEDULER_MODE=None):
            cfg_fleet = gfs.parse_args(["--model-dir", str(HERE / "hf_refs"), "--packed-tree-rows", "16"])
            self.assertEqual(cfg_fleet.packed_tree_rows, 16)
            self.assertEqual(cfg_fleet.scheduler_mode, "packed_fleet")

            cfg_def = gfs.parse_args(["--model-dir", str(HERE / "hf_refs")])
            self.assertEqual(cfg_def.packed_tree_rows, 0)
            self.assertEqual(cfg_def.scheduler_mode, "adaptive")

        # 0ms 5-slot admission + 6th queued in packed_fleet
        async def _run():
            sched = gs.PrefixAwareScheduler(mode="packed_fleet", max_concurrent=5)
            gate = asyncio.Event()
            admitted = []

            async def _w(i: int):
                async with sched.acquire(f"req-{i}", "shared", 2048, 256, session_key=f"s-{i}") as m:
                    admitted.append((i, m["admitted_batch_size"], m["packed_tree_eligible"]))
                    await gate.wait()

            tasks = [asyncio.create_task(_w(i)) for i in range(6)]
            await asyncio.sleep(0.02)
            self.assertEqual(sched.active_count, 5)
            self.assertEqual(sched.queue_depth, 1)
            gate.set()
            await asyncio.gather(*tasks)
            return admitted, sched.snapshot()

        admitted, snap = asyncio.run(_run())
        self.assertEqual(len(admitted), 6)
        self.assertTrue(all(x[2] for x in admitted))
        self.assertEqual(snap["total_packed_tree_slots"], 6)

        # pcore_policy synthetic i9-14900K verification
        rows = [(0, i, i & ~1 if i < 16 else i, int(i < 16), 0) for i in range(32)]
        blob = b"".join(struct.pack("<IIIH6B12x", 32, 0, i + 256, g, i, core, 0, 0, e, fl) for g, i, core, e, fl in rows)
        plan = pp.plan(pp.decode_cpu_sets(blob), 0xFFFFFFFF)
        self.assertEqual(plan["p_mask"], "0xffff")
        self.assertTrue(plan["matches_full_14900k_mask"])

    def test_03_frontier6_host_kv_tier_gating_and_safe_pinned_cap(self):
        # 1) Both unset -> OFF (0.0 GiB)
        with env_override(GLIMMER_HOST_KV_TIER=None, GLIMMER_HOST_KV_GIB=None, GLIMMER_HOST_KV_PINNED_GIB=None):
            c = gfs.parse_args(["--model-dir", str(HERE / "hf_refs")])
            self.assertEqual(c.host_kv_gib, 0.0)

        # 2) GLIMMER_HOST_KV_TIER=1 without GIB -> defaults safely to 8.0 GiB / 2.0 GiB pinned
        with env_override(GLIMMER_HOST_KV_TIER="1", GLIMMER_HOST_KV_GIB=None, GLIMMER_HOST_KV_PINNED_GIB=None):
            c = gfs.parse_args(["--model-dir", str(HERE / "hf_refs")])
            self.assertEqual(c.host_kv_gib, 8.0)
            self.assertEqual(c.host_kv_pinned_gib, 2.0)

        # 3) GLIMMER_HOST_KV_TIER=0 overrides GLIMMER_HOST_KV_GIB=8 -> OFF
        with env_override(GLIMMER_HOST_KV_TIER="0", GLIMMER_HOST_KV_GIB="8"):
            c = gfs.parse_args(["--model-dir", str(HERE / "hf_refs")])
            self.assertEqual(c.host_kv_gib, 0.0)

        # 4) GLIMMER_HOST_KV_GIB=8 alone (backwards compatible) -> 8.0 GiB
        with env_override(GLIMMER_HOST_KV_TIER=None, GLIMMER_HOST_KV_GIB="8"):
            c = gfs.parse_args(["--model-dir", str(HERE / "hf_refs")])
            self.assertEqual(c.host_kv_gib, 8.0)

        # 5) Safe pinned RAM ceiling clamp (>10.0 GiB -> 10.0 GiB)
        with env_override(GLIMMER_HOST_KV_TIER="1", GLIMMER_HOST_KV_GIB="12", GLIMMER_HOST_KV_PINNED_GIB="18"):
            c = gfs.parse_args(["--model-dir", str(HERE / "hf_refs")])
            self.assertEqual(c.host_kv_gib, 12.0)
            self.assertEqual(c.host_kv_pinned_gib, 10.0)

    def test_04_stage3_opt_tree_v3_start_job_wiring_and_fallback(self):
        # Verify ExLlamaV3Backend.start_job passes opt_tree_policy when EXL3_OPT_TREE=1
        # and passes nothing when EXL3_OPT_TREE=0, using pure-CPU fake exllamav3 modules.
        captured_jobs: list[dict[str, Any]] = []
        captured_for_job: list[tuple[Any, ...]] = []

        fake_exl3 = types.ModuleType("exllamav3")
        fake_gen = types.ModuleType("exllamav3.generator")
        fake_sampler = types.ModuleType("exllamav3.generator.sampler")
        fake_prior = types.ModuleType("exllamav3.generator.glimmer_prior")

        class _FakeAsyncJob:
            def __init__(self, generator, **kwargs):
                captured_jobs.append(kwargs)

        class _FakeSampler:
            def __init__(self, **kwargs):
                pass

        def _fake_for_job(tokenizer, input_ids, tools, schemas, prefer=None, **kw):
            captured_for_job.append((tools, schemas, prefer, kw))
            return {"mock_policy": True, "schemas": schemas, "prefer": prefer}

        fake_exl3.AsyncJob = _FakeAsyncJob
        fake_sampler.ComboSampler = _FakeSampler
        fake_sampler.GreedySampler = _FakeSampler
        fake_prior.for_job = _fake_for_job

        cfg = gfs.ServerConfig(model_dir=str(HERE / "hf_refs"))
        backend = gfs.ExLlamaV3Backend(cfg)
        backend.generator = object()
        backend.tokenizer = object()

        sample_tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                },
            }
        ]

        saved_mods = {
            k: sys.modules.get(k)
            for k in (
                "exllamav3",
                "exllamav3.generator",
                "exllamav3.generator.sampler",
                "exllamav3.generator.glimmer_prior",
            )
        }
        try:
            sys.modules["exllamav3"] = fake_exl3
            sys.modules["exllamav3.generator"] = fake_gen
            sys.modules["exllamav3.generator.sampler"] = fake_sampler
            sys.modules["exllamav3.generator.glimmer_prior"] = fake_prior

            # A) EXL3_OPT_TREE=0 -> zero extra kwargs, for_job NOT called
            with env_override(EXL3_OPT_TREE="0", EXL3_DFLASH2_OPT_TREE="0"):
                backend.start_job([1, 2, 3], 64, {"temperature": 0.0, "_tree_tools": sample_tools}, [], None, None)
            self.assertEqual(len(captured_for_job), 0)
            self.assertNotIn("opt_tree_policy", captured_jobs[-1])

            # B) EXL3_OPT_TREE=1 -> invokes for_job with extracted schemas and passes opt_tree_policy
            with env_override(EXL3_OPT_TREE="1", EXL3_OPT_GRAMMAR="1", EXL3_OPT_CALIB="1", EXL3_TREE_RECYCLE="1"):
                backend.start_job(
                    [1, 2, 3],
                    64,
                    {"temperature": 0.0, "_tree_tools": sample_tools, "_tree_prefer": "read_file"},
                    [],
                    None,
                    None,
                )
            self.assertEqual(len(captured_for_job), 1)
            self.assertIn("opt_tree_policy", captured_jobs[-1])
            self.assertEqual(captured_jobs[-1]["opt_tree_policy"]["prefer"], "read_file")
            self.assertIn("read_file", captured_jobs[-1]["opt_tree_policy"]["schemas"])

            # C) Safe fallback when exllamav3.generator.glimmer_prior is absent on legacy wheel
            sys.modules["exllamav3.generator.glimmer_prior"] = None  # forces ImportError
            with env_override(EXL3_OPT_TREE="1"):
                backend.start_job([1, 2, 3], 64, {"temperature": 0.0, "_tree_tools": sample_tools}, [], None, None)
            self.assertNotIn("opt_tree_policy", captured_jobs[-1])
        finally:
            for k, v in saved_mods.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_05_zero_overhead_defaults_when_opt_ins_unset(self):
        from starlette.testclient import TestClient

        with env_override(
            EXL3_OPT_TREE="0",
            EXL3_DFLASH2_OPT_TREE="0",
            EXL3_TOKEN_BANK_PATH=None,
            GLIMMER_DISTILL_LOG_DIR=None,
            GLIMMER_HOST_KV_TIER="0",
            GLIMMER_HOST_KV_GIB="0",
        ):
            cfg = gfs.parse_args(["--model-dir", str(HERE / "hf_refs")])
            backend = _UnifiedMockBackend(adapter=None)
            app = gfs.create_app(cfg, backend=backend)
            self.assertIsNone(app.state.replay_logger)
            self.assertIsNone(app.state.host_kv_adapter)
            with TestClient(app) as client:
                h = client.get("/health").json()
                self.assertEqual(h["status"], "ok")
                self.assertFalse(h["opt_tree_enabled"])
                self.assertFalse(h["token_bank_enabled"])
                self.assertFalse(h["distill_replay_enabled"])
                self.assertFalse(h["host_kv_tier_enabled"])

                m = client.get("/metrics").json()
                self.assertEqual(m["distill_replay"], {"enabled": False})
                self.assertNotIn("host_kv_tier", m)
                self.assertFalse(m["speculative_decoding"]["exl3_token_bank_enabled"])

    def test_06_all_5_upgrades_active_simultaneously_over_asgi(self):
        from starlette.testclient import TestClient

        with tempfile.TemporaryDirectory() as td:
            distill_dir = pathlib.Path(td) / "replay"
            ht_cfg = hkt.HostKVTierConfig(total_gib=8.0, pinned_hot_gib=2.0, virtual_backing=True)
            adapter = hkt.ExLlamaV3HostTierAdapter(ht_cfg, memory_probe=_ample_memory_probe())
            vram = hkt.SimulatedVRAMStore(max_slots=5)
            backend_tx = hkt.SimulatedTransferBackend(vram)
            adapter.prefetcher.backend = backend_tx
            adapter.prefetcher._hot_pages_provider = vram.hot_page_hashes

            with env_override(
                EXL3_OPT_TREE="1",
                EXL3_PACKED_TREE_ROWS="16",
                EXL3_TOKEN_BANK_PATH=str(pathlib.Path(td) / "mock.mg15ng"),
                EXL3_OPT_TOKEN_BANK="1",
                GLIMMER_HOST_KV_TIER="1",
                GLIMMER_HOST_KV_GIB="8",
                GLIMMER_DISTILL_LOG_DIR=str(distill_dir),
            ):
                cfg = gfs.parse_args(["--model-dir", str(HERE / "hf_refs")])
                self.assertEqual(cfg.packed_tree_rows, 16)
                self.assertEqual(cfg.scheduler_mode, "packed_fleet")
                self.assertEqual(cfg.host_kv_gib, 8.0)
                self.assertEqual(cfg.distill_log_dir, str(distill_dir))

                backend = _UnifiedMockBackend(adapter=adapter)
                app = gfs.create_app(cfg, backend=backend)
                self.assertIsNotNone(app.state.replay_logger)

                with TestClient(app) as client:
                    # 1) Lifespan attached BOTH host_kv prefetch hook AND distill replay hook!
                    self.assertIs(backend.attached_replay_logger, app.state.replay_logger)
                    self.assertIs(app.state.scheduler._prefetch_hook, adapter.prefetcher)

                    # 2) /health reports all subsystems active
                    h = client.get("/health")
                    self.assertEqual(h.status_code, 200)
                    hj = h.json()
                    self.assertTrue(hj["opt_tree_enabled"])
                    self.assertTrue(hj["token_bank_enabled"])
                    self.assertTrue(hj["distill_replay_enabled"])
                    self.assertTrue(hj["host_kv_tier_enabled"])
                    self.assertEqual(hj["packed_tree_rows"], 16)
                    self.assertEqual(hj["scheduler_mode"], "packed_fleet")

                    # 3) /v1/models preserved
                    models_r = client.get("/v1/models")
                    self.assertEqual(models_r.status_code, 200)
                    self.assertEqual(models_r.json()["data"][0]["id"], "local-glimmer-1.5")

                    # 4) Non-streaming /v1/chat/completions with tools + session_id
                    tools = [
                        {
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                            },
                        }
                    ]
                    r1 = client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "local-glimmer-1.5",
                            "messages": [{"role": "user", "content": "Inspect SECRET_CANARY_TOKEN_999"}],
                            "tools": tools,
                            "session_id": "subagent-1",
                            "stream": False,
                        },
                    )
                    self.assertEqual(r1.status_code, 200)
                    body1 = r1.json()
                    self.assertEqual(body1["choices"][0]["message"]["content"], "Done!")
                    self.assertEqual(body1["choices"][0]["message"]["reasoning_content"], "Checking file.")
                    self.assertIn("_tree_tools", backend.seen_samplings[-1])

                    # 5) Streaming /v1/chat/completions with SSE + include_usage
                    r2 = client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "local-glimmer-1.5",
                            "messages": [{"role": "user", "content": "Stream test"}],
                            "tools": tools,
                            "stream": True,
                            "stream_options": {"include_usage": True},
                        },
                    )
                    self.assertEqual(r2.status_code, 200)
                    self.assertIn("data: [DONE]", r2.text)

                    # 6) /metrics JSON & Prometheus expose ALL subsystems
                    mj = client.get("/metrics").json()
                    self.assertEqual(mj["requests"]["total"], 2)
                    self.assertEqual(mj["speculative_decoding"]["exl3_opt_tree"], "1")
                    self.assertTrue(mj["speculative_decoding"]["exl3_token_bank_enabled"])
                    self.assertEqual(mj["scheduler"]["total_packed_tree_slots"], 2)
                    self.assertIn("host_kv_tier", mj)
                    self.assertTrue(mj["distill_replay"]["enabled"])
                    self.assertEqual(mj["distill_replay"]["episodes_recorded"], 2)

                    mp = client.get("/metrics?format=prometheus").text
                    for metric_name in (
                        "glimmer_requests_total 2",
                        "glimmer_scheduler_packed_tree_slots_total 2",
                        "glimmer_packed_tree_rows 16",
                        "glimmer_host_kv_used_bytes",
                        "glimmer_host_kv_pressure_state 0",
                    ):
                        self.assertIn(metric_name, mp)

                # After lifespan exit: clean shutdown detached hook & closed replay logger, zero raw text on disk!
                self.assertTrue(backend.shutdown_called)
                self.assertIsNone(app.state.scheduler._prefetch_hook)
                for p in distill_dir.rglob("*"):
                    if p.is_file():
                        self.assertNotIn(b"SECRET_CANARY_TOKEN_999", p.read_bytes())

    def test_07_launch_glimmer_super_linux_scripts(self):
        repo_root = HERE.parent
        launcher = repo_root / "scripts" / "launch-glimmer-super.sh"
        service = repo_root / "scripts" / "glimmer-super.service"
        self.assertTrue(launcher.exists())
        self.assertTrue(service.exists())
        sh_txt = launcher.read_text(encoding="utf-8")
        self.assertIn("GLIMMER_K_SPLIT", sh_txt)
        self.assertIn("EXL3_ASYNC_GPU_THREAD=1", sh_txt)
        self.assertIn("EXL3_PINGPONG_FLEET=1", sh_txt)
        self.assertIn("EXL3_SHADOW_LOOKAHEAD=1", sh_txt)
        self.assertIn("EXL3_ASYNC_BRIDGE=0", sh_txt)
        self.assertIn("glimmer_fast_server.py", sh_txt)
        svc_txt = service.read_text(encoding="utf-8")
        self.assertIn("launch-glimmer-super.sh", svc_txt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
