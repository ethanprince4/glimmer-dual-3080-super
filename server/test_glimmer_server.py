"""Pure-CPU verification suite for glimmer_template, glimmer_parser, glimmer_scheduler, and glimmer_fast_server.

Runs 100% locally with ZERO GPU usage, verifying against the REAL Hugging Face
`Honkware/Muse-Glimmer-1.5-30B-exl3-4.0bpw/chat_template.jinja`!
"""

from __future__ import annotations

import asyncio
import json
import pathlib
import random
import sys
import unittest
from typing import Any, AsyncIterator, Optional

# Ensure local modules resolve cleanly
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from glimmer_parser import (
    EVENT_CONTENT,
    EVENT_REASONING,
    EVENT_TOOL_DELTA,
    GlimmerStreamParser,
    coerce_atem_value,
    extract_tool_param_schemas,
)
from glimmer_scheduler import PrefixAwareScheduler, compute_prefix_hash
from glimmer_template import GlimmerTemplateRenderer, normalize_reasoning_effort


HF_REFS_DIR = HERE / "hf_refs"

SAMPLE_OMP_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write UTF-8 text content to a file on disk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "overwrite": {"type": "boolean"},
                    "line_limit": {"type": "integer"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "metadata": {"type": "object"},
                    "encoding": {"type": ["string", "null"]},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read lines from a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_cwd",
            "description": "Return current working directory.",
            "parameters": {},
        },
    },
]


class TestGlimmerTemplate(unittest.TestCase):
    def setUp(self) -> None:
        self.renderer = GlimmerTemplateRenderer.from_model_dir(
            HF_REFS_DIR,
            default_reasoning_effort="medium",
            date_provider=lambda fmt: "2026-12-20",
        )

    def test_default_reasoning_effort_is_medium_32(self) -> None:
        prompt, meta = self.renderer.render_request(
            {
                "messages": [
                    {"role": "system", "content": "You are OMP worker."},
                    {"role": "user", "content": "Fix bug in main.py"},
                ],
                "tools": SAMPLE_OMP_TOOLS,
            }
        )
        self.assertEqual(meta["reasoning_effort"], "medium")
        self.assertEqual(meta["reasoning_strength"], 32)
        self.assertIn("Reasoning strength: 32.", prompt)
        self.assertTrue(prompt.startswith("<|begin_of_text|><|start|>system<|message|>"))
        self.assertTrue(prompt.endswith("<|start|>assistant"))

    def test_reasoning_effort_overrides_and_aliases(self) -> None:
        for req, expected_eff, expected_strength in [
            ({"reasoning_effort": "low"}, "low", 8),
            ({"reasoning_effort": "high"}, "high", 256),
            ({"reasoning_effort": "xhigh"}, "xhigh", 512),
            ({"reasoning_effort": "max"}, "xhigh", 512),
            ({"reasoning_effort": "minimal"}, "low", 8),
            ({"chat_template_kwargs": {"reasoning_effort": "high"}}, "high", 256),
            ({"reasoning": {"effort": "low"}}, "low", 8),
        ]:
            body = {
                "messages": [{"role": "user", "content": "hi"}],
                **req,
            }
            prompt, meta = self.renderer.render_request(body)
            self.assertEqual(meta["reasoning_effort"], expected_eff)
            self.assertIn(f"Reasoning strength: {expected_strength}.", prompt)

    def test_tool_call_json_string_replay_and_tool_result_sorting(self) -> None:
        """OpenAI clients send assistant tool_calls.function.arguments as JSON strings.
        chat_template.jinja raises if not deserialized to dict before render_atem!"""
        body = {
            "messages": [
                {"role": "system", "content": "OMP coding agent"},
                {"role": "user", "content": "Read a.py and b.py"},
                {
                    "role": "assistant",
                    "reasoning_content": "Need both files.",
                    "content": "Reading both files now.",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"path":"a.py","start_line":1}'},
                        },
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"path":"b.py","start_line":5}'},
                        },
                    ],
                },
                # Deliberately reversed tool result order to verify sorting!
                {"role": "tool", "tool_call_id": "call_2", "content": "content of b"},
                {"role": "tool", "tool_call_id": "call_1", "content": "content of a"},
            ],
            "tools": SAMPLE_OMP_TOOLS,
        }
        prompt, _ = self.renderer.render_request(body)
        self.assertIn("<|start|>assistant to=self<|message|>Need both files.<|eom|>", prompt)
        self.assertIn("<|start|>assistant to=commentary<|message|>Reading both files now.<|eom|>", prompt)
        self.assertIn('<atem:invoke name="read_file">\n<atem:parameter name="path">a.py</atem:parameter>', prompt)
        # Verify call_1 result precedes call_2 result after sorting
        pos_a = prompt.index("content of a")
        pos_b = prompt.index("content of b")
        self.assertLess(pos_a, pos_b)

    def test_kv_prefix_byte_identity_across_five_agents(self) -> None:
        """All 5 concurrent OMP agents sharing system prompt + tools MUST produce
        byte-identical prompt prefixes up to `<|start|>user<|message|>`!"""
        shared_sys = "You are Oh My Pi worker.\n" + ("# Shared repo rules\n" * 100)
        prompts = []
        for idx in range(5):
            p, _ = self.renderer.render_request(
                {
                    "messages": [
                        {"role": "system", "content": shared_sys},
                        {"role": "user", "content": f"Agent {idx}: inspect file_{idx}.ts"},
                    ],
                    "tools": SAMPLE_OMP_TOOLS,
                }
            )
            prompts.append(p)

        marker = "<|start|>user<|message|>"
        prefixes = [p[: p.index(marker) + len(marker)] for p in prompts]
        self.assertEqual(len(set(prefixes)), 1, "System+tools prefix diverged across agents!")
        hashes = {compute_prefix_hash(p) for p in prompts}
        self.assertEqual(len(hashes), 1, "Prefix hash diverged across agents!")

    def test_encode_cached_prevents_double_bos(self) -> None:
        seen_calls = []

        def fake_encode(text: str, add_bos: bool = False, encode_special_tokens: bool = True):
            seen_calls.append((add_bos, encode_special_tokens))
            return [200000] + [10] * (len(text) // 4)

        prompt, meta = self.renderer.render_request({"messages": [{"role": "user", "content": "hi"}]})
        self.assertTrue(meta["bos_included"])
        ids1 = self.renderer.encode_cached(prompt, fake_encode, add_bos=True)
        ids2 = self.renderer.encode_cached(prompt, fake_encode, add_bos=True)
        self.assertEqual(ids1, ids2)
        self.assertEqual(len(seen_calls), 1, "Second call should have hit LRU encode cache!")
        self.assertEqual(seen_calls[0], (False, True), "Must force add_bos=False when prompt starts with bos_token!")


class TestGlimmerParser(unittest.TestCase):
    def _run_chunked(
        self, raw_stream: str, chunk_sizes: list[int], tools: Optional[list[dict[str, Any]]] = None
    ) -> tuple[str, str, list[dict[str, Any]], GlimmerStreamParser]:
        counter = 0

        def id_gen() -> str:
            nonlocal counter
            counter += 1
            return f"call_test_{counter}"

        parser = GlimmerStreamParser(tools=tools, id_factory=id_gen)
        reasoning_out = []
        content_out = []
        tool_deltas: list[dict[str, Any]] = []

        pos = 0
        idx = 0
        while pos < len(raw_stream):
            step = chunk_sizes[idx % len(chunk_sizes)]
            idx += 1
            chunk = raw_stream[pos : pos + step]
            pos += step
            for kind, payload in parser.feed(chunk):
                if kind == EVENT_REASONING:
                    reasoning_out.append(payload)
                elif kind == EVENT_CONTENT:
                    content_out.append(payload)
                elif kind == EVENT_TOOL_DELTA:
                    tool_deltas.extend(payload)

        for kind, payload in parser.finish():
            if kind == EVENT_REASONING:
                reasoning_out.append(payload)
            elif kind == EVENT_CONTENT:
                content_out.append(payload)
            elif kind == EVENT_TOOL_DELTA:
                tool_deltas.extend(payload)

        return "".join(reasoning_out), "".join(content_out), tool_deltas, parser

    @staticmethod
    def _reassemble_tool_calls(deltas: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Reassemble OpenAI streaming tool_calls deltas exactly as OMP openai-completions.ts does."""
        calls: dict[int, dict[str, Any]] = {}
        for d in deltas:
            idx = d["index"]
            if idx not in calls:
                calls[idx] = {
                    "id": d.get("id", ""),
                    "type": d.get("type", "function"),
                    "name": d.get("function", {}).get("name", ""),
                    "arguments": "",
                }
            if d.get("id"):
                calls[idx]["id"] = d["id"]
            fn = d.get("function") or {}
            if fn.get("name"):
                calls[idx]["name"] = fn["name"]
            if "arguments" in fn and isinstance(fn["arguments"], str):
                calls[idx]["arguments"] += fn["arguments"]
        return [calls[i] for i in sorted(calls)]

    def test_schema_aware_string_preservation_vs_tabby_bug(self) -> None:
        """TabbyAPI's muse_glimmer.py corrupts JSON/number/bool strings inside type='string' params.
        Verify glimmer_parser preserves string params verbatim across 1-char, 3-char, and whole chunks!"""
        raw = (
            ' to=self<|message|>Writing JSON config and testing edge cases.<|eom|>'
            '<|start|>assistant to=commentary<|message|>Updating config.json now.<|eom|>'
            '<|start|>assistant to=write_file<|message|><atem:function_calls>\n'
            '<atem:invoke name="write_file">\n'
            '<atem:parameter name="path">config.json</atem:parameter>\n'
            '<atem:parameter name="content">{"debug": true, "count": 42, "html": "<div class=\\"a\\">&amp;</div>"}</atem:parameter>\n'
            '<atem:parameter name="overwrite">true</atem:parameter>\n'
            '<atem:parameter name="line_limit">120</atem:parameter>\n'
            '<atem:parameter name="tags">["alpha", "beta"]</atem:parameter>\n'
            '<atem:parameter name="metadata">{"env": "prod", "v": 2}</atem:parameter>\n'
            '<atem:parameter name="encoding">null</atem:parameter>\n'
            '</atem:invoke>\n</atem:function_calls><|eot|>'
        )

        rng = random.Random(42)
        random_chunks = [rng.randint(1, 7) for _ in range(200)]

        for chunk_pattern in ([1], [2], [3], [17], random_chunks, [len(raw)]):
            reasoning, content, deltas, parser = self._run_chunked(raw, chunk_pattern, tools=SAMPLE_OMP_TOOLS)
            self.assertEqual(reasoning, "Writing JSON config and testing edge cases.")
            self.assertEqual(content, "Updating config.json now.")
            self.assertTrue(parser.has_tool_calls)

            # Verify incremental streaming actually emitted multiple deltas for 1-char chunks
            if chunk_pattern == [1]:
                self.assertGreater(len(deltas), 25, "Expected live incremental tool_call argument streaming!")

            calls = self._reassemble_tool_calls(deltas)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["name"], "write_file")
            parsed_args = json.loads(calls[0]["arguments"])
            self.assertIsInstance(parsed_args["content"], str, "String param MUST stay str, not dict!")
            self.assertEqual(
                parsed_args["content"],
                '{"debug": true, "count": 42, "html": "<div class=\\"a\\">&amp;</div>"}',
            )
            self.assertIs(parsed_args["overwrite"], True)
            self.assertEqual(parsed_args["line_limit"], 120)
            self.assertEqual(parsed_args["tags"], ["alpha", "beta"])
            self.assertEqual(parsed_args["metadata"], {"env": "prod", "v": 2})
            self.assertIsNone(parsed_args["encoding"])

    def test_string_param_literal_true_number_null_stay_strings(self) -> None:
        raw = (
            ' to=write_file<|message|><atem:function_calls>\n'
            '<atem:invoke name="write_file">\n'
            '<atem:parameter name="path">true</atem:parameter>\n'
            '<atem:parameter name="content">12345</atem:parameter>\n'
            '</atem:invoke>\n</atem:function_calls><|eot|>'
        )
        _, _, deltas, _ = self._run_chunked(raw, [2], tools=SAMPLE_OMP_TOOLS)
        calls = self._reassemble_tool_calls(deltas)
        args = json.loads(calls[0]["arguments"])
        self.assertEqual(args["path"], "true")
        self.assertIsInstance(args["path"], str)
        self.assertEqual(args["content"], "12345")
        self.assertIsInstance(args["content"], str)

    def test_parallel_tool_calls_and_empty_args(self) -> None:
        raw = (
            ' to=self<|message|>Checking cwd and two files.<|eom|>'
            '<|start|>assistant to=get_cwd<|message|><atem:function_calls>\n'
            '<atem:invoke name="get_cwd">\n</atem:invoke>\n</atem:function_calls><|eom|>'
            '<|start|>assistant to=read_file<|message|><atem:function_calls>\n'
            '<atem:invoke name="read_file">\n'
            '<atem:parameter name="path">  spaced path.py  </atem:parameter>\n'
            '<atem:parameter name="start_line">10</atem:parameter>\n'
            '</atem:invoke>\n</atem:function_calls><|eot|>'
        )
        reasoning, content, deltas, parser = self._run_chunked(raw, [3], tools=SAMPLE_OMP_TOOLS)
        self.assertEqual(reasoning, "Checking cwd and two files.")
        self.assertEqual(content, "")
        calls = self._reassemble_tool_calls(deltas)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["name"], "get_cwd")
        self.assertEqual(json.loads(calls[0]["arguments"]), {})
        self.assertEqual(calls[1]["name"], "read_file")
        self.assertEqual(json.loads(calls[1]["arguments"]), {"path": "  spaced path.py  ", "start_line": 10})
        self.assertEqual(len(parser.completed_tool_calls), 2)

    def test_reasoning_then_final_user_answer(self) -> None:
        raw = (
            " to=self<|message|>2 + 2 = 4.<|eom|>"
            "<|start|>assistant to=user<|message|>The answer is 4.<|eot|>"
        )
        reasoning, content, deltas, parser = self._run_chunked(raw, [1], tools=SAMPLE_OMP_TOOLS)
        self.assertEqual(reasoning, "2 + 2 = 4.")
        self.assertEqual(content, "The answer is 4.")
        self.assertEqual(deltas, [])
        self.assertFalse(parser.has_tool_calls)


class TestPrefixAwareScheduler(unittest.IsolatedAsyncioTestCase):
    async def test_tree16_priority_serializes_and_orders_by_prefix_and_short_turn(self) -> None:
        sched = PrefixAwareScheduler(mode="tree16_priority", max_concurrent=5)
        order: list[str] = []
        active_peaks: list[int] = []
        gate = asyncio.Event()

        async def run_job(rid: str, phash: str, max_tok: int, hold_gate: bool = False):
            async with sched.acquire(rid, phash, prompt_tokens=4000, max_tokens=max_tok) as meta:
                active_peaks.append(int(meta["admitted_batch_size"]))
                self.assertTrue(meta["tree16_eligible"])
                order.append(rid)
                if hold_gate:
                    await gate.wait()
                await asyncio.sleep(0.01)

        t0 = asyncio.create_task(run_job("first", "hashA", 1000, hold_gate=True))
        await asyncio.sleep(0.01)
        # Enqueue 3 waiters: long mismatch, short mismatch, short matching prefix
        t1 = asyncio.create_task(run_job("long_other", "hashB", 8192))
        t2 = asyncio.create_task(run_job("short_other", "hashB", 256))
        t3 = asyncio.create_task(run_job("short_same_prefix", "hashA", 256))
        await asyncio.sleep(0.01)
        self.assertEqual(sched.active_count, 1)
        self.assertEqual(sched.queue_depth, 3)

        gate.set()
        await asyncio.gather(t0, t1, t2, t3)
        self.assertEqual(max(active_peaks), 1)
        self.assertEqual(order[0], "first")
        self.assertEqual(order[1], "short_same_prefix")
        self.assertEqual(order[2], "short_other")
        self.assertEqual(order[3], "long_other")

    async def test_adaptive_promotes_on_long_wait_and_returns_to_tree16(self) -> None:
        sched = PrefixAwareScheduler(
            mode="adaptive",
            max_concurrent=5,
            batch_promote_wait_ms=60.0,
            batch_promote_depth=4,
        )
        gate = asyncio.Event()
        seen_bsz: dict[str, int] = {}

        async def worker(rid: str, wait_gate: bool):
            async with sched.acquire(rid, "shared", 4000, 1024) as meta:
                seen_bsz[rid] = int(meta["admitted_batch_size"])
                if wait_gate:
                    await gate.wait()
                await asyncio.sleep(0.01)

        t1 = asyncio.create_task(worker("j1", True))
        await asyncio.sleep(0.01)
        t2 = asyncio.create_task(worker("j2", False))
        # Before 60ms, j2 should wait so j1 keeps bsz=1 (Tree-16)
        await asyncio.sleep(0.015)
        self.assertEqual(sched.active_count, 1)
        self.assertEqual(sched.queue_depth, 1)
        # After >60ms (+ Windows timer margin), adaptive scheduler promotes j2 into bsz=2!
        await asyncio.sleep(0.12)
        self.assertIn("j2", seen_bsz)
        self.assertEqual(seen_bsz["j2"], 2)
        gate.set()
        await asyncio.gather(t1, t2)
        # Next standalone job returns cleanly to bsz=1 (Tree-16)
        await worker("j3", False)
        self.assertEqual(seen_bsz["j3"], 1)

    async def test_cancelled_waiter_is_evicted_cleanly(self) -> None:
        sched = PrefixAwareScheduler(mode="tree16_priority", max_concurrent=5)
        gate = asyncio.Event()

        async def blocker():
            async with sched.acquire("blocker", "h", 1000, 512):
                await gate.wait()

        async def waiter():
            async with sched.acquire("waiter", "h", 1000, 512):
                pass

        tb = asyncio.create_task(blocker())
        await asyncio.sleep(0.01)
        tw = asyncio.create_task(waiter())
        await asyncio.sleep(0.01)
        self.assertEqual(sched.queue_depth, 1)
        tw.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await tw
        self.assertEqual(sched.queue_depth, 0)
        self.assertEqual(sched.total_cancelled_while_queued, 1)
        gate.set()
        await tb


# ---------------------------------------------------------------------------
# Full End-to-End ASGI HTTP & SSE Integration Tests (Mock Backend, Zero GPU)
# ---------------------------------------------------------------------------

class _MockJob:
    def __init__(self, script_chunks: list[str], prompt_tokens: int, cached_tokens: int, eos_reason: str = "stop_token"):
        self._chunks = script_chunks
        self._prompt_tokens = prompt_tokens
        self._cached_tokens = cached_tokens
        self._eos_reason = eos_reason
        self.cancelled = False

    async def cancel(self) -> None:
        self.cancelled = True

    async def __aiter__(self) -> AsyncIterator[dict[str, Any]]:
        yield {"stage": "prefill", "curr_progress": self._prompt_tokens, "max_progress": self._prompt_tokens}
        total_toks = 0
        for idx, text in enumerate(self._chunks):
            if self.cancelled:
                break
            await asyncio.sleep(0)
            n = max(1, len(text) // 4)
            total_toks += n
            is_last = idx == len(self._chunks) - 1
            item: dict[str, Any] = {
                "stage": "streaming",
                "text": text,
                "token_ids": [1] * n,
                "eos": is_last,
            }
            if is_last:
                item.update(
                    {
                        "eos_reason": self._eos_reason,
                        "prompt_tokens": self._prompt_tokens,
                        "cached_tokens": self._cached_tokens,
                        "new_tokens": total_toks,
                        "time_prefill": 0.015,
                        "time_generate": 0.080,
                        "accepted_draft_tokens": max(0, total_toks - 2),
                        "rejected_draft_tokens": 2,
                    }
                )
            yield item


class _MockBackend:
    def __init__(self, script_chunks: list[str], eos_reason: str = "stop_token"):
        self.template_renderer = GlimmerTemplateRenderer.from_model_dir(
            HF_REFS_DIR,
            default_reasoning_effort="medium",
            date_provider=lambda fmt: "2026-12-20",
        )
        self.model_aliases = ["local-glimmer-1.5", "Muse-Glimmer-1.5-30B-exl3-4.0bpw"]
        self.loaded = False
        self._script = script_chunks
        self._eos_reason = eos_reason
        self._seen_prompts: list[str] = []

    async def startup(self) -> None:
        self.loaded = True

    async def shutdown(self) -> None:
        self.loaded = False

    def encode_prompt(self, prompt: str) -> tuple[list[int], int]:
        self._seen_prompts.append(prompt)
        n = max(16, len(prompt) // 4)
        return [1] * n, n

    def start_job(
        self,
        input_ids: Any,
        max_new_tokens: int,
        sampling: dict[str, Any],
        stop_strings: list[str],
        seed: Optional[int],
        cache_salt: Optional[str],
    ) -> _MockJob:
        ptoks = len(input_ids)
        cached = int(ptoks * 0.96) if len(self._seen_prompts) > 1 else 0
        return _MockJob(self._script, prompt_tokens=ptoks, cached_tokens=cached, eos_reason=self._eos_reason)

    def get_cache_stats(self) -> dict[str, Any]:
        return {
            "page_size": 256,
            "max_tokens": 131072,
            "used_tokens": 4096,
            "cached_tokens": 8192,
            "free_tokens": 118784,
            "tier_cached_tokens": 0,
            "tier_max_tokens": 32768,
            "hit_rate": 0.96,
        }

    def get_vram_stats(self) -> list[dict[str, Any]]:
        return [
            {
                "device": 0,
                "name": "Mock RTX 3080",
                "allocated_bytes": 8_500_000_000,
                "reserved_bytes": 9_000_000_000,
                "free_bytes": 1_700_000_000,
                "total_bytes": 10_737_418_240,
                "used_gb": 8.42,
                "allocated_gb": 7.92,
                "free_gb": 1.58,
                "total_gb": 10.0,
            }
        ]

    def get_engine_info(self) -> dict[str, Any]:
        return {"backend": "mock-exllamav3", "tree16_patched": True}


async def _asgi_request(
    app: Any,
    method: str,
    path: str,
    query: str = "",
    json_body: Optional[dict[str, Any]] = None,
) -> tuple[int, dict[str, str], bytes]:
    """Zero-dependency raw ASGI HTTP client invoking Starlette app directly."""
    raw_body = json.dumps(json_body).encode("utf-8") if json_body is not None else b""
    headers = []
    if json_body is not None:
        headers.append((b"content-type", b"application/json"))
        headers.append((b"content-length", str(len(raw_body)).encode("ascii")))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": query.encode("ascii"),
        "headers": headers,
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 18085),
    }

    sent_body = False
    disconnect_event = asyncio.Event()

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": raw_body, "more_body": False}
        await disconnect_event.wait()
        return {"type": "http.disconnect"}

    status = 500
    resp_headers: dict[str, str] = {}
    body_parts: list[bytes] = []

    async def send(message: dict[str, Any]):
        nonlocal status
        mtype = message["type"]
        if mtype == "http.response.start":
            status = int(message["status"])
            for k, v in message.get("headers") or []:
                resp_headers[k.decode("latin1").lower()] = v.decode("latin1")
        elif mtype == "http.response.body":
            chunk = message.get("body") or b""
            if chunk:
                body_parts.append(chunk)
            if not message.get("more_body", False):
                disconnect_event.set()

    await app(scope, receive, send)
    return status, resp_headers, b"".join(body_parts)


class TestGlimmerFastServerHTTP(unittest.IsolatedAsyncioTestCase):
    async def test_health_models_streaming_toolcalls_nonstreaming_and_metrics(self) -> None:
        from glimmer_fast_server import ServerConfig, create_app

        script = [
            " to=self<|message|>Plan: ",
            "write config.json.<|eom|><|start|>assistant ",
            'to=commentary<|message|>Creating file.<|eom|><|start|>assistant to=write_file<|message|>',
            '<atem:function_calls>\n<atem:invoke name="write_file">\n',
            '<atem:parameter name="path">cfg.json</atem:parameter>\n',
            '<atem:parameter name="content">{"k": 1, "ok": ',
            'true}</atem:parameter>\n<atem:parameter name="overwrite">true</atem:parameter>\n',
            "</atem:invoke>\n</atem:function_calls><|eot|>",
        ]
        backend = _MockBackend(script)
        cfg = ServerConfig(model_dir=str(HF_REFS_DIR), scheduler_mode="adaptive")
        app = create_app(cfg, backend=backend)

        await backend.startup()
        try:
            # 1. /health
            status, _, raw = await _asgi_request(app, "GET", "/health")
            self.assertEqual(status, 200)
            h = json.loads(raw)
            self.assertEqual(h["status"], "ok")
            self.assertEqual(h["model"], "local-glimmer-1.5")

            # 2. /v1/models
            status, _, raw = await _asgi_request(app, "GET", "/v1/models")
            self.assertEqual(status, 200)
            model_ids = [m["id"] for m in json.loads(raw)["data"]]
            self.assertIn("local-glimmer-1.5", model_ids)

            # 3. Streaming SSE /v1/chat/completions (exact OMP payload shape!)
            omp_payload = {
                "model": "local-glimmer-1.5",
                "messages": [
                    {"role": "system", "content": "You are OMP."},
                    {"role": "user", "content": "Write cfg.json"},
                ],
                "tools": SAMPLE_OMP_TOOLS,
                "tool_choice": "auto",
                "stream": True,
                "stream_options": {"include_usage": True},
                "max_tokens": 1024,
            }
            status, headers, raw = await _asgi_request(app, "POST", "/v1/chat/completions", json_body=omp_payload)
            self.assertEqual(status, 200)
            self.assertIn("text/event-stream", headers.get("content-type", ""))
            raw_lines = [line for line in raw.decode("utf-8").splitlines() if line.startswith("data: ")]

            self.assertEqual(raw_lines[-1], "data: [DONE]")
            chunks = [json.loads(line[6:]) for line in raw_lines[:-1]]

            # First chunk MUST carry role="assistant" alongside real payload (never empty role-only!)
            first_delta = chunks[0]["choices"][0]["delta"]
            self.assertEqual(first_delta["role"], "assistant")
            self.assertIn("reasoning_content", first_delta)

            # No chunk should ever mix reasoning_content + content or tool_calls
            reasoning_acc = ""
            content_acc = ""
            tc_args = ""
            tc_name = ""
            finish_reason = None
            usage_chunk = None

            for c in chunks:
                if c.get("usage") and c.get("choices") == []:
                    usage_chunk = c
                    continue
                ch = c["choices"][0]
                d = ch["delta"]
                active_channels = sum(1 for k in ("reasoning_content", "content", "tool_calls") if k in d)
                self.assertLessEqual(active_channels, 1, f"Mixed channels in one SSE frame: {d}")
                if "reasoning_content" in d:
                    reasoning_acc += d["reasoning_content"]
                if "content" in d:
                    content_acc += d["content"]
                if "tool_calls" in d:
                    for td in d["tool_calls"]:
                        if td.get("function", {}).get("name"):
                            tc_name = td["function"]["name"]
                        tc_args += td.get("function", {}).get("arguments", "")
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]

            self.assertEqual(reasoning_acc, "Plan: write config.json.")
            self.assertEqual(content_acc, "Creating file.")
            self.assertEqual(tc_name, "write_file")
            args_obj = json.loads(tc_args)
            self.assertEqual(args_obj, {"path": "cfg.json", "content": '{"k": 1, "ok": true}', "overwrite": True})
            self.assertEqual(finish_reason, "tool_calls")
            self.assertIsNotNone(usage_chunk)
            self.assertIn("cached_tokens", usage_chunk["usage"]["prompt_tokens_details"])
            self.assertGreater(usage_chunk["usage"]["completion_tokens_details"]["accepted_prediction_tokens"], 0)

            # 4. Non-streaming /v1/chat/completions (2nd request -> should show 96% cached_tokens!)
            nonstream_payload = dict(omp_payload, stream=False)
            status, _, raw = await _asgi_request(app, "POST", "/v1/chat/completions", json_body=nonstream_payload)
            self.assertEqual(status, 200)
            body = json.loads(raw)
            choice = body["choices"][0]
            self.assertEqual(choice["finish_reason"], "tool_calls")
            self.assertEqual(choice["message"]["reasoning_content"], "Plan: write config.json.")
            self.assertEqual(choice["message"]["content"], "Creating file.")
            self.assertEqual(len(choice["message"]["tool_calls"]), 1)
            self.assertEqual(
                json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]),
                {"path": "cfg.json", "content": '{"k": 1, "ok": true}', "overwrite": True},
            )
            self.assertGreater(body["usage"]["prompt_tokens_details"]["cached_tokens"], 0)

            # 5. /metrics (JSON + Prometheus)
            status, _, raw = await _asgi_request(app, "GET", "/metrics")
            self.assertEqual(status, 200)
            m = json.loads(raw)
            self.assertEqual(m["requests"]["total"], 2)
            self.assertGreater(m["throughput"]["live_decode_tok_s"], 0)
            self.assertGreater(m["speculative_decoding"]["live_draft_accept_rate"], 0)
            self.assertEqual(m["scheduler"]["mode"], "adaptive")
            self.assertEqual(len(m["vram_gpus"]), 1)

            status, _, raw_prom = await _asgi_request(app, "GET", "/metrics", query="format=prom")
            self.assertEqual(status, 200)
            prom_text = raw_prom.decode("utf-8")
            self.assertIn("glimmer_decode_tokens_per_second", prom_text)
            self.assertIn("glimmer_prefix_cache_hit_rate", prom_text)
        finally:
            await backend.shutdown()

    async def test_five_concurrent_agents_and_error_edge_cases(self) -> None:
        from glimmer_fast_server import ServerConfig, create_app, parse_args

        # Verify CLI parser defaults cleanly
        cli_cfg = parse_args(["--model-dir", str(HF_REFS_DIR), "--scheduler-mode", "tree16_priority"])
        self.assertEqual(cli_cfg.scheduler_mode, "tree16_priority")
        self.assertEqual(cli_cfg.default_reasoning_effort, "medium")
        self.assertEqual(cli_cfg.recurrent_checkpoint_interval_pp, 2048)

        # 5 concurrent streaming agents in all 3 modes
        script = [
            " to=self<|message|>Quick check.<|eom|>",
            "<|start|>assistant to=user<|message|>All good!<|eot|>",
        ]
        for mode in ("adaptive", "tree16_priority", "continuous_batch"):
            backend = _MockBackend(script)
            cfg = ServerConfig(model_dir=str(HF_REFS_DIR), scheduler_mode=mode, max_concurrent=5)
            app = create_app(cfg, backend=backend)
            await backend.startup()
            try:
                async def call_agent(i: int):
                    payload = {
                        "model": "local-glimmer-1.5",
                        "messages": [
                            {"role": "system", "content": "Shared OMP prompt"},
                            {"role": "user", "content": f"Agent {i} ping"},
                        ],
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    }
                    st, _, raw = await _asgi_request(app, "POST", "/v1/chat/completions", json_body=payload)
                    self.assertEqual(st, 200)
                    lines = [l for l in raw.decode("utf-8").splitlines() if l.startswith("data: ")]
                    self.assertEqual(lines[-1], "data: [DONE]")
                    content = ""
                    for l in lines[:-1]:
                        c = json.loads(l[6:])
                        if c.get("choices"):
                            content += c["choices"][0]["delta"].get("content", "")
                    self.assertEqual(content, "All good!")

                await asyncio.gather(*(call_agent(i) for i in range(5)))
                st, _, mraw = await _asgi_request(app, "GET", "/metrics")
                self.assertEqual(st, 200)
                m = json.loads(mraw)
                self.assertEqual(m["requests"]["total"], 5)
                if mode == "tree16_priority":
                    self.assertEqual(m["scheduler"]["peak_active_jobs"], 1)
            finally:
                await backend.shutdown()

        # Test repetition stop + context_length_exceeded + truncated tool call on max_new_tokens
        rep_backend = _MockBackend([" to=user<|message|>loop loop loop"], eos_reason="loop_detected")
        rep_app = create_app(ServerConfig(model_dir=str(HF_REFS_DIR), max_seq_len=500), backend=rep_backend)
        await rep_backend.startup()
        try:
            st, _, raw = await _asgi_request(
                rep_app,
                "POST",
                "/v1/chat/completions",
                json_body={"model": "local-glimmer-1.5", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            )
            self.assertEqual(st, 200)
            lines = [l for l in raw.decode("utf-8").splitlines() if l.startswith("data: ")]
            finish_chunk = json.loads(lines[-2][6:])
            self.assertEqual(finish_chunk["choices"][0]["finish_reason"], "repetition")
            self.assertEqual(finish_chunk["choices"][0]["stop_reason"], "repetition_detected")

            # Oversized prompt -> 400 context_length_exceeded before SSE commit
            st, _, raw = await _asgi_request(
                rep_app,
                "POST",
                "/v1/chat/completions",
                json_body={"model": "local-glimmer-1.5", "messages": [{"role": "user", "content": "x" * 5000}], "stream": True},
            )
            self.assertEqual(st, 400)
            self.assertEqual(json.loads(raw)["error"]["code"], "context_length_exceeded")

            # Invalid reasoning_effort -> 400
            st, _, raw = await _asgi_request(
                rep_app,
                "POST",
                "/v1/chat/completions",
                json_body={"model": "local-glimmer-1.5", "reasoning_effort": "bogus", "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(st, 400)
        finally:
            await rep_backend.shutdown()

        # Truncated tool call on max_new_tokens -> valid JSON closure + finish_reason="length"
        trunc_backend = _MockBackend(
            [' to=write_file<|message|><atem:function_calls>\n<atem:invoke name="write_file">\n<atem:parameter name="path">a.py</atem:parameter>\n<atem:parameter name="content">def f():\n    pass'],
            eos_reason="max_new_tokens",
        )
        trunc_app = create_app(ServerConfig(model_dir=str(HF_REFS_DIR)), backend=trunc_backend)
        await trunc_backend.startup()
        try:
            st, _, raw = await _asgi_request(
                trunc_app,
                "POST",
                "/v1/chat/completions",
                json_body={"model": "local-glimmer-1.5", "messages": [{"role": "user", "content": "write"}], "tools": SAMPLE_OMP_TOOLS, "stream": False},
            )
            self.assertEqual(st, 200)
            body = json.loads(raw)
            self.assertEqual(body["choices"][0]["finish_reason"], "length")
            tc = body["choices"][0]["message"]["tool_calls"][0]
            self.assertEqual(json.loads(tc["function"]["arguments"]), {"path": "a.py", "content": "def f():\n    pass"})
        finally:
            await trunc_backend.shutdown()


if __name__ == "__main__":
    unittest.main(verbosity=2)
