#!/usr/bin/env python3
"""Comprehensive live HTTP verification for Glimmer-Super (Fixes A-D + 500 Defrag Fix)."""
import concurrent.futures
import json
import sys
import time
import urllib.request

URL = "http://127.0.0.1:18085/v1/chat/completions"
METRICS_URL = "http://127.0.0.1:18085/metrics"

PROMPTS = [
    ("code", "Write a complete Python implementation of an LRU cache with TTL expiration and type annotations."),
    ("edit", "Refactor this Python function to add a tag='v2' key to every accepted record and return the exact same structure:\n```python\ndef process_records(records, threshold=0.75):\n    accepted, rejected = [], []\n    for item in records:\n        score = float(item.get('score', 0.0))\n        (accepted if score >= threshold else rejected).append({'id': item['id'], 'name': item['name'], 'score': score})\n    return {'accepted': accepted, 'rejected': rejected, 'total': len(records)}\n```"),
    ("json", "Output a valid JSON array of 10 server health metrics with keys id, host, cpu_pct, mem_gb, gpu_temp_c, status. JSON only."),
    ("prose", "Explain in two short paragraphs how speculative decoding with a draft tree speeds up LLM inference without hurting output quality."),
    ("bash", "Write a concise bash script that monitors disk usage on /var and /data, logs a timestamped warning if usage exceeds 85%, and rotates logs weekly."),
    ("sql", "Write PostgreSQL DDL and two indexed queries for a multi-tenant job queue supporting priority ordering, worker leases, and dead-letter retries."),
    ("ts", "Write a compact TypeScript async semaphore class with acquire(), release(), and run<T>(fn) plus an optional timeoutMs parameter."),
    ("cuda", "Briefly explain why register-staged small-M GEMM kernels outperform generic shared-memory tiled GEMM kernels on NVIDIA sm_86 GPUs when M<=16."),
    ("debug", "A Python asyncio worker pool hangs under high load when tasks raise CancelledError inside a finally block. Explain the exact cause and fix concisely."),
    ("arch", "Summarize the trade-offs between tensor parallelism and pipeline parallelism across two GPUs connected over an asymmetric PCIe Gen4 x16 + x4 link."),
]

def one_req(tag, prompt, max_tokens=256, effort="medium", temp=0.0, sys_prompt=None):
    payload = json.dumps({
        "model": "local-glimmer-1.5",
        "messages": [
            {"role": "system", "content": sys_prompt or "You are a concise, accurate systems engineering assistant."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temp,
        "reasoning_effort": effort,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")
    req = urllib.request.Request(URL, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    ttft = None
    comp_toks = 0
    timings = {}
    frames = 0
    chunks_txt = []
    with urllib.request.urlopen(req, timeout=240) as resp:
        assert resp.status == 200, f"HTTP {resp.status}"
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            frames += 1
            obj = json.loads(data)
            if obj.get("usage") and obj["usage"].get("completion_tokens"):
                comp_toks = int(obj["usage"]["completion_tokens"])
            if obj.get("timings"):
                timings = obj["timings"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunks_txt.append(txt)
    dt = time.perf_counter() - t0
    full = "".join(chunks_txt)
    if comp_toks == 0:
        comp_toks = max(1, len(full) // 4)
    decode_s = max(1e-4, dt - (ttft or 0.0))
    return {
        "tag": tag, "toks": comp_toks, "dt": dt, "ttft": ttft or dt,
        "wall_tps": comp_toks / dt, "dec_tps": comp_toks / decode_s,
        "srv_tps": timings.get("predicted_per_second", 0.0),
        "prefill_ms": timings.get("prompt_ms", 0.0),
        "cache_n": timings.get("cache_n", 0),
        "frames": frames, "len": len(full), "ok": len(full) > 20,
    }

def run_batch(n, effort="medium", max_tokens=256):
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        futs = [ex.submit(one_req, tag, pr, max_tokens, effort, 0.0) for tag, pr in PROMPTS[:n]]
        res = [f.result() for f in futs]
    dt = time.perf_counter() - t0
    tot = sum(r["toks"] for r in res)
    ok = sum(1 for r in res if r["ok"])
    max_ttft = max(r["ttft"] for r in res)
    min_ttft = min(r["ttft"] for r in res)
    avg_ttft = sum(r["ttft"] for r in res) / len(res)
    dec_wall = max(1e-4, dt - avg_ttft)
    return {
        "agg_wall": tot / dt, "agg_dec": tot / dec_wall, "tot": tot, "dt": dt,
        "ok": ok, "avg_ttft": avg_ttft, "max_ttft": max_ttft, "res": res,
    }

# Warmup
print("=== WARMUP ===", flush=True)
w = one_req("warmup", PROMPTS[0][1], 64, "low", 0.0)
print(f"Warmup: {w['toks']} tok in {w['dt']:.2f}s ({w['wall_tps']:.1f} wall / {w['dec_tps']:.1f} dec tok/s, frames={w['frames']})", flush=True)

for eff in ("medium", "low"):
    print(f"\n=== SHORT-CONTEXT HTTP SUITE (effort={eff}) ===", flush=True)
    s_res = [one_req(tag, pr, 256, eff, 0.0) for tag, pr in PROMPTS[:4]]
    s_wall = sum(r["toks"] for r in s_res) / sum(r["dt"] for r in s_res)
    s_dec = sum(r["toks"] for r in s_res) / sum(max(1e-4, r["dt"] - r["ttft"]) for r in s_res)
    detail = ", ".join(f"{r['tag']}={r['wall_tps']:.1f}(dec={r['dec_tps']:.1f},f={r['frames']})" for r in s_res)
    b5 = run_batch(5, eff, 256)
    b10 = run_batch(10, eff, 256)
    # Also test 10 -> 1 parked native_tree resume right after 10-agent burst!
    post1 = one_req("post10_code", PROMPTS[0][1], 256, eff, 0.0)
    print(f"  1-Agent  : {s_wall:6.1f} wall / {s_dec:6.1f} dec tok/s | {detail}", flush=True)
    print(f"  5-Agents : {b5['agg_wall']:6.1f} wall ({b5['agg_wall']/5:5.1f}/ea) | {b5['agg_dec']:6.1f} dec ({b5['agg_dec']/5:5.1f}/ea) | ttft={b5['avg_ttft']:.2f}s, ok={b5['ok']}/5", flush=True)
    print(f"  10-Agents: {b10['agg_wall']:6.1f} wall ({b10['agg_wall']/10:5.1f}/ea) | {b10['agg_dec']:6.1f} dec ({b10['agg_dec']/10:5.1f}/ea) | ttft={b10['avg_ttft']:.2f}s, ok={b10['ok']}/10", flush=True)
    print(f"  Post-10x 1-Agent resume: {post1['wall_tps']:6.1f} wall / {post1['dec_tps']:6.1f} dec tok/s (ttft={post1['ttft']:.2f}s)", flush=True)

# Long-context 52K-token test (realistic coding agent session turn)
print("\n=== LONG-CONTEXT 52K-TOKEN REAL T3 TEST ===", flush=True)
# Build ~50K tokens of realistic varied Python/config text
blocks = []
for i in range(620):
    blocks.append(f"# Module section {i:04d}: service_worker_{i}\ndef handle_request_{i}(payload: dict, timeout_ms: int = {100 + (i % 50) * 10}) -> dict:\n    status = 'ok' if payload.get('valid', True) else 'retry'\n    return {{'id': {i}, 'status': status, 'latency_ms': timeout_ms / 10.0, 'worker': 'node_{i % 16}'}}\n")
big_ctx = "\n".join(blocks)
r_cold = one_req("long52k_cold", "Summarize what the module sections above do in 120 words.", 180, "low", 0.0, sys_prompt=big_ctx)
print(f"  52K Cold Prefill + 180 tok: ttft={r_cold['ttft']:.2f}s (prefill={r_cold['prefill_ms']/1000:.2f}s) | dec={r_cold['dec_tps']:.1f} tok/s (srv={r_cold['srv_tps']:.1f}) | wall={r_cold['wall_tps']:.1f} tok/s", flush=True)
r_warm = one_req("long52k_warm", "Now write a concise 500-token Python test harness covering handle_request_0 through handle_request_5 with edge cases.", 512, "low", 0.0, sys_prompt=big_ctx)
print(f"  52K Warm Cache + 512 tok : cache={r_warm['cache_n']} | ttft={r_warm['ttft']:.2f}s | dec={r_warm['dec_tps']:.1f} tok/s (srv={r_warm['srv_tps']:.1f}) | wall={r_warm['wall_tps']:.1f} tok/s", flush=True)

# Print final /metrics snapshot
m = json.loads(urllib.request.urlopen(METRICS_URL, timeout=5).read().decode())
print("\n=== FINAL /metrics ===", flush=True)
print("  requests:", m["requests"])
print("  throughput:", m["throughput"])
print("  json_encoder:", m["engine"]["json_encoder"])
print("  vram_gpus:", [(g["device"], g["used_gb"], g["free_gb"]) for g in m["vram_gpus"]])
print("  engine_stats:", {k: m["prefix_cache"]["engine_stats"][k] for k in ("used_tokens", "cached_tokens", "free_tokens", "alloc_pages", "hit_rate")})
