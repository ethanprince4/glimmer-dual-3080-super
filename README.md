# Glimmer Dual-3080 Super-Server (ExLlamaV3 `sm_86` Fork)

> **Experimental, hardware-specific ExLlamaV3 `v1.7.5` fork** built to push **Muse-Glimmer-1.5-30B (EXL3 4.0 bpw)** + **DFlash-2 Tree-16 speculative decoding** on **2× RTX 3080 10GB (`sm_86`)** over an **asymmetric PCIe Gen4 x16 + x4 link with ZERO P2P**.

Built on top of [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3) (`v1.7.5`).

---

## Live End-to-End HTTP Benchmarks

Measured via [benchmarks/bench_http_fleet.py](benchmarks/bench_http_fleet.py) against the live OpenAI-compatible HTTP SSE server (`glimmer_fast_server.py`, `uvloop` + `orjson` + `httptools`) on Ubuntu 24.04, CUDA 13.4, Dual RTX 3080 10GB (`GLIMMER_K_SPLIT=32`, 131K Q4,4 VRAM KV + 14 GiB Host-RAM KV tier):

- **Target checkpoint:** `Honkware/Muse-Glimmer-1.5-30B-exl3-4.0bpw`
- **Drafter checkpoint:** `aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed`

**Short prompts, aggregate HTTP wall tok/s.** Each column is one complete run of the same workload, not the best result per prompt. The benchmark uses a 64-token warm-up, temperature 0 and a 256-token output cap. With one client it pools four sequential requests (code, edit, JSON, prose). With five or ten it divides all completion tokens by elapsed time until the last stream finishes. This includes prompt processing, queueing and streaming. Completion counts include reasoning tokens.

| Reasoning effort | Clients | Before VRAM fix | After VRAM fix | After per client¹ |
|---|---:|---:|---:|---:|
| Medium | 1 | 150.4 | **150.8** | 150.8 |
| Medium | 5 | 240.7 | **258.8** | 51.8 |
| Medium | 10 | 264.1 | **269.7** | 27.0 |
| Low | 1 | 170.9 | **170.1** | 170.1 |
| Low | 5 | 275.9 | **277.6** | 55.5 |
| Low | 10 | 291.6 | **272.2** | 27.2 |

¹ Aggregate rate divided by concurrency, not a guarantee for any individual stream. The script also prints a decode estimate that subtracts time to first text; it is not the wall rate. Two additional 10-client low-effort bursts after the fix measured 256.9, 287.5 aggregate wall tok/s.

**Separate checks in the post-fix run** (43 requests, no errors or cancellations):

- **52K prefix, low effort:** cold prefill took 17.37 s (previously 15.40 s). Reusing 52,224 cached tokens gave **201.1 wall tok/s** with 0.27 s to first text (512-token cap; previously 201.4 wall tok/s).
- **One client immediately after a 10-client burst:** 0.31 s to first text at medium effort and 0.36 s at low effort. These requests are excluded from the table.

**VRAM regression exercise (separate from the timed suite):** issue prompt lengths with `(prompt_tokens - 1) % 256` spanning 1–64, twice each in batches of up to ten. The repeated short final pages previously allowed per-layer graph creation during prefill. All 128 HTTP streams returned the expected answer and normal stop, without allocator mapping warnings or CUDA OOMs. A separate 130,880-token cold request and 130,881-token follow-up both succeeded; the second reused 130,816 tokens.

> **Honest caveat:** These numbers are tightly overfit to **Dual RTX 3080 10GB (`sm_86`)** and the **Muse-Glimmer-1.5-30B** architecture (`H=6656`, 52 layers, hybrid SWA + Global attention, DFlash-2 Tree-16). Expect tuning or fallbacks on other GPUs or model shapes.

---

## Architecture Overview

```
                    ┌──────────────────────────────────────────┐
   OpenAI Clients   │  glimmer_fast_server.py                  │
   (1..10 agents) ──►  uvloop + httptools + orjson + coalesced │
                    │  SSE + Prefix-Aware Scheduler + 14 GiB   │
                    │  Host-RAM KV Tier                        │
                    └────────────────────┬─────────────────────┘
                                         │ Dedicated GPU Worker Thread
                                         │ (EXL3_ASYNC_GPU_THREAD=1)
                    ┌────────────────────▼─────────────────────┐
                    │  ExLlamaV3 Engine (sm_86 Super-Stack)    │
                    ├─────────────────────┬────────────────────┤
                    │ bsz = 1 Fast Path   │ bsz = 2..10 Fleet  │
                    │ Native C++ Mega-    │ Alternating Dual-  │
                    │ Graph + Shadow GPU0 │ GPU Ping-Pong      │
                    │ Lookahead + O(1)    │ Relay (Zero P2P,   │
                    │ SAM + Graph Parking │ 2.1 MB Pinned RAM) │
                    └──────────┬──────────┴──────────┬─────────┘
                               ▼                     ▼
                ┌─────────────────────────┐ ┌─────────────────────────┐
                │ RTX 3080 #0 (PCIe x16)  │ │ RTX 3080 #1 (PCIe x4)   │
                │ Layers 0..31 (K=32)     │ │ Layers 32..51 + LM Head │
                │ Pipe86 K4 + Overfit M16 │ │ + DFlash-2 Tree-16      │
                │ + TC Tree-16 Attention  │ │ + Fused Verify/Sampler  │
                └─────────────────────────┘ └─────────────────────────┘
```

### Key Additions Over Stock ExLlamaV3 `v1.7.5`

1. **Dedicated GPU Worker Thread & Round-Batched SSE (`exllamav3/generator/async_generator.py`)**
   - Decouples `Generator.iterate()` onto a dedicated worker thread (`EXL3_ASYNC_GPU_THREAD=1`) with coalesced cross-thread wakeups and `AsyncJob.iter_batches()`.
   - Eliminates event-loop / JSON serialization stalls between GPU decode steps (reduced 10-client CPU overhead from ~83% to ~2.2% in stub testing).
2. **Custom `sm_86` CUDA Kernels (`exllamav3/exllamav3_ext/overfit/`, `astra86/`, `quant/`)**
   - Register-staged `M<=16` EXL3 GEMM (`exl3_gemm_reg_m16.cu`, `glimmer_reg_m16_overfit.cu`) and `cp.async` triple-buffered K=4 QKVG/linear pipelines with `L2::evict_first` (`k4_pipeline.cu`, `sol_bw_l2_pipe86.cu`).
   - Fused sandwich RMSNorm / DynConv / RoPE (`glimmer_fused_norms.cu`, `astra86_conv.cu`), compact exact verify head (`astra86_head.cu`), and double-buffered Tensor-Core Tree-16 attention (`astra86_tree_attn.cu`, `glimmer_tree_attn_sm86_tc.cu`).
   - DFlash-2 coalesced SOL kernels (`dflash2_sol_kernels.cu`) and Ampere FP16-accumulate Triton prefill (`triton_paged.py`, upstream PR #819).
3. **Native C++ Mega-Graph Driver + Shadow Lookahead (`native_drivers/native_decode_driver/`, `native_drivers/shadow_promote/`, `exllamav3/generator/native_tree.py`)**
   - Drives Tree-16 draft → GPU0 → GPU1 → fused verify inside a single C++ loop with zero per-step Python overhead.
   - `shadow_promote_sm86.cu` speculatively overlaps GPU0's next step with GPU1's verify using 2 borrowed scratch pages and 1 idle SWA slot (zero extra KV VRAM).
   - `SAM32Index` (`shadow_lookahead_runtime.py`) replaces `O(N)` suffix scans with `O(1)` incremental rolling hashes (cutting 52K-context decode overhead dramatically), and `EXL3_NATIVE_PARK=1` parks captured graphs across fleet bursts and page-table defrags without recapture.
4. **Alternating Dual-GPU Ping-Pong Fleet (`native_drivers/dual_lane_relay/`, `exllamav3/generator/pingpong_fleet.py`)**
   - Splits 2–10 concurrent agents into two cohorts (Lane 0 / Lane 1) ping-ponged across GPU 0 and GPU 1 over 2.13 MB portable pinned host staging (`dual_lane_relay.cu`) — requires **zero P2P** and hides the asymmetric PCIe x4 boundary transfer.
5. **Production OpenAI Server + Host-RAM KV Tier (`server/`)**
   - `glimmer_fast_server.py`: OpenAI `/v1/chat/completions` (streaming SSE + tool calls + `reasoning_effort`), `/v1/models`, `/health`, `/metrics`.
   - `direct_loader_glimmer3080.py`: `GLIMMER_K_SPLIT=32` with a cumulative PyTorch reservation limit on each GPU. Leaves 416 MiB of post-load free space outside that budget for native CUDA growth, not a guarantee of 416 MiB remaining free during generation.
   - `exllamav3/model/model_ls.py`: prompt sections run the native attention and gated MLP kernels without creating per-length CUDA graphs. The thread-local guard is restored even on exceptions; decode still uses graphs.
   - `host_kv_tier.py`: 14 GiB pinned+paged host-RAM KV prefix tier for multi-agent session switching.
   - `glimmer_scheduler.py`, `glimmer_parser.py`, `glimmer_template.py`: Schema-aware tool-call parser, byte-identical multi-agent prefix renderer, and burst-coalescing scheduler.

---

## Requirements & Setup (Linux `sm_86`)

- **Hardware:** 2× NVIDIA RTX 3080 10GB (`sm_86`, Ampere) + ≥32 GiB system RAM (for the 14 GiB Host-RAM KV tier).
- **Software:** Ubuntu 24.04 (or similar Linux), CUDA Toolkit 13.x (tested on CUDA 13.4), Python 3.12, PyTorch with CUDA support, `uvloop`, `orjson`, `httptools`, `uvicorn`, `starlette`, `jinja2`.

### 1. Build the ExLlamaV3 CUDA Extension

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128  # match your CUDA toolkit
pip install starlette uvicorn uvloop orjson httptools jinja2 numpy safetensors tokenizers

TORCH_CUDA_ARCH_LIST="8.6" MAX_JOBS=8 pip install --no-build-isolation -e .
```

### 2. Build the Standalone Native CUDA Drivers

```bash
# Set executable permissions even if the checkout did not preserve them.
chmod +x native_drivers/build_linux.sh scripts/launch-glimmer-super.sh
CUDA_HOME=/usr/local/cuda-13.4 ./native_drivers/build_linux.sh
```

This compiles `dual_lane_relay.so`, `native_decode_driver.so`, and `shadow_promote_sm86.so` into `exllamav3/generator/` and runs the C++ CPU unit tests.

### 3. Run the Server

```bash
export MODEL_DIR=/path/to/Muse-Glimmer-1.5-30B-exl3-4.0bpw
export DRAFT_MODEL_DIR=/path/to/aktor-assistant-4.0bpw-mixed
./scripts/launch-glimmer-super.sh
```

An example systemd unit is included at [scripts/glimmer-super.service](scripts/glimmer-super.service).

### 4. Run Tests & Live Benchmark

```bash
# CPU-only server & integration unit tests
python server/test_glimmer_server.py
python server/test_super_server.py

# Live HTTP benchmark (against running server on localhost:18085)
python benchmarks/bench_http_fleet.py
```

---

## Credits & License

- **Base Engine:** [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3) (MIT License) — this repository is a fork of ExLlamaV3 `v1.7.5` and preserves the upstream MIT license ([LICENSE](LICENSE)).
- **`sm_86` Register-Staged GEMM & Tree-16 Inspiration:** [`danbunnell`](https://github.com/turboderp-org/exllamav3/issues/804) (`EXL3_REG_M16` and DFlash-2 Tree-16 prototypes) and ExLlamaV3 PR #819 (Ampere FP16-accumulate Triton prefill).
- **Checkpoints Tested:** `Honkware/Muse-Glimmer-1.5-30B-exl3-4.0bpw` and `aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed`.
