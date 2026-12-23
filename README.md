# Glimmer 1.5 30B on two RTX 3080s

Run **Muse-Glimmer-1.5-30B** on two **10 GB RTX 3080s** with an OpenAI-compatible API, streaming tool calls, and a **131,072-token context window**. The server handles up to **10 concurrent clients** sharing one context pool.

This [ExLlamaV3](https://github.com/turboderp-org/exllamav3) fork uses DFlash-2 speculative decoding and CUDA kernels tuned for Ampere. The two GPUs can run on PCIe 4.0 ×16 and ×4 without GPU-to-GPU peer access.

## Streaming performance

End-to-end throughput in **completion tokens per second**, measured over HTTP on short prompts. Multi-client rates are totals across all active streams.

| Concurrent clients | Medium reasoning | Low reasoning |
|---:|---:|---:|
| 1 | 150.8 | 170.1 |
| 5 | 258.8 | 277.6 |
| 10 | 269.7 | 272.2 |

- **Long conversations:** A follow-up that reused 52,224 cached tokens started streaming in **0.27 s** and delivered **201.1 tokens/s** at low reasoning effort.
- **Switching back to one client:** Immediately after a ten-client burst, the next solo request started streaming in **0.31 s** at medium effort and **0.36 s** at low effort.

<details>
<summary>Benchmark method and hardware</summary>

The [HTTP benchmark](benchmarks/bench_http_fleet.py) uses a 64-token warm-up, temperature 0, and a 256-token output cap for the table. The single-client rate pools four sequential requests: code, editing, JSON, and prose. Concurrent runs divide total completion tokens by elapsed time through the last stream. The timer includes queuing, prompt processing, and streaming. Completion counts include reasoning tokens.

The long-context test uses a separate code prompt. Processing the initial prompt took 17.37 s. The follow-up used a 512-token output cap. Time to first text includes the first streamed reasoning or answer text.

Test system: two RTX 3080 10 GB cards, PCIe 4.0 ×16/×4, 32 GiB system RAM, Ubuntu 24.04, Python 3.12, CUDA Toolkit 13.4, and PyTorch 2.16 with CUDA 13.2.

</details>

## Quick start

Use Linux with two RTX 3080 10 GB cards, 32 GiB of system RAM, an NVIDIA driver, the CUDA Toolkit, and a C++17 compiler. Download both EXL3 checkpoints into separate directories:

| Role | Checkpoint |
|---|---|
| Target | `Honkware/Muse-Glimmer-1.5-30B-exl3-4.0bpw` |
| DFlash-2 drafter | `aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed` |

### 1. Build the CUDA extension and native drivers

```bash
git clone https://github.com/ethanprince4/glimmer-dual-3080-super.git
cd glimmer-dual-3080-super
python3.12 -m venv .venv
source .venv/bin/activate

export CUDA_HOME=/usr/local/cuda-13.4
export PATH="$CUDA_HOME/bin:$PATH"
python -m pip install -U pip 'setuptools>=77' wheel ninja
python -m pip install torch --index-url https://download.pytorch.org/whl/cu132
python -m pip install starlette uvicorn uvloop orjson httptools jinja2
TORCH_CUDA_ARCH_LIST="8.6" MAX_JOBS=8 python -m pip install --no-build-isolation -e .

chmod +x native_drivers/build_linux.sh scripts/launch-glimmer-super.sh
./native_drivers/build_linux.sh
```

### 2. Start the server

Set the model paths to the directories containing each checkpoint's `config.json`. This example listens on localhost.

```bash
export MODEL_DIR=/path/to/Muse-Glimmer-1.5-30B-exl3-4.0bpw
export DRAFT_MODEL_DIR=/path/to/aktor-assistant-4.0bpw-mixed
HOST=127.0.0.1 ./scripts/launch-glimmer-super.sh
```

### 3. Connect a client

Set your client's base URL to `http://127.0.0.1:18085/v1` and model to `local-glimmer-1.5`. To try a streaming request from another terminal:

```bash
curl -N http://127.0.0.1:18085/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "local-glimmer-1.5",
    "messages": [{"role": "user", "content": "Write a Python iterator that reads a file in chunks."}],
    "reasoning_effort": "low",
    "stream": true
  }'
```

The server defaults to `medium` reasoning effort. Use `/health` for readiness, `/v1/models` for model discovery, and `/metrics` for throughput and cache statistics.

Run `.venv/bin/python benchmarks/bench_http_fleet.py` from the repository root to reproduce the benchmark. See the [launcher](scripts/launch-glimmer-super.sh) for configuration and the [systemd unit](scripts/glimmer-super.service) for running it as a service.

## How the two GPUs share the work

| GPU | PCIe link | Work |
|---|---|---|
| RTX 3080 #0 | ×16 | Target layers 0–31 |
| RTX 3080 #1 | ×4 | Target layers 32–51, output head, and DFlash-2 drafter |

**One client.** The [native decode driver](exllamav3/generator/native_tree.py) verifies a tree of 16 candidate tokens at a time. [Shadow lookahead](native_drivers/shadow_promote/shadow_promote_sm86.cu) lets GPU 0 start the next step while GPU 1 finishes verification.

**Multiple clients.** The [scheduler](exllamav3/generator/pingpong_fleet.py) divides requests into two groups. GPU 0 can process one group while GPU 1 finishes the other. A [pinned host-memory relay](native_drivers/dual_lane_relay/dual_lane_relay.cu) transfers activations between the cards.

**Streaming and context reuse.** A [dedicated worker](exllamav3/generator/async_generator.py) drives generation while the [HTTP server](server/glimmer_fast_server.py) batches and streams results. The shared GPU cache uses 4-bit keys and values. The [host cache](server/host_kv_tier.py) keeps reusable prefixes in up to 14 GiB of system RAM.

**Ampere kernels.** The `sm_86` implementation includes [register-staged matrix multiplication](exllamav3/exllamav3_ext/quant/exl3_gemm_reg_m16.cu), [pipelined projections](exllamav3/exllamav3_ext/astra86/k4_pipeline.cu), [Tensor Core tree attention](exllamav3/exllamav3_ext/overfit/glimmer_tree_attn_sm86_tc.cu), and [Triton prompt processing](exllamav3/modules/attention_fn/triton_paged.py).

## Credits and license

Built on [ExLlamaV3 v1.7.5](https://github.com/turboderp-org/exllamav3/tree/v1.7.5) under the [MIT license](LICENSE). Thanks to [danbunnell](https://github.com/turboderp-org/exllamav3/issues/804) for the register-staged GEMM and Tree-16 prototypes, and to the contributors to [ExLlamaV3 PR #819](https://github.com/turboderp-org/exllamav3/pull/819) for Ampere FP16 prefill.
