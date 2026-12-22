#!/usr/bin/env bash
# Launch script for Glimmer 1.5 30B ExLlamaV3 Super-Server on Dual RTX 3080 10GB (Linux).
#
# Override paths via environment variables:
#   REPO_ROOT       - Path to this repository (default: auto-detected from script location)
#   VENV_DIR        - Python virtual environment (default: ${REPO_ROOT}/.venv)
#   CUDA_HOME       - CUDA toolkit path (default: /usr/local/cuda)
#   MODEL_DIR       - Target EXL3 4.0bpw model directory (REQUIRED)
#   DRAFT_MODEL_DIR - DFlash-2 EXL3 drafter model directory (REQUIRED)
#   HOST            - Bind address (default: 0.0.0.0)
#   PORT            - HTTP port (default: 18085)
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
VENV_DIR="${VENV_DIR:-${REPO_ROOT}/.venv}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to your Muse-Glimmer-1.5-30B EXL3 checkpoint directory}"
DRAFT_MODEL_DIR="${DRAFT_MODEL_DIR:?Set DRAFT_MODEL_DIR to your DFlash-2 EXL3 drafter directory}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-18085}"
MODEL_ALIAS="${MODEL_ALIAS:-local-glimmer-1.5}"

export CUDA_HOME
export PATH="${CUDA_HOME}/bin:${VENV_DIR}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/server"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128,garbage_collection_threshold:0.80

# Balanced Dual-3080 K=32 split (~944 MiB GPU0 / ~894 MiB GPU1 steady free -> eliminates GPU1 OOM thrash)
export GLIMMER_K_SPLIT="${GLIMMER_K_SPLIT:-32}"
# Ampere sm_86 FP16-accumulate Triton prefill (+12-16% long-context prefill)
export EXL3_PREFILL_FP16_ACC="${EXL3_PREFILL_FP16_ACC:-1}"

# Custom sm_86 overfit GEMM/MLP/head + Pipe86 K4 QKVG + L2::evict_first + DFlash-2 SOL kernels
export EXL3_REG_M16=1
export EXL3_RAW_HEAD=1
export EXL3_DFLASH2_RAW_HEAD=1
export EXL3_DFLASH2_TREE=16
export EXL3_DFLASH2_HYBRID_TREE=1
export EXL3_DFLASH2_HOST_CB=1
# Keep disabled: legacy async_p2p_bridge conflicts with PyTorch CUDACachingAllocator cross-stream ordering
# during PrefillPipeline. Both native_tree and pingpong_fleet use their own dedicated native relays.
export EXL3_ASYNC_BRIDGE=0
export EXL3_BC_ATTN=1
export EXL3_PREFILL_SUB_CHUNK=2048

export EXL3_GLIMMER_OVERFIT_ALL=1
export EXL3_GLIMMER_OVERFIT_MLP=1
export EXL3_GLIMMER_OVERFIT_DRAFT_MLP=0
export EXL3_GLIMMER_SPARSE_I8=0
export EXL3_GLIMMER_VERIFY_HEAD=1
export EXL3_GLIMMER_TC_ATTN=1
export EXL3_GLIMMER_FUSED_NORMS=1
export EXL3_PIPE86_QKVG=1
export EXL3_PIPE86_LINEAR=1
export EXL3_PIPE86_SOL=1
export EXL3_L2_EVICT_FIRST=1
export EXL3_L2_PERSIST_MB=3
export EXL3_DFLASH2_SOL=1
export EXL3_SPARSE_MLP_THRESH=0

# Native C++ Mega-Graph + Shadow Lookahead + O(1) SAM + Graph Parking (single-agent fast path)
export EXL3_NATIVE_DRIVER=1
export EXL3_NATIVE_TREE=1
export EXL3_SHADOW_LOOKAHEAD=1
export EXL3_BURST_MODE=0
export EXL3_BURST_STEPS=0
export EXL3_NATIVE_FLUSH=32
export EXL3_NATIVE_PARK=1
export EXL3_NATIVE_PREFER_OVER_OPT=1

# Dedicated GPU worker thread + coalesced SSE + burst admission (uvloop + orjson + httptools)
export EXL3_ASYNC_GPU_THREAD=1
export GLIMMER_BURST_COALESCE_MS=8
export GLIMMER_DISCONNECT_CHECK_MS=50

# Alternating Dual-GPU Ping-Pong Fleet (multi-agent fast path, 2-10 concurrent agents)
export EXL3_REG_M64_REUSE=0
export EXL3_PACKED_TREE_ROWS=60
export EXL3_PACKED_UNIFORM=1
export EXL3_PINGPONG_FLEET=1
export EXL3_PINGPONG_UNIFORM=1
export EXL3_PINGPONG_SYNC_FENCE=0
export EXL3_PINGPONG_CUDA_GRAPH=0
export EXL3_PINGPONG_GRAPH_VALIDATE=2
export EXL3_PINGPONG_LAZY_DRAFT_SYNC=1
export EXL3_PINGPONG_SOFT_RELEASE=1
export EXL3_PINGPONG_AUTO_BUDGET=1
export EXL3_PINGPONG_MIN_JOBS=2
export GLIMMER_SCHEDULER_MODE=packed_fleet
export GLIMMER_PREFILL_COOLDOWN=0
export GLIMMER_SHARED_CHUNK_SIZE=2048

export EXL3_OPT_TREE=0
export EXL3_ZE_MARGIN=0
export EXL3_SAM_MAX_DRAFT=0

exec "${VENV_DIR}/bin/python" "${REPO_ROOT}/server/glimmer_fast_server.py" \
  --model-dir "${MODEL_DIR}" \
  --draft-model-dir "${DRAFT_MODEL_DIR}" \
  --model-alias "${MODEL_ALIAS}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --max-seq-len 131072 \
  --cache-size 131072 \
  --cache-mode 4,4 \
  --draft-cache-mode 4,4 \
  --chunk-size 2048 \
  --shared-chunk-size 2048 \
  --host-kv-gib 14 \
  --host-kv-pinned-gib 4 \
  --host-kv-headroom-gib 6 \
  --max-concurrent 10 \
  --batch-promote-wait-ms 0 \
  --batch-promote-depth 2 \
  --default-reasoning-effort medium \
  --default-max-tokens 8192
