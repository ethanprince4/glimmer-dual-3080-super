#!/usr/bin/env python3
"""
direct_loader_glimmer3080.py

Custom Direct-Allocation Loader & Placement Solver overfitted for:
  - Target : Honkware/Muse-Glimmer-1.5-30B-exl3-4.0bpw (or any EXL3 Muse-Glimmer-1.5-30B quant)
  - Draft  : aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed (DFlash-2 5L)
  - GPU Rig: 2x NVIDIA RTX 3080 10GB (sm_86, 10,240 MiB each; ~8.88 GiB stock WDDM / ~9.70 GiB tuned)

Why this replaces ExLlamaV3's generic `_load_autosplit`:
  1. Zero dummy forward-pass probing (eliminates ~624 MiB MLP peak transient + 312 MiB dummy
     DFlash tap exports + 256 MiB EXL3_AUTOSPLIT_MARGIN_MB + reserve clipping during load).
  2. Guarantees DFlash-2 draft lands on `cuda:1` (co-located with target `lm_head`, taps 37 & 49,
     and final norm — fixing glimmer_fast_server.py's bug that placed draft on cuda:0).
  3. Eliminates 128 MiB safetensors slab-arena tail waste (~74 MiB wasted on cuda:1 by draft's
     54 MiB of <=16 MiB tensors, plus ~40 MiB tail on cuda:1 target).
  4. Hard-pins:
       - `embed_tokens` (2,565.06 MiB BF16) -> CPU RAM (0 MiB VRAM, async pinned staging)
       - Vision tower   (1,383.20 MiB)      -> NOT instantiated (0 MiB VRAM)
       - DFlash-2 codebooks (197.31 MiB)    -> Zero-copy pinned host RAM via EXL3_DFLASH2_HOST_CB=1
       - Target layers 0..K-1               -> `cuda:0` (K = 31 unless GLIMMER_K_SPLIT selects 26..37)
       - Target layers K..51 + norm + head  -> `cuda:1`
       - DFlash-2 5L drafter + draft SWA    -> `cuda:1`

Usage (drop-in for glimmer_fast_server.py or standalone):
    from direct_loader_glimmer3080 import configure_glimmer3080_env, load_glimmer_dual3080
    configure_glimmer3080_env()  # MUST be called before importing torch / exllamav3!
    ...
    report = load_glimmer_dual3080(
        target_model=self.model,
        draft_model=self.draft_model,
        ctx_len=cache_size,
        max_batch_size=self.cfg.max_concurrent,
        max_chunk_size=chunk_size,
        k_split=31,    # direct_profile() reads GLIMMER_K_SPLIT; every split-aware consumer accepts 26..37
        verbose=True,
    )

Dry-run planner (pure CPU, zero CUDA / zero GPU allocation):
    python direct_loader_glimmer3080.py --dry-run --ctx 131072 --slots 5 --budget-gib 8.88
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from typing import Any


# -------------------------------------------------------------------------------------------------
# Verified Exact Byte Constants for Honkware 4.0bpw + Aktor DFlash-2 4.0bpw-mixed
# (Audited directly from safetensors headers on Dual RTX 3080)
# -------------------------------------------------------------------------------------------------
NUM_TARGET_LAYERS = 52
GLOBAL_LAYER_INDICES = frozenset(i for i in range(NUM_TARGET_LAYERS) if i % 4 == 3)  # 13 layers
TAP_LAYERS = (1, 13, 25, 37, 49)
DEFAULT_K_SPLIT = 31
# Splits every split-aware consumer accepts: native_tree requires its GPU 1 module index in 28..39 (K 26..37),
# which also keeps taps (1, 13, 25) on GPU 0 and (37, 49) on GPU 1; pingpong_fleet and the relay resolve the
# cut from module devices. host_kv_tier.py is NOT split-aware: see host_kv_geometry_error()
K_SPLIT_RANGE = range(26, 38)

# Target (4.0 bpw uniform K=4, lm_head K=6)
EXACT_TARGET_LAYER_BYTES_4BPW = 242_264_096         # 231.041046 MiB exact/layer
EXACT_TARGET_LAYER_SMALL_BYTES_4BPW = 42_740_000    # ~40.76 MiB <=16 MiB tensors/layer
EXACT_TARGET_FINAL_NORM_BYTES = 13_312              # 0.0127 MiB
EXACT_TARGET_LM_HEAD_BYTES_H6 = 1_009_359_236       # 962.600 MiB (padded vocab 202112, K=6)
EXACT_TARGET_EMBED_CPU_BYTES = 2_689_662_976        # 2,565.062 MiB (CPU-resident)
EXACT_TARGET_VISION_BYTES = 1_450_387_000           # 1,383.20 MiB (unloaded)

# Draft (aktor-assistant-4.0bpw-mixed, EXL3_DFLASH2_HOST_CB=1)
EXACT_DRAFT_GPU_BYTES = 1_500_551_000               # 1,431.037 MiB (fc + 5L incl. BF16 conv + norm + hidden_proj)
EXACT_DRAFT_HOST_CODEBOOK_BYTES = 206_897_152       # 197.3125 MiB (pinned host RAM zero-copy)

# Runtime fixed overhead per GPU (DevCtx 16 MiB ws + 12 MiB locks + BC_GatedMLP/Attn statics + graphs)
DEFAULT_FIXED_RUNTIME_MIB = 55.0

# Growth from post-load to steady state per GPU (generator, native-tree / fleet graphs, relay buffers, cached
# allocator blocks), measured on the production profile (slots 10, pool 131072, Q4,4, K=31) on 2026-12-21:
# post-load free 1463 / 1241 MiB -> steady free 1130 / 646 MiB. Prefill transients come on top of this.
STEADY_RUNTIME_MIB = (333.0, 595.0)

# SWA ring buffer constants (from ExLlamaV3 SlidingAttention: ceil((2047 + 512)/256)*256 = 2560)
SWA_RING_LEN = 2560
TARGET_KV_HEADS = 2
DRAFT_KV_HEADS = 8
HEAD_DIM = 128


def configure_glimmer3080_env(
    prefill_sub_chunk: int = 2048,
    enable_reg_m16: bool = True,
    enable_raw_head: bool = True,
    tree_size: int = 16,
    is_windows: bool | None = None,
) -> dict[str, str]:
    """
    Configure optimal environment variables BEFORE importing `torch` or `exllamav3`.
    Returns the applied env dict for logging.
    """
    if is_windows is None:
        is_windows = sys.platform.startswith("win")

    # On Windows WDDM, PyTorch's caching allocator benefits most from bounding split sizes
    # and tightening power-of-2 roundup divisions (preventing 512 MiB -> 1 GiB rounding bloat)
    # plus proactive GC at 80% VRAM. On Linux, expandable_segments:True eliminates fragmentation.
    if is_windows:
        alloc_conf = (
            "max_split_size_mb:64,"
            "roundup_power2_divisions:[256:8,512:4,1024:4],"
            "garbage_collection_threshold:0.80"
        )
    else:
        alloc_conf = (
            "expandable_segments:True,"
            "max_split_size_mb:128,"
            "garbage_collection_threshold:0.80"
        )

    applied = {
        "PYTORCH_CUDA_ALLOC_CONF": alloc_conf,
        # Pin DFlash-2 197.3 MiB codebooks in zero-copy host RAM (saves ~200 MiB on cuda:1)
        "EXL3_DFLASH2_HOST_CB": "1",
        # Bound SWA prefill Q/K/V/G/O scratch during long prefill chunks (huge peak VRAM saver!)
        "EXL3_PREFILL_SUB_CHUNK": str(prefill_sub_chunk),
        # Keep async cross-GPU bridge active for GPU 0 -> GPU 1 activation + tap DMA
        "EXL3_ASYNC_BRIDGE": "1",
        # Ampere sm_86 reg_m16 + DFlash-2 raw-head + lossless Tree-16 flags
        "EXL3_REG_M16": "1" if enable_reg_m16 else "0",
        "EXL3_DFLASH2_RAW_HEAD": "1" if enable_raw_head else "0",
        "EXL3_DFLASH2_TREE": str(tree_size),
    }
    for k, v in applied.items():
        os.environ.setdefault(k, v)
    return {k: os.environ[k] for k in applied}


def global_kv_bytes_per_layer(ctx_len: int, k_bits: int = 4, v_bits: int = 4) -> int:
    """Exact ExLlamaV3 CacheLayer_quant storage_size() for 1 global layer (2 KV heads x 128 dim)."""
    token_dim = TARGET_KV_HEADS * HEAD_DIM  # 256
    groups = token_dim // 32                # 8
    # qk: (ctx, groups*k_bits) int32; qv: (ctx, groups*v_bits) int32; sk,sv: (ctx, groups) fp16
    bytes_per_tok = groups * k_bits * 4 + groups * v_bits * 4 + 2 * groups * 2
    return ctx_len * bytes_per_tok


def swa_target_bytes_per_layer(max_batch_size: int, ring_len: int = SWA_RING_LEN, dtype_bytes: int = 2) -> int:
    """Exact ExLlamaV3 SWALayerState storage_size() for 1 target SWA layer (FP16 = 2.50 MiB/slot)."""
    return max_batch_size * 2 * ring_len * TARGET_KV_HEADS * (HEAD_DIM // 32) * (34 if dtype_bytes == 1 else 32 * dtype_bytes)


def swa_draft_total_bytes(max_batch_size: int, ring_len: int = SWA_RING_LEN, dtype_bytes: int = 2) -> int:
    """Exact ExLlamaV3 SWALayerState storage_size() for all 5 DFlash-2 draft layers (FP16 = 50.0 MiB/slot)."""
    return 5 * max_batch_size * 2 * ring_len * DRAFT_KV_HEADS * (HEAD_DIM // 32) * (34 if dtype_bytes == 1 else 32 * dtype_bytes)


def mlp_prefill_transient_mib(chunk_size: int) -> float:
    """Peak GatedMLP activation transient in MiB for a given prefill chunk_size."""
    # x [C, 6656] fp16 + gate/up/silu [C, 19968] fp16 x3 + out [C, 6656] fp32
    return (chunk_size * (6656 * 2 + 3 * 19968 * 2 + 6656 * 4)) / (1024 ** 2)


def prefill_floor_mib(chunk_size: int) -> float:
    """Free VRAM a GPU needs for one prefill chunk: the MLP transient, five FP16 tap exports and a margin for
    attention partials, staging and allocator fragmentation (762 MiB at 2048, 1204 MiB at 4096)."""
    return mlp_prefill_transient_mib(chunk_size) + len(TAP_LAYERS) * 6656 * 2 * chunk_size / (1 << 20) + 320


@dataclass
class PlacementPlan:
    k_split: int
    gpu0_layers: list[int]
    gpu1_layers: list[int]
    gpu0_global_layers: int
    gpu1_global_layers: int
    gpu0_swa_layers: int
    gpu1_swa_layers: int
    taps_gpu0: list[int]
    taps_gpu1: list[int]
    layers_after_last_gpu0_tap: int
    gpu0_budget_mib: float
    gpu1_budget_mib: float
    gpu0_weights_mib: float
    gpu1_weights_mib: float
    gpu0_kv_mib: float
    gpu1_kv_mib: float
    gpu0_fixed_mib: float
    gpu1_fixed_mib: float
    gpu0_total_resident_mib: float
    gpu1_total_resident_mib: float
    gpu0_headroom_mib: float
    gpu1_headroom_mib: float
    min_headroom_mib: float
    gpu0_steady_headroom_mib: float
    gpu1_steady_headroom_mib: float
    min_steady_headroom_mib: float
    recommended_max_chunk: int
    gpu0_arena_block_mib: int
    gpu1_arena_block_mib: int
    fits_with_chunk_2048: bool
    fits_with_chunk_4096: bool


def _optimal_arena_block_mib(small_mib: float, min_block: int = 32, max_block: int = 128) -> int:
    """
    Pick a power/multiple-of-4 MiB slab size between [min_block, max_block] that minimizes
    unused tail memory on the last arena slab while keeping slab count low.
    """
    if small_mib <= 0:
        return 32
    best_blk = 128
    best_waste = 1e9
    for blk in range(min_block, max_block + 1, 4):
        # Account for ~13 MiB max single small tensor packing efficiency (q/g/o_proj)
        n_slabs = math.ceil(small_mib / (blk - 1.0))
        waste = n_slabs * blk - small_mib
        # Slight tie-breaker toward larger slabs (fewer allocations)
        score = waste + 0.15 * n_slabs
        if score < best_waste:
            best_waste = score
            best_blk = blk
    return best_blk


def compute_exact_placement(
    gpu0_free_mib: float = 9093.0,
    gpu1_free_mib: float = 9093.0,
    ctx_len: int = 131072,
    max_batch_size: int = 5,
    k_bits: int = 4,
    v_bits: int = 4,
    has_draft: bool = True,
    layer_bytes: list[int] | None = None,
    lm_head_bytes: int = EXACT_TARGET_LM_HEAD_BYTES_H6,
    draft_gpu_bytes: int = EXACT_DRAFT_GPU_BYTES,
    swa_dtype_bytes: int = 2,
    fixed_k_split: int | None = None,
) -> PlacementPlan:
    """
    Pure-math exact placement solver for 2x RTX 3080 10GB.
    Works offline (dry-run) or live (reading exact per-layer sizes from `config.stc`).
    """
    if layer_bytes is None:
        layer_bytes = [EXACT_TARGET_LAYER_BYTES_4BPW] * NUM_TARGET_LAYERS
    assert len(layer_bytes) == NUM_TARGET_LAYERS

    gkv_mib = global_kv_bytes_per_layer(ctx_len, k_bits, v_bits) / (1024 ** 2)
    tswa_mib = swa_target_bytes_per_layer(max_batch_size, SWA_RING_LEN, swa_dtype_bytes) / (1024 ** 2)
    dswa_mib = (swa_draft_total_bytes(max_batch_size, SWA_RING_LEN, swa_dtype_bytes) / (1024 ** 2)) if has_draft else 0.0
    draft_w_mib = (draft_gpu_bytes / (1024 ** 2)) if has_draft else 0.0
    head_w_mib = (lm_head_bytes + EXACT_TARGET_FINAL_NORM_BYTES) / (1024 ** 2)

    candidates = [fixed_k_split] if fixed_k_split is not None else list(K_SPLIT_RANGE)
    plans: list[PlacementPlan] = []

    for k in candidates:
        g0_layers = list(range(0, k))
        g1_layers = list(range(k, NUM_TARGET_LAYERS))
        g0_glob = sum(1 for i in g0_layers if i in GLOBAL_LAYER_INDICES)
        g1_glob = 13 - g0_glob
        g0_swa = len(g0_layers) - g0_glob
        g1_swa = len(g1_layers) - g1_glob

        taps_g0 = [t for t in TAP_LAYERS if t < k]
        taps_g1 = [t for t in TAP_LAYERS if t >= k]
        after_tap = (k - 1 - max(taps_g0)) if taps_g0 else k

        g0_w = sum(layer_bytes[i] for i in g0_layers) / (1024 ** 2)
        g1_w = sum(layer_bytes[i] for i in g1_layers) / (1024 ** 2) + head_w_mib + draft_w_mib

        g0_kv = g0_glob * gkv_mib + g0_swa * tswa_mib
        g1_kv = g1_glob * gkv_mib + g1_swa * tswa_mib + dswa_mib

        g0_small_mib = k * (EXACT_TARGET_LAYER_SMALL_BYTES_4BPW / (1024 ** 2))
        g1_small_mib = (NUM_TARGET_LAYERS - k) * (EXACT_TARGET_LAYER_SMALL_BYTES_4BPW / (1024 ** 2))
        a0 = _optimal_arena_block_mib(g0_small_mib)
        a1 = _optimal_arena_block_mib(g1_small_mib)
        # Small residual slab tail (<12 MiB with tuned blocks) + DevCtx/BC/graph statics
        g0_fixed = DEFAULT_FIXED_RUNTIME_MIB + 12.0
        g1_fixed = DEFAULT_FIXED_RUNTIME_MIB + 12.0

        g0_tot = g0_w + g0_kv + g0_fixed
        g1_tot = g1_w + g1_kv + g1_fixed
        g0_head = gpu0_free_mib - g0_tot
        g1_head = gpu1_free_mib - g1_tot
        min_head = min(g0_head, g1_head)
        g0_steady = g0_head - STEADY_RUNTIME_MIB[0]
        g1_steady = g1_head - STEADY_RUNTIME_MIB[1]
        min_steady = min(g0_steady, g1_steady)

        # Prefill runs at steady state, so a chunk fits only if both GPUs keep its floor free after the runtime
        fits_2048 = min_steady >= prefill_floor_mib(2048)
        fits_4096 = min_steady >= prefill_floor_mib(4096)
        if fits_4096:
            rec_chunk = 4096
        elif fits_2048:
            rec_chunk = 2048
        elif min_steady >= prefill_floor_mib(1024):
            rec_chunk = 1024
        else:
            rec_chunk = 512

        plans.append(
            PlacementPlan(
                k_split=k,
                gpu0_layers=g0_layers,
                gpu1_layers=g1_layers,
                gpu0_global_layers=g0_glob,
                gpu1_global_layers=g1_glob,
                gpu0_swa_layers=g0_swa,
                gpu1_swa_layers=g1_swa,
                taps_gpu0=taps_g0,
                taps_gpu1=taps_g1,
                layers_after_last_gpu0_tap=after_tap,
                gpu0_budget_mib=round(gpu0_free_mib, 1),
                gpu1_budget_mib=round(gpu1_free_mib, 1),
                gpu0_weights_mib=round(g0_w, 1),
                gpu1_weights_mib=round(g1_w, 1),
                gpu0_kv_mib=round(g0_kv, 1),
                gpu1_kv_mib=round(g1_kv, 1),
                gpu0_fixed_mib=round(g0_fixed, 1),
                gpu1_fixed_mib=round(g1_fixed, 1),
                gpu0_total_resident_mib=round(g0_tot, 1),
                gpu1_total_resident_mib=round(g1_tot, 1),
                gpu0_headroom_mib=round(g0_head, 1),
                gpu1_headroom_mib=round(g1_head, 1),
                min_headroom_mib=round(min_head, 1),
                gpu0_steady_headroom_mib=round(g0_steady, 1),
                gpu1_steady_headroom_mib=round(g1_steady, 1),
                min_steady_headroom_mib=round(min_steady, 1),
                recommended_max_chunk=rec_chunk,
                gpu0_arena_block_mib=a0,
                gpu1_arena_block_mib=a1,
                fits_with_chunk_2048=fits_2048,
                fits_with_chunk_4096=fits_4096,
            )
        )

    # Prefer splits where tap 25 has >=2 layers of overlap before the split boundary (k >= 28), then the
    # best worst-case steady headroom (the runtime grows GPU 1 more than GPU 0)
    return max(plans, key=lambda p: (p.layers_after_last_gpu0_tap >= 2, p.min_steady_headroom_mib))


def _set_stc_arena_block(stc: Any, block_bytes: int) -> list[tuple[Any, int]]:
    """Temporarily tune ARENA_BLOCK on SafetensorsCollection / MultiSafetensorsCollection."""
    saved: list[tuple[Any, int]] = []
    targets = []
    if hasattr(stc, "main"):
        targets.append(stc.main)
        for item in getattr(stc, "stcs", []):
            targets.append(item[-1] if isinstance(item, tuple) else item)
    else:
        targets.append(stc)
    for t in targets:
        if hasattr(t, "ARENA_BLOCK"):
            saved.append((t, t.ARENA_BLOCK))
            t.ARENA_BLOCK = block_bytes
    return saved


def _restore_stc_arena_block(saved: list[tuple[Any, int]]) -> None:
    for t, old_val in saved:
        t.ARENA_BLOCK = old_val


def direct_profile(cache_size: int, chunk_size: int, slots: int, bits: tuple[int, int] | None) -> dict[str, int]:
    """Validated, page-aligned, shared-pool geometry. No CUDA import or probing."""
    if not 1 <= slots <= 12 or not 256 <= cache_size <= 262144 or cache_size % 256:
        raise ValueError("direct mode needs 1..12 slots and a page-aligned pool <= 256K")
    if bits is None or len(bits) != 2 or any(not 2 <= b <= 8 for b in bits):
        raise ValueError("direct mode requires quantized global KV; use GLIMMER_DIRECT_LOADER=0 for FP16")
    if chunk_size <= 0 or chunk_size % 256:
        raise ValueError("direct mode requires a positive page-aligned chunk")
    k_split = int(os.environ.get("GLIMMER_K_SPLIT", str(DEFAULT_K_SPLIT)))
    if k_split not in K_SPLIT_RANGE:
        raise ValueError(f"GLIMMER_K_SPLIT={k_split} outside {K_SPLIT_RANGE.start}..{K_SPLIT_RANGE.stop - 1}")
    return dict(k_split=k_split, ctx_len=cache_size, max_batch_size=slots, k_bits=bits[0], v_bits=bits[1],
                max_chunk_size=min(cache_size, chunk_size, 2048))


def require_headroom(free_mib: float, chunk: int, phase: str) -> None:
    floor = prefill_floor_mib(chunk)
    if not math.isfinite(free_mib) or free_mib < floor:
        raise MemoryError(f"{phase}: {free_mib:.0f} MiB headroom, require {floor:.0f} MiB; "
                          "reduce cache/slots/chunk or free VRAM. Not retrying a partial load.")


def host_kv_geometry_error(k_split: int, has_draft: bool) -> str | None:
    """host_kv_tier sizes each parked page and SWA snapshot from fixed per-GPU layer counts. Loading a split it
    was not written for would park and restore payloads of the wrong size, so report the mismatch instead."""
    if importlib.util.find_spec("host_kv_tier") is None:
        return None
    import host_kv_tier as hk
    g0_glob = sum(1 for i in GLOBAL_LAYER_INDICES if i < k_split)
    g1_glob = len(GLOBAL_LAYER_INDICES) - g0_glob
    want = {
        "GLOBAL_LAYERS_PER_GPU": (g0_glob, g1_glob),
        "SWA_RING_HEADS_PER_GPU": (
            (k_split - g0_glob) * TARGET_KV_HEADS,
            (NUM_TARGET_LAYERS - k_split - g1_glob) * TARGET_KV_HEADS + (5 * DRAFT_KV_HEADS if has_draft else 0),
        ),
    }
    bad = [f"{name}={tuple(getattr(hk, name))} (K={k_split} needs {value})"
           for name, value in want.items()
           if hasattr(hk, name) and tuple(getattr(hk, name)) != value]
    return "host_kv_tier geometry does not match the split: " + ", ".join(bad) if bad else None


def _measure_target_layer_bytes_from_stc(target_model: Any) -> tuple[list[int], int]:
    stc = target_model.config.stc
    layers = [0] * NUM_TARGET_LAYERS
    for mod in target_model.modules:
        if mod.layer_idx is not None:
            layers[mod.layer_idx] = sum(stc.get_tensor_sizes(mod.key))
    head = sum(stc.get_tensor_sizes("lm_head"))
    if not all(layers) or not head or not target_model.modules[0].caps.get("prefer_cpu"):
        raise ValueError("expected a 52-layer text model, separate head and CPU embedding")
    return layers, head


def _measure_draft_gpu_bytes_from_stc(draft_model: Any) -> int:
    if draft_model is None:
        return 0
    stc = draft_model.config.stc
    # hidden_norm is not below the input module's 'fc' key. Count all five namespaces once.
    total = 0
    for prefix in ("fc", "hidden_norm", "layers", "norm", "candidate_selector"):
        tensors = stc.list_tensors(prefix=prefix)
        if not tensors:
            raise ValueError(f"missing draft tensor namespace {prefix}")
        total += sum(info["n_bytes"] for k, info in tensors.items()
                     if not k.startswith(("candidate_selector.predecessor_codebook",
                                          "candidate_selector.successor_codebook")))
    return total


def target_device(module, idx, first_block, k_split):
    if module.caps.get("prefer_cpu"):
        return "cpu"
    if module.layer_idx is not None:
        return "cuda:0" if module.layer_idx < k_split else "cuda:1"
    return "cuda:0" if idx < first_block else "cuda:1"


def load_glimmer_dual3080(
    target_model: Any,
    draft_model: Any | None = None,
    ctx_len: int = 131072,
    max_batch_size: int = 5,
    k_bits: int = 4,
    v_bits: int = 4,
    max_chunk_size: int = 2048,
    k_split: int = DEFAULT_K_SPLIT,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Direct, deterministic, zero-probing loader for Muse-Glimmer-1.5-30B + DFlash-2 on 2x RTX 3080.

    Replaces BOTH `draft_model.load_gen(...)` and `target_model.load_gen(...)` in `glimmer_fast_server.py`.
    Attach `Cache` objects to `target_model` and `draft_model` BEFORE calling this function (exactly
    as standard ExLlamaV3 `model.load()` requires).
    """
    import torch
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.util.memory import device_mem_info, free_mem, gc_paused, touch_device
    from exllamav3.util.tensor import g_tensor_cache

    if torch.cuda.device_count() != 2 or k_split not in K_SPLIT_RANGE:
        raise ValueError(f"direct profile requires exactly two visible GPUs and K in "
                         f"{K_SPLIT_RANGE.start}..{K_SPLIT_RANGE.stop - 1}")
    profile = direct_profile(ctx_len, max_chunk_size, max_batch_size, (k_bits, v_bits))
    if profile["max_chunk_size"] != max_chunk_size:
        raise ValueError("cap the generator and loader chunk together before loading")
    if type(target_model).__name__ != "MuseGlimmerTextModel" or target_model.swa_full:
        raise ValueError("direct profile requires Muse Glimmer text with recurrent SWA")
    cfg = target_model.config
    expected_global = {i for i, t in enumerate(cfg.layer_types) if t != "sliding_attention"}
    if (cfg.num_hidden_layers != 52 or cfg.hidden_size != 6656 or cfg.num_kv_heads != 2 or
        cfg.head_dim != 128 or cfg.sliding_window != 2047 or expected_global != GLOBAL_LAYER_INDICES):
        raise ValueError("target geometry does not match the memory model")
    if draft_model is not None:
        d = draft_model.config
        if (type(draft_model).__name__ != "DFlash2Model" or d.num_hidden_layers != 5 or d.num_kv_heads != 8
                or d.head_dim != 128 or tuple(d.target_layer_ids) != TAP_LAYERS or d.block_size != 16
                or d.sliding_window != 2048 or list(d.layer_types) != ["sliding_attention"] * 5
                or not draft_model.caps.get("recurrent_states")):
            raise ValueError("draft geometry does not match the memory model")
    geometry_error = host_kv_geometry_error(k_split, draft_model is not None)
    if geometry_error:
        raise ValueError(geometry_error)

    t0 = time.perf_counter()

    if draft_model is not None and os.getenv("EXL3_DFLASH2_HOST_CB") != "1":
        raise ValueError("configure EXL3_DFLASH2_HOST_CB=1 before importing ExLlamaV3")

    # 2. Initialize CUDA contexts + ExLlamaV3 DevCtx (16 MiB ws + 12 MiB locks) ONCE up front
    #    so permanent runtime allocations live contiguously at the base of VRAM on both GPUs.
    for dev_idx in (0, 1):
        touch_device(dev_idx)
        if hasattr(ext, "prepare_ctx"):
            ext.prepare_ctx(dev_idx)

    free_mem()
    # Free bytes only: the allocator's cached blocks may be fragmented.
    f0_mib = device_mem_info(0)[0] / (1 << 20)
    f1_mib = device_mem_info(1)[0] / (1 << 20)

    # 3. Read exact tensor sizes from safetensors headers & solve optimal split K
    layer_bytes, lm_head_bytes = _measure_target_layer_bytes_from_stc(target_model)
    draft_bytes = _measure_draft_gpu_bytes_from_stc(draft_model)
    plan = compute_exact_placement(
        gpu0_free_mib=f0_mib,
        gpu1_free_mib=f1_mib,
        ctx_len=ctx_len,
        max_batch_size=max_batch_size,
        k_bits=k_bits,
        v_bits=v_bits,
        has_draft=(draft_model is not None),
        layer_bytes=layer_bytes,
        lm_head_bytes=lm_head_bytes,
        draft_gpu_bytes=draft_bytes,
        fixed_k_split=k_split,
    )
    require_headroom(plan.min_headroom_mib, max_chunk_size, "pre-load estimate")

    if verbose:
        print(
            f"[direct_loader_glimmer3080] Plan K={plan.k_split} "
            f"(GPU0: L0..{plan.k_split-1} [{plan.gpu0_global_layers}G/{plan.gpu0_swa_layers}S], "
            f"GPU1: L{plan.k_split}..51 + head + draft [{plan.gpu1_global_layers}G/{plan.gpu1_swa_layers}S])",
            flush=True,
        )
        print(
            f"[direct_loader_glimmer3080] Budgets: GPU0={f0_mib:.0f} MiB (est res={plan.gpu0_total_resident_mib:.0f}M, "
            f"headroom={plan.gpu0_headroom_mib:+.0f}M, steady={plan.gpu0_steady_headroom_mib:+.0f}M) | "
            f"GPU1={f1_mib:.0f} MiB (est res={plan.gpu1_total_resident_mib:.0f}M, "
            f"headroom={plan.gpu1_headroom_mib:+.0f}M, steady={plan.gpu1_steady_headroom_mib:+.0f}M) | "
            f"rec_chunk={plan.recommended_max_chunk}",
            flush=True,
        )

    dev_cpu = torch.device("cpu")
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1")

    freeze = gc.get_freeze_count() == 0
    if freeze:
        gc.freeze()

    try:
        # -----------------------------------------------------------------------------------------
        # PHASE A: Direct-load Target Model (CPU embed -> GPU 0 layers 0..K-1 -> GPU 1 K..51+head)
        # -----------------------------------------------------------------------------------------
        t_cfg = target_model.config
        saved_arena_0 = _set_stc_arena_block(t_cfg.stc, plan.gpu0_arena_block_mib << 20)
        switched_to_gpu1 = False

        try:
            for idx, module in enumerate(target_model.modules):
                name = target_device(module, idx, target_model.first_block_idx, plan.k_split)
                target_dev = dev_cpu if name == "cpu" else dev0 if name == "cuda:0" else dev1

                if target_dev == dev1 and not switched_to_gpu1:
                    # Immediately release GPU 0's open slab list so zero tail blocks stay pinned
                    t_cfg.stc.release_arena(0)
                    _restore_stc_arena_block(saved_arena_0)
                    saved_arena_0 = _set_stc_arena_block(t_cfg.stc, plan.gpu1_arena_block_mib << 20)
                    switched_to_gpu1 = True

                defer = module.can_defer_load() and target_dev.type == "cuda"
                with gc_paused():
                    if defer:
                        t_cfg.stc.begin_deferred_load(arena=True)
                    try:
                        module.load(target_dev, max_chunk_size=max_chunk_size)
                        if defer:
                            t_cfg.stc.end_deferred_load(keep_snapshot=False)
                    except BaseException:
                        if defer:
                            t_cfg.stc.abort_deferred_load()
                        raise
        finally:
            t_cfg.stc.release_arena()
            _restore_stc_arena_block(saved_arena_0)
            t_cfg.stc.close()

        target_model.active_devices = [0, 1]
        target_model.output_device = target_model.modules[-1].device
        target_model._mark_caches_initialized()

        # -----------------------------------------------------------------------------------------
        # PHASE B: Direct-load DFlash-2 Draft Model onto GPU 1 (arena=False -> saves 74 MiB slab!)
        # -----------------------------------------------------------------------------------------
        if draft_model is not None:
            d_cfg = draft_model.config
            try:
                for module in draft_model.modules:
                    target_dev = dev_cpu if module.caps.get("prefer_cpu") else dev1
                    defer = module.can_defer_load() and target_dev.type == "cuda"
                    with gc_paused():
                        if defer:
                            # CRITICAL: arena=False prevents opening a 128 MiB slab for 54 MiB
                            # of draft k/v/norm tensors, saving ~74 MiB permanently on cuda:1!
                            d_cfg.stc.begin_deferred_load(arena=False)
                        try:
                            module.load(target_dev)
                            if defer:
                                d_cfg.stc.end_deferred_load(keep_snapshot=False)
                        except BaseException:
                            if defer:
                                d_cfg.stc.abort_deferred_load()
                            raise
            finally:
                d_cfg.stc.release_arena()
                d_cfg.stc.close()

            pins = getattr(draft_model.selector, "_pinned_store", {})
            if len(pins) != 2 or not all(t.is_pinned() for t in pins.values()):
                raise RuntimeError("both selector codebooks must be pinned; refusing unexpected VRAM residency")
            draft_model.active_devices = [1]
            draft_model.output_device = draft_model.modules[-1].device
            draft_model._mark_caches_initialized()

        # -----------------------------------------------------------------------------------------
        # PHASE C: Final hygiene (drop shared temp cache, reclaim unused PyTorch cache blocks)
        # -----------------------------------------------------------------------------------------
        g_tensor_cache.drop_all()
        free_mem()

    finally:
        if freeze:
            gc.unfreeze()

    elapsed_s = time.perf_counter() - t0
    stats = {}
    for i in (0, 1):
        free_b, tot_b = device_mem_info(i)
        alloc_b = torch.cuda.memory_allocated(i)
        resv_b = torch.cuda.memory_reserved(i)
        stats[f"cuda:{i}"] = {
            "allocated_mib": round(alloc_b / (1024 ** 2), 1),
            "reserved_mib": round(resv_b / (1024 ** 2), 1),
            "free_mib": round(free_b / (1024 ** 2), 1),
            "total_mib": round(tot_b / (1024 ** 2), 1),
        }
        # CUDA graph instantiation cannot evict the PyTorch caching allocator's
        # unused blocks. The 32/20 split adds ~285 MiB of non-torch memory after
        # load; leave 416 MiB per card for that growth and a driver margin.
        # The cap is cumulative: include bytes already reserved for the weights
        # and never relax a stricter limit supplied by the caller.
        fraction = min(torch.cuda.get_per_process_memory_fraction(i),
                       (resv_b + free_b - (416 << 20)) / tot_b)
        budget_b = int(fraction * tot_b)
        require_headroom((budget_b - resv_b) / (1 << 20), max_chunk_size, f"post-load torch budget GPU {i}")
        torch.cuda.set_per_process_memory_fraction(fraction, i)
        stats[f"cuda:{i}"]["torch_limit_mib"] = round(budget_b / (1 << 20), 1)

    if verbose:
        print(
            f"[direct_loader_glimmer3080] LOADED in {elapsed_s:.2f}s | "
            f"GPU0 alloc={stats['cuda:0']['allocated_mib']}M resv={stats['cuda:0']['reserved_mib']}M "
            f"free={stats['cuda:0']['free_mib']}M | "
            f"GPU1 alloc={stats['cuda:1']['allocated_mib']}M resv={stats['cuda:1']['reserved_mib']}M "
            f"free={stats['cuda:1']['free_mib']}M",
            flush=True,
        )

    return {
        "elapsed_s": round(elapsed_s, 3),
        "plan": asdict(plan),
        "live_vram": stats,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Muse-Glimmer-1.5-30B + DFlash-2 Direct Dual-3080 Placement Planner (Pure CPU dry-run)"
    )
    ap.add_argument("--dry-run", action="store_true", default=True, help="Run pure-CPU math planner")
    ap.add_argument("--ctx", type=int, default=131072, help="Global Q4,4 KV length (default: 131072)")
    ap.add_argument("--slots", type=int, default=5, help="Max concurrent SWA slots (default: 5)")
    ap.add_argument("--budget-gib", type=float, default=8.88, help="Per-GPU free VRAM in GiB (8.88 WDDM, 9.70 tuned)")
    ap.add_argument("--gpu0-display-penalty-mib", type=float, default=0.0, help="Extra DWM penalty on GPU 0 (MiB)")
    ap.add_argument("--k-split", type=int, default=None, choices=K_SPLIT_RANGE, metavar="K",
                    help=f"Force split layer K ({K_SPLIT_RANGE.start}..{K_SPLIT_RANGE.stop - 1}); default: solve")
    ap.add_argument("--lm-head-bits", type=int, default=6, choices=(4, 5, 6), help="lm_head bitwidth (default: 6)")
    ap.add_argument("--swa-q8", action="store_true", help="Estimate Q8/32 SWA including half scales; does not enable it")
    ap.add_argument("--json", action="store_true", help="Output JSON")
    args = ap.parse_args()

    g0_mib = args.budget_gib * 1024.0 - args.gpu0_display_penalty_mib
    g1_mib = args.budget_gib * 1024.0
    head_bytes = int((202112 * 6656 * args.lm_head_bits) // 8 + 417_540)

    plan = compute_exact_placement(
        gpu0_free_mib=g0_mib,
        gpu1_free_mib=g1_mib,
        ctx_len=args.ctx,
        max_batch_size=args.slots,
        lm_head_bytes=head_bytes,
        swa_dtype_bytes=1 if args.swa_q8 else 2,
        fixed_k_split=args.k_split,
    )

    if args.json:
        print(json.dumps(asdict(plan), indent=2))
        return

    print("=== Direct Dual-RTX-3080 Placement Blueprint (Pure CPU Verified) ===")
    print(f"  Context / Slots : {args.ctx:,} Q4,4 Global | {args.slots}x {'Q8' if args.swa_q8 else 'FP16'} SWA-2048 | lm_head=K{args.lm_head_bits}")
    print(f"  GPU Budgets     : GPU0={plan.gpu0_budget_mib:.0f} MiB | GPU1={plan.gpu1_budget_mib:.0f} MiB")
    print(f"  Optimal Split   : K = {plan.k_split} (GPU0: L0..{plan.k_split-1} [{plan.gpu0_global_layers}G/{plan.gpu0_swa_layers}S] | "
          f"GPU1: L{plan.k_split}..51 + head + draft [{plan.gpu1_global_layers}G/{plan.gpu1_swa_layers}S])")
    print(f"  GPU0 Breakdown  : weights={plan.gpu0_weights_mib:.1f}M + KV/SWA={plan.gpu0_kv_mib:.1f}M + fixed={plan.gpu0_fixed_mib:.1f}M "
          f"= {plan.gpu0_total_resident_mib:.1f} MiB -> FREE = {plan.gpu0_headroom_mib:+.1f} MiB (arena={plan.gpu0_arena_block_mib}M)")
    print(f"  GPU1 Breakdown  : weights={plan.gpu1_weights_mib:.1f}M + KV/SWA={plan.gpu1_kv_mib:.1f}M + fixed={plan.gpu1_fixed_mib:.1f}M "
          f"= {plan.gpu1_total_resident_mib:.1f} MiB -> FREE = {plan.gpu1_headroom_mib:+.1f} MiB (arena={plan.gpu1_arena_block_mib}M, draft arena=OFF)")
    print(f"  Steady State    : GPU0 FREE = {plan.gpu0_steady_headroom_mib:+.1f} MiB | GPU1 FREE = {plan.gpu1_steady_headroom_mib:+.1f} MiB "
          f"(measured runtime {STEADY_RUNTIME_MIB[0]:.0f}/{STEADY_RUNTIME_MIB[1]:.0f} MiB; chunk floor 2048={prefill_floor_mib(2048):.0f}M, "
          f"4096={prefill_floor_mib(4096):.0f}M)")
    print(f"  Tap Overlap     : GPU0 taps {plan.taps_gpu0} -> {plan.layers_after_last_gpu0_tap} layers before split boundary")
    print(f"  Chunk Safety    : chunk=2048 -> {'SAFE' if plan.fits_with_chunk_2048 else 'TIGHT'} | "
          f"chunk=4096 -> {'SAFE' if plan.fits_with_chunk_4096 else 'TIGHT'} | Recommended={plan.recommended_max_chunk}")


if __name__ == "__main__":
    main()
