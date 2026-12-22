"""Frontier 1: Zero-Entropy Sampler-Matched Margin Scoring (`ze_margin.py`).

Layers cleanly ON TOP of `stage3_opt_tree` (`opt_policy.py` + `opt_tree_v3_dflash2.cu`),
strictly gated on `EXL3_ZE_MARGIN=1` (default OFF).

Core mechanism (100% lossless, proposal-only):
  - Previews the next 15 uint32 depth seeds from `job.rng` WITHOUT advancing `job.rng`.
  - Matches `exllamav3_ext/generator/sampling_fused.cu:39-43,786-788` bit-for-bit:
    Philox-4x32-10 with key=(depth_seed, 0), subsequence=token_id, offset=0 -> `u` ->
    `E = -log(u)` -> `g = -log(E)`.
  - Scores M16 draft branches by the sampler-matched Gumbel-Max margin posterior
    `v = z_target / T_job + g`, hedged with an untruncated fallback component (`0.13`),
    while NEVER touching target verifier logits or advancing target RNG state.
  - Strictly fail-closed: auto-disables on greedy (`T==0`), active constrained filters /
    logit masks, active sampler penalties/biases/bans, uncollapsed sorted-rank sampling,
    forced tokens, token healing, CFG/multi-sequence jobs, or non-depth-seeded mode.

No GPU or torch imports on module load.
"""
from __future__ import annotations

import inspect
import math
import os
import random
import struct
from dataclasses import dataclass

U32 = 0xFFFFFFFF
DEPTH = 15
K = 16
_FP32 = struct.Struct("<f")

# Exact cuRAND constants (`curand_philox4x32_x.h`, `curand_globals.h`, `sampling_fused.cu`)
PHILOX_M0 = 0xD2511F53
PHILOX_M1 = 0xCD9E8D57
PHILOX_W0 = 0x9E3779B9
PHILOX_W1 = 0xBB67AE85
CURAND_2POW32_INV = _FP32.unpack(_FP32.pack(2.3283064e-10))[0]  # exact 2^-32 (0x2f800000)
MAX_F32_LT1 = _FP32.unpack(_FP32.pack(0.99999994))[0]           # exact 1 - 2^-24 (0x3f7fffff)
MIN_CLAMP_F32 = _FP32.unpack(_FP32.pack(1e-20))[0]              # exact float32(1e-20)

# Calibrated defaults matching Track 3 `frontier/posterior.py` at T=0.8:
#   sigma_0 = 0.424 / T_job (= 0.53 at T=0.8), drift = 0.048 / T_job (= 0.06 at T=0.8)
DEFAULT_SIGMA_LOGIT_0 = 0.53 * 0.8   # 0.424 target nats
DEFAULT_SIGMA_LOGIT_DRIFT = 0.06 * 0.8  # 0.048 target nats / depth
DEFAULT_FALLBACK = 0.13
DEFAULT_ZE_CAL = 1.2

_UNCOLLAPSED_ALLOWED = frozenset(("SS_NoOp", "SS_Temperature", "SS_MinP", "SS_Normalize", "SS_Sample"))
_PENALTY_STEPS = frozenset(("SS_RepP", "SS_PresFreqP", "SS_DRY", "SS_BanTokens", "SS_LogitBias"))
_SORTED_STEPS = frozenset(("SS_Sort", "SS_TopK", "SS_TopP"))


def _f32(x: float) -> float:
    return _FP32.unpack(_FP32.pack(float(x)))[0]


def ze_margin_enabled() -> bool:
    """Master opt-in gate: strictly OFF unless `EXL3_ZE_MARGIN=1` (or true/yes/on)."""
    raw = os.environ.get("EXL3_ZE_MARGIN", "0")
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


# =================================================================================================
# Bit-Exact Philox-4x32-10 & cuRAND / `sampling_fused.cu` Gumbel Math (CPU)
# =================================================================================================
def philox4x32(
    counter: tuple[int, int, int, int],
    key: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Random123 / cuRAND Philox-4x32-10 returning 4 unsigned 32-bit words."""
    x, y, z, w = (c & U32 for c in counter)
    kx, ky = key[0] & U32, key[1] & U32
    for _ in range(10):
        p0 = PHILOX_M0 * x
        p1 = PHILOX_M1 * z
        x = ((p1 >> 32) ^ y ^ kx) & U32
        y = p1 & U32
        z = ((p0 >> 32) ^ w ^ ky) & U32
        w = p0 & U32
        kx = (kx + PHILOX_W0) & U32
        ky = (ky + PHILOX_W1) & U32
    return (x, y, z, w)


def philox4x32_first(seed: int, token: int) -> int:
    """First 32-bit word of `curand_init(seed, token, 0, &rng); curand(&rng)`."""
    return philox4x32((0, 0, token & U32, 0), (seed & U32, 0))[0]


def curand_uniform_f32(word: int) -> float:
    """Bit-exact float32 match to cuRAND `_curand_uniform(unsigned int word)`."""
    vf = _f32(float(word & U32))
    # Since 2^-32 and 2^-33 are exact powers of 2, (vf + 0.5) * 2^-32 matches
    # fmaf(__uint2float_rn(word), 0x1p-32f, 0x1p-33f) bit-for-bit for every uint32.
    return _f32((vf + 0.5) * CURAND_2POW32_INV)


def philox_uniform(seed: int, token: int) -> float:
    """Bit-exact `curand_uniform(&rng)` after `curand_init(seed, token, 0, &rng)`."""
    return curand_uniform_f32(philox4x32_first(seed, token))


def native_exponential(seed: int, token: int) -> float:
    """Exponential draw E = max(-log(max(min(u, 0.99999994f), 1e-20f)), 1e-20f)."""
    u = min(MAX_F32_LT1, max(MIN_CLAMP_F32, philox_uniform(seed, token)))
    return max(MIN_CLAMP_F32, -math.log(u))


def native_gumbel(seed: int, token: int) -> float:
    """Gumbel(0, 1) draw `g = -log(E)` matching `sampling_fused.cu:39-43,786-788`."""
    return -math.log(native_exponential(seed, token))


def peek_depth_seeds(rng: random.Random, count: int = DEPTH) -> tuple[int, ...]:
    """Preview the next `count` uint32 draws from `rng` WITHOUT advancing `rng`."""
    preview = random.Random(0)
    preview.setstate(rng.getstate())
    return tuple(preview.randint(0, U32) for _ in range(count))


# =================================================================================================
# Fail-Closed Eligibility & Sampler Spec Extraction
# =================================================================================================
@dataclass(frozen=True, slots=True)
class ZESpec:
    temperature: float
    inv_temp: float
    minp_log: float
    top_k: int
    top_p: float
    inv_temp_filter: float
    sampler_mode: int
    uncertainty: float
    drift: float
    fallback: float
    cal_factor: float = DEFAULT_ZE_CAL


def _build_spec(
    temperature: float,
    minp_log: float,
    top_k: int,
    top_p: float,
    inv_temp_filter: float,
    sampler_mode: int,
) -> ZESpec:
    inv_t = 1.0 / temperature
    # Physical scaling: sigma_logit(d) / T_job matches Track 3's exact (0.53, 0.06) at T=0.8
    # and smoothly reduces to blind drafting as T_job -> 0 without over-sharpening.
    default_u0 = max(0.35, DEFAULT_SIGMA_LOGIT_0 * inv_t)
    default_dr = DEFAULT_SIGMA_LOGIT_DRIFT * inv_t
    return ZESpec(
        temperature=float(temperature),
        inv_temp=float(inv_t),
        minp_log=float(minp_log),
        top_k=int(top_k),
        top_p=float(top_p),
        inv_temp_filter=float(inv_temp_filter),
        sampler_mode=int(sampler_mode),
        uncertainty=_env_float("EXL3_ZE_UNCERTAINTY", default_u0),
        drift=_env_float("EXL3_ZE_DRIFT", default_dr),
        fallback=min(1.0, max(0.0, _env_float("EXL3_ZE_FALLBACK", DEFAULT_FALLBACK))),
        cal_factor=max(0.25, _env_float("EXL3_ZE_CAL", DEFAULT_ZE_CAL)),
    )


def _receive_logits_accepts_seed(job) -> bool:
    fn = getattr(job, "receive_logits", None)
    if fn is None:
        return True  # Mock job without receive_logits method
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return True
    for p in sig.parameters.values():
        if p.name == "sampler_seed" or p.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


def diagnose_ze_eligibility(
    job,
    *,
    depth_seeded: bool = True,
    force_spine: bool = False,
    check_env: bool = True,
) -> tuple[ZESpec | None, str]:
    """Fail-closed eligibility check returning `(ZESpec, 'ok')` or `(None, reason)`."""
    if check_env and not ze_margin_enabled():
        return None, "env_disabled"
    if not depth_seeded:
        return None, "not_depth_seeded"
    if force_spine:
        return None, "force_spine"
    if job is None:
        return None, "missing_job"
    if not _receive_logits_accepts_seed(job):
        return None, "receive_logits_not_depth_seeded"

    seqs = getattr(job, "sequences", None)
    if seqs is not None and len(seqs) != 1:
        return None, "multi_sequence"

    if getattr(job, "forced_ids", None) is not None:
        return None, "forced_tokens"

    if int(getattr(job, "new_tokens", 0)) < 0:
        return None, "token_healing"

    filters = getattr(job, "filters", None)
    filters_suspended = bool(getattr(job, "filters_suspended", False))
    if filters and not filters_suspended:
        return None, "active_filters"

    if (
        getattr(job, "device_logit_mask", None) is not None
        or getattr(job, "logit_mask", None) is not None
    ):
        return None, "active_logit_mask"

    rng = getattr(job, "rng", None)
    if rng is None or not (hasattr(rng, "getstate") and hasattr(rng, "setstate") and hasattr(rng, "randint")):
        return None, "missing_rng"

    sampler = getattr(job, "sampler", None)
    if sampler is None:
        return None, "missing_sampler"
    if getattr(sampler, "reqs_past_ids", False) or getattr(sampler, "reqs_torch_seed", False):
        return None, "sampler_penalties_or_state"

    steps = getattr(sampler, "steps", None)
    if steps is None:
        steps = getattr(sampler, "stack", None)
    if not steps:
        return None, "empty_sampler_steps"

    # Path A: Collapsed SS_Fused terminal step (Modes 1, 2, 3 all index Philox by token ID!)
    if len(steps) == 1 and type(steps[0]).__name__ == "SS_Fused":
        if getattr(sampler, "fused_only", True) is False:
            return None, "sampler_penalties_or_state"
        st = steps[0]
        mode = int(getattr(st, "mode", 0))
        if mode == 0:
            return None, "greedy"
        if mode not in (1, 2, 3):
            return None, "unsupported_fused_mode"
        inv_t = float(getattr(st, "inv_temp", 0.0))
        if not math.isfinite(inv_t) or inv_t <= 0.0:
            return None, "greedy"
        temp = 1.0 / inv_t
        if temp <= 1e-4:
            return None, "greedy"

        f_bits = int(getattr(st, "filters", 0))
        f_topk = int(getattr(st, "F_TOPK", 1))
        f_topp = int(getattr(st, "F_TOPP", 2))
        f_minp = int(getattr(st, "F_MINP", 4))

        has_minp = (mode == 2) or (mode == 3 and bool(f_bits & f_minp))
        if has_minp:
            minp_log = float(getattr(st, "minp_log", 0.0))
            if not math.isfinite(minp_log) or minp_log >= -1e-9:
                return None, "degenerate_truncation"
        else:
            minp_log = -1e30

        top_k = int(getattr(st, "top_k", 0)) if (mode == 3 and bool(f_bits & f_topk)) else 0
        top_p = float(getattr(st, "top_p", 1.0)) if (mode == 3 and bool(f_bits & f_topp)) else 1.0
        inv_t_filt = float(getattr(st, "inv_temp_filter", 1.0)) if mode == 3 else 1.0
        if top_k == 1 or top_p <= 0.0:
            return None, "degenerate_truncation"

        return _build_spec(temp, minp_log, top_k, top_p, inv_t_filt, mode), "ok"

    # Path B: Uncollapsed unsorted Gumbel stack (e.g. EXL3_FUSED_SAMPLER=0 without SS_Sort)
    active_steps = [s for s in steps if type(s).__name__ != "SS_NoOp"]
    if not active_steps:
        return None, "empty_sampler_steps"

    temp = 1.0
    temp_seen = False
    temp_first = False
    min_p = 0.0
    minp_seen = False

    for st in active_steps:
        cname = type(st).__name__
        if cname == "SS_Argmax":
            return None, "greedy"
        if cname in _PENALTY_STEPS:
            return None, "sampler_penalties_or_state"
        if cname in _SORTED_STEPS:
            return None, "sorted_rank_indexing"
        if cname not in _UNCOLLAPSED_ALLOWED:
            return None, "unsupported_sampler_step"
        if cname == "SS_Temperature":
            if temp_seen:
                return None, "unsupported_sampler_step"
            t_val = float(getattr(st, "temperature", 0.0))
            if not math.isfinite(t_val) or t_val <= 1e-4:
                return None, "greedy"
            temp = t_val
            temp_seen = True
            if not minp_seen:
                temp_first = True
        elif cname == "SS_MinP":
            mp = float(getattr(st, "min_p", 0.0))
            if mp >= 1.0:
                return None, "degenerate_truncation"
            if mp > 0.0:
                min_p = mp
                minp_seen = True

    if type(active_steps[-1]).__name__ != "SS_Sample":
        return None, "unsupported_sampler_step"

    if min_p > 0.0:
        minp_log = (temp if temp_first else 1.0) * math.log(min_p)
        mode = 2
    else:
        minp_log = -1e30
        mode = 1
    return _build_spec(temp, minp_log, 0, 1.0, 1.0, mode), "ok"


def extract_ze_spec(
    job,
    *,
    depth_seeded: bool = True,
    force_spine: bool = False,
    check_env: bool = True,
) -> ZESpec | None:
    """Return a validated `ZESpec` if ZE-Margin is enabled & safe for `job`, else `None`."""
    spec, _ = diagnose_ze_eligibility(
        job,
        depth_seeded=depth_seeded,
        force_spine=force_spine,
        check_env=check_env,
    )
    return spec


# =================================================================================================
# Per-Job Buffer Controller (Zero-Sync Pinned -> GPU 60-Byte Seed Transfer)
# =================================================================================================
class ZEMarginState:
    """Per-job state attached to `TreePolicy`. Proposal-only, zero RNG mutation."""

    def __init__(self):
        self.active: bool = False
        self.spec: ZESpec | None = None
        self.disable_reason: str = "env_disabled"
        self.logit_scale: float = 1.0 / DEFAULT_ZE_CAL
        self.preview_seeds: tuple[int, ...] | None = None
        self.seeds_host = None
        self.seeds_dev = None

    def configure_scale(self, raw_unscaled: bool, pre_scale: float = 1.0) -> float:
        """Compute `ze_logit_scale` mapping draft `score - hi` into target-logit units."""
        cal = self.spec.cal_factor if self.spec is not None else DEFAULT_ZE_CAL
        eff_pre = max(float(pre_scale), 1e-4) if raw_unscaled else 1.0
        self.logit_scale = eff_pre / cal
        return self.logit_scale

    def tail_lse_inv_temp(self, blind_inv_temp: float) -> float:
        """Return the exact `lse_inv_temp` to pass to `dflash2_topk`."""
        if self.active and self.spec is not None and self.spec.top_p < 0.9999:
            return self.logit_scale * self.spec.inv_temp_filter
        return float(blind_inv_temp)

    def prepare(
        self,
        job,
        torch_mod=None,
        device=None,
        *,
        depth_seeded: bool = True,
        force_spine: bool = False,
        check_env: bool = True,
    ) -> bool:
        """Check eligibility and asynchronously stage previewed depth seeds (zero RNG advance)."""
        spec, reason = diagnose_ze_eligibility(
            job,
            depth_seeded=depth_seeded,
            force_spine=force_spine,
            check_env=check_env,
        )
        self.spec = spec
        self.disable_reason = reason
        if spec is None:
            self.active = False
            self.preview_seeds = None
            return False

        seeds = peek_depth_seeds(job.rng, DEPTH)
        self.preview_seeds = seeds
        if torch_mod is not None and device is not None:
            import numpy as np

            dev = torch_mod.device(device)
            if self.seeds_dev is None or self.seeds_dev.device != dev:
                self.seeds_dev = torch_mod.empty((DEPTH,), dtype=torch_mod.int32, device=dev)
                self.seeds_host = torch_mod.empty((DEPTH,), dtype=torch_mod.int32, pin_memory=True)
            # Reinterpret uint32 bit patterns as int32 (lossless 32-bit transport to CUDA `const u32*`)
            self.seeds_host.numpy()[:] = np.asarray(seeds, dtype=np.uint32).view(np.int32)
            self.seeds_dev.copy_(self.seeds_host, non_blocking=True)
        self.active = True
        return True


# =================================================================================================
# Exact CPU Reference Mirroring `ze_margin_v3.cu`
# =================================================================================================
def _softmax_masked(vals: list[float], mask: list[bool]) -> list[float]:
    hi = -math.inf
    for v, ok in zip(vals, mask):
        if ok and v > hi:
            hi = v
    if not math.isfinite(hi):
        return [0.0] * len(vals)
    ws = [math.exp(v - hi) if ok else 0.0 for v, ok in zip(vals, mask)]
    s = math.fsum(ws)
    return [w / s if s > 0.0 else 0.0 for w in ws]


def margin_posterior_row(
    ids: tuple[int, ...],
    scores: tuple[float, ...],
    depth: int,
    depth_seed: int,
    spec: ZESpec,
    *,
    logit_scale: float | None = None,
    tail_lse: float | None = None,
    tail_lse_inv_temp: float = 0.0,
) -> list[float]:
    """Exact CPU mirror of `ze_opt_tree_v3_kernel`'s ZE-Margin posterior over a candidate row."""
    n = len(ids)
    if n == 0:
        return []
    scale = (1.0 / spec.cal_factor) if logit_scale is None else float(logit_scale)
    top_c = max(range(n), key=lambda i: (scores[i], -i))
    hi = scores[top_c]
    z_tgt = [(scores[i] - hi) * scale for i in range(n)]
    v = [z_tgt[i] * spec.inv_temp + native_gumbel(depth_seed, ids[i]) for i in range(n)]
    sigma = spec.uncertainty + spec.drift * depth
    inv_sigma = 1.0 / sigma
    inv_sigma_alt = 1.0 / max(1.0, sigma)

    keep = [z_tgt[i] >= spec.minp_log for i in range(n)]
    want_topk = 0 < spec.top_k < n
    filt_scale = scale * spec.inv_temp_filter
    want_topp = (
        spec.top_p < 0.9999
        and tail_lse is not None
        and abs(tail_lse_inv_temp - filt_scale) <= 1e-4
    )
    if want_topk or want_topp:
        ex_f = [math.exp(z_tgt[i] * spec.inv_temp_filter) for i in range(n)]
        sum_f = math.fsum(ex_f)
        z_tail_f = 0.0
        if want_topp:
            diff_f = tail_lse - hi * tail_lse_inv_temp
            if diff_f > -30.0:
                z_tail_f = math.exp(min(20.0, diff_f))
        z_tot = sum_f + z_tail_f
        inv_zf = (1.0 / z_tot) if z_tot > 0.0 else 0.0
        for i in range(n):
            rank_i = 0
            cum_before = 0.0
            for j in range(n):
                if z_tgt[j] > z_tgt[i] or (z_tgt[j] == z_tgt[i] and j < i):
                    rank_i += 1
                    cum_before += ex_f[j]
            if want_topk and rank_i >= spec.top_k:
                keep[i] = False
            if want_topp and rank_i > 0 and (cum_before * inv_zf) >= spec.top_p:
                keep[i] = False

    keep[top_c] = True
    main_p = _softmax_masked([x * inv_sigma for x in v], keep)
    alt_p = _softmax_masked([x * inv_sigma_alt for x in v], [True] * n)
    fb = spec.fallback
    return [max(1e-35, (1.0 - fb) * m + fb * a) for m, a in zip(main_p, alt_p)]


def make_ze_guided_rows(
    rows,
    depth_seeds: tuple[int, ...],
    spec: ZESpec,
    *,
    logit_scale: float | None = None,
    tail_lse_inv_temp: float = 0.0,
):
    """Wrap a `rows(prefix) -> Row` callback with ZE-Margin posterior log-probabilities."""
    def guided(prefix):
        d = len(prefix)
        row = rows(prefix)
        probs = margin_posterior_row(
            row.ids,
            row.logits,
            d,
            depth_seeds[d],
            spec,
            logit_scale=logit_scale,
            tail_lse=getattr(row, "tail_lse", None),
            tail_lse_inv_temp=tail_lse_inv_temp,
        )
        return type(row)(row.ids, tuple(math.log(p) for p in probs))
    return guided
