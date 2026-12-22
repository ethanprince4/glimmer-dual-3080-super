"""Unified V3 job-local speculative OPT-Tree policy.

Combines:
  - Track 3 lossless verifier RNG-seed mapping (`row_seeds`), censored online EWMA
    calibration (`Calibration`), bounded rejected-row `Recycling`, and Q10 odds-mixture
    8-trail packing (`Trail`, `compact`, `pack`).
  - V2 (`spec_tree_rd`) quadrature sampling-temperature calibration `T_eff(T_job)`,
    recency-biased SAM (`last_end_` + earliest fallback), Bayesian depth-0 SAM gating,
    ForkOPT off-spine re-anchoring, exact full-vocab `tail_lse`, and independent env-var
    A/B toggles (`EXL3_OPT_TREE`, `EXL3_OPT_GRAMMAR`, `EXL3_OPT_CALIB`).

No target sampling, global mutable caches, or GPU imports on module load.
"""
from __future__ import annotations

import math
import os
from collections import OrderedDict
from dataclasses import dataclass

VOCAB, K, DEPTH, PATHS = 202048, 16, 15, 8
BOS, END, EOM, EOT, START, MESSAGE, MASK = 200000, 200001, 200007, 200008, 200022, 200023, 201818
STOP = frozenset((EOT, END))
SAM_SOURCES = frozenset(("prompt", "prompt_recent", "prompt_earliest", "session", "sam", "memory", "token_bank"))


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "", "false", "no", "off")


@dataclass(frozen=True, slots=True)
class Trail:
    ids: tuple[int, ...]
    odds: float
    source: str

    @property
    def q10(self) -> int:
        return min(65536, max(0, round(self.odds * 1024)))


def compact(trails, vocab: int = VOCAB, stop=STOP, mask_id: int = MASK):
    """No reserved tree slots. Invalid MM IDs and post-stop suffixes cannot reach a codebook."""
    out = []
    for t in trails:
        if not t.q10:
            continue
        ids = []
        for token in t.ids[:DEPTH]:
            if not 0 <= token < vocab or token == mask_id:
                break
            ids.append(int(token))
            if token in stop:
                break
        if ids:
            out.append(Trail(tuple(ids), t.q10 / 1024, t.source))
        if len(out) == PATHS:
            break
    return tuple(out)


def pack(trails, dest, vocab: int = VOCAB) -> int:
    """Write an int32[8,16] host view; inactive rows are never followed.

    Returns packed uint32 `trail_flags`:
      - bits [0..7]  (`sam_mask`): rows from SAM copy sources (Bayesian depth-0 gating)
      - bits [8..15] (`grammar_mask`): rows from Grammar FSM sources (uncontested HMM boost)
    """
    dest.fill(-1)
    dest[:, 0] = 0
    trail_flags = 0
    for i, t in enumerate(compact(trails, vocab=vocab)):
        dest[i, 0] = t.q10
        dest[i, 1 : 1 + len(t.ids)] = t.ids
        if t.source in SAM_SOURCES:
            trail_flags |= (1 << i)
        elif t.source.startswith("grammar"):
            trail_flags |= (1 << (8 + i))
    return trail_flags


def extract_sampler_temp(job) -> float:
    """Extract target sampling temperature T_job from an ExLlamaV3 Job (0.0 for greedy)."""
    t_job = 0.0
    smp = getattr(job, "sampler", None)
    if smp is None:
        return 0.0
    stack = getattr(smp, "steps", None)
    if stack is None:
        stack = getattr(smp, "stack", None)
    if not stack:
        return 0.0
    is_greedy = False
    for st in stack:
        cname = type(st).__name__
        if cname == "SS_Argmax":
            is_greedy = True
        elif cname == "SS_Temperature":
            t_job = float(getattr(st, "temperature", 0.0))
        elif cname == "SS_Fused":
            if getattr(st, "mode", 0) == 0:  # MODE_ARGMAX
                is_greedy = True
            else:
                inv_t = float(getattr(st, "inv_temp", 0.0))
                if inv_t > 0.0:
                    t_job = 1.0 / inv_t
    return 0.0 if is_greedy else max(0.0, t_job)


def compute_quadrature_temp(
    t_job: float,
    raw_unscaled: bool = True,
    pre_scale: float = 0.196116135,
    t0_raw: float = 1.65,
    t0_scaled: float = 0.35,
    minp_shrink: float = 0.82,
) -> float:
    """Quadrature sampling-temperature calibration: T_eff = sqrt(T0^2 + (alpha_T * T_job)^2).

    Adapts tree width/depth immediately from step 0 across greedy T=0 (1.65 raw) to
    stochastic T=0.8 (3.73 raw on Muse-Glimmer-1.5 with pre_scale=0.1961).
    """
    t0 = t0_raw if raw_unscaled else t0_scaled
    if t_job <= 1e-4:
        return t0
    eff_pre = max(float(pre_scale), 1e-4) if raw_unscaled else 1.0
    alpha_t = minp_shrink / eff_pre
    return math.sqrt(t0 * t0 + (alpha_t * t_job) ** 2)


def compute_sam_odds(match_len: int, recency_tokens: int | None = None) -> float:
    """Calibrated copy-mode prior odds for a suffix match of length `match_len`.

    Inside the V3 tree kernel (when Bayesian depth-0 SAM gating is active), these odds
    undergo an exact Bayesian posterior update against DFlash-2's depth-0 distribution,
    suppressing stale copies and coincidental prose 3-grams while promoting confirmed copies.
    """
    if match_len < 3:
        return 0.0
    if match_len == 3:
        odds = 0.14
    elif match_len == 4:
        odds = 0.55
    elif match_len == 5:
        odds = 1.40
    else:
        odds = min(6.0, 2.0 + 0.65 * (match_len - 5))
    if recency_tokens is not None:
        if recency_tokens < 2000:
            odds = min(7.5, odds * 1.25)
        elif recency_tokens > 16000 and match_len <= 4:
            odds *= 0.72
    return odds


def copy_trail(ids, matched: int, source: str, recency_tokens: int | None = None) -> Trail:
    """Build a prior Trail from a SAM match. Backward-compatible with 3-arg Track 3 calls."""
    if recency_tokens is None:
        # Preserve smooth monotonic mapping across match_len >= 3
        odds = 0.0 if matched < 3 else 0.32 if matched < 5 else 1.0 if matched < 9 else 3.5
    else:
        odds = compute_sam_odds(matched, recency_tokens)
    return Trail(tuple(ids[:DEPTH]), odds, source)


class Calibration:
    """Censored online EWMA calibration over queried path edges only.

    Leaf-only, forced, and rewound/truncated rows are excluded. Solves the exact
    monotone moment equation sum_{k=1}^D exposure[k-1] * alpha^k = hits for `alpha`
    and takes a clipped conditional NLL log-step for `temperature`.
    """
    def __init__(
        self,
        temperature: float = 1.25,
        alpha: float = 0.97,
        forgetting: float = 0.95,
        t_min: float = 0.2,
        t_max: float | None = None,
    ):
        self.temperature = float(temperature)
        self.alpha = float(alpha)
        self.forgetting = float(forgetting)
        self.t_min = float(t_min)
        self.t_max = float(t_max) if t_max is not None else max(4.0, min(12.0, 2.5 * self.temperature))
        self.exposure = [0.0] * DEPTH
        self.exposure[0] = 8.0
        self.hits = 8.0 * self.alpha

    def reseed_temperature(self, temperature: float) -> None:
        """Initialize temperature from quadrature T_eff(T_job) on first round before observations."""
        self.temperature = float(temperature)
        self.t_max = max(4.0, min(12.0, 2.5 * self.temperature))

    def observe(self, labels) -> None:
        # (1-based depth, sum of raw probabilities of available children,
        #  actual match, centered draft logits divided by T, index in draft top-k or -1)
        if not labels:
            return
        f = self.forgetting
        a = self.exposure
        for i in range(DEPTH):
            a[i] *= f
        self.hits *= f
        grad = 0.0
        count = 0
        for depth, covered, hit, z, rank in labels:
            a[depth - 1] += covered
            self.hits += int(hit)
            if rank >= 0:
                weights = [math.exp(v) for v in z]
                wsum = sum(weights)
                if wsum > 0.0:
                    mean = sum(v * w for v, w in zip(z, weights)) / wsum
                    grad += max(-2.0, min(2.0, mean - z[rank]))
                    count += 1
        # Monotone moment equation, not a division by realized tau. Effective exposure ~20 rounds.
        lo, hi = 0.5, 1.0
        for _ in range(16):
            m = (lo + hi) * 0.5
            v = 0.0
            for x in reversed(a):
                v = (v + x) * m
            if v < self.hits:
                lo = m
            else:
                hi = m
        self.alpha = (lo + hi) * 0.5
        if count:
            self.temperature = min(
                self.t_max,
                max(self.t_min, self.temperature * math.exp(0.04 * grad / count)),
            )


def row_seeds(rng, depths):
    """Unvisited siblings share the serial draw at their depth, not physical row.

    CRITICAL LOSSLESSNESS FIX: The caller saves RNG state before staging, then replays
    just `positions_used` draws after early termination. Mapping seeds by node depth
    guarantees every root-to-leaf path consumes draws 0, 1, ..., positions_used-1 in
    exact serial order with zero RNG-draw reuse across rounds.
    """
    seeds = [rng.randint(0, (1 << 32) - 1) for _ in range(max(depths) + 1)]
    return [seeds[d] for d in depths]


class Recycling:
    """Bounded, per-conversation two-successor table from rejected tree nodes.

    Never consumes sampler RNG; strictly cleared on banned-string rewind.
    """
    def __init__(self, capacity: int = 2048, ttl: int = 128):
        self.rows: OrderedDict[int, tuple[int, tuple[int, ...]]] = OrderedDict()
        self.capacity = capacity
        self.ttl = ttl
        self.tick = 0

    def record(self, tokens, top2, accepted) -> None:
        self.tick += 1
        used = set(accepted)
        seen = set()
        # Physical order is best-first. Retain the highest-ranked rejected context per token.
        for i, token in enumerate(tokens):
            if i in used or token in seen or token in STOP:
                continue
            seen.add(token)
            pair = tuple(int(x) for x in top2[i] if 0 <= x < VOCAB and x != MASK)
            if not pair:
                continue
            self.rows[token] = (self.tick, pair)
            self.rows.move_to_end(token)
            if len(self.rows) > self.capacity:
                self.rows.popitem(last=False)

    def get(self, token: int) -> tuple[int, ...]:
        row = self.rows.get(token)
        return row[1] if row and self.tick - row[0] < self.ttl else ()

    def proposals(self, anchor: int):
        for j, token in enumerate(self.get(anchor)):
            seq = [token]
            while len(seq) < 4 and seq[-1] not in STOP:
                more = self.get(seq[-1])
                if not more or more[0] in seq:
                    break
                seq.append(more[0])
            yield Trail(tuple(seq), (0.17, 0.055)[j], "recycle")


class TreePolicy:
    """One instance per Job, carried only over its requeues. All state is proposal-only.

    Respects independent A/B env toggles:
      - EXL3_OPT_GRAMMAR (default 1): schema Grammar (if attached) or zero-overhead ID FSM
      - EXL3_OPT_CALIB   (default 1): censored online EWMA calibration (starting from T_eff)
      - EXL3_OPT_FORK    (default 1): ForkOPT off-spine pairwise re-anchoring + discount
      - EXL3_OPT_TAIL_LSE(default 1): exact full-vocab tail_lse normalization
      - EXL3_OPT_BAYES_SAM(default 1): Bayesian depth-0 SAM gating
      - EXL3_TREE_RECYCLE(default 1): rejected-row Recycling
      - EXL3_ZE_MARGIN(default 0): Frontier-1 Zero-Entropy sampler-matched margin
      - EXL3_TOKEN_BANK_PATH (unset): opt-in cross-session read-only mmap N-gram token bank
      - EXL3_OPT_TOKEN_BANK (default 1 when EXL3_TOKEN_BANK_PATH is set): A/B toggle for token bank
    """
    def __init__(
        self,
        grammar=None,
        session_ids=None,
        recycle: bool | None = None,
        enable_grammar: bool | None = None,
        enable_calib: bool | None = None,
        enable_fork_opt: bool | None = None,
        enable_tail_lse: bool | None = None,
        enable_bayes_sam: bool | None = None,
        base_temp: float | None = None,
        token_bank=None,
        enable_token_bank: bool | None = None,
        bank_damping=None,
    ):
        self.enable_grammar = _env_flag("EXL3_OPT_GRAMMAR", True) if enable_grammar is None else bool(enable_grammar)
        self.enable_calib = _env_flag("EXL3_OPT_CALIB", True) if enable_calib is None else bool(enable_calib)
        self.enable_fork_opt = _env_flag("EXL3_OPT_FORK", True) if enable_fork_opt is None else bool(enable_fork_opt)
        self.enable_tail_lse = _env_flag("EXL3_OPT_TAIL_LSE", True) if enable_tail_lse is None else bool(enable_tail_lse)
        self.enable_bayes_sam = _env_flag("EXL3_OPT_BAYES_SAM", True) if enable_bayes_sam is None else bool(enable_bayes_sam)
        self.enable_token_bank = _env_flag("EXL3_OPT_TOKEN_BANK", True) if enable_token_bank is None else bool(enable_token_bank)
        use_recycle = _env_flag("EXL3_TREE_RECYCLE", True) if recycle is None else bool(recycle)

        self.grammar = grammar if self.enable_grammar else None
        self.session_ids = session_ids
        self.session_sam = None
        self.rec = Recycling() if use_recycle else None

        self.token_bank = None
        self.bank_damping = bank_damping
        self._bank_pending: tuple[int, ...] | None = None
        if token_bank is not None and self.enable_token_bank:
            self.token_bank = token_bank
        elif self.enable_token_bank and os.environ.get("EXL3_TOKEN_BANK_PATH", "").strip():
            try:
                from .token_bank import open_env_bank
            except ImportError:
                from token_bank import open_env_bank
            self.token_bank = open_env_bank()
        if self.token_bank is not None and self.bank_damping is None:
            try:
                from .token_bank import BankDamping
            except ImportError:
                from token_bank import BankDamping
            self.bank_damping = BankDamping()

        init_t = float(base_temp) if base_temp is not None else 1.65
        self.cal = Calibration(temperature=init_t, alpha=0.985)
        self._temp_seeded = base_temp is not None
        self.trail_flags = 0
        self.stop_tokens = (END, EOT)

        self.trace = None
        self.paths = None
        self.host = None
        self.tail_lse = None
        self.ze = None

    @property
    def ze_active(self) -> bool:
        return bool(self.ze is not None and self.ze.active)

    def prepare_ze(
        self,
        job,
        torch,
        device,
        *,
        depth_seeded: bool = True,
        force_spine: bool = False,
    ) -> bool:
        """Prepare optional Zero-Entropy Margin state (strictly gated on EXL3_ZE_MARGIN=1)."""
        if self.ze is None:
            if __package__:
                from .ze_margin import ZEMarginState
            else:
                from ze_margin import ZEMarginState
            self.ze = ZEMarginState()
        return self.ze.prepare(
            job,
            torch,
            device,
            depth_seeded=depth_seeded,
            force_spine=force_spine,
        )

    def configure_ze_scale(self, raw_unscaled: bool, pre_scale: float = 1.0) -> None:
        if self.ze is not None:
            self.ze.configure_scale(raw_unscaled=raw_unscaled, pre_scale=pre_scale)

    def configure_temperature(self, t_eff: float, force_fixed: bool = False) -> None:
        """Seed initial temperature from quadrature T_eff(T_job) on first round (or pin if fixed)."""
        if force_fixed or not self.enable_calib:
            self.cal.temperature = float(t_eff)
            self._temp_seeded = True
        elif not self._temp_seeded:
            self.cal.reseed_temperature(float(t_eff))
            self._temp_seeded = True

    def prepare(self, job, ext, torch, device, vocab: int = VOCAB) -> None:
        seq = job.sequences[0].sequence_ids.torch()
        paths: list[Trail] = []

        # 1. Recency-biased Prompt SAM (with earliest fallback when diverged & match_len >= 5)
        if _env_flag("EXL3_DFLASH2_HYBRID_TREE", True):
            if job.sam is None:
                job.sam = ext.BC_SAM()
            if hasattr(job, "get_hybrid_draft_multi"):
                recent_toks, mlen, recency, earliest_toks = job.get_hybrid_draft_multi(DEPTH)
                if recent_toks is not None and mlen >= 3:
                    paths.append(copy_trail(recent_toks, mlen, "prompt_recent", recency_tokens=recency))
                    if earliest_toks is not None and mlen >= 5:
                        e_odds = compute_sam_odds(mlen, 10000) * 0.35
                        paths.append(Trail(tuple(earliest_toks[:DEPTH]), e_odds, "prompt_earliest"))
            else:
                hint, matched = job.get_hybrid_draft(DEPTH)
                if matched >= 3:
                    paths.append(copy_trail(hint[0].tolist(), matched, "prompt"))

        # 2. Request-scoped completed assistant session history SAM
        history = self.session_ids
        if history is not None and history.numel():
            if self.session_sam is None:
                self.session_sam = ext.BC_SAM()
                self.session_sam.accept_tensor(history)
            if hasattr(self.session_sam, "lookup_suffix"):
                length, end = self.session_sam.lookup_suffix(seq, 256)
                if length >= 3:
                    trail = copy_trail(history[end : end + DEPTH].tolist(), length, "session", recency_tokens=2500)
                    if trail.ids and all(trail.ids != p.ids for p in paths):
                        paths.append(trail)

        # 3. Muse-Glimmer ATEM / Channel Grammar Prior (schema-aware OR zero-overhead ID FSM)
        if self.enable_grammar:
            if self.grammar is not None:
                paths.extend(self.grammar.propose(seq))
            else:
                from .glimmer_prior import get_glimmer_grammar_trails
                tail_ids = seq[0, max(0, seq.shape[-1] - 24) :].tolist()
                paths.extend(get_glimmer_grammar_trails(tail_ids, DEPTH))

        # 3.5. Cross-session read-only mmap N-gram Token Bank (opt-in, Bayesian stale-damped)
        self._bank_pending = None
        if self.token_bank is not None and len(paths) < PATHS:
            tail8 = seq[0, max(0, seq.shape[-1] - 8) :].tolist()
            raw_trail = self.token_bank.lookup(tail8)
            if raw_trail is not None and all(raw_trail.ids != p.ids for p in paths):
                damped = self.bank_damping.damp(raw_trail) if self.bank_damping is not None else raw_trail
                if damped is not None:
                    paths.append(damped)
                    self._bank_pending = damped.ids

        # 4. Bounded rejected-row Recycling
        if self.rec is not None:
            paths.extend(self.rec.proposals(int(seq[0, -1])))

        dev = torch.device(device)
        if self.paths is None or self.paths.device != dev:
            self.trace = torch.empty((16, 34), dtype=torch.float32, device=dev)
            self.paths = torch.empty((PATHS, 16), dtype=torch.int32, device=dev)
            self.host = torch.empty((PATHS, 16), dtype=torch.int32, pin_memory=True)
            self.tail_lse = torch.empty((1, DEPTH), dtype=torch.float32, device=dev)
        self.trail_flags = pack(paths, self.host.numpy(), vocab=vocab)
        self.paths.copy_(self.host, non_blocking=True)

    def finish(self, tokens, children, visited, accepted, logits, rewound: bool = False) -> None:
        bank_pending = self._bank_pending
        self._bank_pending = None
        if rewound:
            if self.rec is not None:
                self.rec = Recycling(self.rec.capacity, self.rec.ttl)
            return
        if bank_pending is not None and self.bank_damping is not None and visited:
            matched_depth = 0
            for depth, _node, actual in visited:
                idx = depth - 1
                if idx == matched_depth and idx < len(bank_pending) and actual == bank_pending[idx]:
                    matched_depth += 1
                else:
                    break
            self.bank_damping.observe(matched_depth)
        # Only rejected rows are imported for Recycling (never passed through sampler).
        # Guard logits shape for zero-logit-write EXL3_GLIMMER_VERIFY_HEAD compact_ids.
        pairs = None
        if self.rec is not None and logits is not None and logits.shape[-1] >= 2 and len(accepted) != len(tokens):
            vlim = min(VOCAB, int(logits.shape[-1]))
            pairs = logits[0, :, :vlim].topk(2, dim=-1).indices
        if self.enable_calib and visited and self.trace is not None:
            trace = self.trace.tolist()
            labels = []
            for depth, node, actual in visited:
                edges = children[node]
                if not edges:
                    continue
                z = trace[node]
                covered = sum(trace[child][32] for _, child in edges)
                hit = any(tok == actual for tok, _ in edges)
                rank = next((i for i in range(K) if int(z[i]) == actual), -1)
                labels.append((depth, covered, hit, z[K : 2 * K], rank))
            self.cal.observe(labels)
        if pairs is not None:
            self.rec.record(tokens, pairs.tolist(), accepted)
        elif self.rec is not None:
            self.rec.tick += 1
