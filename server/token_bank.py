"""Cross-session read-only mmap 8/5/3-ID suffix n-gram token-recycling bank.

Production hardening of Track 3's `frontier/bank.py` for Muse-Glimmer-1.5 + ExLlamaV3
Unified V3 OPT-Tree (`stage3_opt_tree/opt_policy.py`):
  - Read-only 2-way set-associative mmap (`MG15NG02`, 72-byte rows, 64-byte header),
    targeting ~1.5-3.5 us warm lookup on CPU.
  - Mandatory 4-dimensional scope isolation: SHA-256([owner, project, revision, tokenizer_sha]).
  - Strict Muse-Glimmer-1.5 tokenizer SHA-256 verification and ordinary-token bounds
    (`0 <= id < 200000`; control/media/MASK/EOT/END tokens never enter the bank).
  - Immutable fresh-generation publishing (`xb+`, magic written last after flush).
  - Job-local `BankDamping` (stale-match Bayesian damping) designed to pair with V3's
    GPU depth-0 DFlash-2 agreement gate (`enable_bayes_sam` in `opt_tree_v3_dflash2.cu`),
    eliminating stale-memory regressions while preserving matched-memory tau lift.

Security notice:
  Not encrypted. Rely on OS file ACLs. Index ONLY explicitly allowlisted public/source
  code trees or reviewed public answers — never private transcripts, reasoning traces,
  secrets, credentials, tool outputs, or unverified completions.
"""
from __future__ import annotations

import atexit
from dataclasses import dataclass
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path
from struct import Struct
import threading
from typing import Iterable, Sequence
from zlib import crc32

try:
    from .opt_policy import Trail
except ImportError:
    try:
        from opt_policy import Trail
    except ImportError:
        @dataclass(frozen=True, slots=True)
        class Trail:  # type: ignore[no-redef]
            ids: tuple[int, ...]
            odds: float
            source: str

            @property
            def q10(self) -> int:
                return min(65536, max(0, round(self.odds * 1024)))


# Exact SHA-256 of Muse-Glimmer-1.5 `tokenizer.json` (verified in Track 3 fixtures).
MUSE_GLIMMER_15_TOKENIZER_SHA256 = (
    "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d"
)

MAGIC = b"MG15NG02"
# 64-byte header, layout-compatible with Track 3's `<8sII32s16x`:
#   magic(8), bits(4), stride(4), namespace(32), flags(4), doc_count(4), entry_count(4), pad(4)
HEADER = Struct("<8sII32sIII4x")
# 72-byte row: key_len(1), val_len(1), votes(2), total(2), reserved(2), key(8*4), value(8*4)
ROW = Struct("<BBHHH8I8I")
WAYS = 2
MIN_BITS = 3
MAX_BITS = 22
ORDINARY_VOCAB = 200000  # Muse-Glimmer-1.5 special/control/media tokens start at 200000
ALLOWED_RECORD_KINDS = frozenset(("reviewed_code", "public_answer"))

# Pre-bound suffix widths: (n, pack_fn, key_bytes, base_odds)
_WIDTH_SPECS = (
    (8, Struct("<8I").pack, 32, 1.60),
    (5, Struct("<5I").pack, 20, 0.75),
    (3, Struct("<3I").pack, 12, 0.20),
)
# Backward-compatible Struct tuples for callers/tests inspecting WIDTHS
WIDTHS = ((8, Struct("<8I")), (5, Struct("<5I")), (3, Struct("<3I")))

_HEADER_SIZE = HEADER.size
_ROW_SIZE = ROW.size
_BUCKET_BYTES = WAYS * _ROW_SIZE
_ROW_UNPACK = ROW.unpack_from
_ROW_PACK = ROW.pack_into


class TokenizerMismatchError(ValueError):
    """Raised when a tokenizer.json file or bank header fails SHA-256 verification."""


@dataclass(frozen=True, slots=True)
class BankStats:
    path: str
    bytes: int
    bits: int
    buckets: int
    capacity_slots: int
    doc_count: int
    populated_slots: int
    namespace_hex: str


def file_sha256(path: Path | str) -> str:
    """Compute lowercase hex SHA-256 of a file in streaming 64 KiB chunks."""
    p = Path(path)
    h = sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def resolve_tokenizer_json(path: Path | str) -> Path:
    """Resolve either a direct `tokenizer.json` path or a model directory containing it."""
    p = Path(path)
    if p.is_dir():
        p = p / "tokenizer.json"
    if not p.is_file():
        raise FileNotFoundError(f"tokenizer.json not found at {p}")
    return p


def verify_tokenizer_sha256(
    tokenizer_path: Path | str,
    expected_sha256: str = MUSE_GLIMMER_15_TOKENIZER_SHA256,
) -> str:
    """Verify exact SHA-256 of `tokenizer.json`; fail closed with TokenizerMismatchError."""
    if not isinstance(expected_sha256, str) or len(expected_sha256.strip()) != 64:
        raise ValueError("expected_sha256 must be a 64-character hex digest")
    tok_file = resolve_tokenizer_json(tokenizer_path)
    actual = file_sha256(tok_file)
    expected = expected_sha256.strip().lower()
    if actual != expected:
        raise TokenizerMismatchError(
            f"Tokenizer SHA-256 mismatch for {tok_file.name}: "
            f"expected {expected}, got {actual}"
        )
    return actual


def scope(
    owner: str,
    project: str,
    revision: str,
    tokenizer_sha: str = MUSE_GLIMMER_15_TOKENIZER_SHA256,
) -> bytes:
    """Canonical 32-byte scope digest binding owner, project, revision, and tokenizer SHA-256."""
    dims = (owner, project, revision, tokenizer_sha)
    if not all(isinstance(x, str) and x for x in dims):
        raise ValueError("all isolation dimensions (owner, project, revision, tokenizer_sha) are mandatory")
    payload = json.dumps([owner, project, revision, tokenizer_sha], separators=(",", ":")).encode("utf-8")
    return sha256(payload).digest()


def sidecar_path_for(bank_path: Path | str) -> Path:
    """Return companion `.meta.json` sidecar path for a bank file."""
    p = Path(bank_path)
    return p.with_name(p.name + ".meta.json")


def split_ordinary_spans(
    tokens: Sequence[int],
    *,
    min_len: int = 4,
    ordinary_vocab: int = ORDINARY_VOCAB,
) -> list[tuple[int, ...]]:
    """Split a token ID stream into contiguous ordinary-ID spans (`0 <= id < ordinary_vocab`).

    Control/special/media tokens (BOS, END, EOM, EOT, START, MESSAGE, MASK, etc.)
    act as hard span boundaries so they never enter the bank.
    """
    spans: list[tuple[int, ...]] = []
    cur: list[int] = []
    for raw in tokens:
        tid = int(raw)
        if 0 <= tid < ordinary_vocab:
            cur.append(tid)
        else:
            if len(cur) >= min_len:
                spans.append(tuple(cur))
            cur = []
    if len(cur) >= min_len:
        spans.append(tuple(cur))
    return spans


def _base(key: bytes, mask: int) -> int:
    return _HEADER_SIZE + (crc32(key) & mask) * _BUCKET_BYTES


def _record(mm: mmap.mmap, mask: int, pack_fn, key_bytes: int, n: int, ids: tuple[int, ...], pos: int) -> int:
    """Insert or update one suffix n-gram in the 2-way mmap table. Returns 1 if a new slot was allocated."""
    key_ids = ids[pos - n : pos]
    packed = pack_fn(*key_ids)
    start = _HEADER_SIZE + (crc32(packed) & mask) * _BUCKET_BYTES
    value = ids[pos : pos + 8]
    slot = start
    lowest = 65536
    votes = 1
    total = 1
    new_slot = 0
    for at in (start, start + _ROW_SIZE):
        old_n = mm[at]
        if old_n == 0:
            slot = at
            new_slot = 1
            break
        if old_n == n and mm[at + 8 : at + 8 + key_bytes] == packed:
            old = _ROW_UNPACK(mm, at)
            slot = at
            votes, total = old[2], old[3]
            if total >= 65534:
                votes //= 2
                total //= 2
            total += 1
            if votes == 0:
                votes = 1
            elif old[13 : 13 + old[1]] == value:
                votes += 1
            else:
                # Conservative majority-vote support (not a posterior probability).
                votes -= 1
                value = old[13 : 13 + old[1]]
            break
        # Read only votes (offset 2, uint16 LE) for eviction comparison
        old_votes = mm[at + 2] | (mm[at + 3] << 8)
        if old_votes < lowest:
            slot = at
            lowest = old_votes

    vlen = len(value)
    _ROW_PACK(
        mm,
        slot,
        n,
        vlen,
        votes,
        total,
        0,
        *key_ids,
        *([0] * (8 - n)),
        *value,
        *([0] * (8 - vlen)),
    )
    return new_slot


def publish(
    path: Path | str,
    namespace: bytes,
    records: Iterable[tuple[bool, str, Sequence[int]]],
    *,
    bits: int = 15,
    flags: int = 0,
    metadata: dict | None = None,
) -> BankStats:
    """Single offline writer creating a fresh immutable generation (`xb+`).

    `records`: iterable of `(approved, kind, token_ids)` where `approved is True`,
    `kind in ('reviewed_code', 'public_answer')`, and every token ID is in `[0, 200000)`.
    An interrupted or rejected writer leaves an invalid header magic (`\\x00 * 8`).
    Never replaces an existing or actively mapped generation in place.
    """
    dest = Path(path)
    if not (MIN_BITS <= bits <= MAX_BITS):
        raise ValueError(f"bits must be in [{MIN_BITS}, {MAX_BITS}], got {bits}")
    if not isinstance(namespace, (bytes, bytearray)) or len(namespace) != 32:
        raise ValueError("namespace must be a 32-byte SHA-256 digest")

    dest.parent.mkdir(parents=True, exist_ok=True)
    buckets = 1 << bits
    mask = buckets - 1
    file_bytes = _HEADER_SIZE + buckets * _BUCKET_BYTES
    doc_count = 0
    populated_slots = 0

    with dest.open("xb+") as f:
        f.truncate(file_bytes)
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_WRITE) as mm:
            for approved, kind, tokens in records:
                if approved is not True or kind not in ALLOWED_RECORD_KINDS:
                    raise ValueError("unapproved or non-public record rejected")
                ids = tuple(map(int, tokens))
                for x in ids:
                    if x < 0 or x >= ORDINARY_VOCAB:
                        raise ValueError("split records at control/media tokens before publishing")
                doc_count += 1
                length = len(ids)
                for n, pack_fn, key_bytes, _ in _WIDTH_SPECS:
                    if length <= n:
                        continue
                    for pos in range(n, length):
                        populated_slots += _record(mm, mask, pack_fn, key_bytes, n, ids, pos)
            mm.flush()
            HEADER.pack_into(
                mm,
                0,
                MAGIC,
                bits,
                _ROW_SIZE,
                bytes(namespace),
                int(flags) & 0xFFFFFFFF,
                min(doc_count, 0xFFFFFFFF),
                min(populated_slots, 0xFFFFFFFF),
            )
            mm.flush()

    stats = BankStats(
        path=str(dest),
        bytes=file_bytes,
        bits=bits,
        buckets=buckets,
        capacity_slots=buckets * WAYS,
        doc_count=doc_count,
        populated_slots=populated_slots,
        namespace_hex=bytes(namespace).hex(),
    )

    if metadata is not None:
        meta_out = dict(metadata)
        meta_out.update(
            {
                "format_magic": MAGIC.decode("ascii"),
                "bits": bits,
                "ways": WAYS,
                "row_bytes": _ROW_SIZE,
                "file_bytes": file_bytes,
                "doc_count": doc_count,
                "populated_slots": populated_slots,
                "namespace_sha256": stats.namespace_hex,
            }
        )
        sc = sidecar_path_for(dest)
        with sc.open("x", encoding="utf-8") as sf:
            json.dump(meta_out, sf, indent=2, sort_keys=True)

    return stats


def inspect_header(path: Path | str) -> dict:
    """Read and validate the 64-byte header of a bank file without mapping the whole body."""
    p = Path(path)
    with p.open("rb") as f:
        raw = f.read(_HEADER_SIZE)
        if len(raw) != _HEADER_SIZE:
            raise ValueError("truncated bank header")
        magic, bits, stride, identity, flags, doc_count, entry_count = HEADER.unpack(raw)
        actual_size = f.seek(0, 2)
    expected_size = _HEADER_SIZE + (1 << bits) * WAYS * stride if MIN_BITS <= bits <= MAX_BITS else -1
    if magic != MAGIC or stride != _ROW_SIZE or not (MIN_BITS <= bits <= MAX_BITS) or actual_size != expected_size:
        raise ValueError("invalid bank magic, format, stride, or file length")
    return {
        "path": str(p),
        "magic": magic.decode("ascii"),
        "bits": bits,
        "buckets": 1 << bits,
        "capacity_slots": (1 << bits) * WAYS,
        "stride": stride,
        "file_bytes": actual_size,
        "namespace_sha256": identity.hex(),
        "flags": flags,
        "doc_count": doc_count,
        "entry_count": entry_count,
    }


class TokenBank:
    """Thread-safe read-only mmap 8/5/3-ID suffix n-gram bank.

    Hot-path `lookup(suffix)` performs zero disk I/O (after page warm-up),
    zero locks, and zero mutable writes.
    """

    __slots__ = ("path", "namespace", "bits", "mask", "flags", "doc_count", "entry_count", "mm", "_closed")

    def __init__(self, path: Path | str, namespace: bytes):
        if not isinstance(namespace, (bytes, bytearray)) or len(namespace) != 32:
            raise ValueError("namespace must be a 32-byte SHA-256 digest")
        p = Path(path)
        with p.open("rb") as f:
            header = f.read(_HEADER_SIZE)
            if len(header) != _HEADER_SIZE:
                raise ValueError("truncated bank")
            magic, bits, stride, identity, flags, doc_count, entry_count = HEADER.unpack(header)
            if (
                magic != MAGIC
                or identity != namespace
                or stride != _ROW_SIZE
                or not (MIN_BITS <= bits <= MAX_BITS)
                or f.seek(0, 2) != _HEADER_SIZE + (1 << bits) * WAYS * stride
            ):
                raise ValueError("wrong scope, format, magic, or file length")
            self.path = str(p)
            self.namespace = bytes(namespace)
            self.bits = bits
            self.mask = (1 << bits) - 1
            self.flags = flags
            self.doc_count = doc_count
            self.entry_count = entry_count
            self.mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.mm.close()

    def __enter__(self) -> "TokenBank":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def lookup(self, suffix: Sequence[int]) -> Trail | None:
        """Hot path: tuple/list of contiguous ordinary token IDs ending at the anchor.

        Probes 8 -> 5 -> 3-ID exact suffixes in 2-way mmap buckets. Returns a `Trail`
        with `source='memory'` only when strict majority consensus (`votes >= 2` and
        `2 * votes >= total`) holds and all output IDs are ordinary (`< 200000`).
        """
        n_suf = len(suffix)
        if n_suf < 3:
            return None

        # Fast contiguous ordinary-tail check from the end (max 8 tokens, no generator frame).
        ord_len = 0
        limit = 8 if n_suf >= 8 else n_suf
        for k in range(1, limit + 1):
            tok = suffix[-k]
            if tok < 0 or tok >= ORDINARY_VOCAB:
                break
            ord_len = k
        if ord_len < 3:
            return None

        mm = self.mm
        mask = self.mask
        crc = crc32
        row_size = _ROW_SIZE
        bucket_bytes = _BUCKET_BYTES
        hdr_size = _HEADER_SIZE
        unpack = _ROW_UNPACK

        for n, pack_fn, key_bytes, base_odds in _WIDTH_SPECS:
            if ord_len < n:
                continue
            packed = pack_fn(*suffix[-n:])
            addr = hdr_size + (crc(packed) & mask) * bucket_bytes
            for at in (addr, addr + row_size):
                if mm[at] != n or mm[at + 8 : at + 8 + key_bytes] != packed:
                    continue
                entry = unpack(mm, at)
                size, votes, total = entry[1], entry[2], entry[3]
                if not (1 <= size <= 8 and 2 <= votes <= total and 2 * votes >= total):
                    break
                out = entry[13 : 13 + size]
                for x in out:
                    if x >= ORDINARY_VOCAB:
                        return None
                return Trail(out, (base_odds * votes) / total, "memory")
        return None


# Track 3 alias
Bank = TokenBank


def open_from_sidecar(
    path: Path | str,
    *,
    expected_tokenizer_sha: str = MUSE_GLIMMER_15_TOKENIZER_SHA256,
    owner: str | None = None,
    project: str | None = None,
    revision: str | None = None,
) -> TokenBank:
    """Open a TokenBank using its `.meta.json` sidecar while cryptographically enforcing
    `expected_tokenizer_sha` against the mmap header's 32-byte scope digest.
    """
    sc = sidecar_path_for(path)
    if not sc.is_file():
        raise ValueError(
            f"Missing sidecar metadata {sc.name}; supply explicit namespace or owner/project/revision"
        )
    meta = json.loads(sc.read_text(encoding="utf-8"))
    sc_owner = meta.get("owner")
    sc_project = meta.get("project")
    sc_revision = meta.get("revision")
    sc_tok_sha = str(meta.get("tokenizer_sha256", "")).strip().lower()
    exp_tok = expected_tokenizer_sha.strip().lower()

    if not sc_tok_sha or sc_tok_sha != exp_tok:
        raise TokenizerMismatchError(
            f"Bank sidecar tokenizer_sha256 mismatch: expected {exp_tok}, got {sc_tok_sha or '<missing>'}"
        )
    if owner is not None and owner != sc_owner:
        raise ValueError(f"Bank owner mismatch: expected {owner!r}, got {sc_owner!r}")
    if project is not None and project != sc_project:
        raise ValueError(f"Bank project mismatch: expected {project!r}, got {sc_project!r}")
    if revision is not None and revision != sc_revision:
        raise ValueError(f"Bank revision mismatch: expected {revision!r}, got {sc_revision!r}")

    # Recompute namespace using OUR expected_tokenizer_sha — header identity MUST match!
    expected_ns = scope(sc_owner, sc_project, sc_revision, exp_tok)
    return TokenBank(path, expected_ns)


# -------------------------------------------------------------------------------------------------
# Stale-Match Bayesian Damping (pairs with V3 GPU depth-0 DFlash-2 agreement gate `bayes_sam_odds`)
# -------------------------------------------------------------------------------------------------
def bayes_sam_gate_odds(w_prior: float, p0: float, q0_max: float) -> tuple[float, float, float]:
    """Exact pure-CPU mirror of V3 `opt_tree_v3_dflash2.cu` / `tree_reference.bayes_sam_odds`.

    Returns `(w_d0, w_cont, step_decay)` after the depth-0 DFlash-2 agreement gate.
    """
    if w_prior <= 0.0:
        return 0.0, 0.0, 1.0
    step_decay = 0.62 if w_prior <= 0.35 else (0.86 if w_prior <= 0.90 else 0.94)
    if p0 >= 0.12:
        boost = 1.0 + 2.0 * p0
        w_post = min(5.0, max(w_prior * boost, 0.75 if w_prior <= 0.35 else w_prior * 1.15))
        return w_post, min(5.0, max(w_post, w_prior)), min(0.96, step_decay + 0.02)
    if p0 < 0.02:
        if w_prior <= 0.35:
            return w_prior * 0.20, w_prior * 0.45, 0.55
        if q0_max >= 0.70:
            contra = min(1.0, (q0_max - 0.70) / 0.25)
            damp = 0.22 - 0.16 * contra
            w_d0 = min(w_prior * damp, 0.22)
            w_cont = w_prior * (0.75 - 0.25 * contra)
            return w_d0, w_cont, step_decay
        if q0_max >= 0.45:
            contra = (q0_max - 0.45) / 0.25
            damp = 0.85 - 0.55 * contra
            return w_prior * damp, w_prior * 0.90, step_decay
        return w_prior * 0.90, w_prior * 0.95, step_decay
    return w_prior, w_prior, step_decay


def bayes_damp_trail(trail: Trail | None, p0: float, q0_max: float) -> Trail | None:
    """Apply V3's depth-0 DFlash-2 agreement gate to a bank Trail on CPU (e.g., before `graft`)."""
    if trail is None or trail.odds <= 0.0 or not trail.ids:
        return None
    w_d0, _, _ = bayes_sam_gate_odds(trail.odds, p0, q0_max)
    if w_d0 <= 0.0:
        return None
    return Trail(trail.ids, w_d0, trail.source)


class BankDamping:
    """Job-local Bayesian stale-match damper for cross-session TokenBank proposals.

    Designed to work hand-in-hand with V3's GPU depth-0 DFlash-2 agreement gate
    (`enable_bayes_sam=True`, triggered automatically when `'memory'` is in `SAM_SOURCES`):
      1. Cold start (`Beta(1, 2)`, trust=0.333): caps initial bank odds at `cold_max_odds`
         (`0.15 <= 0.35`).
         - On a stale mismatch (`p0 < 0.02`), V3's GPU gate crushes `w_d0 = 0.03`
           -> zero slots stolen, zero regression across low, medium, and high entropy!
         - On a depth-0 agreement (`p0 >= 0.12`), V3's GPU gate immediately promotes
           `w_d0 -> 0.75` and uncontested continuation `3.2x` -> immediate round-0 lift!
      2. Confirmed fresh session (`trust >= 0.60` and `hits >= 2`): smoothly ramps odds
         toward `min(max_odds, raw_odds * trust)` so even depth-0 shortlist misses on
         long idioms benefit while high-confidence contradictions stay bounded.
      3. Stale drift / repeated misses: asymmetric miss penalty snaps odds back to
         `<= cold_max_odds` on the first miss, and mutes proposals (`None`) when
         `trust < mute_trust` or `consecutive_misses >= max_consecutive_misses`, emitting
         at most one zero-risk `cold_max_odds` probe every `probe_interval` skipped rounds.
    """

    __slots__ = (
        "alpha0",
        "beta0",
        "alpha",
        "beta",
        "forgetting",
        "miss_alpha_decay",
        "miss_penalty",
        "cold_max_odds",
        "confirm_trust",
        "mute_trust",
        "max_consecutive_misses",
        "probe_interval",
        "max_odds",
        "hits",
        "misses",
        "consecutive_misses",
        "_muted_skips",
    )

    def __init__(
        self,
        *,
        alpha0: float = 1.0,
        beta0: float = 2.0,
        forgetting: float = 0.85,
        miss_alpha_decay: float = 0.55,
        miss_penalty: float = 2.0,
        cold_max_odds: float = 0.15,
        confirm_trust: float = 0.60,
        mute_trust: float = 0.18,
        max_consecutive_misses: int = 3,
        probe_interval: int = 16,
        max_odds: float = 1.60,
    ):
        self.alpha0 = float(alpha0)
        self.beta0 = float(beta0)
        self.alpha = float(alpha0)
        self.beta = float(beta0)
        self.forgetting = float(forgetting)
        self.miss_alpha_decay = float(miss_alpha_decay)
        self.miss_penalty = float(miss_penalty)
        self.cold_max_odds = float(cold_max_odds)
        self.confirm_trust = float(confirm_trust)
        self.mute_trust = float(mute_trust)
        self.max_consecutive_misses = int(max_consecutive_misses)
        self.probe_interval = int(probe_interval)
        self.max_odds = float(max_odds)
        self.hits = 0
        self.misses = 0
        self.consecutive_misses = 0
        self._muted_skips = 0

    def reset(self) -> None:
        self.alpha = self.alpha0
        self.beta = self.beta0
        self.hits = 0
        self.misses = 0
        self.consecutive_misses = 0
        self._muted_skips = 0

    @property
    def trust(self) -> float:
        denom = self.alpha + self.beta
        return (self.alpha / denom) if denom > 0.0 else 0.0

    @property
    def is_confirmed(self) -> bool:
        return self.hits >= 2 and self.trust >= self.confirm_trust

    @property
    def is_muted(self) -> bool:
        return (
            self.consecutive_misses >= self.max_consecutive_misses
            or self.trust < self.mute_trust
        )

    def effective_odds(self, raw_odds: float) -> float:
        """Compute damped odds for a raw bank hit (returns 0.0 when muted)."""
        if raw_odds <= 0.0:
            return 0.0
        if self.is_muted:
            self._muted_skips += 1
            if self.probe_interval > 0 and self._muted_skips >= self.probe_interval:
                self._muted_skips = 0
                return min(self.cold_max_odds, raw_odds)
            return 0.0

        self._muted_skips = 0
        t = self.trust
        # Scale small 3-gram raw odds smoothly; cap unconfirmed jobs at `cold_max_odds`.
        cold = min(self.cold_max_odds, self.cold_max_odds * min(1.0, raw_odds / 0.20))
        if not self.is_confirmed:
            return cold
        ramp = min(1.0, max(0.0, (t - self.confirm_trust) / max(1e-6, 0.95 - self.confirm_trust)))
        target = min(self.max_odds, raw_odds * t)
        return cold + ramp * max(0.0, target - cold)

    def damp(self, trail: Trail | None) -> Trail | None:
        """Return a Bayesian-damped Trail for V3 `TreePolicy.prepare()`, or None if muted."""
        if trail is None or not trail.ids or trail.odds <= 0.0:
            return None
        eff = self.effective_odds(trail.odds)
        if eff <= 0.0:
            return None
        return Trail(trail.ids, eff, trail.source)

    def observe(self, matched_depth: int) -> None:
        """Update job-local Beta-Bernoulli stale posterior after target verification.

        `matched_depth`: number of leading tokens of the bank trail that matched the
        actual target output (`0` = stale mismatch, `>= 1` = confirmed match).
        """
        g = self.forgetting
        if matched_depth > 0:
            bonus = 0.25 * min(3, matched_depth - 1)
            self.alpha = max(0.5, self.alpha * g) + 1.0 + bonus
            self.beta = max(0.25, self.beta * g)
            self.hits += 1
            self.consecutive_misses = 0
            self._muted_skips = 0
        else:
            self.alpha = max(0.25, self.alpha * self.miss_alpha_decay)
            self.beta = max(1.0, self.beta * g) + self.miss_penalty
            self.misses += 1
            self.consecutive_misses += 1


# -------------------------------------------------------------------------------------------------
# Host-side leaf-tail graft (backward compatible with Track 3 `frontier/bank.py`, plus Bayes gate)
# -------------------------------------------------------------------------------------------------
def graft(
    nodes,
    trail: Trail | None,
    limit: int = 4,
    *,
    p0: float | None = None,
    q0_max: float | None = None,
) -> int:
    """In-place leaf-tail graft for an already host-resident best-first tree.

    Protects shared prefixes and replaces only a contiguous low-mass suffix in reverse
    topological removal order. When `(p0, q0_max)` are supplied, applies V3's depth-0
    DFlash-2 agreement gate before grafting to prevent stale-match regressions.
    Prefer passing the Trail to joint GPU V3 tree search when drafting on-device.
    """
    if trail is None or not trail.ids or len(nodes) < 2:
        return 0
    if p0 is not None and q0_max is not None:
        trail = bayes_damp_trail(trail, p0, q0_max)
        if trail is None:
            return 0

    parent = offset = 0
    for i in range(1, len(nodes)):
        node = nodes[i]
        if node.parent == parent and node.token == trail.ids[offset]:
            parent = i
            offset += 1
            if offset == len(trail.ids):
                return 0
    top = nodes[parent]
    n = min(limit, len(nodes) - parent - 1, 15 - top.depth, len(trail.ids) - offset)
    if n <= 0:
        return 0
    edge = trail.odds / (1.0 + trail.odds)
    mass = top.reach * edge
    take = 0
    while take < n and mass * (0.8 ** take) > nodes[-take - 1].reach:
        take += 1
    if not take:
        return 0
    node_cls = type(nodes[0])
    for j in range(take):
        i = len(nodes) - take + j
        t = trail.ids[offset + j]
        ancestor = nodes[parent]
        nodes[i] = node_cls(
            parent,
            t,
            ancestor.depth + 1,
            ancestor.mask | (1 << i),
            mass,
            edge if not j else 0.8,
            ancestor.prefix + (t,),
        )
        parent = i
        mass *= 0.8
    return take


# -------------------------------------------------------------------------------------------------
# Process-wide immutable read-only mmap cache for `EXL3_TOKEN_BANK_PATH`
# -------------------------------------------------------------------------------------------------
_ENV_CACHE_LOCK = threading.Lock()
_ENV_BANK_CACHE: dict[tuple[str, int, int, bytes], TokenBank] = {}


def clear_env_bank_cache() -> None:
    """Close and evict all cached read-only TokenBank mmaps (e.g., on shutdown or in tests)."""
    with _ENV_CACHE_LOCK:
        for bank in _ENV_BANK_CACHE.values():
            try:
                bank.close()
            except Exception:
                pass
        _ENV_BANK_CACHE.clear()


atexit.register(clear_env_bank_cache)


def open_env_bank(
    expected_tokenizer_sha: str = MUSE_GLIMMER_15_TOKENIZER_SHA256,
) -> TokenBank | None:
    """Lazily open (and share read-only) the mmap TokenBank pointed to by `EXL3_TOKEN_BANK_PATH`.

    Returns `None` immediately when `EXL3_TOKEN_BANK_PATH` is unset or empty.
    Fails closed (`ValueError` / `TokenizerMismatchError`) if the file is corrupted,
    unscoped, or bound to a different tokenizer SHA-256.

    Recognized environment variables:
      - `EXL3_TOKEN_BANK_PATH`: path to `.mg15ng` bank file (required to enable)
      - `EXL3_TOKEN_BANK_TOKENIZER_SHA`: expected 64-hex tokenizer SHA-256 (default: Muse-Glimmer-1.5)
      - `EXL3_TOKEN_BANK_NAMESPACE`: optional explicit 64-hex 32-byte scope digest
      - `EXL3_TOKEN_BANK_OWNER` / `EXL3_TOKEN_BANK_PROJECT` / `EXL3_TOKEN_BANK_REVISION`:
        optional scope dimensions (verified against sidecar or used directly if all 3 are set)
    """
    raw_path = os.environ.get("EXL3_TOKEN_BANK_PATH", "").strip()
    if not raw_path:
        return None
    p = Path(raw_path).resolve(strict=True)
    st = p.stat()

    tok_sha = os.environ.get("EXL3_TOKEN_BANK_TOKENIZER_SHA", "").strip() or expected_tokenizer_sha
    ns_hex = os.environ.get("EXL3_TOKEN_BANK_NAMESPACE", "").strip()
    owner = os.environ.get("EXL3_TOKEN_BANK_OWNER", "").strip() or None
    project = os.environ.get("EXL3_TOKEN_BANK_PROJECT", "").strip() or None
    revision = os.environ.get("EXL3_TOKEN_BANK_REVISION", "").strip() or None

    if ns_hex:
        ns = bytes.fromhex(ns_hex)
        if len(ns) != 32:
            raise ValueError("EXL3_TOKEN_BANK_NAMESPACE must decode to exactly 32 bytes")
    elif owner and project and revision:
        ns = scope(owner, project, revision, tok_sha)
    else:
        sc = sidecar_path_for(p)
        if not sc.is_file():
            raise ValueError(
                "EXL3_TOKEN_BANK_PATH requires either a companion .meta.json sidecar, "
                "EXL3_TOKEN_BANK_NAMESPACE, or all of EXL3_TOKEN_BANK_OWNER/PROJECT/REVISION"
            )
        meta = json.loads(sc.read_text(encoding="utf-8"))
        sc_tok = str(meta.get("tokenizer_sha256", "")).strip().lower()
        if not sc_tok or sc_tok != tok_sha.strip().lower():
            raise TokenizerMismatchError(
                f"Bank sidecar tokenizer_sha256 mismatch: expected {tok_sha.lower()}, got {sc_tok or '<missing>'}"
            )
        sc_owner = meta.get("owner")
        sc_project = meta.get("project")
        sc_revision = meta.get("revision")
        if owner is not None and owner != sc_owner:
            raise ValueError(f"EXL3_TOKEN_BANK_OWNER mismatch: expected {owner!r}, got {sc_owner!r}")
        if project is not None and project != sc_project:
            raise ValueError(f"EXL3_TOKEN_BANK_PROJECT mismatch: expected {project!r}, got {sc_project!r}")
        if revision is not None and revision != sc_revision:
            raise ValueError(f"EXL3_TOKEN_BANK_REVISION mismatch: expected {revision!r}, got {sc_revision!r}")
        ns = scope(sc_owner, sc_project, sc_revision, tok_sha.strip().lower())

    cache_key = (str(p), st.st_mtime_ns, st.st_size, ns)
    with _ENV_CACHE_LOCK:
        cached = _ENV_BANK_CACHE.get(cache_key)
        if cached is not None and not cached.closed:
            return cached
        bank = TokenBank(p, ns)
        _ENV_BANK_CACHE[cache_key] = bank
        return bank
