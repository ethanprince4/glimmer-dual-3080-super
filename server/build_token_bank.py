#!/usr/bin/env python3
"""Offline CLI indexer for the Cross-Session Persistent N-Gram Token-Recycling Bank.

STRICT SAFETY GUARANTEES:
  - Indexes ONLY explicitly supplied `--root <dir>` public/source code directories.
    No implicit home/disk/workspace scan; rejects sensitive root paths (`.ssh`, `.aws`,
    `.t3`, `AppData`, home root, drive roots, transcript/session directories, etc.).
  - Enforces a strict source-code extension allowlist (Python/TS/JS/Rust/C/C++/CUDA/etc.),
    automatically skipping `.env`, private keys, credentials, secrets, `.jsonl`
    transcripts, lockfiles, minified bundles, symlinks, oversized files, and binaries.
  - Content-level secret screen skips any file containing private key headers, API keys,
    embedded URL credentials, or hardcoded secret assignments (never logs matched text).
  - Verifies Muse-Glimmer-1.5's exact `tokenizer.json` SHA-256 BEFORE indexing anything.
  - Pure CPU (uses HuggingFace `tokenizers` directly on `tokenizer.json`; never loads
    model weights or touches the GPU).
  - Publishes an immutable fresh-generation read-only mmap (`MG15NG02`) + `.meta.json`
    sidecar (`xb+`, never overwrites an actively mapped bank in place).
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import fnmatch
import json
import os
from pathlib import Path
import re
import sys
from typing import Callable, Iterable, Sequence

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from token_bank import (
    ALLOWED_RECORD_KINDS,
    MAX_BITS,
    MIN_BITS,
    MUSE_GLIMMER_15_TOKENIZER_SHA256,
    ORDINARY_VOCAB,
    BankStats,
    TokenizerMismatchError,
    publish,
    resolve_tokenizer_json,
    scope,
    split_ordinary_spans,
    verify_tokenizer_sha256,
)

# Strict source-code allowlist (excludes .env, .jsonl transcripts, .json/.yaml configs, binaries)
DEFAULT_CODE_EXTENSIONS: frozenset[str] = frozenset(
    (
        ".py", ".pyi", ".pxd", ".pyx",
        ".ts", ".tsx", ".mts", ".cts",
        ".js", ".jsx", ".mjs", ".cjs",
        ".rs",
        ".c", ".h", ".cc", ".hh", ".cpp", ".hpp", ".cxx", ".hxx", ".cu", ".cuh", ".inl",
        ".go", ".java", ".kt", ".cs", ".swift", ".zig", ".sql", ".glsl", ".wgsl",
    )
)

DOC_EXTENSIONS: frozenset[str] = frozenset((".md", ".rst"))

# Never allow these extensions even if passed via `--ext`
FORBIDDEN_EXTENSIONS: frozenset[str] = frozenset(
    (
        ".env", ".pem", ".key", ".p12", ".pfx", ".jks", ".keystore", ".kdbx",
        ".gpg", ".asc", ".age", ".crt", ".cer", ".der",
        ".jsonl", ".log", ".sqlite", ".sqlite3", ".db", ".bak",
        ".exe", ".dll", ".so", ".dylib", ".pyd", ".o", ".obj", ".a", ".lib", ".bin",
        ".safetensors", ".gguf", ".pt", ".pth", ".ckpt", ".onnx", ".whl",
        ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".rar",
        ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".pdf", ".mp4", ".mp3", ".wav",
    )
)

# Directories pruned before descent (lowercase comparison)
SKIP_DIR_NAMES: frozenset[str] = frozenset(
    (
        ".git", ".hg", ".svn",
        "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox", ".nox",
        "node_modules", "target", "dist", "build", "out",
        ".venv", "venv", "env", ".conda", "vendor", "third_party",
        ".next", ".nuxt", ".turbo", "cmake-build-debug", "cmake-build-release",
        ".ssh", ".aws", ".gnupg", ".kube", ".docker",
        ".secrets", "secrets", "credentials", "private",
        "transcripts", "sessions",
        ".t3", ".cursor", ".claude", ".codex", ".gemini", ".omp",
    )
)

# Forbidden root path segments (blocks indexing sensitive home/agent/credential subtrees)
FORBIDDEN_ROOT_SEGMENTS: frozenset[str] = frozenset(
    (
        ".ssh", ".aws", ".gnupg", ".kube", ".docker",
        ".secrets", "secrets", "credentials", "private",
        "transcripts", "sessions",
        ".t3", ".cursor", ".claude", ".codex", ".gemini", ".omp",
        "appdata", "keychain", "keyrings",
    )
)

# Forbidden filename glob patterns (lowercase comparison)
FORBIDDEN_FILENAME_GLOBS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*.env",
    "*.env.*",
    ".npmrc",
    ".pypirc",
    ".netrc",
    ".htpasswd",
    ".pgpass",
    ".git-credentials",
    "id_rsa*",
    "id_ed25519*",
    "id_ecdsa*",
    "id_dsa*",
    "authorized_keys",
    "known_hosts",
    "secret.*",
    "secrets.*",
    "*.secret.*",
    "*.secrets.*",
    "*credentials*",
    "*passwd*",
    "*.min.js",
    "*.min.mjs",
    "*.bundle.js",
    "*.map",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "cargo.lock",
)

# Content-level secret screen (aligned with Track 3 `omp_extract.py` UNSAFE patterns).
# Never logs or echoes matched content!
SECRET_CONTENT_RE = re.compile(
    r"(?:"
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"
    r"|\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}"
    r"|sk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|AIza[0-9A-Za-z_-]{35}"
    r"|glpat-[A-Za-z0-9_-]{20,}"
    r"|npm_[A-Za-z0-9]{36})\b"
    r"|\$\$SEC\d+\$\$"
    r"|(?i:\b(?:bearer|basic)\s+[A-Za-z0-9._~+/=-]{16,})"
    r"|https?://[^/\s@:\"'`]+:[^/\s@\"'`]+@"
    r"|(?i:\b(?:api[_-]?key|secret[_-]?key|access[_-]?key|private[_-]?key"
    r"|client[_-]?secret|auth[_-]?token|password|passwd)\b\s*[:=]\s*[\"'][A-Za-z0-9_+/=.-]{16,}[\"'])"
    r")"
)

DEFAULT_MAX_FILE_BYTES = 512 * 1024  # 512 KiB
MIN_FILE_BYTES = 16


@dataclass(frozen=True, slots=True)
class IndexReport:
    out_path: str | None
    dry_run: bool
    owner: str
    project: str
    revision: str
    tokenizer_sha256: str
    files_indexed: int
    spans_indexed: int
    tokens_indexed: int
    bytes_indexed: int
    skipped: dict[str, int]
    stats: BankStats | None


def validate_allowlisted_root(root: Path | str, *, allow_temp_home_subpath: bool = False) -> Path:
    """Validate that a caller-supplied `--root` is an explicit safe directory, never a home/system/secret tree."""
    raw = Path(root)
    if raw.is_symlink():
        raise ValueError(f"Refusing symlink root directory: {root}")
    resolved = raw.resolve(strict=True)
    if not resolved.is_dir():
        raise ValueError(f"Allowlisted root is not a directory: {resolved}")

    # Refuse filesystem / drive roots (e.g. `/` or `C:\`)
    if resolved == resolved.parent:
        raise ValueError(f"Refusing filesystem root directory: {resolved}")

    # Refuse user home directory itself
    try:
        home = Path.home().resolve()
        if resolved == home:
            raise ValueError("Refusing user home directory as an index root; pass a specific source repo")
    except RuntimeError:
        pass

    # Refuse any path inside sensitive credential/agent/transcript directories
    if not allow_temp_home_subpath:
        for part in resolved.parts:
            if part.lower() in FORBIDDEN_ROOT_SEGMENTS:
                raise ValueError(
                    f"Refusing sensitive directory segment {part!r} in root path"
                )
    return resolved


def is_forbidden_filename(name: str) -> bool:
    low = name.lower()
    if any(fnmatch.fnmatch(low, pat) for pat in FORBIDDEN_FILENAME_GLOBS):
        return True
    # Check multi-suffix files like `foo.key.txt` or `bar.env.local`
    suffixes = {s.lower() for s in Path(low).suffixes}
    if suffixes & FORBIDDEN_EXTENSIONS:
        return True
    return False


def is_binary_bytes(data: bytes) -> bool:
    """Fast heuristic binary check: NUL bytes or excessive non-printable control characters."""
    if not data:
        return True
    sample = data[:8192]
    if b"\x00" in sample:
        return True
    # Count non-text control bytes (ASCII < 32 excluding \t, \n, \r, \f, \v)
    ctrl = 0
    for b in sample:
        if b < 32 and b not in (9, 10, 12, 13, 11):
            ctrl += 1
    return (ctrl / len(sample)) > 0.10


def contains_secret_content(text: str) -> bool:
    """Return True if text appears to contain private keys, API tokens, or hardcoded credentials."""
    return SECRET_CONTENT_RE.search(text) is not None


def parse_extensions(ext_arg: str | None, *, include_docs: bool = False) -> frozenset[str]:
    if not ext_arg:
        return DEFAULT_CODE_EXTENSIONS | (DOC_EXTENSIONS if include_docs else frozenset())
    exts: set[str] = set()
    for raw in ext_arg.split(","):
        s = raw.strip().lower()
        if not s:
            continue
        if "*" in s or "?" in s:
            raise ValueError("wildcard extensions are forbidden")
        if not s.startswith("."):
            s = "." + s
        if s in FORBIDDEN_EXTENSIONS:
            raise ValueError(f"forbidden extension rejected: {s}")
        exts.add(s)
    if not exts:
        raise ValueError("at least one allowlisted extension is required")
    return frozenset(exts)


def scan_allowlisted_sources(
    roots: Sequence[Path | str],
    *,
    extensions: frozenset[str] = DEFAULT_CODE_EXTENSIONS,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    allow_temp_home_subpath: bool = False,
) -> tuple[list[tuple[Path, str]], Counter]:
    """Deterministically discover and screen approved source files under explicit `roots`.

    Returns `(approved_files, skip_counts)` where `approved_files` is a list of
    `(file_path, decoded_utf8_text)`. Never logs or retains rejected file contents.
    """
    if not roots:
        raise ValueError("at least one explicit --root directory is required")
    if extensions & FORBIDDEN_EXTENSIONS:
        raise ValueError("forbidden extensions present in extension set")

    resolved_roots = [
        validate_allowlisted_root(r, allow_temp_home_subpath=allow_temp_home_subpath)
        for r in roots
    ]
    skipped: Counter = Counter()
    approved: list[tuple[Path, str]] = []
    seen_real: set[Path] = set()

    for root in resolved_roots:
        for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
            cur_dir = Path(dirpath)
            # Prune excluded or symlinked subdirectories in-place, sorted for determinism
            kept_dirs: list[str] = []
            for dname in sorted(dirnames):
                dpath = cur_dir / dname
                if dpath.is_symlink():
                    skipped["symlink"] += 1
                    continue
                if dname.lower() in SKIP_DIR_NAMES:
                    skipped["excluded_dir"] += 1
                    continue
                kept_dirs.append(dname)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                fpath = cur_dir / fname
                if fpath.is_symlink():
                    skipped["symlink"] += 1
                    continue
                if is_forbidden_filename(fname):
                    skipped["secret_filename"] += 1
                    continue
                ext = fpath.suffix.lower()
                if ext not in extensions:
                    skipped["non_allowlisted_ext"] += 1
                    continue
                try:
                    real = fpath.resolve(strict=True)
                except OSError:
                    skipped["io_error"] += 1
                    continue
                if not real.is_relative_to(root):
                    skipped["outside_root"] += 1
                    continue
                if real in seen_real:
                    skipped["duplicate_file"] += 1
                    continue
                seen_real.add(real)

                try:
                    size = real.stat().st_size
                except OSError:
                    skipped["io_error"] += 1
                    continue
                if size < MIN_FILE_BYTES:
                    skipped["too_small"] += 1
                    continue
                if size > max_file_bytes:
                    skipped["oversized"] += 1
                    continue

                try:
                    raw = real.read_bytes()
                except OSError:
                    skipped["io_error"] += 1
                    continue
                if is_binary_bytes(raw):
                    skipped["binary"] += 1
                    continue
                try:
                    text = raw.decode("utf-8")
                except UnicodeDecodeError:
                    skipped["non_utf8"] += 1
                    continue
                if contains_secret_content(text):
                    skipped["secret_content"] += 1
                    continue
                approved.append((real, text))

    return approved, skipped


def load_hf_tokenizer_encoder(
    tokenizer_path: Path | str,
    *,
    expected_sha256: str = MUSE_GLIMMER_15_TOKENIZER_SHA256,
) -> tuple[Callable[[str], list[int]], str]:
    """Verify `tokenizer.json` SHA-256 and return a pure-CPU `encode_fn` + verified SHA-256.

    Never loads model weights or initializes CUDA.
    """
    tok_file = resolve_tokenizer_json(tokenizer_path)
    verified_sha = verify_tokenizer_sha256(tok_file, expected_sha256)
    try:
        from tokenizers import Tokenizer as HFTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "HuggingFace `tokenizers` package is required to tokenize source files "
            "(pure CPU; e.g., use ExLlamaV3's `.venv` or `pip install tokenizers`)."
        ) from exc
    tok = HFTokenizer.from_file(str(tok_file))

    def _encode(text: str) -> list[int]:
        return tok.encode(text, add_special_tokens=False).ids

    return _encode, verified_sha


def index_directories(
    roots: Sequence[Path | str],
    out_path: Path | str | None,
    *,
    owner: str,
    project: str,
    revision: str,
    encode_fn: Callable[[str], Sequence[int]] | None,
    tokenizer_sha256: str = MUSE_GLIMMER_15_TOKENIZER_SHA256,
    bits: int = 15,
    extensions: frozenset[str] = DEFAULT_CODE_EXTENSIONS,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    min_span_tokens: int = 4,
    dry_run: bool = False,
    allow_temp_home_subpath: bool = False,
) -> IndexReport:
    """Scan allowlisted source trees, tokenize into ordinary-ID spans, and publish a fresh TokenBank."""
    if not (MIN_BITS <= bits <= MAX_BITS):
        raise ValueError(f"bits must be in [{MIN_BITS}, {MAX_BITS}], got {bits}")
    ns = scope(owner, project, revision, tokenizer_sha256.strip().lower())

    approved_files, skipped = scan_allowlisted_sources(
        roots,
        extensions=extensions,
        max_file_bytes=max_file_bytes,
        allow_temp_home_subpath=allow_temp_home_subpath,
    )

    total_bytes = sum(len(text.encode("utf-8")) for _, text in approved_files)
    if dry_run:
        return IndexReport(
            out_path=str(out_path) if out_path is not None else None,
            dry_run=True,
            owner=owner,
            project=project,
            revision=revision,
            tokenizer_sha256=tokenizer_sha256.strip().lower(),
            files_indexed=len(approved_files),
            spans_indexed=0,
            tokens_indexed=0,
            bytes_indexed=total_bytes,
            skipped=dict(sorted(skipped.items())),
            stats=None,
        )

    if out_path is None:
        raise ValueError("out_path is required when dry_run=False")
    if encode_fn is None:
        raise ValueError("encode_fn is required when dry_run=False")

    records: list[tuple[bool, str, tuple[int, ...]]] = []
    tokens_indexed = 0
    for _fpath, text in approved_files:
        raw_ids = encode_fn(text)
        spans = split_ordinary_spans(raw_ids, min_len=min_span_tokens, ordinary_vocab=ORDINARY_VOCAB)
        for sp in spans:
            records.append((True, "reviewed_code", sp))
            tokens_indexed += len(sp)

    metadata = {
        "owner": owner,
        "project": project,
        "revision": revision,
        "tokenizer_sha256": tokenizer_sha256.strip().lower(),
        "files_indexed": len(approved_files),
        "spans_indexed": len(records),
        "tokens_indexed": tokens_indexed,
        "bytes_indexed": total_bytes,
        "skipped": dict(sorted(skipped.items())),
        "allowlisted_extensions": sorted(extensions),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    stats = publish(out_path, ns, records, bits=bits, metadata=metadata)
    return IndexReport(
        out_path=stats.path,
        dry_run=False,
        owner=owner,
        project=project,
        revision=revision,
        tokenizer_sha256=tokenizer_sha256.strip().lower(),
        files_indexed=len(approved_files),
        spans_indexed=len(records),
        tokens_indexed=tokens_indexed,
        bytes_indexed=total_bytes,
        skipped=dict(sorted(skipped.items())),
        stats=stats,
    )


def index_pretokenized_jsonl(
    jsonl_path: Path | str,
    out_path: Path | str,
    *,
    owner: str,
    project: str,
    revision: str,
    tokenizer_sha256: str,
    expected_tokenizer_sha256: str = MUSE_GLIMMER_15_TOKENIZER_SHA256,
    bits: int = 15,
) -> IndexReport:
    """Publish a bank from an explicitly reviewed pre-tokenized JSONL manifest.

    Each JSON line must have `{"approved": true, "kind": "reviewed_code"|"public_answer", "tokens": [...]}`.
    Enforces exact tokenizer SHA-256 match before publishing.
    """
    actual_sha = tokenizer_sha256.strip().lower()
    expected_sha = expected_tokenizer_sha256.strip().lower()
    if actual_sha != expected_sha:
        raise TokenizerMismatchError(
            f"Pre-tokenized manifest tokenizer_sha256 mismatch: expected {expected_sha}, got {actual_sha}"
        )
    ns = scope(owner, project, revision, actual_sha)
    p = Path(jsonl_path).resolve(strict=True)
    records: list[tuple[bool, str, tuple[int, ...]]] = []
    skipped: Counter = Counter()
    tokens_indexed = 0
    with p.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("approved") is not True or row.get("kind") not in ALLOWED_RECORD_KINDS:
                skipped["unapproved_or_kind"] += 1
                continue
            raw_ids = row.get("tokens")
            if not isinstance(raw_ids, list):
                skipped["malformed"] += 1
                continue
            for sp in split_ordinary_spans(raw_ids, min_len=4, ordinary_vocab=ORDINARY_VOCAB):
                records.append((True, row["kind"], sp))
                tokens_indexed += len(sp)

    metadata = {
        "owner": owner,
        "project": project,
        "revision": revision,
        "tokenizer_sha256": actual_sha,
        "files_indexed": 1,
        "spans_indexed": len(records),
        "tokens_indexed": tokens_indexed,
        "bytes_indexed": p.stat().st_size,
        "skipped": dict(sorted(skipped.items())),
        "source_mode": "pretokenized_jsonl",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    stats = publish(out_path, ns, records, bits=bits, metadata=metadata)
    return IndexReport(
        out_path=stats.path,
        dry_run=False,
        owner=owner,
        project=project,
        revision=revision,
        tokenizer_sha256=actual_sha,
        files_indexed=1,
        spans_indexed=len(records),
        tokens_indexed=tokens_indexed,
        bytes_indexed=p.stat().st_size,
        skipped=dict(sorted(skipped.items())),
        stats=stats,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Build an immutable read-only mmap N-gram TokenBank from explicit allowlisted source directories."
    )
    p.add_argument(
        "--root",
        action="append",
        type=Path,
        default=[],
        help="Explicit allowlisted source code directory to index (repeatable). No implicit disk scan.",
    )
    p.add_argument(
        "--pretokenized-jsonl",
        type=Path,
        default=None,
        help="Alternative offline mode: publish from reviewed pre-tokenized JSONL records.",
    )
    p.add_argument(
        "--tokenizer",
        type=Path,
        default=None,
        help="Path to Muse-Glimmer-1.5 `tokenizer.json` or model directory (pure CPU; SHA-256 verified).",
    )
    p.add_argument(
        "--expected-tokenizer-sha256",
        type=str,
        default=MUSE_GLIMMER_15_TOKENIZER_SHA256,
        help=f"Expected tokenizer.json SHA-256 (default: Muse-Glimmer-1.5 {MUSE_GLIMMER_15_TOKENIZER_SHA256[:12]}...).",
    )
    p.add_argument(
        "--tokenizer-sha256",
        type=str,
        default=None,
        help="Declared tokenizer SHA-256 for --pretokenized-jsonl (verified against --expected-tokenizer-sha256).",
    )
    p.add_argument("--owner", type=str, required=True, help="Scope owner label (e.g., 'public' or team).")
    p.add_argument("--project", type=str, required=True, help="Scope project name (e.g., 'exllamav3').")
    p.add_argument("--revision", type=str, required=True, help="Scope revision tag or git short SHA.")
    p.add_argument("--out", type=Path, default=None, help="Fresh output bank path (refuses existing files).")
    p.add_argument("--bits", type=int, default=15, help="Hash table log2 buckets (3..22; default 15 = 4.5 MiB).")
    p.add_argument("--ext", type=str, default=None, help="Comma-separated allowlisted extensions (subset of code files).")
    p.add_argument("--include-docs", action="store_true", help="Also allow .md and .rst files.")
    p.add_argument("--max-file-bytes", type=int, default=DEFAULT_MAX_FILE_BYTES, help="Max source file size in bytes.")
    p.add_argument("--dry-run", action="store_true", help="Audit allowlisted files & skip counts without writing.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.pretokenized_jsonl is not None:
        if args.root:
            raise SystemExit("Pass either --root or --pretokenized-jsonl, not both.")
        if args.out is None:
            raise SystemExit("--out is required with --pretokenized-jsonl.")
        if not args.tokenizer_sha256:
            raise SystemExit("--tokenizer-sha256 is required with --pretokenized-jsonl.")
        report = index_pretokenized_jsonl(
            args.pretokenized_jsonl,
            args.out,
            owner=args.owner,
            project=args.project,
            revision=args.revision,
            tokenizer_sha256=args.tokenizer_sha256,
            expected_tokenizer_sha256=args.expected_tokenizer_sha256,
            bits=args.bits,
        )
    else:
        if not args.root:
            raise SystemExit("At least one explicit --root directory is required.")
        exts = parse_extensions(args.ext, include_docs=args.include_docs)
        encode_fn = None
        verified_sha = args.expected_tokenizer_sha256.strip().lower()
        if args.tokenizer is not None:
            if args.dry_run:
                verified_sha = verify_tokenizer_sha256(args.tokenizer, args.expected_tokenizer_sha256)
            else:
                encode_fn, verified_sha = load_hf_tokenizer_encoder(
                    args.tokenizer, expected_sha256=args.expected_tokenizer_sha256
                )
        elif not args.dry_run:
            raise SystemExit("--tokenizer <tokenizer.json or model dir> is required unless --dry-run is set.")

        report = index_directories(
            args.root,
            args.out,
            owner=args.owner,
            project=args.project,
            revision=args.revision,
            encode_fn=encode_fn,
            tokenizer_sha256=verified_sha,
            bits=args.bits,
            extensions=exts,
            max_file_bytes=args.max_file_bytes,
            dry_run=args.dry_run,
        )

    out_dict = {
        "out_path": report.out_path,
        "dry_run": report.dry_run,
        "owner": report.owner,
        "project": report.project,
        "revision": report.revision,
        "tokenizer_sha256": report.tokenizer_sha256,
        "files_indexed": report.files_indexed,
        "spans_indexed": report.spans_indexed,
        "tokens_indexed": report.tokens_indexed,
        "bytes_indexed": report.bytes_indexed,
        "skipped": report.skipped,
        "stats": None
        if report.stats is None
        else {
            "bytes": report.stats.bytes,
            "bits": report.stats.bits,
            "capacity_slots": report.stats.capacity_slots,
            "doc_count": report.stats.doc_count,
            "populated_slots": report.stats.populated_slots,
            "namespace_sha256": report.stats.namespace_hex,
        },
    }
    print(json.dumps(out_dict, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
