#!/usr/bin/env python3
"""Windows i9-14900K P-core topology verifier and process-scoped launcher.

Derived from Track 5's read-only `windows/policy.py` and `windows/dispatch.hpp`.
Never blindly hardcodes 0xFFFF: dynamically verifies via `GetSystemCpuSetInformation`
that logical CPUs 0..15 correspond to 8 hybrid P-cores with SMT (EfficiencyClass max)
and intersects with `GetProcessAffinityMask` before pinning any process.

Safe modes:
  python pcore_policy.py --status                      # 100% read-only JSON topology check
  python pcore_policy.py --priority high --exec -- ... # Launch child pinned to verified P-cores
  python pcore_policy.py --apply-pid <PID>             # Pin an existing worker PID to P-cores
"""
from __future__ import annotations

import argparse
import ctypes as C
import json
import os
import struct
import subprocess
import sys
from typing import Any

PRIORITY_CLASSES = {
    "normal": 0x00000020,
    "above_normal": 0x00008000,
    "high": 0x00000080,
}
PROCESS_SET_INFORMATION = 0x0200
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
CREATE_SUSPENDED = 0x00000004


def decode_cpu_sets(data: bytes) -> list[tuple[int, int, int, int, int]]:
    rows: list[tuple[int, int, int, int, int]] = []
    pos = 0
    while pos < len(data):
        if pos + 8 > len(data):
            raise ValueError("truncated processor-set header")
        size, kind = struct.unpack_from("<II", data, pos)
        if size < 8 or pos + size > len(data):
            raise ValueError("invalid processor-set entry")
        if kind == 0:
            if size < 20:
                raise ValueError("short CPU set")
            _, group, lp, core, _, _, performance, flags = struct.unpack_from("<IH6B", data, pos + 8)
            rows.append((group, lp, core, performance, flags))
        pos += size
    return rows


def plan(rows: list[tuple[int, int, int, int, int]], allowed: int) -> dict[str, Any]:
    if not rows or any(row[0] for row in rows):
        raise ValueError("only the single-group i9 topology is supported")
    classes = {r[3] for r in rows}
    if len(classes) != 2:
        raise ValueError("hybrid efficiency classes not identified")
    best = max(classes)
    p = [r for r in rows if r[3] == best]
    if len(p) != 16 or len({r[2] for r in p}) != 8 or len({r[1] for r in p}) != 16:
        raise ValueError("not 8 P-cores with SMT; refusing guessed 0xffff affinity")
    mask = 0
    preferred: dict[int, int] = {}
    for _, lp, core, _, flags in sorted(p, key=lambda r: (r[4] & 1, r[1])):
        if not (allowed & (1 << lp)) or (flags & 2 and not (flags & 4)):
            continue
        mask |= 1 << lp
        if not (flags & 1):
            preferred.setdefault(core, lp)
    if not mask:
        raise ValueError("no allowed P-core")
    return {
        "p_mask_int": mask,
        "p_mask": hex(mask),
        "p_logical_cpus": sorted(r[1] for r in p if mask & (1 << r[1])),
        "matches_full_14900k_mask": mask == 0xFFFF,
        "unparked_one_per_core": sorted(preferred.values()),
        "dispatch_choices": [i for i in sorted(preferred.values()) if i != 0],
        "timer_request_100ns": 5000,
        "timer_request_ms": 0.5,
        "requested_guard_mib": 256,
    }


def host_sizes(page: int) -> dict[str, int]:
    if page <= 0 or page & (page - 1):
        raise ValueError("unsupported large-page size")
    return {
        name: ((length + page - 1) // page) * page
        for name, length in [
            ("embedding", 202048 * 6656 * 2),
            ("codebooks", 2 * 202048 * 256 * 2),
            ("cold_kv", 4 << 30),
        ]
    }


def live() -> dict[str, Any]:
    if os.name != "nt" or C.sizeof(C.c_void_p) != 8:
        raise OSError("requires Windows x64")
    kernel = C.WinDLL("kernel32", use_last_error=True)
    pid = C.c_void_p(-1)
    n = C.c_uint32()
    kernel.GetSystemCpuSetInformation(None, 0, C.byref(n), pid, 0)
    if not n.value:
        raise C.WinError(C.get_last_error())
    buf = C.create_string_buffer(n.value)
    if not kernel.GetSystemCpuSetInformation(buf, n, C.byref(n), pid, 0):
        raise C.WinError(C.get_last_error())
    proc, machine = C.c_size_t(), C.c_size_t()
    if not kernel.GetProcessAffinityMask(pid, C.byref(proc), C.byref(machine)):
        raise C.WinError(C.get_last_error())
    rows = decode_cpu_sets(buf.raw[: n.value])
    result: dict[str, Any] = {"sets_count": len(rows), "allowed": hex(proc.value)}
    try:
        result["pin_plan"] = plan(rows, proc.value)
    except ValueError as exc:
        result["pin_rejected"] = str(exc)
    page = kernel.GetLargePageMinimum()
    result["large_page_minimum"] = page
    if page:
        result["hypothetical_rounded_bytes"] = host_sizes(page)
    slow, fast, current = C.c_ulong(), C.c_ulong(), C.c_ulong()
    status = C.WinDLL("ntdll").NtQueryTimerResolution(C.byref(slow), C.byref(fast), C.byref(current))
    if status == 0:
        result["timer_100ns"] = {"coarsest": slow.value, "finest": fast.value, "current": current.value}
    return result


def resolve_affinity_mask(allow_non_14900k_fallback: bool = False) -> tuple[int, dict[str, Any]]:
    info = live()
    if "pin_plan" in info:
        return int(info["pin_plan"]["p_mask_int"]), info
    if allow_non_14900k_fallback:
        return int(info["allowed"], 16), info
    raise RuntimeError(f"Refusing unverified P-core affinity: {info.get('pin_rejected', 'unknown topology')}")


def apply_to_pid(pid: int, mask: int, priority: str) -> None:
    if os.name != "nt":
        raise OSError("apply_to_pid requires Windows")
    if priority not in PRIORITY_CLASSES:
        raise ValueError(f"Unsupported priority {priority!r}; expected {tuple(PRIORITY_CLASSES)}")
    kernel = C.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [C.c_uint32, C.c_int, C.c_uint32]
    kernel.OpenProcess.restype = C.c_void_p
    kernel.SetProcessAffinityMask.argtypes = [C.c_void_p, C.c_size_t]
    kernel.SetProcessAffinityMask.restype = C.c_int
    kernel.SetPriorityClass.argtypes = [C.c_void_p, C.c_uint32]
    kernel.SetPriorityClass.restype = C.c_int
    kernel.CloseHandle.argtypes = [C.c_void_p]
    kernel.CloseHandle.restype = C.c_int

    handle = kernel.OpenProcess(PROCESS_SET_INFORMATION | PROCESS_QUERY_LIMITED_INFORMATION, 0, int(pid))
    if not handle:
        raise C.WinError(C.get_last_error())
    try:
        if not kernel.SetProcessAffinityMask(handle, C.c_size_t(mask)):
            raise C.WinError(C.get_last_error())
        if not kernel.SetPriorityClass(handle, PRIORITY_CLASSES[priority]):
            raise C.WinError(C.get_last_error())
    finally:
        kernel.CloseHandle(handle)


def exec_pinned(cmd: list[str], priority: str, allow_fallback: bool = False, dry_run: bool = False) -> int:
    if not cmd:
        raise ValueError("Missing command after --exec --")
    mask, info = resolve_affinity_mask(allow_non_14900k_fallback=allow_fallback)
    if dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "affinity_mask": hex(mask),
                    "priority": priority,
                    "command": cmd,
                    "topology": info.get("pin_plan") or {"pin_rejected": info.get("pin_rejected")},
                },
                indent=2,
            )
        )
        return 0
    # Pin self before spawning so the child inherits P-core affinity from instruction 0
    # (including CUDA context init, thread pools, and PyTorch allocator init!).
    apply_to_pid(os.getpid(), mask, priority)
    print(
        f"[pcore_policy] Launching with affinity={hex(mask)} priority={priority}: {' '.join(cmd)}",
        flush=True,
    )
    proc = subprocess.Popen(cmd, creationflags=PRIORITY_CLASSES[priority])
    try:
        apply_to_pid(proc.pid, mask, priority)
        return proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        return proc.wait()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verified i9-14900K P-core (0-15) topology checker and process launcher")
    ap.add_argument("--status", action="store_true", help="Read-only JSON inspection of CPU sets and timer")
    ap.add_argument("--priority", choices=tuple(PRIORITY_CLASSES), default="high", help="Process priority class")
    ap.add_argument("--apply-pid", type=int, default=None, help="Apply verified P-core mask + priority to PID")
    ap.add_argument("--exec", dest="do_exec", action="store_true", help="Spawn command pinned to verified P-cores")
    ap.add_argument("--allow-fallback", action="store_true", help="Allow current allowed mask on non-14900K CPUs")
    ap.add_argument("--dry-run", action="store_true", help="Validate topology and print plan without executing")
    ap.add_argument("command", nargs=argparse.REMAINDER, help="Command to run after `--` with --exec")
    args = ap.parse_args(argv)

    if args.apply_pid is not None:
        mask, _ = resolve_affinity_mask(allow_non_14900k_fallback=args.allow_fallback)
        if not args.dry_run:
            apply_to_pid(args.apply_pid, mask, args.priority)
        print(json.dumps({"pid": args.apply_pid, "affinity_mask": hex(mask), "priority": args.priority, "dry_run": args.dry_run}))
        return 0

    if args.do_exec:
        cmd = list(args.command)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        return exec_pinned(cmd, priority=args.priority, allow_fallback=args.allow_fallback, dry_run=args.dry_run)

    print(json.dumps(live(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
