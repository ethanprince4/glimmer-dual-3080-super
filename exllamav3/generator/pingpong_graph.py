"""Opt-in CUDA-graph replay of the Stage-5 ping-pong fleet's per-lane decode sections.

`EXL3_PINGPONG_CUDA_GRAPH=1` replays two sections per lane step as one CUDA graph each:

- prefix (GPU 0): the CUDA modules after the CPU embedding up to the pipeline cut, plus the
  deferred-residual / hyperconnection flush that materializes the FP32 boundary
- suffix (GPU 1): the cut up to the final norm; the norm + LM head stay eager, so the vocab-sized
  logits never live in a graph pool

A graph is keyed by (section, lane, input shape/dtype, target SWA slots, static input pointer,
pointer/shape/stride of every per-lane device buffer the section reads). Any step a graph cannot
represent exactly runs the unchanged eager section instead:

- a sliding-window ring shift this step (host-planned copy, decided from rs.position/window_beg)
- a key not yet seen in `EXL3_PINGPONG_GRAPH_WARMUP` eager steps (BC graphs, autotune, configure)
- a capture that fails (host sync, pageable copy, Triton fallback, foreign stream) or leaves state
  a replay cannot reproduce (unknown params keys, tensor-valued params, host uploads, recurrent
  state mutation): the key is blocked; three failures disable the device
- free VRAM below `EXL3_PINGPONG_GRAPH_MIN_FREE_MIB`, or a graph pool past
  `EXL3_PINGPONG_GRAPH_MAX_MIB` per device (disables the device and frees its graphs)

The first `EXL3_PINGPONG_GRAPH_VALIDATE` replays of every graph also run the eager section right
after it (same KV positions, so the eager values overwrite the graph's) and compare outputs; any
mismatch disables graphs on that device for the life of the process.

No torch import at module load: keys, SWA planning, LRU, budget and validation bookkeeping run on CPU.
"""
from __future__ import annotations

import os
import sys
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable

PAGE_SIZE = 256

# params keys a section may leave changed; their final (non-tensor) values are re-applied after a
# replay. Anything else changing during capture makes the key unsafe.
REPLAYABLE_PARAM_KEYS = frozenset({
    "layer_instance",
    "resid_defer",
    "_glimmer_next_norm",
    "_glimmer_dflash_next_norm",
})
# Swapped by the capture itself (export list, native SWA views) or checked separately (dev_cache).
# "residual" is a per-block scratch (set by every TransformerBlock, read only by that block's MLP).
IGNORED_PARAM_KEYS = frozenset({"export_states", "_native_swa", "dev_cache", "residual"})
STATE_ATTRS = ("slot", "position", "window_beg", "wshift", "last_history")
_MISSING = object()


def _env_str(name: str, default: str) -> str:
    return os.getenv(name, default).strip().lower()


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)).strip())
    except ValueError:
        return default


def graph_enabled() -> bool:
    """On by default; each device still has to pass the coordinator's eligibility checks."""
    return _env_str("EXL3_PINGPONG_CUDA_GRAPH", "1") in ("1", "true", "yes", "on")


class GraphUnsafe(RuntimeError):
    """Raised inside a capture when the section takes a path a replay cannot reproduce."""


def _is_tensor(v: Any) -> bool:
    return hasattr(v, "data_ptr") and hasattr(v, "shape")


def swa_lengths(states: list[Any], seqlen: int, state_size: int) -> list[int] | None:
    """In-ring sequence lengths exactly as `SlidingAttention._decode_state_prep` computes them,
    or None when any state needs a ring shift this step (the eager path must perform it)."""
    out = []
    for rs in states:
        pos = int(rs.position) - int(rs.window_beg)
        if pos < 0 or pos + seqlen > state_size:
            return None
        out.append(pos)
    return out


def swa_table_rows(slots: tuple[int, ...], pages_per_slot: int) -> list[list[int]]:
    """Per-slot SWA block table rows exactly as `_decode_state_prep` builds `bt_cache[slots]`."""
    return [[s * pages_per_slot + j for j in range(pages_per_slot)] for s in slots]


def snapshot_states(states: list[Any]) -> list[tuple[Any, ...]]:
    return [tuple(getattr(rs, a, None) for a in STATE_ATTRS) for rs in states]


def restore_states(states: list[Any], snap: list[tuple[Any, ...]]) -> None:
    for rs, vals in zip(states, snap):
        for a, v in zip(STATE_ATTRS, vals):
            if v is not None:
                setattr(rs, a, v)


def param_delta(before: dict, after: dict) -> tuple[dict, list[str]]:
    """(replayable key -> final value or _MISSING, unsafe keys) between two params snapshots."""
    replay: dict[str, Any] = {}
    unsafe: list[str] = []
    for k in set(before) | set(after):
        if k in IGNORED_PARAM_KEYS:
            continue
        b = before.get(k, _MISSING)
        a = after.get(k, _MISSING)
        if a is b:
            continue
        if k in REPLAYABLE_PARAM_KEYS and not _is_tensor(a):
            replay[k] = a
        else:
            unsafe.append(str(k))
    return replay, sorted(unsafe)


def apply_param_delta(params: dict, replay: dict) -> None:
    for k, v in replay.items():
        if v is _MISSING:
            params.pop(k, None)
        else:
            params[k] = v


def tensor_sig(t: Any) -> tuple[Any, ...]:
    if t is None or not _is_tensor(t):
        return (0,)
    stride = tuple(t.stride()) if hasattr(t, "stride") else ()
    return (int(t.data_ptr()), tuple(t.shape), stride)


@dataclass
class SectionGraph:
    key: tuple
    graph: Any
    x_in: Any                 # static input copy target (None when the caller's input is static)
    out: Any
    taps: list[Any]
    bt: Any
    lengths: Any
    lengths_host: Any
    replay_params: dict
    keepalive: list[Any]
    nbytes: int
    replays: int = 0
    validated: int = 0
    device: Any = None


@dataclass
class GraphResult:
    graph: SectionGraph
    out: Any
    taps: list[Any]
    validate: bool
    snapshot_out: Any = None
    snapshot_taps: list[Any] = field(default_factory=list)


class GraphBank:
    """Per-device LRU of captured sections sharing one private memory pool.

    A later capture may place its temporaries or outputs on blocks an earlier graph freed after its
    own capture, so a replay can overwrite another graph's static outputs. `PingPongGraphs.run`
    therefore clones every output on the replaying stream right after the replay: callers only ever
    see fresh allocations, exactly like the eager section, and nothing reads pool memory later.
    """

    def __init__(self, device: Any, max_graphs: int, budget_bytes: int):
        self.device = device
        self.max_graphs = max(1, max_graphs)
        self.budget_bytes = budget_bytes
        self.graphs: OrderedDict[tuple, SectionGraph] = OrderedDict()
        self.warm: dict[tuple, int] = {}
        self.blocked: set[tuple] = set()
        self.pool: Any = None
        self.used_bytes = 0
        self.failures = 0
        self.disabled: str | None = None

    def get(self, key: tuple) -> SectionGraph | None:
        sg = self.graphs.get(key)
        if sg is not None:
            self.graphs.move_to_end(key)
        return sg

    def warm_up(self, key: tuple, need: int) -> bool:
        """Count one eager step for `key`; True once it has run `need` eager steps."""
        n = self.warm.get(key, 0)
        if n >= need:
            return True
        if len(self.warm) >= 256:
            self.warm.clear()
        self.warm[key] = n + 1
        return False

    def add(self, sg: SectionGraph) -> list[SectionGraph]:
        self.graphs[sg.key] = sg
        self.graphs.move_to_end(sg.key)
        evicted = []
        while len(self.graphs) > self.max_graphs:
            _, old = self.graphs.popitem(last=False)
            evicted.append(old)
        return evicted

    def disable(self, reason: str) -> None:
        self.disabled = reason
        self.graphs.clear()
        self.warm.clear()
        self.pool = None


class TorchGraphOps:
    """Real CUDA backend. Every method is a thin torch call so tests can swap the whole object."""

    def __init__(self):
        import torch
        self.torch = torch
        try:
            from ..ext import exllamav3_ext as ext
        except ImportError:
            ext = None
        self.ext = ext

    def new_pool(self, device: Any) -> Any:
        return self.torch.cuda.graph_pool_handle()

    def free_bytes(self, device: Any) -> int:
        return int(self.torch.cuda.mem_get_info(device)[0])

    def reserved_bytes(self, device: Any) -> int:
        return int(self.torch.cuda.memory_reserved(device))

    def release(self, device: Any) -> None:
        with self.torch.cuda.device(device):
            self.torch.cuda.empty_cache()

    def empty_like(self, x: Any) -> Any:
        return self.torch.empty_like(x)

    def int32_host(self, rows: list) -> Any:
        return self.torch.tensor(rows, dtype=self.torch.int32).pin_memory()

    def int32_device(self, n: int, device: Any) -> Any:
        return self.torch.empty((n,), dtype=self.torch.int32, device=device)

    def to_device(self, host: Any, device: Any) -> Any:
        return host.to(device, non_blocking=True)

    def copy_(self, dst: Any, src: Any) -> None:
        dst.copy_(src, non_blocking=True)

    def write_host(self, host: Any, values: list[int]) -> None:
        for i, v in enumerate(values):
            host[i] = v

    def clone(self, x: Any) -> Any:
        return x.clone()

    def capture(self, device: Any, stream: Any, pool: Any, fn: Callable[[], Any]) -> tuple[Any, Any]:
        torch = self.torch
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.device(device), torch.cuda.stream(stream), _CaptureGuards(self.ext):
            graph.capture_begin(pool=pool, capture_error_mode="thread_local")
            try:
                out = fn()
            except BaseException:
                try:
                    graph.capture_end()
                except Exception:
                    pass
                raise
            graph.capture_end()
        return graph, out

    def replay(self, graph: Any) -> None:
        graph.replay()

    def compare(self, a: Any, b: Any, rtol: float, atol: float) -> tuple[bool, float]:
        torch = self.torch
        if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
            return False, float("inf")
        af, bf = a.float(), b.float()
        ok = bool(torch.allclose(af, bf, rtol=rtol, atol=atol, equal_nan=True))
        diff = float(torch.nan_to_num((af - bf).abs(), nan=0.0, posinf=0.0, neginf=0.0).max().item()) if af.numel() else 0.0
        return ok, diff


class _CaptureGuards:
    """Outer-graph mode for the BC/MLP extension (raw kernels onto the capturing stream) and a hard
    failure on the packed Triton decode fallback, whose launch bound comes from host lengths."""

    def __init__(self, ext: Any):
        self.ext = ext
        self.tp = None
        self.saved = None

    def __enter__(self):
        if self.ext is not None and hasattr(self.ext, "set_outer_graph_capture"):
            self.ext.set_outer_graph_capture(True)
        try:
            from ..modules.attention_fn import triton_paged as tp
        except ImportError:
            tp = None
        if tp is not None and hasattr(tp, "paged_attn_triton_decode"):
            self.tp, self.saved = tp, tp.paged_attn_triton_decode

            def _refuse(*_a, **_k):
                raise GraphUnsafe("packed Triton decode fallback during capture")

            tp.paged_attn_triton_decode = _refuse
        return self

    def __exit__(self, *exc):
        if self.tp is not None:
            self.tp.paged_attn_triton_decode = self.saved
        if self.ext is not None and hasattr(self.ext, "set_outer_graph_capture"):
            self.ext.set_outer_graph_capture(False)
        return False


class PingPongGraphs:
    """Owns one GraphBank per device and runs/validates captured sections for the coordinator."""

    def __init__(self, geometry: dict[Any, tuple[int, int]], ops: Any = None, log: Callable[[str], None] | None = None):
        # geometry: device -> (SWA kv_state_size, pages per slot), uniform per device
        self.geometry = dict(geometry)
        self.ops = ops if ops is not None else TorchGraphOps()
        self.warmup = max(0, _env_int("EXL3_PINGPONG_GRAPH_WARMUP", 2))
        self.validate_n = max(0, _env_int("EXL3_PINGPONG_GRAPH_VALIDATE", 2))
        self.max_graphs = max(1, _env_int("EXL3_PINGPONG_GRAPH_MAX", 4))
        self.budget_bytes = max(1, _env_int("EXL3_PINGPONG_GRAPH_MAX_MIB", 120)) << 20
        self.min_free_bytes = max(0, _env_int("EXL3_PINGPONG_GRAPH_MIN_FREE_MIB", 256)) << 20
        self.rtol = float(os.getenv("EXL3_PINGPONG_GRAPH_RTOL", "1e-2"))
        self.atol = float(os.getenv("EXL3_PINGPONG_GRAPH_ATOL", "1e-2"))
        self.banks: dict[Any, GraphBank] = {}
        self.stats: dict[str, int] = {
            "replay": 0, "capture": 0, "eager_shift": 0, "eager_warm": 0, "eager_blocked": 0,
            "eager_disabled": 0, "capture_fail": 0, "unsafe": 0, "validated": 0, "mismatch": 0,
            "evicted": 0,
        }
        self._log = log or (lambda msg: sys.stderr.write(f"[pingpong-graph] {msg}\n"))
        self._logged: set[str] = set()

    # ------------------------------------------------------------------
    def _note(self, msg: str) -> None:
        if msg not in self._logged and len(self._logged) < 64:
            self._logged.add(msg)
            self._log(msg)

    def bank(self, device: Any) -> GraphBank | None:
        if device not in self.geometry:
            return None
        b = self.banks.get(device)
        if b is None:
            b = self.banks[device] = GraphBank(device, self.max_graphs, self.budget_bytes)
        return b

    def disable(self, device: Any, reason: str) -> None:
        b = self.bank(device)
        if b is None or b.disabled:
            return
        b.disable(reason)
        self._note(f"graphs disabled on {device}: {reason}")
        try:
            self.ops.release(device)
        except Exception:
            pass

    def close(self) -> None:
        for b in self.banks.values():
            b.graphs.clear()
            b.warm.clear()
            b.blocked.clear()
            b.pool = None

    # ------------------------------------------------------------------
    def run(
        self,
        *,
        section: str,
        lane: int,
        device: Any,
        stream: Any,
        params: dict,
        states: list[Any],
        seqlen: int,
        x: Any,
        x_static: bool,
        body: Callable[[Any, dict], Any],
        ptr_key: tuple,
    ) -> GraphResult | None:
        """Replay (capturing on first eligible use) one section. None -> caller runs eager."""
        b = self.bank(device)
        if b is None or b.disabled:
            self.stats["eager_disabled"] += 1
            return None
        state_size, pps = self.geometry[device]
        lengths = swa_lengths(states, seqlen, state_size)
        if lengths is None:
            self.stats["eager_shift"] += 1
            return None
        slots = tuple(int(rs.slot) for rs in states)
        key = (
            section, int(lane), tuple(x.shape), str(x.dtype), slots, int(seqlen),
            int(x.data_ptr()) if x_static else 0, tuple(ptr_key),
        )
        if key in b.blocked:
            self.stats["eager_blocked"] += 1
            return None
        sg = b.get(key)
        if sg is None:
            if not b.warm_up(key, self.warmup):
                self.stats["eager_warm"] += 1
                return None
            sg = self._capture(b, key, device, stream, params, states, x, x_static, body, lengths, slots, pps)
            if sg is None:
                return None
        else:
            self.ops.write_host(sg.lengths_host, lengths)
            self.ops.copy_(sg.lengths, sg.lengths_host)
            if sg.x_in is not None:
                self.ops.copy_(sg.x_in, x)
        validate = sg.validated < self.validate_n
        # Blocks add residuals into their input in place; a validation step re-runs the eager
        # section on the same input, so restore it after the replay.
        x_saved = self.ops.clone(x) if validate else None
        # The eager path writes wshift = 0 per layer when no shift is needed; replay runs no Python.
        for rs in states:
            rs.wshift = 0
        self.ops.replay(sg.graph)
        apply_param_delta(params, sg.replay_params)
        sg.replays += 1
        self.stats["replay"] += 1
        res = GraphResult(sg, self.ops.clone(sg.out), [self.ops.clone(t) for t in sg.taps], validate)
        if validate:
            self.ops.copy_(x, x_saved)
            res.snapshot_out = res.out
            res.snapshot_taps = res.taps
        return res

    def verify(self, res: GraphResult, eager_out: Any, eager_taps: list[Any]) -> bool:
        """Compare a validation replay against the eager section that ran right after it."""
        sg = res.graph
        device = sg.device
        ok = len(eager_taps) == len(res.snapshot_taps)
        worst = 0.0
        if ok:
            pairs = [(res.snapshot_out, eager_out)] + list(zip(res.snapshot_taps, eager_taps))
            for a, e in pairs:
                good, diff = self.ops.compare(a, e, self.rtol, self.atol)
                worst = max(worst, diff)
                ok = ok and good
        if ok:
            sg.validated += 1
            self.stats["validated"] += 1
            return True
        self.stats["mismatch"] += 1
        self.disable(device, f"validation mismatch on {sg.key[0]} lane {sg.key[1]} (max |diff| {worst:.4g}, taps {len(res.snapshot_taps)}/{len(eager_taps)})")
        return False

    # ------------------------------------------------------------------
    def _capture(
        self,
        b: GraphBank,
        key: tuple,
        device: Any,
        stream: Any,
        params: dict,
        states: list[Any],
        x: Any,
        x_static: bool,
        body: Callable[[Any, dict], Any],
        lengths: list[int],
        slots: tuple[int, ...],
        pps: int,
    ) -> SectionGraph | None:
        ops = self.ops
        try:
            if ops.free_bytes(device) < self.min_free_bytes:
                b.blocked.add(key)
                self._note(f"capture skipped on {device}: free VRAM below EXL3_PINGPONG_GRAPH_MIN_FREE_MIB")
                return None
            before_bytes = ops.reserved_bytes(device)
            x_in = None if x_static else ops.empty_like(x)
            bt = ops.to_device(ops.int32_host(swa_table_rows(slots, pps)), device)
            lengths_host = ops.int32_host(list(lengths))
            lengths_dev = ops.int32_device(len(slots), device)
            ops.copy_(lengths_dev, lengths_host)
            if x_in is not None:
                ops.copy_(x_in, x)
            if b.pool is None:
                b.pool = ops.new_pool(device)
        except Exception as exc:
            b.blocked.add(key)
            self._note(f"capture setup failed on {device}: {type(exc).__name__}: {exc}")
            return None

        cap_params = dict(params)
        cap_params["export_states"] = []
        cap_params["_native_swa"] = (bt, lengths_dev)
        before_params = dict(cap_params)
        dev_cache = cap_params.get("dev_cache")
        dev_cache_len = len(dev_cache) if isinstance(dev_cache, dict) else -1
        state_snap = snapshot_states(states)
        x_body = x if x_in is None else x_in

        try:
            graph, out = ops.capture(device, stream, b.pool, lambda: body(x_body, cap_params))
        except Exception as exc:
            restore_states(states, state_snap)
            b.blocked.add(key)
            b.failures += 1
            self.stats["capture_fail"] += 1
            self._note(f"{key[0]} capture failed on {device}: {type(exc).__name__}: {str(exc)[:160]}")
            if b.failures >= 3:
                self.disable(device, "three capture failures")
            return None

        replay_params, unsafe = param_delta(before_params, cap_params)
        if snapshot_states(states) != state_snap:
            unsafe.append("recurrent_state")
        restore_states(states, state_snap)
        if isinstance(dev_cache, dict) and len(dev_cache) != dev_cache_len:
            unsafe.append("dev_cache_upload")
        taps = list(cap_params.get("export_states") or [])
        if not _is_tensor(out) or any(not _is_tensor(t) for t in taps):
            unsafe.append("non_tensor_output")
        if unsafe:
            b.blocked.add(key)
            self.stats["unsafe"] += 1
            self._note(f"{key[0]} capture unsafe on {device}: {', '.join(unsafe)}")
            return None

        nbytes = max(0, ops.reserved_bytes(device) - before_bytes)
        b.used_bytes += nbytes
        if b.used_bytes > b.budget_bytes:
            self.disable(device, f"graph pool {b.used_bytes >> 20} MiB > EXL3_PINGPONG_GRAPH_MAX_MIB")
            return None

        keepalive = [v for v in params.values() if _is_tensor(v)]
        if isinstance(dev_cache, dict):
            keepalive.extend(dev_cache.values())
        sg = SectionGraph(
            key=key, graph=graph, x_in=x_in, out=out, taps=taps, bt=bt, lengths=lengths_dev,
            lengths_host=lengths_host, replay_params=replay_params, keepalive=keepalive, nbytes=nbytes,
            device=device,
        )
        self.stats["evicted"] += len(b.add(sg))
        self.stats["capture"] += 1
        return sg
