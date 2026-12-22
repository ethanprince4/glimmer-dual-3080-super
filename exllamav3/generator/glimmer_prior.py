"""Unified Muse-Glimmer-1.5 proposal grammar (schema-aware + zero-overhead pure-ID FSM).

100% lossless proposal prior — NEVER constrains target logits or sampling:
  1. Schema-aware `Grammar` (when `tools` + `tokenizer` are supplied via `for_job` from
     `glimmer_fast_server.py`): compiles OpenAI/namespace tool schemas, required/optional
     parameters in arbitrary order, `const`/`enum`/`default`/`boolean`/`null` literals,
     partial closing delimiters, forced tool preference, and request-scoped completed
     assistant `session_tokens`.
  2. Zero-overhead Pure-Token-ID ATEM/Channel FSM (`get_glimmer_grammar_hints` /
     `get_glimmer_grammar_trails`, <3 us CPU): automatically activates in standalone `Job`
     contexts without tool schemas (e.g. direct `Generator` API or arbitrary MCP tools).

All Muse-Glimmer-1.5 token IDs verified directly against tokenizer_config.json / tokenizer.json.
Terminal stop tokens (END=200001, EOT=200008) are excluded from slot allocation because the
verifier emits them as bonus tokens without matching child nodes.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

if __package__:
    from .opt_policy import (
        DEPTH,
        END,
        EOM,
        EOT,
        MESSAGE,
        START,
        Trail,
        TreePolicy,
        compute_sam_odds,
    )
else:
    from opt_policy import (
        DEPTH,
        END,
        EOM,
        EOT,
        MESSAGE,
        START,
        Trail,
        TreePolicy,
        compute_sam_odds,
    )

# =================================================================================================
# Symbolic control markers (constructed dynamically) & verified Muse-Glimmer-1.5 Token IDs
# =================================================================================================
S, M, MORE, DONE, EOF = ("<|" + k + "|>" for k in ("start", "message", "eom", "eot", "end_of_text"))
CONTROLS = {S: START, M: MESSAGE, MORE: EOM, DONE: EOT, EOF: END}
ROLE = S + "assistant"
CLOSE_ARG = "</atem:parameter>\n"
CLOSE = "</atem:invoke>\n</atem:function_calls>"

TOK_END = END             # 200001
TOK_EOM = EOM             # 200007
TOK_EOT = EOT             # 200008
TOK_START = START         # 200022
TOK_MESSAGE = MESSAGE     # 200023
TOK_ASSISTANT = 140680    # "assistant"
TOK_SPACE_TO = 328        # " to"
TOK_EQ = 41               # "="
TOK_EQ_USER = 76976       # "=user"
TOK_EQ_SELF = 19669       # "=self"
TOK_COMMENT = 13929       # "comment"
TOK_ARY = 811             # "ary"

TOK_LT = 40               # "<"
TOK_LT_SLASH = 695        # "</"
TOK_GT = 42               # ">"
TOK_GT_NL = 460           # ">\n"
TOK_ATEM = 33255          # "atem"
TOK_COLON = 38            # ":"
TOK_COLON_FUNC = 50337    # ":function"
TOK_CALLS = 123688        # "_calls"
TOK_INVOKE = 68137        # "invoke"
TOK_PARAM = 16691         # "parameter"
TOK_SPACE_NAME = 1327     # " name"
TOK_EQ_QUOTE = 508        # '="'
TOK_QUOTE_GT = 1110       # '">'
TOK_QUOTE_GT_NL = 1153    # '">\n'

# Canonical token-ID sequences for zero-overhead standalone FSM fallback
SEQ_AFTER_EOM_USER = (TOK_START, TOK_ASSISTANT, TOK_SPACE_TO, TOK_EQ_USER, TOK_MESSAGE)
SEQ_AFTER_EOM_SELF = (TOK_START, TOK_ASSISTANT, TOK_SPACE_TO, TOK_EQ_SELF, TOK_MESSAGE)
SEQ_AFTER_EOM_COMMENTARY = (TOK_START, TOK_ASSISTANT, TOK_SPACE_TO, TOK_EQ, TOK_COMMENT, TOK_ARY, TOK_MESSAGE)
SEQ_AFTER_START_USER = (TOK_ASSISTANT, TOK_SPACE_TO, TOK_EQ_USER, TOK_MESSAGE)
SEQ_AFTER_START_SELF = (TOK_ASSISTANT, TOK_SPACE_TO, TOK_EQ_SELF, TOK_MESSAGE)
SEQ_AFTER_START_COMMENTARY = (TOK_ASSISTANT, TOK_SPACE_TO, TOK_EQ, TOK_COMMENT, TOK_ARY, TOK_MESSAGE)
SEQ_AFTER_ASSISTANT_USER = (TOK_SPACE_TO, TOK_EQ_USER, TOK_MESSAGE)
SEQ_AFTER_ASSISTANT_SELF = (TOK_SPACE_TO, TOK_EQ_SELF, TOK_MESSAGE)

# `<atem:function_calls>\n<atem:invoke name="` (11 tokens)
SEQ_ATEM_OPEN_INVOKE = (
    TOK_LT, TOK_ATEM, TOK_COLON_FUNC, TOK_CALLS, TOK_GT_NL,
    TOK_LT, TOK_ATEM, TOK_COLON, TOK_INVOKE, TOK_SPACE_NAME, TOK_EQ_QUOTE,
)
# `">\n<atem:parameter name="` (7 tokens)
SEQ_ATEM_OPEN_PARAM = (
    TOK_QUOTE_GT_NL, TOK_LT, TOK_ATEM, TOK_COLON, TOK_PARAM, TOK_SPACE_NAME, TOK_EQ_QUOTE,
)
# `<atem:parameter name="` (6 tokens)
SEQ_ATEM_NEXT_PARAM = (TOK_LT, TOK_ATEM, TOK_COLON, TOK_PARAM, TOK_SPACE_NAME, TOK_EQ_QUOTE)
# `</atem:invoke>\n</atem:function_calls>` (10 tokens — EOT omitted since emitted as bonus!)
SEQ_ATEM_CLOSE_INVOKE = (
    TOK_LT_SLASH, TOK_ATEM, TOK_COLON, TOK_INVOKE, TOK_GT_NL,
    TOK_LT_SLASH, TOK_ATEM, TOK_COLON_FUNC, TOK_CALLS, TOK_GT,
)
# `</atem:invoke>\n</atem:function_calls>` + EOM (11 tokens — EOM continues to next channel!)
SEQ_ATEM_CLOSE_INVOKE_EOM = SEQ_ATEM_CLOSE_INVOKE + (TOK_EOM,)
# Kept as alias for compatibility (stop token excluded by tree builder regardless)
SEQ_ATEM_CLOSE_INVOKE_EOT = SEQ_ATEM_CLOSE_INVOKE

DEFAULT_TOOL_FIRST_PARAM: dict[tuple[int, ...], tuple[int, ...]] = {
    (1436, 6567): (4800, TOK_QUOTE_GT),    # read_file -> path">
    (7125, 6567): (4800, TOK_QUOTE_GT),    # edit_file -> path">
    (9295, 6567): (4800, TOK_QUOTE_GT),    # write_file -> path">
    (26652,):     (9830, TOK_QUOTE_GT),    # bash -> command">
    (82435,):     (29213, TOK_QUOTE_GT),   # grep -> pattern">
    (7762,):      (29213, TOK_QUOTE_GT),   # find -> pattern">
    (36866, 8589):  (4800, TOK_QUOTE_GT),  # functions.read -> path">
    (36866, 27103): (4800, TOK_QUOTE_GT),  # functions.edit -> path">
}

# Precomputed suffix triggers -> list of (continuation_tuple, init_prior, step_decay)
_EXACT_SUFFIX_TRIGGERS: list[tuple[tuple[int, ...], list[tuple[tuple[int, ...], float, float]]]] = [
    (
        (TOK_LT_SLASH, TOK_ATEM, TOK_COLON, TOK_PARAM, TOK_GT_NL),
        [
            (SEQ_ATEM_CLOSE_INVOKE, 0.56, 0.985),
            (SEQ_ATEM_NEXT_PARAM, 0.40, 0.980),
        ],
    ),
    (
        (TOK_LT_SLASH, TOK_ATEM, TOK_COLON, TOK_PARAM),
        [
            ((TOK_GT_NL,) + SEQ_ATEM_CLOSE_INVOKE, 0.56, 0.985),
            ((TOK_GT_NL,) + SEQ_ATEM_NEXT_PARAM, 0.40, 0.980),
        ],
    ),
    (
        (TOK_LT_SLASH, TOK_ATEM),
        [
            ((TOK_COLON, TOK_PARAM, TOK_GT_NL) + SEQ_ATEM_CLOSE_INVOKE, 0.54, 0.985),
            ((TOK_COLON, TOK_PARAM, TOK_GT_NL) + SEQ_ATEM_NEXT_PARAM, 0.38, 0.980),
        ],
    ),
    (
        (TOK_LT_SLASH, TOK_ATEM, TOK_COLON, TOK_INVOKE, TOK_GT_NL),
        [
            ((TOK_LT_SLASH, TOK_ATEM, TOK_COLON_FUNC, TOK_CALLS, TOK_GT), 0.78, 0.99),
            ((TOK_LT_SLASH, TOK_ATEM, TOK_COLON_FUNC, TOK_CALLS, TOK_GT, TOK_EOM), 0.20, 0.99),
        ],
    ),
    (
        (TOK_LT, TOK_ATEM, TOK_COLON_FUNC, TOK_CALLS, TOK_GT_NL),
        [
            ((TOK_LT, TOK_ATEM, TOK_COLON, TOK_INVOKE, TOK_SPACE_NAME, TOK_EQ_QUOTE), 0.95, 0.99),
        ],
    ),
    (
        (TOK_EOM,),
        [
            (SEQ_AFTER_EOM_USER, 0.48, 0.97),
            (SEQ_AFTER_EOM_SELF, 0.28, 0.97),
            (SEQ_AFTER_EOM_COMMENTARY, 0.16, 0.96),
        ],
    ),
    (
        (TOK_EOM, TOK_START),
        [
            (SEQ_AFTER_START_USER, 0.52, 0.97),
            (SEQ_AFTER_START_SELF, 0.26, 0.97),
            (SEQ_AFTER_START_COMMENTARY, 0.16, 0.96),
        ],
    ),
    (
        (TOK_START,),
        [
            (SEQ_AFTER_START_SELF, 0.45, 0.97),
            (SEQ_AFTER_START_USER, 0.45, 0.97),
        ],
    ),
    (
        (TOK_START, TOK_ASSISTANT),
        [
            (SEQ_AFTER_ASSISTANT_SELF, 0.45, 0.97),
            (SEQ_AFTER_ASSISTANT_USER, 0.45, 0.97),
        ],
    ),
]


def _extract_recent_tool_recipient(tail: Sequence[int]) -> tuple[int, ...] | None:
    """If tail ends at MESSAGE right after ` to=<tool_name>`, return `<tool_name>` token tuple."""
    n = len(tail)
    if n < 5 or tail[-1] != TOK_MESSAGE:
        return None
    for back in range(2, min(11, n)):
        idx = n - 1 - back
        if tail[idx] == TOK_EQ and idx > 0 and tail[idx - 1] == TOK_SPACE_TO:
            tool_toks = tuple(tail[idx + 1 : n - 1])
            if tool_toks and tool_toks != (TOK_COMMENT, TOK_ARY):
                return tool_toks
    return None


def _extract_mid_invoke_tool(tail: Sequence[int]) -> tuple[int, ...] | None:
    """If tail ends right after `<atem:invoke name="`, look back for ` to=<tool_name>`."""
    n = len(tail)
    if n < 14 or tail[-1] != TOK_EQ_QUOTE or tail[-2] != TOK_SPACE_NAME or tail[-3] != TOK_INVOKE:
        return None
    for m_idx in range(n - 4, max(0, n - 18), -1):
        if tail[m_idx] == TOK_MESSAGE:
            for idx in range(m_idx - 1, max(0, m_idx - 10), -1):
                if tail[idx] == TOK_EQ and idx > 0 and tail[idx - 1] == TOK_SPACE_TO:
                    tool_toks = tuple(tail[idx + 1 : m_idx])
                    if tool_toks and tool_toks != (TOK_COMMENT, TOK_ARY):
                        return tool_toks
            break
    return None


def get_glimmer_grammar_hints(
    tail_ids: Sequence[int],
    max_len: int = DEPTH,
    extra_tool_params: dict[tuple[int, ...], tuple[int, ...]] | None = None,
) -> list[tuple[list[int], float, float]]:
    """Zero-overhead (<3 us) pure-token-ID ATEM / Channel FSM proposals.

    Returns 0..3 `(token_ids[:max_len], init_prior, step_decay)` tuples.
    """
    n = len(tail_ids)
    if n == 0 or tail_ids[-1] in (TOK_END, TOK_EOT):
        return []
    tool_param_map = extra_tool_params if extra_tool_params is not None else DEFAULT_TOOL_FIRST_PARAM

    tool_toks = _extract_recent_tool_recipient(tail_ids)
    if tool_toks is not None:
        cont = list(SEQ_ATEM_OPEN_INVOKE) + list(tool_toks) + list(SEQ_ATEM_OPEN_PARAM)
        p1 = tool_param_map.get(tool_toks)
        if p1 is not None:
            cont.extend(p1)
        return [(cont[:max_len], 0.95, 0.992)]

    mid_tool = _extract_mid_invoke_tool(tail_ids)
    if mid_tool is not None:
        cont = list(mid_tool) + list(SEQ_ATEM_OPEN_PARAM)
        p1 = tool_param_map.get(mid_tool)
        if p1 is not None:
            cont.extend(p1)
        return [(cont[:max_len], 0.96, 0.992)]

    for pat, branches in _EXACT_SUFFIX_TRIGGERS:
        plen = len(pat)
        if n >= plen:
            matched = True
            for i in range(plen):
                if tail_ids[n - plen + i] != pat[i]:
                    matched = False
                    break
            if matched:
                return [(list(seq[:max_len]), pri, dec) for (seq, pri, dec) in branches]

    return []


def get_glimmer_grammar_trails(
    tail_ids: Sequence[int],
    max_len: int = DEPTH,
    extra_tool_params: dict[tuple[int, ...], tuple[int, ...]] | None = None,
) -> list[Trail]:
    """Convert pure-ID FSM hints into Q10-compatible `Trail` objects for the V3 tree kernel."""
    hints = get_glimmer_grammar_hints(tail_ids, max_len=max_len, extra_tool_params=extra_tool_params)
    trails: list[Trail] = []
    for toks, pri, _ in hints:
        if not toks:
            continue
        # Convert probability prior pi in (0, 0.96) to bounded odds pi / (1 - pi)
        p_clamped = min(0.86, max(0.01, float(pri)))
        odds = p_clamped / (1.0 - p_clamped)
        trails.append(Trail(tuple(toks[:max_len]), odds, "grammar_fsm"))
    return trails


# =================================================================================================
# Schema-Aware Canonical Muse-Glimmer-1.5 Grammar (Track 3 — exact template & parser parity)
# =================================================================================================
def esc(s) -> str:
    return str(s).replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")


def header(s) -> str:
    return esc(s).replace("\r", " ").replace("\n", " ")


def attr(s) -> str:
    return (
        header(s)
        .replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def body_value(v) -> str:
    if v is None or isinstance(v, (bool, list, dict)):
        return esc(json.dumps(v, ensure_ascii=False, allow_nan=False))
    return esc(v)


def flatten(tools):
    for tool in tools or ():
        if not isinstance(tool, dict):
            continue
        ns = tool.get("type") == "namespace"
        prefix = str(tool.get("name") or "") if ns else ""
        for member in (tool.get("tools") or ()) if ns else (tool,):
            if not isinstance(member, dict):
                continue
            fn = member["function"] if isinstance(member.get("function"), dict) else member
            if fn.get("name"):
                name = str(fn["name"])
                yield (prefix + "." + name if prefix else name), fn


@dataclass(frozen=True, slots=True)
class Arg:
    name: str
    opening: str
    required: bool
    values: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Call:
    opening: str
    args: tuple[Arg, ...]


def compile_call(name, fn, types) -> Call:
    params = fn.get("parameters") or {}
    required = set(params.get("required") or ())
    args = []
    for key, spec in (params.get("properties") or {}).items():
        if not isinstance(spec, dict):
            spec = {}
        kinds = types.get(key, set())
        vals = []
        for src in (spec, *(spec.get("anyOf") or ()), *(spec.get("oneOf") or ())):
            if not isinstance(src, dict):
                continue
            if "const" in src:
                vals.append(src["const"])
            elif isinstance(src.get("enum"), list):
                vals.extend(src["enum"][:8])
        if not vals:
            if "default" in spec:
                vals.append(spec["default"])
            if "boolean" in kinds:
                vals.extend((True, False))
            if "null" in kinds:
                vals.append(None)
        values = tuple(dict.fromkeys(body_value(v) for v in vals))
        args.append(Arg(key, '<atem:parameter name="' + attr(key) + '">', key in required, values))
    args.sort(key=lambda a: not a.required)
    return Call('<atem:function_calls>\n<atem:invoke name="' + attr(name) + '">\n', tuple(args))


def _next(rest: str, remaining: tuple[Arg, ...]):
    """Recognize canonical inter-parameter boundaries in any property order."""
    while True:
        current = next((a for a in remaining if rest.startswith(a.opening)), None)
        if current is None:
            for arg in remaining:
                if arg.opening.startswith(rest):
                    extra = arg.values[0] + CLOSE_ARG if len(arg.values) == 1 else ""
                    yield arg.opening[len(rest) :] + extra, 1.6 if arg.required else 0.48
            if rest == CLOSE:
                yield MORE + ROLE + " to=", 0.15
            elif not any(a.required for a in remaining) and CLOSE.startswith(rest):
                yield CLOSE[len(rest) :], 1.5 if rest or not remaining else 0.5
            return
        rest = rest[len(current.opening) :]
        remaining = tuple(a for a in remaining if a is not current)
        value, close, after = rest.partition(CLOSE_ARG)
        if close:
            rest = after
            continue
        tail = remaining[0].opening if remaining and remaining[0].required else CLOSE if not remaining else ""
        for literal in current.values:
            proposal = literal + CLOSE_ARG + tail
            if proposal.startswith(value):
                yield proposal[len(value) :], 2.25 if len(current.values) == 1 else 0.9
        # Open strings, arrays, objects and numbers are intentionally not invented.
        # A partial closing delimiter is much stronger evidence than a value byte.
        for n in range(min(len(value), len(CLOSE_ARG) - 1), 0, -1):
            if value.endswith(CLOSE_ARG[:n]):
                yield CLOSE_ARG[n:] + tail, 4.0 if n >= 3 else 0.5
                return
        if value and not current.values:
            yield CLOSE_ARG + tail, 0.04
        return


class Grammar:
    def __init__(self, tools, schemas, encode, decode, prefer=None):
        self.encode = lru_cache(maxsize=256)(encode)
        self.decode = decode
        for marker, expected in CONTROLS.items():
            if tuple(self.encode(marker)) != (expected,):
                raise ValueError(f"wrong Muse control-token map; expected ID {expected}")
        self.heads = {
            ROLE + " to=" + r + M: (None, weight)
            for r, weight in [("self", 0.50), ("user", 0.31), ("commentary", 0.12)]
        }
        pairs = list(flatten(tools))
        for name, fn in pairs:
            head = ROLE + " to=" + header(name) + M
            if head in self.heads:
                continue
            call = compile_call(name, fn, schemas.get(name, {}))
            self.heads[head] = (call, 1.5 if name == prefer else 0.35 / max(1, len(pairs)))

    def suggest(self, text: str):
        if text.endswith(MORE):
            text = ""
        elif S in text:
            text = text[text.rfind(S) :]
        else:
            return
        if M not in text:
            for head, (call, weight) in self.heads.items():
                if head.startswith(text):
                    yield head[len(text) :] + (call.opening if call else ""), weight
            return
        h, _, rest = text.partition(M)
        call, _ = self.heads.get(h + M, (None, 0))
        if not call:
            return  # no syntax evidence inside prose/reasoning
        if rest.startswith(call.opening):
            yield from _next(rest[len(call.opening) :], call.args)
        elif call.opening.startswith(rest):
            for nxt, w in _next("", call.args):
                yield call.opening[len(rest) :] + nxt, w * 2.0

    def propose(self, seq) -> list[Trail]:
        # Bounded tail prevents unbounded decode on long code completions.
        tail = seq[0, -1024:]
        tokens = tail.tolist()
        if not tokens or tokens[-1] in (END, EOT):
            return []
        if tokens[-1] == EOM:
            text = MORE
        else:
            idx = next((i for i in range(len(tokens) - 1, -1, -1) if tokens[i] == START), None)
            if idx is None:
                return []
            text = self.decode(tail[idx:])
        # Encode only the uncommitted suffix: never retokenize/rewrite committed BPEs.
        ranked = sorted(self.suggest(text), key=lambda x: -x[1])
        paths: dict[tuple[int, ...], float] = {}
        for suffix, w in ranked:
            if not suffix:
                continue
            ids = tuple(self.encode(suffix)[:DEPTH])
            if ids:
                paths[ids] = paths.get(ids, 0.0) + w
            if len(paths) == 4:
                break
        return [Trail(ids, odds, "grammar") for ids, odds in paths.items()]


def session_tokens(prompt, assistant: list[int]) -> list[int]:
    """Only completed assistant messages in THIS request, keeping delimiters between turns."""
    ids = prompt[0, -32768:].tolist()
    out: list[int] = []
    collecting = False
    message_start = 0
    for i, tok in enumerate(ids):
        if tok == START:
            message_start = len(out)
            collecting = ids[i + 1 : i + 1 + len(assistant)] == assistant
        if collecting:
            out.append(tok)
            if tok in (END, EOT, EOM):
                collecting = False
    if collecting:  # no final open assistant prefix in the immutable index
        del out[message_start:]
    return out


def compute_sam_prior(match_len: int, recency_tokens: int) -> tuple[float, float]:
    """Compatibility helper returning (pi_sam, step_decay) from match_len and recency."""
    odds = compute_sam_odds(match_len, recency_tokens)
    if odds <= 0.0:
        return 0.0, 0.0
    pi = odds / (1.0 + odds)
    dec = 0.50 if match_len == 3 else 0.84 if match_len == 4 else 0.91 if match_len == 5 else 0.94
    return pi, dec


def for_job(
    tokenizer,
    prompt,
    tools,
    schemas,
    prefer=None,
    recycle: bool | None = None,
    enable_grammar: bool | None = None,
    enable_calib: bool | None = None,
) -> TreePolicy:
    """Create a request-scoped V3 `TreePolicy` for `glimmer_fast_server.py`."""
    def encode(s: str) -> tuple[int, ...]:
        return tuple(tokenizer.encode(s, add_bos=False, encode_special_tokens=True)[0].tolist())

    def decode(ids) -> str:
        return tokenizer.decode(ids, decode_special_tokens=True)

    use_grammar = (
        os.environ.get("EXL3_OPT_GRAMMAR", "1").strip().lower() not in ("0", "", "false")
        if enable_grammar is None
        else bool(enable_grammar)
    )
    grammar = Grammar(tools, schemas, encode, decode, prefer) if use_grammar else None
    history = session_tokens(prompt, list(encode("assistant")))
    return TreePolicy(
        grammar=grammar,
        session_ids=prompt.new_tensor(history) if history else None,
        recycle=recycle,
        enable_grammar=use_grammar,
        enable_calib=enable_calib,
    )
