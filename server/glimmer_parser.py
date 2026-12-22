"""Streaming Muse-Glimmer-1.5 channel state machine + schema-aware incremental ATEM tool parser.

Parses Muse-Glimmer-1.5 raw assistant output (starting right after `<|start|>assistant`):
  - `to=self<|message|>...<|eom|>`                 -> `reasoning_content` deltas
  - `to=commentary<|message|>...<|eom|>`           -> `content` deltas (pre-/between-tool updates)
  - `to=user<|message|>...<|eot|>`                 -> `content` deltas (final reply)
  - `to=<tool_name><|message|><atem:function_calls>
     <atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke>
     </atem:function_calls>(<|eom|>|<|eot|>)`      -> incremental OpenAI `tool_calls` deltas

Key improvements over TabbyAPI's stock `muse_glimmer.py`:
  1. **Schema-aware parameter type coercion**: consults the request's `tools` JSON
     Schemas! A parameter declared `type: "string"` (e.g., `write_file.content`,
     `edit_file.old_string`, `grep.pattern`) is ALWAYS kept as a JSON string even
     when its text looks like `"true"`, `"123"`, `"null"`, or `'{"a": 1}'`.
  2. **True incremental tool-call delta streaming**: string parameters stream
     character-by-character as tokens arrive (escaped JSON fragments), so T3 /
     Oh My Pi displays live file edits and never risks idle-timeout stalls on
     2,000-token `write_file` tool calls.
  3. **Zero XML body corruption**: `name="..."` attributes are HTML-unescaped
     (matching `esc_attr` in `chat_template.jinja`), while parameter bodies are
     kept verbatim with zero whitespace stripping or HTML unescaping.
  4. **Exact OpenAI / OMP SSE contract**: emits clean separated deltas so
     `reasoning_content`, `content`, and `tool_calls` never collide in one frame.
"""

from __future__ import annotations

import html
import json
import re
import uuid
from dataclasses import dataclass
from typing import Any, Optional


# Event types emitted by GlimmerStreamParser.feed() / finish()
EVENT_REASONING = "reasoning"
EVENT_CONTENT = "content"
EVENT_TOOL_DELTA = "tool_delta"

# Special control tokens emitted by Muse-Glimmer-1.5
_CTRL_TOKENS = ("<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>")
_CTRL_RE = re.compile("|".join(re.escape(t) for t in _CTRL_TOKENS))
_CTRL_FIRST_CHARS = frozenset(t[0] for t in _CTRL_TOKENS)
_CTRL_MAX_HOLD = max(len(t) - 1 for t in _CTRL_TOKENS)

_RECIPIENT_RE = re.compile(r"\bto=([^\s<]+)")

# ATEM regexes matching Meta's tokenizer_config.json response_template & chat_template.jinja
_ATEM_INVOKE_OPEN_RE = re.compile(r'<atem:invoke\b[^>]*?\bname="([^"]+)"[^>]*>')
_ATEM_PARAM_OPEN_RE = re.compile(r'<atem:parameter\b[^>]*?\bname="([^"]+)"[^>]*>')
_ATEM_INVOKE_CLOSE = "</atem:invoke>"
_ATEM_PARAM_CLOSE = "</atem:parameter>"

# Characters that could begin a JSON literal when a parameter is untyped in the schema
_JSON_LITERAL_STARTERS = frozenset('"{[0123456789-')
_JSON_KEYWORDS = ("true", "false", "null")

# Max header buffer before falling back to plain content if model omits <|message|>
_MAX_HEADER_CHARS = 128


def _partial_suffix_hold(buf: str, tokens: tuple[str, ...], first_chars: frozenset[str], max_hold: int) -> int:
    """Length of the longest suffix of `buf` that is a proper prefix of any token in `tokens`."""
    limit = min(max_hold, len(buf))
    if limit <= 0:
        return 0
    tail = buf[-limit:]
    for pos, ch in enumerate(tail):
        if ch in first_chars:
            suffix = tail[pos:]
            for tok in tokens:
                if tok.startswith(suffix):
                    return len(suffix)
    return 0


def _json_escape_inner(text: str) -> str:
    """JSON-escape a string fragment without surrounding quotes."""
    return json.dumps(text, ensure_ascii=False)[1:-1]


def extract_tool_param_schemas(tools: Optional[list[dict[str, Any]]]) -> dict[str, dict[str, set[str]]]:
    """Extract `{tool_name: {param_name: {allowed_json_types}}}` from OpenAI `tools`."""
    schemas: dict[str, dict[str, set[str]]] = {}
    if not tools:
        return schemas

    def _collect_fn(full_name: str, fn_obj: dict[str, Any]) -> None:
        params = fn_obj.get("parameters")
        if not isinstance(params, dict):
            schemas[full_name] = {}
            return
        props = params.get("properties")
        if not isinstance(props, dict):
            schemas[full_name] = {}
            return
        prop_types: dict[str, set[str]] = {}
        for pname, pspec in props.items():
            if not isinstance(pspec, dict):
                continue
            types = _extract_types_from_prop(pspec)
            if types:
                prop_types[pname] = types
        schemas[full_name] = prop_types

    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") == "namespace":
            ns_name = str(tool.get("name") or "")
            for member in tool.get("tools") or []:
                if not isinstance(member, dict):
                    continue
                mfn = member.get("function") if isinstance(member.get("function"), dict) else member
                mname = mfn.get("name")
                if mname:
                    full = f"{ns_name}.{mname}" if ns_name else str(mname)
                    _collect_fn(full, mfn)
        else:
            fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
            name = fn.get("name")
            if name:
                _collect_fn(str(name), fn)

    return schemas


def _extract_types_from_prop(spec: dict[str, Any]) -> set[str]:
    types: set[str] = set()
    t = spec.get("type")
    if isinstance(t, str):
        types.add(t)
    elif isinstance(t, list):
        for item in t:
            if isinstance(item, str):
                types.add(item)
    for union_key in ("anyOf", "oneOf"):
        variants = spec.get(union_key)
        if isinstance(variants, list):
            for v in variants:
                if isinstance(v, dict):
                    types.update(_extract_types_from_prop(v))
    return types


def coerce_atem_value(raw: str, allowed_types: Optional[set[str]] = None) -> Any:
    """Coerce raw `<atem:parameter>` body text according to the tool's JSON Schema.

    Rules (matching Muse-Glimmer-1.5 `chat_template.jinja` training format):
      - String values are NEVER stripped and NEVER parsed as JSON when the
        schema declares `string` (only `null` is allowed if `null` is ALSO in
        the union type `["string", "null"]`).
      - Integer / number / boolean / null / array / object parameters parse via
        JSON (with clean fallback to raw string if model output is malformed).
      - Untyped parameters (no schema entry) try `json.loads(raw)` and fall back
        to raw string verbatim.
    """
    if allowed_types:
        # Pure string parameter -> ALWAYS preserve verbatim!
        if allowed_types == {"string"}:
            return raw

        # Nullable string (`["string", "null"]`)
        if allowed_types == {"string", "null"}:
            if raw == "null":
                return None
            return raw

        stripped = raw.strip()

        if "null" in allowed_types and stripped == "null":
            return None

        if "boolean" in allowed_types:
            if stripped == "true":
                return True
            if stripped == "false":
                return False

        if "integer" in allowed_types or "number" in allowed_types:
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, (int, float)) and not isinstance(parsed, bool):
                    if "integer" in allowed_types and "number" not in allowed_types:
                        if isinstance(parsed, int):
                            return parsed
                        if isinstance(parsed, float) and parsed.is_integer():
                            return int(parsed)
                    else:
                        return parsed
            except (json.JSONDecodeError, ValueError):
                pass

        if "array" in allowed_types or "object" in allowed_types:
            try:
                parsed = json.loads(stripped)
                if ("array" in allowed_types and isinstance(parsed, list)) or (
                    "object" in allowed_types and isinstance(parsed, dict)
                ):
                    return parsed
            except (json.JSONDecodeError, ValueError):
                pass

        if "string" in allowed_types:
            return raw

        # Fallback: try generic json.loads for non-string schemas, else keep raw
        try:
            return json.loads(stripped)
        except (json.JSONDecodeError, ValueError):
            return raw

    # Untyped parameter: exact match with Muse-Glimmer response_template
    # (`value_parser: json, allow_non_json: true, strip: false`)
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return raw


def _can_untyped_still_be_json_literal(buf: str) -> bool:
    """True while an untyped parameter value might still resolve to a non-string JSON literal."""
    if not buf:
        return True
    ch = buf[0]
    if ch in _JSON_LITERAL_STARTERS or ch.isspace():
        return True
    for kw in _JSON_KEYWORDS:
        if kw.startswith(buf):
            return True
    return False


@dataclass
class CompletedToolCall:
    index: int
    id: str
    name: str
    arguments: str

    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.arguments,
            },
        }


class AtemToolCallStreamer:
    """Incremental `<atem:invoke>` / `<atem:parameter>` -> OpenAI `tool_calls` delta streamer.

    Produces a sequence of OpenAI delta dicts (ready to drop into `delta.tool_calls`)
    whose concatenated `function.arguments` strings are guaranteed valid JSON matching
    the schema-coerced parameter dictionary.
    """

    _STATE_OUT = 0
    _STATE_IN_VALUE = 1

    def __init__(
        self,
        tool_schemas: Optional[dict[str, dict[str, set[str]]]] = None,
        id_factory: Optional[Any] = None,
    ):
        self._tool_schemas = tool_schemas or {}
        self._id_factory = id_factory or (lambda: f"call_{uuid.uuid4().hex[:16]}")

        self._state = self._STATE_OUT
        self._buf = ""

        # Active tool call state
        self._call_index = -1
        self._in_call = False
        self._call_id = ""
        self._call_name = ""
        self._call_first_param = True
        self._call_args_parts: list[str] = []

        # Active parameter state
        self._param_name = ""
        self._param_types: Optional[set[str]] = None
        self._param_streaming_str = False
        self._param_buf = ""

        # Completed calls (for non-streaming composition / verification)
        self.completed_calls: list[CompletedToolCall] = []

    @property
    def has_emitted_any(self) -> bool:
        return self._call_index >= 0

    def _emit_arg_fragment(self, fragment: str, out_deltas: list[dict[str, Any]]) -> None:
        if not fragment:
            return
        self._call_args_parts.append(fragment)
        out_deltas.append(
            {
                "index": self._call_index,
                "function": {"arguments": fragment},
            }
        )

    def _open_call(self, name: str, out_deltas: list[dict[str, Any]]) -> None:
        if self._in_call:
            self._close_call(out_deltas)
        self._call_index += 1
        self._in_call = True
        self._call_id = self._id_factory()
        self._call_name = html.unescape(name)
        self._call_first_param = True
        self._call_args_parts = ["{"]
        out_deltas.append(
            {
                "index": self._call_index,
                "id": self._call_id,
                "type": "function",
                "function": {
                    "name": self._call_name,
                    "arguments": "{",
                },
            }
        )

    def _open_param(self, raw_name: str, out_deltas: list[dict[str, Any]]) -> None:
        self._param_name = html.unescape(raw_name)
        call_schema = self._tool_schemas.get(self._call_name)
        self._param_types = call_schema.get(self._param_name) if call_schema else None
        self._param_buf = ""

        # Pure `type: "string"` parameters stream immediately from char 1!
        if self._param_types == {"string"}:
            self._param_streaming_str = True
            prefix = "" if self._call_first_param else ", "
            self._call_first_param = False
            self._emit_arg_fragment(
                f"{prefix}{json.dumps(self._param_name, ensure_ascii=False)}: \"",
                out_deltas,
            )
        else:
            self._param_streaming_str = False

    def _feed_param_value(self, text: str, out_deltas: list[dict[str, Any]]) -> None:
        if not text:
            return
        if self._param_streaming_str:
            self._emit_arg_fragment(_json_escape_inner(text), out_deltas)
            return

        self._param_buf += text
        # For untyped params OR nullable strings, once the accumulated prefix
        # provably cannot be a JSON literal (or "null"), promote to live string
        # streaming so long unschematized code parameters still stream smoothly!
        if self._param_types is None:
            if not _can_untyped_still_be_json_literal(self._param_buf):
                self._promote_buf_to_streaming_string(out_deltas)
        elif self._param_types == {"string", "null"}:
            if not "null".startswith(self._param_buf):
                self._promote_buf_to_streaming_string(out_deltas)

    def _promote_buf_to_streaming_string(self, out_deltas: list[dict[str, Any]]) -> None:
        self._param_streaming_str = True
        prefix = "" if self._call_first_param else ", "
        self._call_first_param = False
        self._emit_arg_fragment(
            f"{prefix}{json.dumps(self._param_name, ensure_ascii=False)}: \"{_json_escape_inner(self._param_buf)}",
            out_deltas,
        )
        self._param_buf = ""

    def _close_param(self, out_deltas: list[dict[str, Any]]) -> None:
        if self._param_streaming_str:
            self._emit_arg_fragment("\"", out_deltas)
        else:
            val = coerce_atem_value(self._param_buf, self._param_types)
            prefix = "" if self._call_first_param else ", "
            self._call_first_param = False
            rendered = f"{prefix}{json.dumps(self._param_name, ensure_ascii=False)}: {json.dumps(val, ensure_ascii=False)}"
            self._emit_arg_fragment(rendered, out_deltas)
        self._param_name = ""
        self._param_types = None
        self._param_streaming_str = False
        self._param_buf = ""

    def _close_call(self, out_deltas: list[dict[str, Any]]) -> None:
        if not self._in_call:
            return
        if self._state == self._STATE_IN_VALUE:
            # Close truncated parameter cleanly (e.g. max_tokens or missing </atem:parameter>)
            self._close_param(out_deltas)
            self._state = self._STATE_OUT
        self._emit_arg_fragment("}", out_deltas)
        self.completed_calls.append(
            CompletedToolCall(
                index=self._call_index,
                id=self._call_id,
                name=self._call_name,
                arguments="".join(self._call_args_parts),
            )
        )
        self._in_call = False
        self._call_args_parts = []

    @staticmethod
    def _partial_out_hold(buf: str) -> int:
        # Hold incomplete opening tag `<atem:invoke ...` or `<atem:parameter ...`
        for opener in ("<atem:invoke", "<atem:parameter"):
            pos = buf.rfind(opener)
            if pos >= 0 and buf.find(">", pos) < 0:
                return len(buf) - pos
        # Hold proper suffix of any ATEM tag prefix
        tags = ("<atem:invoke", "<atem:parameter", _ATEM_INVOKE_CLOSE, _ATEM_PARAM_CLOSE)
        return _partial_suffix_hold(buf, tags, frozenset("<"), max(len(t) - 1 for t in tags))

    @staticmethod
    def _partial_value_hold(buf: str) -> int:
        return _partial_suffix_hold(buf, (_ATEM_PARAM_CLOSE,), frozenset("<"), len(_ATEM_PARAM_CLOSE) - 1)

    def feed(self, text: str) -> list[dict[str, Any]]:
        deltas: list[dict[str, Any]] = []
        if not text:
            return deltas
        self._buf += text

        while self._buf:
            if self._state == self._STATE_IN_VALUE:
                close_pos = self._buf.find(_ATEM_PARAM_CLOSE)
                if close_pos < 0:
                    hold = self._partial_value_hold(self._buf)
                    emit_len = len(self._buf) - hold
                    if emit_len > 0:
                        self._feed_param_value(self._buf[:emit_len], deltas)
                        self._buf = self._buf[emit_len:]
                    break
                if close_pos > 0:
                    self._feed_param_value(self._buf[:close_pos], deltas)
                self._buf = self._buf[close_pos + len(_ATEM_PARAM_CLOSE) :]
                self._close_param(deltas)
                self._state = self._STATE_OUT
                continue

            # _STATE_OUT: look for earliest <atem:invoke ...>, <atem:parameter ...>, or </atem:invoke>
            inv_m = _ATEM_INVOKE_OPEN_RE.search(self._buf)
            par_m = _ATEM_PARAM_OPEN_RE.search(self._buf)
            inv_close = self._buf.find(_ATEM_INVOKE_CLOSE)

            candidates: list[tuple[int, str, int, Optional[str]]] = []
            if inv_m is not None:
                candidates.append((inv_m.start(), "invoke_open", inv_m.end(), inv_m.group(1)))
            if par_m is not None:
                candidates.append((par_m.start(), "param_open", par_m.end(), par_m.group(1)))
            if inv_close >= 0:
                candidates.append((inv_close, "invoke_close", inv_close + len(_ATEM_INVOKE_CLOSE), None))

            if not candidates:
                hold = self._partial_out_hold(self._buf)
                self._buf = self._buf[len(self._buf) - hold :] if hold else ""
                break

            _start, kind, end, attr = min(candidates, key=lambda c: c[0])
            self._buf = self._buf[end:]

            if kind == "invoke_open":
                self._open_call(attr or "", deltas)
            elif kind == "invoke_close":
                self._close_call(deltas)
            elif kind == "param_open":
                if not self._in_call:
                    # Stray parameter outside an invoke; drop silently
                    continue
                self._open_param(attr or "", deltas)
                self._state = self._STATE_IN_VALUE

        return deltas

    def end_message(self) -> list[dict[str, Any]]:
        """Called at `<|eom|>` / `<|eot|>` or end-of-stream to finalize any open call."""
        deltas: list[dict[str, Any]] = []
        if self._state == self._STATE_IN_VALUE and self._buf:
            self._feed_param_value(self._buf, deltas)
            self._buf = ""
        elif self._state == self._STATE_OUT and self._buf:
            self._buf = ""
        if self._in_call:
            self._close_call(deltas)
        return deltas


class GlimmerStreamParser:
    """Full Muse-Glimmer-1.5 streaming state machine.

    Usage:
        parser = GlimmerStreamParser(tools=request_tools)
        for chunk_text in model_stream:
            for event_kind, payload in parser.feed(chunk_text):
                ...
        for event_kind, payload in parser.finish():
            ...

    Event kinds:
        - `(EVENT_REASONING, str)`
        - `(EVENT_CONTENT, str)`
        - `(EVENT_TOOL_DELTA, list[dict])`  # OpenAI `delta.tool_calls` array
    """

    _MODE_HEADER = "header"
    _MODE_REASONING = "reasoning"
    _MODE_CONTENT = "content"
    _MODE_TOOL = "tool"
    _MODE_DONE = "done"

    def __init__(
        self,
        tools: Optional[list[dict[str, Any]]] = None,
        start_mode: str = _MODE_HEADER,
        id_factory: Optional[Any] = None,
    ):
        self._mode = start_mode
        self._pending = ""
        self._header_buf = ""
        self._tool_schemas = extract_tool_param_schemas(tools)
        self._tool_streamer = AtemToolCallStreamer(
            tool_schemas=self._tool_schemas,
            id_factory=id_factory,
        )

        # Accumulated full fields (for non-streaming response & telemetry)
        self.full_reasoning_parts: list[str] = []
        self.full_content_parts: list[str] = []
        self.reasoning_chars = 0
        self.content_chars = 0

    @property
    def in_reasoning(self) -> bool:
        return self._mode == self._MODE_REASONING

    @property
    def has_tool_calls(self) -> bool:
        return self._tool_streamer.has_emitted_any

    @property
    def completed_tool_calls(self) -> list[CompletedToolCall]:
        return self._tool_streamer.completed_calls

    def full_reasoning(self) -> str:
        return "".join(self.full_reasoning_parts)

    def full_content(self) -> str:
        return "".join(self.full_content_parts)

    def _emit_text(self, text: str, events: list[tuple[str, Any]]) -> None:
        if not text:
            return
        if self._mode == self._MODE_REASONING:
            self.full_reasoning_parts.append(text)
            self.reasoning_chars += len(text)
            if events and events[-1][0] == EVENT_REASONING:
                events[-1] = (EVENT_REASONING, events[-1][1] + text)
            else:
                events.append((EVENT_REASONING, text))
        elif self._mode == self._MODE_CONTENT:
            self.full_content_parts.append(text)
            self.content_chars += len(text)
            if events and events[-1][0] == EVENT_CONTENT:
                events[-1] = (EVENT_CONTENT, events[-1][1] + text)
            else:
                events.append((EVENT_CONTENT, text))
        elif self._mode == self._MODE_TOOL:
            deltas = self._tool_streamer.feed(text)
            if deltas:
                if events and events[-1][0] == EVENT_TOOL_DELTA:
                    events[-1][1].extend(deltas)
                else:
                    events.append((EVENT_TOOL_DELTA, deltas))
        elif self._mode == self._MODE_HEADER:
            self._header_buf += text
            # Safety escape hatch: if model forgot to emit `<|message|>` and
            # started emitting plain answer text, fall back to content mode so
            # we never drop output or stall streaming!
            if len(self._header_buf) > _MAX_HEADER_CHARS and "to=" not in self._header_buf:
                fallback = self._header_buf
                self._header_buf = ""
                self._mode = self._MODE_CONTENT
                self._emit_text(fallback, events)

    def _resolve_header_mode(self, header: str) -> str:
        m = _RECIPIENT_RE.search(header)
        recipient = m.group(1) if m else None
        if recipient == "self":
            return self._MODE_REASONING
        if recipient in (None, "user", "commentary"):
            return self._MODE_CONTENT
        return self._MODE_TOOL

    def _handle_control_token(self, token: str, events: list[tuple[str, Any]]) -> None:
        if token == "<|message|>":
            self._mode = self._resolve_header_mode(self._header_buf)
            self._header_buf = ""
            return

        if token in ("<|eom|>", "<|start|>"):
            if self._mode == self._MODE_TOOL:
                deltas = self._tool_streamer.end_message()
                if deltas:
                    if events and events[-1][0] == EVENT_TOOL_DELTA:
                        events[-1][1].extend(deltas)
                    else:
                        events.append((EVENT_TOOL_DELTA, deltas))
            self._mode = self._MODE_HEADER
            self._header_buf = ""
            return

        if token in ("<|eot|>", "<|end_of_text|>"):
            if self._mode == self._MODE_TOOL:
                deltas = self._tool_streamer.end_message()
                if deltas:
                    if events and events[-1][0] == EVENT_TOOL_DELTA:
                        events[-1][1].extend(deltas)
                    else:
                        events.append((EVENT_TOOL_DELTA, deltas))
            self._mode = self._MODE_DONE
            self._header_buf = ""

    def feed(self, text: str) -> list[tuple[str, Any]]:
        if not text or self._mode == self._MODE_DONE:
            return []

        events: list[tuple[str, Any]] = []
        self._pending += text

        while self._pending and self._mode != self._MODE_DONE:
            m = _CTRL_RE.search(self._pending)
            if m:
                start, end = m.span()
                if start > 0:
                    self._emit_text(self._pending[:start], events)
                token = m.group(0)
                self._pending = self._pending[end:]
                self._handle_control_token(token, events)
            else:
                hold = _partial_suffix_hold(self._pending, _CTRL_TOKENS, _CTRL_FIRST_CHARS, _CTRL_MAX_HOLD)
                emit_len = len(self._pending) - hold
                if emit_len > 0:
                    self._emit_text(self._pending[:emit_len], events)
                    self._pending = self._pending[emit_len:]
                break

        return events

    def finish(self) -> list[tuple[str, Any]]:
        """Flush any held buffer at EOS / max_tokens."""
        events: list[tuple[str, Any]] = []
        if self._pending and self._mode != self._MODE_DONE:
            self._emit_text(self._pending, events)
            self._pending = ""
        if self._mode == self._MODE_HEADER and self._header_buf:
            # Flush unexpected unheaded plain text if the model never emitted <|message|>
            rem = self._header_buf
            self._header_buf = ""
            if not rem.strip().startswith("to="):
                self._mode = self._MODE_CONTENT
                self._emit_text(rem, events)
        if self._mode == self._MODE_TOOL:
            deltas = self._tool_streamer.end_message()
            if deltas:
                if events and events[-1][0] == EVENT_TOOL_DELTA:
                    events[-1][1].extend(deltas)
                else:
                    events.append((EVENT_TOOL_DELTA, deltas))
        self._mode = self._MODE_DONE
        return events
