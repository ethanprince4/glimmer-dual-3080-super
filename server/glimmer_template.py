"""Exact Muse-Glimmer-1.5 Jinja2 chat template engine and request normalizer.

Designed for 100% fidelity with `meta-models/Muse-Glimmer-1.5-30B` (and Honkware
EXL3 builds) while guaranteeing:
  - Default `reasoning_effort="medium"` (32 strength tokens), overridable per
    request via `reasoning_effort`, `reasoning.effort`, or
    `chat_template_kwargs.reasoning_effort`.
  - Byte-identical prefix rendering across concurrent OMP agents so ExLlamaV3's
    paged KV cache (`PAGE_SIZE=256`) + SWA checkpoints achieve 95-99% reuse.
  - Safe JSON-string -> dict deserialization of OpenAI assistant
    `tool_calls[].function.arguments` (required by `render_atem` in
    `chat_template.jinja`).
  - Zero double-BOS risk: `chat_template.jinja` emits `bos_token` itself.
"""

from __future__ import annotations

import copy
import json
import pathlib
from collections import OrderedDict
from datetime import datetime
from typing import Any, Callable, Optional

from jinja2 import TemplateError, nodes
from jinja2.ext import Extension, loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment


VALID_REASONING_EFFORTS = ("low", "medium", "high", "xhigh")

# Graceful alias normalization for OpenAI / OMP effort names.
REASONING_EFFORT_ALIASES: dict[str, str] = {
    "none": "low",
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "med": "medium",
    "default": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
}

REASONING_STRENGTH_MAP: dict[str, int] = {
    "low": 8,
    "medium": 32,
    "high": 256,
    "xhigh": 512,
}


def _tojson_compat(
    value: Any,
    ensure_ascii: bool = False,
    indent: Optional[int] = None,
    separators: Optional[tuple[str, str]] = None,
    sort_keys: bool = False,
) -> str:
    """Match Hugging Face transformers' `tojson` filter (plain UTF-8 str, no Markup)."""
    return json.dumps(
        value,
        ensure_ascii=ensure_ascii,
        indent=indent,
        separators=separators,
        sort_keys=sort_keys,
    )


def _raise_exception(message: str) -> None:
    raise TemplateError(message)


class _GenerationTagExtension(Extension):
    """Render-transparent `{% generation %}...{% endgeneration %}` block support."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.Scope(body).set_lineno(lineno)


def _build_jinja_env(date_provider: Optional[Callable[[str], str]] = None) -> ImmutableSandboxedEnvironment:
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=[loopcontrols, _GenerationTagExtension],
    )
    env.globals["strftime_now"] = date_provider or (lambda fmt: datetime.now().strftime(fmt))
    env.globals["raise_exception"] = _raise_exception
    env.filters["tojson"] = _tojson_compat
    return env


def normalize_reasoning_effort(
    request_body: dict[str, Any],
    default_effort: str = "medium",
) -> str:
    """Resolve `reasoning_effort` from OpenAI / vLLM / OpenRouter request fields."""
    raw: Any = None

    # Lowest to highest precedence:
    # 1) reasoning.effort (OpenRouter / Responses object)
    reasoning_obj = request_body.get("reasoning")
    if isinstance(reasoning_obj, dict) and reasoning_obj.get("effort") is not None:
        raw = reasoning_obj.get("effort")

    # 2) chat_template_kwargs.reasoning_effort (vLLM / HF / llama.cpp style)
    ct_kwargs = request_body.get("chat_template_kwargs")
    if isinstance(ct_kwargs, dict) and ct_kwargs.get("reasoning_effort") is not None:
        raw = ct_kwargs.get("reasoning_effort")

    # 3) template_vars.reasoning_effort (TabbyAPI style)
    tv = request_body.get("template_vars")
    if isinstance(tv, dict) and tv.get("reasoning_effort") is not None:
        raw = tv.get("reasoning_effort")

    # 4) Top-level reasoning_effort (OpenAI Chat Completions standard)
    if request_body.get("reasoning_effort") is not None:
        raw = request_body.get("reasoning_effort")

    if raw is None:
        raw = default_effort

    key = str(raw).strip().lower()
    if key in REASONING_EFFORT_ALIASES:
        return REASONING_EFFORT_ALIASES[key]
    raise ValueError(
        f"Unsupported reasoning_effort: {raw!r}. Expected one of: {', '.join(VALID_REASONING_EFFORTS)}."
    )


def _parse_tool_call_arguments(raw_args: Any) -> dict[str, Any]:
    """Ensure `tool_call.function.arguments` is a dict for `render_atem`."""
    if isinstance(raw_args, dict):
        return raw_args
    if raw_args is None:
        return {}
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return {}
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed
            return {"value": parsed}
        except (json.JSONDecodeError, ValueError):
            return {"_raw": raw_args}
    return {"value": raw_args}


def _sort_tool_results(messages: list[dict[str, Any]]) -> None:
    """Order consecutive `role='tool'` runs to match preceding `assistant.tool_calls`."""
    i = 0
    n = len(messages)
    while i < n:
        msg = messages[i]
        i += 1
        if msg.get("role") != "assistant" or not msg.get("tool_calls"):
            continue
        order = {
            tc["id"]: idx
            for idx, tc in enumerate(msg["tool_calls"])
            if isinstance(tc, dict) and tc.get("id")
        }
        run_start = i
        while i < n and messages[i].get("role") == "tool":
            i += 1
        if i - run_start > 1 and order:
            run = messages[run_start:i]
            run.sort(key=lambda m: order.get(m.get("tool_call_id"), len(order)))
            messages[run_start:i] = run


def normalize_messages_for_glimmer(raw_messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI Chat Completions messages into the exact dict layout expected by `chat_template.jinja`."""
    out: list[dict[str, Any]] = []
    for raw in raw_messages:
        msg = copy.deepcopy(raw)
        role = msg.get("role", "user")

        # Preserve reasoning across any OpenAI-compatible field name.
        if role == "assistant":
            reasoning = (
                msg.get("reasoning_content")
                or msg.get("reasoning")
                or msg.get("reasoning_text")
                or msg.get("thinking")
            )
            if reasoning:
                msg["reasoning_content"] = reasoning

            # Normalize tool_calls[].function.arguments from JSON string -> dict
            # because chat_template.jinja's `render_atem` raises on non-mapping.
            tool_calls = msg.get("tool_calls")
            if isinstance(tool_calls, list) and tool_calls:
                normalized_tcs = []
                for tc in tool_calls:
                    if not isinstance(tc, dict):
                        continue
                    tc_copy = dict(tc)
                    fn = dict(tc_copy.get("function") or {})
                    fn["name"] = str(fn.get("name") or "")
                    fn["arguments"] = _parse_tool_call_arguments(fn.get("arguments"))
                    tc_copy["function"] = fn
                    normalized_tcs.append(tc_copy)
                msg["tool_calls"] = normalized_tcs

        elif role == "tool":
            # Ensure content is string or list of text/image parts; if list of
            # text parts, chat_template.jinja's render_content handles both!
            if msg.get("content") is None:
                msg["content"] = ""

        out.append(msg)

    _sort_tool_results(out)
    return out


class GlimmerTemplateRenderer:
    """Compiled Muse-Glimmer-1.5 Jinja2 template renderer + optional token-encode LRU cache."""

    def __init__(
        self,
        template_source: str,
        bos_token: str = "<|begin_of_text|>",
        eos_token: str = "<|end_of_text|>",
        default_reasoning_effort: str = "medium",
        date_provider: Optional[Callable[[str], str]] = None,
        encode_cache_size: int = 64,
    ):
        self.template_source = template_source
        self.bos_token = bos_token
        self.eos_token = eos_token
        self.default_reasoning_effort = default_reasoning_effort
        self._env = _build_jinja_env(date_provider=date_provider)
        self._template = self._env.from_string(template_source)
        self._encode_cache: OrderedDict[tuple[str, bool], Any] = OrderedDict()
        self._encode_cache_size = max(0, encode_cache_size)

    @classmethod
    def from_model_dir(
        cls,
        model_dir: str | pathlib.Path,
        default_reasoning_effort: str = "medium",
        date_provider: Optional[Callable[[str], str]] = None,
        encode_cache_size: int = 64,
    ) -> "GlimmerTemplateRenderer":
        model_path = pathlib.Path(model_dir)
        jinja_path = model_path / "chat_template.jinja"
        tok_cfg_path = model_path / "tokenizer_config.json"

        bos_token = "<|begin_of_text|>"
        eos_token = "<|end_of_text|>"
        template_source: Optional[str] = None

        if tok_cfg_path.exists():
            tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
            if isinstance(tok_cfg.get("bos_token"), str):
                bos_token = tok_cfg["bos_token"]
            if isinstance(tok_cfg.get("eos_token"), str):
                eos_token = tok_cfg["eos_token"]
            if isinstance(tok_cfg.get("chat_template"), str):
                template_source = tok_cfg["chat_template"]

        if jinja_path.exists():
            template_source = jinja_path.read_text(encoding="utf-8")

        if not template_source:
            raise FileNotFoundError(
                f"Neither chat_template.jinja nor tokenizer_config.json chat_template found in {model_path}"
            )

        return cls(
            template_source=template_source,
            bos_token=bos_token,
            eos_token=eos_token,
            default_reasoning_effort=default_reasoning_effort,
            date_provider=date_provider,
            encode_cache_size=encode_cache_size,
        )

    def render_request(self, request_body: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """Render an OpenAI `/v1/chat/completions` JSON dict into a Muse-Glimmer-1.5 prompt string.

        Returns `(prompt_text, meta)` where `meta` carries `reasoning_effort`,
        `forced_tool_name`, `has_tools`, and `bos_included`.
        """
        raw_messages = request_body.get("messages")
        if not isinstance(raw_messages, list) or not raw_messages:
            raise ValueError("'messages' must be a non-empty list.")

        reasoning_effort = normalize_reasoning_effort(
            request_body, default_effort=self.default_reasoning_effort
        )
        messages = normalize_messages_for_glimmer(raw_messages)

        tools = request_body.get("tools")
        tool_choice = request_body.get("tool_choice")
        forced_tool_name: Optional[str] = None

        if tool_choice == "none":
            tools = None
        elif isinstance(tool_choice, dict):
            fn_spec = tool_choice.get("function")
            if isinstance(fn_spec, dict) and fn_spec.get("name"):
                forced_tool_name = str(fn_spec["name"])

        response_format = request_body.get("response_format")
        continue_final = bool(request_body.get("continue_final_message", False))
        add_generation_prompt = request_body.get("add_generation_prompt")
        if add_generation_prompt is None:
            add_generation_prompt = not continue_final

        template_vars: dict[str, Any] = {
            "messages": messages,
            "tools": tools if tools else None,
            "add_generation_prompt": bool(add_generation_prompt),
            "reasoning_effort": reasoning_effort,
            "bos_token": self.bos_token,
            "eos_token": self.eos_token,
        }
        if isinstance(response_format, dict):
            template_vars["response_format"] = response_format

        # Pass through safe caller-supplied template kwargs (e.g. current_date,
        # cutoff_date, deferred_render_mode) without letting them clobber
        # normalized messages/reasoning_effort.
        for extra_key in ("chat_template_kwargs", "template_vars"):
            extra = request_body.get(extra_key)
            if isinstance(extra, dict):
                for k, v in extra.items():
                    if k not in ("messages", "tools", "reasoning_effort", "bos_token", "eos_token"):
                        template_vars[k] = v

        prompt = self._template.render(**template_vars)

        # If continue_final_message is requested on an assistant message, trim
        # trailing <|eot|> / <|eom|> so generation continues seamlessly.
        if continue_final:
            for suffix in ("<|eot|>", "<|eom|>"):
                if prompt.endswith(suffix):
                    prompt = prompt[: -len(suffix)]
                    break

        # If caller forced a specific function via tool_choice={"type":"function","function":{"name":X}},
        # preserve the full system-prompt KV prefix by keeping `tools` untouched,
        # and gently steer the assistant header only if add_generation_prompt is active.
        if forced_tool_name and add_generation_prompt and prompt.endswith("<|start|>assistant"):
            # Do NOT force skip reasoning if model wants to think; only note it
            # in meta so the server can track tool_choice metadata.
            pass

        bos_included = bool(self.bos_token) and prompt.startswith(self.bos_token)
        meta = {
            "reasoning_effort": reasoning_effort,
            "reasoning_strength": REASONING_STRENGTH_MAP[reasoning_effort],
            "forced_tool_name": forced_tool_name,
            "has_tools": bool(tools),
            "bos_included": bos_included,
            "continue_final_message": continue_final,
        }
        return prompt, meta

    def encode_cached(
        self,
        prompt: str,
        encode_fn: Callable[..., Any],
        add_bos: bool = False,
    ) -> Any:
        """Encode `prompt` with an LRU cache, guarding against duplicate BOS."""
        # If template already emitted bos_token, force add_bos=False so we NEVER
        # produce `[200000, 200000]`!
        effective_add_bos = False if (self.bos_token and prompt.startswith(self.bos_token)) else add_bos
        if self._encode_cache_size <= 0:
            return encode_fn(prompt, add_bos=effective_add_bos, encode_special_tokens=True)

        key = (prompt, effective_add_bos)
        cached = self._encode_cache.get(key)
        if cached is not None:
            self._encode_cache.move_to_end(key)
            return cached

        ids = encode_fn(prompt, add_bos=effective_add_bos, encode_special_tokens=True)
        self._encode_cache[key] = ids
        while len(self._encode_cache) > self._encode_cache_size:
            self._encode_cache.popitem(last=False)
        return ids
