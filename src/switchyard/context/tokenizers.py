"""Token counting per model, exact where we can and calibrated where we cannot (design section 9.1).

Local Hugging Face models are counted exactly, by rendering the model's own
chat template, which is the Jinja program that turns messages into the text
the model reads, and tokenizing the result with its fast tokenizer. OpenAI
models are counted with tiktoken plus the per-message overhead of the chat
format, and everything else with a characters-per-token heuristic that
calibration corrects over time. A counter that cannot load, for example
because its files cannot be downloaded, falls back to the heuristic.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import OrderedDict
from pathlib import Path
from typing import Any, Protocol, cast

from jinja2.sandbox import ImmutableSandboxedEnvironment

from switchyard.core.types import (
    CanonicalRequest,
    ImagePart,
    Message,
    ReasoningPart,
    TextPart,
    ToolResultPart,
)

IMAGE_TOKENS = 1600


class TokenizerUnavailable(Exception):
    """A tokenizer whose files or encoding could not be loaded."""


class TokenCounter(Protocol):
    name: str
    exact: bool

    def count_text(self, text: str) -> int: ...

    def count_request(self, req: CanonicalRequest) -> int: ...


def _tool_json(req: CanonicalRequest) -> str:
    tools = [
        {"name": t.name, "description": t.description, "parameters": t.parameters}
        for t in req.tools
    ]
    return json.dumps(tools, sort_keys=True, separators=(",", ":")) if tools else ""


class HeuristicCounter:
    """Characters per token, with a fixed overhead per message and per image."""

    exact = False

    def __init__(
        self,
        chars_per_token: float = 4.0,
        *,
        per_message: int = 4,
        per_request: int = 3,
        name: str = "heuristic",
    ) -> None:
        if chars_per_token <= 0:
            raise ValueError("chars_per_token must be positive")
        self.chars_per_token = chars_per_token
        self.per_message = per_message
        self.per_request = per_request
        self.name = f"{name}:{chars_per_token:g}"

    def count_text(self, text: str) -> int:
        return math.ceil(len(text) / self.chars_per_token) if text else 0

    def _message(self, message: Message) -> int:
        total = self.per_message
        for part in message.parts:
            if isinstance(part, TextPart):
                total += self.count_text(part.text)
            elif isinstance(part, ImagePart):
                total += IMAGE_TOKENS
            elif isinstance(part, ToolResultPart):
                for inner in part.content:
                    total += (
                        self.count_text(inner.text) if isinstance(inner, TextPart) else IMAGE_TOKENS
                    )
            else:
                total += self.count_text(part.text or "")
        for call in message.tool_calls:
            total += self.count_text(call.name) + self.count_text(call.arguments) + 3
        return total

    def count_request(self, req: CanonicalRequest) -> int:
        total = self.per_request
        for block in req.system:
            total += self.per_message + sum(self.count_text(p.text) for p in block.parts)
        total += sum(self._message(m) for m in req.messages)
        total += self.count_text(_tool_json(req))
        return total


class TiktokenCounter:
    """OpenAI's tokenizer plus the chat format's overhead of three tokens per message and three to prime the reply."""

    exact = False

    def __init__(self, encoding: str) -> None:
        import tiktoken

        try:
            self._encoding = tiktoken.get_encoding(encoding)
        except Exception as exc:  # tiktoken fetches encodings over the network on first use
            raise TokenizerUnavailable(
                f"tiktoken encoding {encoding} is unavailable: {type(exc).__name__}"
            ) from exc
        self.name = f"tiktoken:{encoding}"

    def count_text(self, text: str) -> int:
        return len(self._encoding.encode(text, disallowed_special=())) if text else 0

    def count_request(self, req: CanonicalRequest) -> int:
        total = 3
        for block in req.system:
            total += 3 + sum(self.count_text(p.text) for p in block.parts)
        for message in req.messages:
            total += 3 + (1 if message.name else 0)
            for part in message.parts:
                if isinstance(part, TextPart):
                    total += self.count_text(part.text)
                elif isinstance(part, ImagePart):
                    total += IMAGE_TOKENS
                elif isinstance(part, ToolResultPart):
                    total += sum(
                        self.count_text(c.text) if isinstance(c, TextPart) else IMAGE_TOKENS
                        for c in part.content
                    )
            for call in message.tool_calls:
                total += self.count_text(call.name) + self.count_text(call.arguments) + 3
        tools = _tool_json(req)
        return total + (self.count_text(tools) + 9 if tools else 0)


def template_messages(req: CanonicalRequest) -> list[dict[str, Any]]:
    """The OpenAI-style message dicts that Hugging Face chat templates expect."""
    out: list[dict[str, Any]] = []
    for block in req.system:
        out.append({"role": block.role, "content": "".join(p.text for p in block.parts)})
    for message in req.messages:
        if message.role == "tool":
            for part in message.parts:
                if isinstance(part, ToolResultPart):
                    text = "".join(c.text for c in part.content if isinstance(c, TextPart))
                    out.append({"role": "tool", "tool_call_id": part.tool_call_id, "content": text})
            continue
        item: dict[str, Any] = {"role": message.role, "content": message.text()}
        reasoning = "".join(p.text or "" for p in message.parts if isinstance(p, ReasoningPart))
        if reasoning:
            item["reasoning_content"] = reasoning
        if message.tool_calls:
            item["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": _arguments(c.arguments)},
                }
                for c in message.tool_calls
            ]
        out.append(item)
    return out


def _arguments(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def template_tools(req: CanonicalRequest) -> list[dict[str, Any]] | None:
    if not req.tools:
        return None
    return [
        {
            "type": "function",
            "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
        }
        for t in req.tools
    ]


def _raise(message: str) -> None:
    raise ValueError(message)


def _tojson(
    value: Any,
    ensure_ascii: bool = False,
    indent: int | None = None,
    separators: Any = None,
    sort_keys: bool = False,
) -> str:
    return json.dumps(
        value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys
    )


class HFTemplateCounter:
    """A fast tokenizer and a chat template, rendered the way `apply_chat_template` renders it."""

    exact = True

    def __init__(
        self,
        tokenizer: Any,
        chat_template: str,
        *,
        bos_token: str = "",
        eos_token: str = "",
        name: str = "hf",
        tool_template: str | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        env = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
        )
        # jinja2 types these mappings loosely, so they are reached through Any.
        loose: Any = env
        loose.filters["tojson"] = _tojson
        loose.globals["raise_exception"] = _raise
        self._template = env.from_string(chat_template)
        # Some models ship a second template for requests with tools, which
        # `apply_chat_template` picks whenever tools are passed, and so do we.
        self._tool_template = env.from_string(tool_template) if tool_template else None
        self.bos_token = bos_token
        self.eos_token = eos_token
        self.name = name

    def render(self, req: CanonicalRequest, *, add_generation_prompt: bool = True) -> str:
        template = self._tool_template if req.tools and self._tool_template else self._template
        return template.render(
            messages=template_messages(req),
            tools=template_tools(req),
            add_generation_prompt=add_generation_prompt,
            bos_token=self.bos_token,
            eos_token=self.eos_token,
        )

    def count_text(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids) if text else 0

    def count_request(self, req: CanonicalRequest) -> int:
        return self.count_text(self.render(req))

    @classmethod
    def from_files(
        cls,
        tokenizer_json: str | Path,
        config_json: str | Path,
        template_file: str | Path | None = None,
        *,
        name: str = "hf",
    ) -> HFTemplateCounter:
        """Build a counter from a model's tokenizer files, which is what `from_hub` downloads."""
        from tokenizers import Tokenizer

        config: dict[str, Any] = json.loads(Path(config_json).read_text())
        template, tool_template = chat_templates_from(config.get("chat_template"))
        if template is None:
            if template_file is None:
                raise TokenizerUnavailable(f"{name} has no chat template")
            template = Path(template_file).read_text()
        return cls(
            Tokenizer.from_file(str(tokenizer_json)),
            template,
            bos_token=_token_text(config.get("bos_token")),
            eos_token=_token_text(config.get("eos_token")),
            name=name,
            tool_template=tool_template,
        )

    @classmethod
    def from_hub(cls, repo: str, revision: str | None = None) -> HFTemplateCounter:
        """Load tokenizer files only, never weights, pinned to a revision (design section 16.5)."""
        name = f"hf:{repo}@{revision or 'main'}"
        try:
            import huggingface_hub

            hub: Any = huggingface_hub
            download = hub.hf_hub_download
            tokenizer_json = download(repo, "tokenizer.json", revision=revision)
            config_json = download(repo, "tokenizer_config.json", revision=revision)
            config: dict[str, Any] = json.loads(Path(config_json).read_text())
            template_file = None
            if chat_templates_from(config.get("chat_template"))[0] is None:
                template_file = download(repo, "chat_template.jinja", revision=revision)
            return cls.from_files(tokenizer_json, config_json, template_file, name=name)
        except Exception as exc:  # network, missing files or a bad config all mean no exact counter
            raise TokenizerUnavailable(
                f"{repo}@{revision} tokenizer is unavailable: {type(exc).__name__}"
            ) from exc


def chat_templates_from(value: Any) -> tuple[str | None, str | None]:
    """The default and tool-use chat templates, from one template or the list of named ones some models ship."""
    if isinstance(value, str):
        return value, None
    named: dict[str, str] = {}
    if isinstance(value, list):
        for item in cast(list[Any], value):
            if isinstance(item, dict):
                entry = cast(dict[str, Any], item)
                if isinstance(entry.get("name"), str) and isinstance(entry.get("template"), str):
                    named[entry["name"]] = entry["template"]
    return named.get("default"), named.get("tool_use")


def _token_text(value: Any) -> str:
    if isinstance(value, dict):
        return str(value.get("content", ""))  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]
    return str(value) if isinstance(value, str) else ""


def request_hash(req: CanonicalRequest) -> str:
    payload = (
        [b.model_dump(mode="json") for b in req.system],
        [m.model_dump(mode="json") for m in req.messages],
        _tool_json(req),
    )
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


class CountCache:
    """An LRU of counts by tokenizer and request hash, so the same prompt is never tokenized twice."""

    def __init__(self, size: int = 20_000) -> None:
        self.size = size
        self._items: OrderedDict[tuple[str, str], int] = OrderedDict()

    def get(self, key: tuple[str, str]) -> int | None:
        value = self._items.get(key)
        if value is not None:
            self._items.move_to_end(key)
        return value

    def put(self, key: tuple[str, str], value: int) -> None:
        self._items[key] = value
        self._items.move_to_end(key)
        if len(self._items) > self.size:
            self._items.popitem(last=False)
