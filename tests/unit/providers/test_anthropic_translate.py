from __future__ import annotations

import copy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from switchyard.core.errors import Infeasible, InvalidRequestError
from switchyard.core.types import (
    CanonicalRequest,
    GenerationParams,
    Message,
    ModelCapabilities,
    ReasoningConfig,
    ReasoningPart,
    ResponseFormat,
    SystemBlock,
    TextPart,
    ToolCall,
    ToolChoice,
    ToolResultPart,
    ToolSpec,
)
from switchyard.cost.catalog import load_catalog
from switchyard.providers.translate.anthropic_messages import (
    RenderOptions,
    normalize_body,
    origin_of_signature,
    parse_request,
    render_request,
    signature_for,
)
from switchyard.providers.translate.reasoning import effort_for_budget

T0 = datetime(2026, 1, 1, tzinfo=UTC)
CATALOG = load_catalog(Path(__file__).resolve().parents[3] / "catalog/models.yaml")
CURRENT = ModelCapabilities(
    reasoning="effort",
    structured_output="native",
    forced_tool_choice=False,
    mid_conversation_system=True,
    tools="parallel",
)
OLDER = ModelCapabilities(
    reasoning="budget",
    structured_output="tool_emulation",
    forced_tool_choice=True,
    mid_conversation_system=False,
)


def parse(body: dict[str, Any]) -> CanonicalRequest:
    return parse_request(body, request_id="r", received_at=T0)


FULL: dict[str, Any] = {
    "model": "fake/large",
    "max_tokens": 512,
    "system": [
        {"type": "text", "text": "be brief", "cache_control": {"type": "ephemeral", "ttl": "1h"}}
    ],
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "look"},
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"},
                },
                {"type": "image", "source": {"type": "url", "url": "https://img.test/a.png"}},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "hmm", "signature": "sig-abc"},
                {"type": "redacted_thinking", "data": "opaque"},
                {"type": "text", "text": "calling"},
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "get",
                    "input": {"x": 1, "nested": {"y": [1, 2]}},
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_1",
                    "content": [{"type": "text", "text": "42"}, {"type": "text", "text": "more"}],
                    "is_error": True,
                },
                {"type": "text", "text": "thanks"},
            ],
        },
        {"role": "system", "content": "mid note"},
        {"role": "assistant", "content": "ok"},
    ],
    "tools": [
        {"name": "get", "description": "fetch", "input_schema": {"type": "object"}, "strict": True}
    ],
    "tool_choice": {"type": "tool", "name": "get", "disable_parallel_tool_use": True},
    "stop_sequences": ["END"],
    "temperature": 0.2,
    "top_p": 0.9,
    "top_k": 5,
    "stream": True,
    "thinking": {"type": "enabled", "budget_tokens": 2048},
    "output_config": {
        "effort": "low",
        "format": {"type": "json_schema", "schema": {"type": "object"}},
    },
    "metadata": {"user_id": "u1"},
    "cache_control": {"type": "ephemeral"},
    "switchyard": {"task": "extract"},
}


def test_full_body_parses() -> None:
    req = parse(FULL)
    assert req.inbound == "anthropic_messages"
    assert req.system[0].parts[0].cache_ttl == "1h"
    roles = [m.role for m in req.messages]
    assert roles == ["user", "assistant", "tool", "user", "system", "assistant"]
    thinking = req.messages[1].parts[0]
    assert isinstance(thinking, ReasoningPart)
    assert thinking.opaque == {"signature": "sig-abc"}
    assert req.messages[1].tool_calls[0].arguments == '{"x":1,"nested":{"y":[1,2]}}'
    result = req.messages[2].parts[0]
    assert isinstance(result, ToolResultPart)
    assert result.is_error
    assert req.params.tool_choice == ToolChoice(mode="tool", name="get", disable_parallel=True)
    assert req.params.parallel_tool_calls is False
    assert req.params.reasoning == ReasoningConfig(kind="enabled", budget_tokens=2048, effort="low")
    assert req.params.response_format == ResponseFormat(
        type="json_schema", schema={"type": "object"}
    )
    assert req.user == "u1"
    assert req.cache_hints.top_level_cache_control == {"type": "ephemeral"}


def test_round_trip_is_lossless_for_the_full_body() -> None:
    req = parse(FULL)
    body, transforms = render_request(
        req, model=req.requested_model, options=RenderOptions(include_controls=True)
    )
    assert transforms == []
    assert normalize_body(body) == normalize_body(copy.deepcopy(FULL))


@pytest.mark.parametrize(
    ("body", "param"),
    [
        ({"model": "m", "max_tokens": 1, "messages": [], "top_logprobs": 1}, "top_logprobs"),
        ({"max_tokens": 1, "messages": []}, "model"),
        ({"model": "m", "messages": []}, "max_tokens"),
        (
            {"model": "m", "max_tokens": 1, "messages": [], "output_config": {"task_budget": {}}},
            "output_config.task_budget",
        ),
        (
            {
                "model": "m",
                "max_tokens": 1,
                "messages": [],
                "output_config": {"format": {"type": "regex"}},
            },
            "output_config.format.type",
        ),
        (
            {"model": "m", "max_tokens": 1, "messages": [], "metadata": {"other": "x"}},
            "metadata.other",
        ),
        (
            {
                "model": "m",
                "max_tokens": 1,
                "messages": [],
                "tools": [{"type": "web_search_20260209", "name": "web_search"}],
            },
            "tools[0].type",
        ),
        (
            {"model": "m", "max_tokens": 1, "messages": [], "tool_choice": {"type": "maybe"}},
            "tool_choice.type",
        ),
        (
            {"model": "m", "max_tokens": 1, "messages": [], "thinking": {"type": "sometimes"}},
            "thinking.type",
        ),
        (
            {"model": "m", "max_tokens": 1, "messages": [{"role": "robot", "content": "x"}]},
            "messages[0].role",
        ),
        (
            {
                "model": "m",
                "max_tokens": 1,
                "messages": [{"role": "user", "content": [{"type": "document"}]}],
            },
            "messages[0].content[0].type",
        ),
        (
            {
                "model": "m",
                "max_tokens": 1,
                "messages": [{"role": "assistant", "content": [{"type": "server_tool_use"}]}],
            },
            "messages[0].content[0].type",
        ),
        (
            {
                "model": "m",
                "max_tokens": 1,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "a"},
                            {"type": "tool_result", "tool_use_id": "t"},
                        ],
                    }
                ],
            },
            "messages[0].content[1]",
        ),
        (
            {
                "model": "m",
                "max_tokens": 1,
                "messages": [
                    {"role": "user", "content": [{"type": "image", "source": {"type": "file"}}]}
                ],
            },
            "messages[0].content[0].source.type",
        ),
        (
            {"model": "m", "max_tokens": 1, "messages": [], "system": [{"type": "image"}]},
            "system[0].type",
        ),
        (
            {
                "model": "m",
                "max_tokens": 1,
                "messages": [{"role": "user", "content": [{"type": "text"}]}],
            },
            "messages[0].content[0].text",
        ),
    ],
)
def test_unsupported_input_names_the_parameter(body: dict[str, Any], param: str) -> None:
    with pytest.raises(InvalidRequestError) as info:
        parse(body)
    assert info.value.param == param


def test_tool_pairing_and_lenient_mode() -> None:
    with pytest.raises(InvalidRequestError):
        parse(
            {
                "model": "m",
                "max_tokens": 1,
                "messages": [
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "nope"}]}
                ],
            }
        )
    req = parse_request(
        {"model": "m", "max_tokens": 1, "messages": [], "service_tier": "auto"},
        request_id="r",
        received_at=T0,
        strict=False,
    )
    assert req.messages == []


def _req(**kw: Any) -> CanonicalRequest:
    base: dict[str, Any] = {
        "request_id": "r",
        "received_at": T0,
        "app": "a",
        "key_id": "k",
        "inbound": "openai_chat",
        "requested_model": "m",
        "messages": [Message(role="user", parts=[TextPart(text="hi")])],
    }
    base.update(kw)
    return CanonicalRequest(**base)


def upstream(
    req: CanonicalRequest, caps: ModelCapabilities = CURRENT, **kw: Any
) -> tuple[dict[str, Any], list[str]]:
    return render_request(
        req,
        model="claude-x",
        options=RenderOptions(
            upstream=True, capabilities=caps, max_tokens=kw.pop("max_tokens", 1000), **kw
        ),
    )


def test_upstream_drops_sampling_and_relaxes_forced_tools() -> None:
    req = _req(
        tools=[ToolSpec(name="f")],
        params=GenerationParams(
            temperature=0,
            top_p=0.5,
            top_k=3,
            tool_choice=ToolChoice(mode="required"),
            parallel_tool_calls=False,
        ),
    )
    body, transforms = upstream(req)
    assert "temperature" not in body
    assert body["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    assert transforms == ["tool_choice_relaxed", "dropped_sampling_params"]
    kept, transforms = upstream(
        req.model_copy(
            update={"params": GenerationParams(tool_choice=ToolChoice(mode="tool", name="f"))}
        ),
        OLDER,
    )
    assert kept["tool_choice"] == {"type": "tool", "name": "f"}
    assert transforms == []
    plain, _ = upstream(
        _req(tools=[ToolSpec(name="f")], params=GenerationParams(parallel_tool_calls=False))
    )
    assert plain["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    none_choice, _ = upstream(
        _req(
            tools=[ToolSpec(name="f")],
            params=GenerationParams(tool_choice=ToolChoice(mode="none"), parallel_tool_calls=False),
        )
    )
    assert none_choice["tool_choice"] == {"type": "none"}


def test_reasoning_maps_to_what_the_model_takes() -> None:
    adaptive, t1 = upstream(
        _req(
            params=GenerationParams(
                reasoning=ReasoningConfig(kind="enabled", budget_tokens=9000, display="summarized")
            )
        )
    )
    assert adaptive["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert adaptive["output_config"] == {"effort": "high"}
    assert t1 == ["reasoning_budget_to_effort"]
    effort, _ = upstream(_req(params=GenerationParams(reasoning=ReasoningConfig(effort="minimal"))))
    assert effort["output_config"] == {"effort": "low"}
    budget, t2 = upstream(
        _req(params=GenerationParams(reasoning=ReasoningConfig(effort="high"))),
        OLDER,
        max_tokens=4000,
    )
    assert budget["thinking"] == {"type": "enabled", "budget_tokens": 3999}
    assert t2 == ["reasoning_budget_clamped"]
    older_off, _ = upstream(
        _req(params=GenerationParams(reasoning=ReasoningConfig(kind="disabled"))), OLDER
    )
    assert "thinking" not in older_off
    assert "thinking" not in upstream(_req())[0]
    none, t4 = upstream(
        _req(params=GenerationParams(reasoning=ReasoningConfig(effort="low"))),
        ModelCapabilities(reasoning="none"),
    )
    assert "thinking" not in none
    assert t4 == ["reasoning_disabled"]
    assert [effort_for_budget(b) for b in (1000, 5000, 20000, 90000)] == [
        "low",
        "medium",
        "high",
        "xhigh",
    ]


@pytest.mark.parametrize(
    ("model", "thinking", "effort"),
    [
        ("anthropic/claude-haiku-5-5", {"type": "disabled"}, None),
        ("anthropic/claude-sonnet-5-5", {"type": "between_tools"}, None),
        # These two always think, and refuse a request with either of the types above.
        ("anthropic/claude-opus-5-5", None, "low"),
        ("anthropic/claude-fable-5-2", None, "low"),
    ],
)
@pytest.mark.parametrize(
    "off", [ReasoningConfig(kind="disabled"), ReasoningConfig(effort="none")], ids=["claude", "gpt"]
)
def test_thinking_is_switched_off_in_the_way_each_model_takes(
    model: str, thinking: dict[str, str] | None, effort: str | None, off: ReasoningConfig
) -> None:
    # Regression: a request to switch thinking off sent no setting at first, which left a judge
    # to spend its 200 tokens on thinking, and then `between_tools` to every model, which every
    # one but Sonnet 5.5 refuses.
    entry = CATALOG.get(model)
    assert entry is not None
    body, transforms = upstream(_req(params=GenerationParams(reasoning=off)), entry.capabilities)
    assert body.get("thinking") == thinking
    assert (body.get("output_config") or {}).get("effort") == effort
    assert transforms == ([] if thinking else ["reasoning_kept_low"])


def test_json_output_by_capability() -> None:
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
    fmt = GenerationParams(response_format=ResponseFormat(type="json_schema", schema=schema))
    native, t0 = upstream(_req(params=fmt))
    closed = {**schema, "additionalProperties": False}
    assert native["output_config"] == {"format": {"type": "json_schema", "schema": closed}}
    assert t0 == ["schema_closed"]
    emulated, t1 = upstream(_req(params=fmt), OLDER)
    assert emulated["tool_choice"] == {"type": "tool", "name": "emit_result"}
    assert emulated["tools"][-1]["input_schema"] == schema
    assert t1 == ["json_tool_emulation"]
    prompt, t2 = upstream(
        _req(
            system=[SystemBlock(parts=[TextPart(text="sys")])],
            params=GenerationParams(response_format=ResponseFormat(type="json_object")),
        )
    )
    assert prompt["system"][-1]["text"].startswith("Respond with one valid JSON object")
    assert t2 == ["json_prompt_only"]
    schema_prompt, _ = upstream(
        _req(params=fmt), ModelCapabilities(structured_output="prompt_only")
    )
    assert "JSON Schema" in schema_prompt["system"][-1]["text"]


def test_every_object_of_a_schema_is_closed_for_claude() -> None:
    # Regression: Claude refuses an object schema without additionalProperties set to false,
    # so a JSON schema from a client that left it out came back from upstream as a 400.
    leaf = {"type": "object", "properties": {"n": {"type": "integer"}}}
    schema = {
        "type": "object",
        "properties": {
            "level": leaf,
            "rows": {"type": "array", "items": leaf},
            "either": {"anyOf": [leaf, {"type": "null"}]},
            "ref": {"$ref": "#/$defs/thing"},
        },
        "$defs": {"thing": {"properties": {"x": {"type": "string"}}}},
        "required": ["level"],
    }
    fmt = GenerationParams(response_format=ResponseFormat(type="json_schema", schema=schema))
    body, transforms = upstream(_req(params=fmt))
    sent = body["output_config"]["format"]["schema"]
    closed_leaf = {**leaf, "additionalProperties": False}
    assert sent["additionalProperties"] is False
    assert sent["properties"]["level"] == closed_leaf
    assert sent["properties"]["rows"]["items"] == closed_leaf
    assert sent["properties"]["either"]["anyOf"] == [closed_leaf, {"type": "null"}]
    assert sent["$defs"]["thing"]["additionalProperties"] is False
    assert sent["required"] == ["level"]
    assert transforms == ["schema_closed"]
    assert "additionalProperties" not in schema["properties"]["level"]
    already, untouched = upstream(
        _req(
            params=GenerationParams(
                response_format=ResponseFormat(type="json_schema", schema=closed_leaf)
            )
        )
    )
    assert already["output_config"]["format"]["schema"] == closed_leaf
    assert untouched == []


def test_system_notes_reasoning_drops_and_signatures() -> None:
    msgs = [
        Message(role="user", parts=[TextPart(text="hi")]),
        Message(
            role="assistant",
            parts=[
                ReasoningPart(origin_provider="vllm", origin_model="local/x", text="t"),
                ReasoningPart(
                    origin_provider="anthropic",
                    origin_model="m",
                    text="u",
                    opaque={"signature": "real"},
                ),
                TextPart(text="ok"),
            ],
        ),
        Message(role="developer", parts=[TextPart(text="be terse")]),
    ]
    body, transforms = upstream(_req(messages=msgs), OLDER)
    assert body["messages"][-1] == {"role": "user", "content": "[system note] be terse"}
    assert [b["type"] for b in body["messages"][1]["content"]] == ["thinking", "text"]
    assert body["messages"][1]["content"][0]["signature"] == "real"
    assert transforms == ["dropped_reasoning", "system_note"]
    native, _ = upstream(_req(messages=msgs))
    assert native["messages"][-1] == {"role": "system", "content": "be terse"}
    foreign = ReasoningPart(origin_provider="vllm", origin_model="local/x", text="t")
    assert signature_for(foreign).startswith("sy:vllm:local/x:")
    assert origin_of_signature(signature_for(foreign)) == ("vllm", "local/x")
    assert origin_of_signature("anthropic-sig") == ("anthropic", "")
    assert origin_of_signature("sy:broken") == ("anthropic", "")


def test_tool_arguments_are_repaired_or_infeasible() -> None:
    def with_args(args: str) -> CanonicalRequest:
        return _req(
            messages=[
                Message(role="user", parts=[TextPart(text="x")]),
                Message(role="assistant", tool_calls=[ToolCall(id="c", name="f", arguments=args)]),
            ]
        )

    body, transforms = upstream(with_args('{"a": 1,'))
    assert body["messages"][1]["content"][0]["input"] == {"a": 1}
    assert transforms == ["tool_args_repaired"]
    empty, _ = upstream(with_args(""))
    assert empty["messages"][1]["content"][0]["input"] == {}
    with pytest.raises(Infeasible) as info:
        upstream(with_args("[1, 2"))
    assert info.value.reason == "tool_args_unparseable"


def test_breakpoints_are_trimmed_to_four() -> None:
    parts = [TextPart(text=str(i), cache_breakpoint=True) for i in range(5)]
    req = _req(
        messages=[Message(role="user", parts=list(parts))],
        cache_hints={"top_level_cache_control": {"type": "ephemeral"}},
    )
    body, transforms = upstream(req)
    marked = [b for b in body["messages"][0]["content"] if "cache_control" in b]
    assert len(marked) == 3
    assert "cache_breakpoints_trimmed" in transforms
    plan_body, _ = upstream(_req(), top_level_cache={"type": "ephemeral", "ttl": "1h"})
    assert plan_body["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_normalize_body_edge_cases() -> None:
    body = {
        "model": "m",
        "max_tokens": 1,
        "stream": False,
        "tools": [],
        "system": [],
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t",
                        "is_error": False,
                        "content": [{"type": "text", "text": "x"}],
                    }
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "u", "content": ""}],
            },
        ],
        "tool_choice": {"type": "auto", "disable_parallel_tool_use": False},
    }
    out = normalize_body(body)
    assert "stream" not in out
    assert "system" not in out
    assert out["messages"][0]["content"] == [
        {"type": "tool_result", "tool_use_id": "t", "content": "x"}
    ]
    assert out["messages"][1]["content"] == [{"type": "tool_result", "tool_use_id": "u"}]
    assert out["tool_choice"] == {"type": "auto"}


def test_valid_json_that_is_not_an_object_is_refused() -> None:
    """Regression test, since a JSON array used to pass through and Anthropic refuses any input that is not an object."""
    req = _req(
        messages=[
            Message(role="user", parts=[TextPart(text="x")]),
            Message(role="assistant", tool_calls=[ToolCall(id="c", name="f", arguments="[1, 2]")]),
        ]
    )
    with pytest.raises(Infeasible) as info:
        upstream(req)
    assert info.value.reason == "tool_args_unparseable"


def test_a_seed_the_messages_api_cannot_take_is_recorded() -> None:
    # Regression: the Messages API has no seed, and the translation dropped one without
    # naming the loss, unlike every other parameter it cannot send.
    body, transforms = upstream(_req(params=GenerationParams(seed=7)))
    assert "seed" not in body
    assert transforms == ["dropped_seed"]
    assert upstream(_req())[1] == []
