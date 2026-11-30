"""Edge cases of the OpenAI translator, kept apart so the main tests stay readable."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest

from switchyard.core.errors import InvalidRequestError
from switchyard.core.types import (
    CanonicalRequest,
    GenerationParams,
    ImagePart,
    Message,
    ResponseFormat,
    StreamStart,
    TextPart,
    ToolChoice,
    ToolSpec,
)
from switchyard.providers.translate.openai_chat import (
    normalize_body,
    parse_request,
    render_request,
    render_response_format,
    render_tool_choice,
    render_tools,
)
from switchyard.providers.translate.openai_response import (
    OpenAIStreamEncoder,
    _parse_logprobs,
    parse_response,
)

T0 = datetime(2026, 1, 1, tzinfo=UTC)


def parse(body: dict[str, Any]) -> CanonicalRequest:
    return parse_request(body, request_id="r", received_at=T0)


@pytest.mark.parametrize(
    "body",
    [
        {"model": "m", "messages": [], "response_format": "json"},
        {"model": "m", "messages": [{"role": "system", "content": [{"type": "image_url"}]}]},
        {
            "model": "m",
            "messages": [
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": 3}}]}
            ],
        },
        {
            "model": "m",
            "messages": [
                {
                    "role": "assistant",
                    "tool_calls": [{"id": "c", "type": "custom", "function": {"name": "f"}}],
                }
            ],
        },
        {
            "model": "m",
            "messages": [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "c", "type": "function", "function": {"name": "f", "arguments": {}}}
                    ],
                }
            ],
        },
    ],
)
def test_malformed_shapes_are_400(body: dict[str, Any]) -> None:
    with pytest.raises(InvalidRequestError):
        parse(body)


def test_plain_image_urls_and_string_tool_choices() -> None:
    req = parse(
        {
            "model": "m",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "https://img.test/a.png"}}
                    ],
                }
            ],
            "tool_choice": "required",
            "response_format": {"type": "json_object"},
        }
    )
    image = req.messages[0].parts[0]
    assert isinstance(image, ImagePart)
    assert image.source == "url"
    assert req.params.tool_choice == ToolChoice(mode="required")
    assert req.params.response_format == ResponseFormat(type="json_object")
    body, _ = render_request(req, model="m")
    assert body["messages"][0]["content"] == [
        {"type": "image_url", "image_url": {"url": "https://img.test/a.png"}}
    ]
    assert body["tool_choice"] == "required"
    assert body["response_format"] == {"type": "json_object"}
    assert parse(
        {"model": "m", "messages": [], "response_format": {"type": "text"}}
    ).params.response_format == ResponseFormat(type="text")


def test_rendering_defaults_and_optional_fields() -> None:
    assert render_tools([ToolSpec(name="f", parameters={"type": "object"})]) == [
        {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}
    ]
    assert render_tool_choice(ToolChoice(mode="none")) == "none"
    assert render_response_format(ResponseFormat(type="json_schema")) == {
        "type": "json_schema",
        "json_schema": {"name": "response"},
    }
    full = render_response_format(
        ResponseFormat(
            type="json_schema", name="n", schema={"type": "object"}, strict=False, description="d"
        )
    )
    assert full["json_schema"] == {
        "name": "n",
        "description": "d",
        "schema": {"type": "object"},
        "strict": False,
    }
    req = CanonicalRequest(
        request_id="r",
        received_at=T0,
        app="a",
        key_id="k",
        inbound="openai_chat",
        requested_model="m",
        messages=[Message(role="tool", parts=[TextPart(text="stray")])],
        params=GenerationParams(logprobs_requested=True, n=2),
        stream=True,
    )
    body, _ = render_request(req, model="m", include_controls=True)
    assert body["logprobs"] is True
    assert "top_logprobs" not in body
    assert body["n"] == 2
    assert "stream_options" not in body
    assert "switchyard" not in body
    assert body["messages"] == []


def test_normalize_body_drops_meaningless_defaults() -> None:
    body = {
        "model": "m",
        "messages": [],
        "stream": False,
        "n": 1,
        "logprobs": False,
        "top_logprobs": 2,
        "tools": [],
        "metadata": {},
        "switchyard": {},
    }
    assert normalize_body(body) == {"model": "m", "messages": []}
    kept = {
        "model": "m",
        "messages": [],
        "tools": [
            {"type": "function", "function": {"name": "f", "description": "d", "strict": True}}
        ],
    }
    assert normalize_body(kept) == kept


def test_response_edge_cases() -> None:
    assert _parse_logprobs({"content": None}) is None
    assert _parse_logprobs("x") is None
    resp = parse_response(
        {
            "choices": [{"message": {"content": ""}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 0},
        },
        backend_id="b",
        catalog_model="m",
        origin_provider="p",
    )
    assert resp.message.parts == []
    enc = OpenAIStreamEncoder(response_id="r", model="m", created=1, include_usage=False)
    first = enc.encode(StreamStart(id="s", model="m"))
    assert len(first) == 1
    assert enc.encode(StreamStart(id="s", model="m")) == []
