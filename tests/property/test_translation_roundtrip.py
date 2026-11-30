"""Translation round trips are lossless within each format (design sections 6.3 and 20.5).

The strategies build valid conversations, with tool calls answered before
the next turn, and the property compares the normal forms of the original
body and of the body rendered back from the canonical request.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from switchyard.providers.translate import anthropic_messages as anth
from switchyard.providers.translate import openai_chat as oai

EXAMPLES = max(500, settings.default.max_examples)
T0 = datetime(2026, 1, 1, tzinfo=UTC)
Json = dict[str, Any]

words = st.text(
    alphabet=st.characters(codec="utf-8", exclude_categories=("Cs",)), min_size=0, max_size=12
)
nonempty = words.filter(lambda s: s != "")
names = st.from_regex(r"[a-z][a-z_]{0,8}", fullmatch=True)
ids = st.from_regex(r"[a-z0-9]{1,6}", fullmatch=True)
scalars = st.one_of(st.integers(-5, 5), st.booleans(), words, st.none())
json_obj = st.dictionaries(names, st.one_of(scalars, st.lists(scalars, max_size=3)), max_size=3)
schemas = st.sampled_from(
    [
        {"type": "object"},
        {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]},
    ]
)


def cache_control() -> st.SearchStrategy[Json]:
    return st.sampled_from([{"type": "ephemeral"}, {"type": "ephemeral", "ttl": "1h"}])


@st.composite
def openai_text_part(draw: st.DrawFn) -> Json:
    part: Json = {"type": "text", "text": draw(words)}
    if draw(st.booleans()):
        part["cache_control"] = draw(cache_control())
    return part


@st.composite
def openai_image_part(draw: st.DrawFn) -> Json:
    url = draw(
        st.sampled_from(
            ["https://img.test/a.png", "data:image/png;base64,QUJD", "data:image/jpeg;base64,eHl6"]
        )
    )
    image: Json = {"url": url}
    if draw(st.booleans()):
        image["detail"] = draw(st.sampled_from(["low", "high", "auto"]))
    return {"type": "image_url", "image_url": image}


@st.composite
def openai_messages(draw: st.DrawFn) -> list[Json]:
    messages: list[Json] = []
    for _ in range(draw(st.integers(0, 2))):
        role = draw(st.sampled_from(["system", "developer"]))
        content: Any = draw(st.one_of(words, st.lists(openai_text_part(), min_size=1, max_size=2)))
        messages.append({"role": role, "content": content})
    for turn in range(draw(st.integers(1, 3))):
        content = draw(
            st.one_of(
                words,
                st.lists(
                    st.one_of(openai_text_part(), openai_image_part()), min_size=1, max_size=3
                ),
            )
        )
        user: Json = {"role": "user", "content": content}
        if draw(st.booleans()):
            user["name"] = draw(names)
        messages.append(user)
        if draw(st.booleans()):
            calls = [
                {
                    "id": f"c{turn}_{i}_{draw(ids)}",
                    "type": "function",
                    "function": {
                        "name": draw(names),
                        "arguments": draw(st.sampled_from(["{}", '{"a": 1}', "{bad"])),
                    },
                }
                for i in range(draw(st.integers(1, 2)))
            ]
            assistant: Json = {
                "role": "assistant",
                "content": draw(st.one_of(st.none(), nonempty)),
                "tool_calls": calls,
            }
            messages.append(assistant)
            for call in calls:
                messages.append(
                    {"role": "tool", "tool_call_id": call["id"], "content": draw(words)}
                )
        else:
            messages.append({"role": "assistant", "content": draw(nonempty)})
        if draw(st.booleans()):
            messages.append(
                {"role": draw(st.sampled_from(["system", "developer"])), "content": draw(nonempty)}
            )
    return messages


@st.composite
def openai_bodies(draw: st.DrawFn) -> Json:
    body: Json = {
        "model": draw(st.sampled_from(["fake/small", "switchyard/auto", "anthropic/claude-x"])),
        "messages": draw(openai_messages()),
    }
    if draw(st.booleans()):
        body[draw(st.sampled_from(["max_tokens", "max_completion_tokens"]))] = draw(
            st.integers(1, 4096)
        )
    optional = {
        "temperature": st.floats(0, 2, allow_nan=False),
        "top_p": st.floats(0, 1, allow_nan=False),
        "seed": st.integers(0, 2**31),
        "stop": st.one_of(nonempty, st.lists(nonempty, min_size=1, max_size=3)),
        "reasoning_effort": st.sampled_from(
            ["none", "minimal", "low", "medium", "high", "xhigh", "max"]
        ),
        "user": nonempty,
        "metadata": st.dictionaries(names, words, min_size=1, max_size=2),
        "prompt_cache_key": nonempty,
        "parallel_tool_calls": st.booleans(),
        "response_format": st.one_of(
            st.just({"type": "text"}),
            st.just({"type": "json_object"}),
            st.builds(
                lambda s, n, strict: {
                    "type": "json_schema",
                    "json_schema": {
                        "name": n,
                        "schema": s,
                        **({"strict": strict} if strict is not None else {}),
                    },
                },
                schemas,
                names,
                st.none() | st.booleans(),
            ),
        ),
        "switchyard": st.fixed_dictionaries(
            {"task": st.sampled_from(["extract", "chat"])},
            optional={
                "tags": st.dictionaries(names, names, min_size=1, max_size=2),
                "session_id": nonempty,
            },
        ),
    }
    for key, strategy in optional.items():
        if draw(st.booleans()):
            body[key] = draw(strategy)
    if draw(st.booleans()):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": n,
                    "description": draw(words),
                    "parameters": draw(schemas),
                    "strict": draw(st.booleans()),
                },
            }
            for n in draw(st.lists(names, min_size=1, max_size=3, unique=True))
        ]
        body["tools"] = tools
        body["tool_choice"] = draw(
            st.one_of(
                st.sampled_from(["auto", "none", "required"]),
                st.just({"type": "function", "function": {"name": tools[0]["function"]["name"]}}),
            )
        )
    if draw(st.booleans()):
        body["logprobs"] = True
        if draw(st.booleans()):
            body["top_logprobs"] = draw(st.integers(0, 5))
    if draw(st.booleans()):
        body["stream"] = True
        if draw(st.booleans()):
            body["stream_options"] = {"include_usage": True}
    return body


@settings(max_examples=EXAMPLES)
@given(openai_bodies())
def test_openai_round_trip_is_lossless(body: Json) -> None:
    req = oai.parse_request(body, request_id="r", received_at=T0)
    rendered, transforms = oai.render_request(
        req, model=req.requested_model, include_controls=True, metadata=req.metadata
    )
    assert transforms == []
    assert oai.normalize_body(rendered) == oai.normalize_body(body)


@st.composite
def anthropic_text(draw: st.DrawFn, cached: bool = True) -> Json:
    block: Json = {"type": "text", "text": draw(words)}
    if cached and draw(st.booleans()):
        block["cache_control"] = draw(cache_control())
    return block


def anthropic_image() -> st.SearchStrategy[Json]:
    return st.sampled_from(
        [
            {"type": "image", "source": {"type": "url", "url": "https://img.test/a.png"}},
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"},
            },
        ]
    )


@st.composite
def anthropic_messages(draw: st.DrawFn) -> list[Json]:
    messages: list[Json] = []
    pending: list[str] = []
    for turn in range(draw(st.integers(1, 3))):
        results: list[Json] = []
        for call_id in pending:
            result: Json = {"type": "tool_result", "tool_use_id": call_id}
            content = draw(
                st.one_of(
                    words,
                    st.lists(
                        st.one_of(anthropic_text(), anthropic_image()), min_size=1, max_size=2
                    ),
                )
            )
            if content != "":
                result["content"] = content
            if draw(st.booleans()):
                result["is_error"] = True
            if draw(st.booleans()):
                result["cache_control"] = {"type": "ephemeral"}
            results.append(result)
        pending = []
        rest = draw(
            st.lists(
                st.one_of(anthropic_text(), anthropic_image()),
                min_size=0 if results else 1,
                max_size=2,
            )
        )
        if not results and draw(st.booleans()):
            messages.append({"role": "user", "content": draw(words)})
        else:
            messages.append({"role": "user", "content": [*results, *rest]})
        if draw(st.booleans()) and turn > 0:
            messages.append({"role": "system", "content": draw(nonempty)})
        blocks: list[Json] = []
        if draw(st.booleans()):
            blocks.append(
                {
                    "type": "thinking",
                    "thinking": draw(words),
                    "signature": draw(st.from_regex(r"sig[a-z0-9]{1,8}", fullmatch=True)),
                }
            )
        if draw(st.booleans()):
            blocks.append({"type": "redacted_thinking", "data": draw(ids)})
        blocks.extend(draw(st.lists(anthropic_text(), min_size=0, max_size=2)))
        if draw(st.booleans()):
            for i in range(draw(st.integers(1, 2))):
                call_id = f"toolu_{turn}_{i}_{draw(ids)}"
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call_id,
                        "name": draw(names),
                        "input": draw(json_obj),
                    }
                )
                pending.append(call_id)
        if not blocks:
            blocks.append({"type": "text", "text": draw(nonempty)})
        messages.append(
            {
                "role": "assistant",
                "content": blocks[0]["text"]
                if len(blocks) == 1
                and blocks[0]["type"] == "text"
                and "cache_control" not in blocks[0]
                and draw(st.booleans())
                else blocks,
            }
        )
    if pending:
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": c, "content": "done"} for c in pending
                ],
            }
        )
    return messages


@st.composite
def anthropic_bodies(draw: st.DrawFn) -> Json:
    body: Json = {
        "model": draw(st.sampled_from(["fake/large", "switchyard/auto"])),
        "max_tokens": draw(st.integers(1, 8192)),
        "messages": draw(anthropic_messages()),
    }
    if draw(st.booleans()):
        body["system"] = draw(
            st.one_of(nonempty, st.lists(anthropic_text(), min_size=1, max_size=3))
        )
    optional = {
        "stop_sequences": st.lists(nonempty, min_size=1, max_size=3),
        "temperature": st.floats(0, 1, allow_nan=False),
        "top_p": st.floats(0, 1, allow_nan=False),
        "top_k": st.integers(1, 50),
        "stream": st.booleans(),
        "metadata": st.builds(lambda u: {"user_id": u}, nonempty),
        "cache_control": cache_control(),
        "thinking": st.one_of(
            st.builds(lambda b: {"type": "enabled", "budget_tokens": b}, st.integers(1024, 4096)),
            st.just({"type": "adaptive"}),
            st.just({"type": "adaptive", "display": "summarized"}),
            st.just({"type": "disabled"}),
        ),
        "output_config": st.fixed_dictionaries(
            {},
            optional={
                "effort": st.sampled_from(["low", "medium", "high", "max"]),
                "format": st.builds(lambda s: {"type": "json_schema", "schema": s}, schemas),
            },
        ).filter(bool),
        "switchyard": st.fixed_dictionaries({"policy": st.sampled_from(["balanced", "economy"])}),
    }
    for key, strategy in optional.items():
        if draw(st.booleans()):
            body[key] = draw(strategy)
    if draw(st.booleans()):
        tools = []
        for n in draw(st.lists(names, min_size=1, max_size=3, unique=True)):
            tool: Json = {"name": n, "input_schema": draw(schemas)}
            if draw(st.booleans()):
                tool["description"] = draw(nonempty)
            if draw(st.booleans()):
                tool["strict"] = True
            if draw(st.booleans()):
                tool["cache_control"] = {"type": "ephemeral"}
            tools.append(tool)
        body["tools"] = tools
        choice = draw(
            st.sampled_from(
                [
                    {"type": "auto"},
                    {"type": "any"},
                    {"type": "none"},
                    {"type": "tool", "name": tools[0]["name"]},
                ]
            )
        )
        if choice["type"] != "none" and draw(st.booleans()):
            choice["disable_parallel_tool_use"] = draw(st.booleans())
        body["tool_choice"] = choice
    return body


@settings(max_examples=EXAMPLES)
@given(anthropic_bodies())
def test_anthropic_round_trip_is_lossless(body: Json) -> None:
    req = anth.parse_request(body, request_id="r", received_at=T0)
    rendered, transforms = anth.render_request(
        req, model=req.requested_model, options=anth.RenderOptions(include_controls=True)
    )
    assert transforms == []
    assert anth.normalize_body(rendered) == anth.normalize_body(body)
