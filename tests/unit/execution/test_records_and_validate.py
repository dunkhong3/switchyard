from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from switchyard.core.config_load import parse_config
from switchyard.core.types import (
    CanonicalRequest,
    Finish,
    Message,
    ReasoningDelta,
    RoutingControls,
    StreamStart,
    TextDelta,
    TextPart,
    ToolCallDelta,
    Usage,
    UsageEvent,
)
from switchyard.cost.catalog import load_catalog
from switchyard.execution.accumulate import StreamAccumulator
from switchyard.execution.records import (
    AttemptRecord,
    attempt_row,
    decompress,
    payload_row,
    request_row,
)
from switchyard.execution.validate import is_loopback, validate

ROOT = Path(__file__).resolve().parents[3]
CATALOG = load_catalog(ROOT / "catalog/models.yaml")


def req() -> CanonicalRequest:
    return CanonicalRequest(
        request_id="r",
        received_at=datetime(2026, 1, 1, tzinfo=UTC),
        app="a",
        key_id="k",
        inbound="openai_chat",
        requested_model="fake/small",
        messages=[Message(role="user", parts=[TextPart(text="key sk-ant-" + "w" * 20)])],
        controls=RoutingControls(tags={"family": "f"}),
    )


def test_rows_have_one_shape_and_store_content_by_setting() -> None:
    usage = Usage(input_tokens=5, output_tokens=2)
    row = request_row(
        req(),
        sensitivity="internal",
        catalog_version="v",
        config_hash="h",
        final_model="fake/small",
        status="ok",
        http_status=200,
        usage=usage,
        ttft_ms=1.4,
        total_ms=2.6,
        overhead_us=12.3,
        extra={"x": 1},
    )
    assert row["ttft_ms"] == 1
    assert row["tags_json"] == '{"family": "f"}'
    assert row["x"] == 1
    a = attempt_row(
        "r",
        AttemptRecord(n=1, backend_id="b", model="m", started_at="t", usage=usage, extra={"y": 2}),
    )
    assert a["input_tokens"] == 5
    assert a["y"] == 2
    assert (
        attempt_row("r", AttemptRecord(n=2, backend_id="b", model="m", started_at="t"))[
            "input_tokens"
        ]
        is None
    )
    assert payload_row(req(), None, store_content="none") is None
    full = payload_row(req(), None, store_content="full")
    assert full is not None
    assert "w" * 20 in decompress(full["request_zst"])["messages"][0]["parts"][0]["text"]
    redacted = payload_row(req(), None, store_content="redacted")
    assert redacted is not None
    assert redacted["redacted"] == 1
    assert "w" * 20 not in decompress(redacted["request_zst"])["messages"][0]["parts"][0]["text"]


def test_accumulator_rebuilds_a_response() -> None:
    acc = StreamAccumulator(model="m", backend_id="b")
    for t, ev in enumerate(
        [
            StreamStart(id="s", model="m", provider_request_id="p"),
            ReasoningDelta(text="think"),
            ReasoningDelta(signature="sig"),
            TextDelta(text="he"),
            TextDelta(text="llo"),
            ToolCallDelta(index=0, id="c", name="f", arguments="{"),
            ToolCallDelta(index=0, arguments="}"),
            Finish(finish_reason="tool_calls"),
            UsageEvent(usage=Usage(input_tokens=3, output_tokens=4)),
        ]
    ):
        acc.add(ev, now=10.0 + t)
    resp = acc.response(prompt_estimate=1, started_at=10.0, ended_at=20.0)
    assert resp.message.text() == "hello"
    assert resp.message.tool_calls[0].arguments == "{}"
    assert resp.usage.output_tokens == 4
    assert resp.timings.ttft_ms == 1000.0
    assert resp.provider_request_id == "p"
    bare = StreamAccumulator(model="m", backend_id="b")
    bare.add(TextDelta(text="x" * 40), now=1.0)
    out = bare.response(prompt_estimate=7, started_at=0.0, ended_at=2.0, finish="cancelled")
    assert out.usage.estimated
    assert out.usage.input_tokens == 7
    assert out.finish_reason == "cancelled"


def test_validate_reports_errors_and_warnings() -> None:
    cfg = parse_config(
        {
            "server": {"host": "0.0.0.0"},
            "auth": {"mode": "none"},
            "providers": [
                {"id": "p", "kind": "fake", "simulate_paid": True},
                {"id": "p", "kind": "fake"},
            ],
            "models": [
                {"id": "fake/small", "provider": "p"},
                {"id": "fake/small", "provider": "p"},
                {"id": "fake/large", "provider": "zz"},
                {"id": "nope/x", "provider": "p"},
                {"id": "anthropic/x", "provider": "p", "enabled": False},
            ],
            "apps": {
                "default": {
                    "budgets": ["missing"],
                    "policy": "p1",
                    "aliases": {"a": {"target": "unknown/x"}},
                }
            },
            "policies": {
                "p2": {"type": "cascade", "steps": [{"model": "fake/zz"}], "model": "fake/yy"}
            },
        },
        env={},
    )
    report = validate(cfg, CATALOG)
    text = "\n".join(report.errors)
    for fragment in (
        "share an id",
        "allow_remote",
        "auth.mode none",
        "TLS",
        "listed twice",
        "unknown provider",
        "no catalog entry",
        "budget missing",
        "policy p1",
        "aliases.a",
        "step model",
        "model fake/yy",
    ):
        assert fragment in text, fragment
    assert report.warnings == ["models: anthropic/x is disabled, so it is never a candidate"]
    assert not report.ok
    assert is_loopback("127.0.0.1")
    assert is_loopback("localhost")
    assert not is_loopback("example.test")


def test_validate_flags_an_unpriced_paid_model(tmp_path: Path) -> None:
    catalog_text = (
        (ROOT / "catalog/models.yaml")
        .read_text()
        .replace(
            "price: {input_per_mtok: 3.0, output_per_mtok: 15.0}",
            "price: {input_per_mtok: null, output_per_mtok: null}",
        )
    )
    path = tmp_path / "c.yaml"
    path.write_text(catalog_text)
    cfg = parse_config(
        {
            "providers": [{"id": "api", "kind": "openai_compat", "base_url": "http://x"}],
            "models": [{"id": "fake/large", "provider": "api"}],
        },
        env={},
    )
    report = validate(cfg, load_catalog(path))
    assert report.errors == [
        "models: fake/large is an enabled paid model without a price in the catalog"
    ]


def test_validate_warns_when_openai_tools_go_through_chat_completions() -> None:
    # OpenAI's GPT-6 models refuse function tools over Chat Completions, so a config that
    # still sends them through the 'openai' profile works for every request but those.
    catalog = load_catalog(ROOT / "catalog/models.yaml")
    provider = {"id": "openai", "base_url": "https://api.openai.com/v1", "api_key": "k"}
    models = [{"id": "openai/gpt-6-luna", "provider": "openai", "upstream": "gpt-6-luna"}]
    chat = parse_config(
        {
            "providers": [{**provider, "kind": "openai_compat", "profile": "openai"}],
            "models": models,
        },
        env={},
    )
    assert validate(chat, catalog).warnings == [
        "models: openai/gpt-6-luna goes through Chat Completions, which refuses its tools, "
        "so provider openai should be kind openai_responses"
    ]
    responses = parse_config(
        {
            "providers": [{**provider, "kind": "openai_responses", "profile": "openai"}],
            "models": models,
        },
        env={},
    )
    assert validate(responses, catalog).warnings == []


def test_validate_checks_routing_policies_and_aliases() -> None:
    cfg = parse_config(
        {
            "providers": [{"id": "fake", "kind": "fake"}],
            "models": [{"id": "fake/small", "provider": "fake"}],
            "apps": {
                "default": {"policy": "economy", "aliases": {"gpt": {"target": "switchyard/nope"}}},
                "ops": {"policy": "missing"},
            },
            "policies": {
                "routed": {
                    "type": "rules",
                    "rules": [
                        {"when": {"colour": "blue"}, "model": "fake/small"},
                        {"when": {"task": "code"}, "policy": "ghost"},
                    ],
                    "default": "economy",
                },
                "pinned": {"type": "fixed", "model": "fake/small", "fallbacks": ["fake/gone"]},
                "explorer": {"type": "bandit", "base": "absent"},
            },
        },
        env={},
    )
    errors = validate(cfg, load_catalog(ROOT / "catalog/models.yaml")).errors
    assert "apps.default.aliases.gpt: target switchyard/nope is unknown" in errors
    assert "apps.ops: policy missing does not exist" in errors
    assert "policies.routed.rules[0]: unknown keys ['colour']" in errors
    assert "policies.routed: rule target ghost is neither a policy nor a model" in errors
    assert "policies.pinned: fallback fake/gone is not configured" in errors
    assert "policies.explorer: base policy absent does not exist" in errors
    # Built-in policies such as economy always exist, so they are never reported.
    assert not any("economy" in e for e in errors)


def test_validate_knows_the_models_that_an_app_names() -> None:
    config = parse_config(
        {
            "providers": [{"id": "fake-local", "kind": "fake"}],
            "models": [{"id": "fake/small", "provider": "fake-local"}],
            "apps": {
                "right": {
                    "reference_model": "fake/small",
                    "escalation": {"finish_check": {"model": "fake/small"}},
                },
                "wrong": {
                    "reference_model": "fake/gone",
                    "escalation": {"finish_check": {"model": "fake/none"}},
                },
            },
        }
    )
    assert validate(config, CATALOG).errors == [
        "apps.wrong.reference_model: model fake/gone is not configured",
        "apps.wrong.escalation.finish_check: model fake/none is not configured",
    ]
