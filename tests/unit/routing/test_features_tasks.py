from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from support.requests import request, user
from switchyard.core.toolargs import read_tool_arguments
from switchyard.core.types import (
    Message,
    RoutingControls,
    TextPart,
    ToolCall,
    ToolResultPart,
    ToolSpec,
)
from switchyard.routing.embed import HashEmbedder
from switchyard.routing.features import extract, lexical, prompt_family, routing_text
from switchyard.routing.tasks import (
    TAXONOMY,
    TaskClassifier,
    TaskModel,
    load_classifier,
    read_seed,
    rule_task,
    train,
)

ROOT = Path(__file__).resolve().parents[3]
SEED = ROOT / "datasets" / "tasks" / "seed.jsonl"


def test_prompt_families_ignore_digits_and_can_be_named() -> None:
    a = request(system="You are agent 7. Today is 2026-11-30.")
    b = request(system="You are agent 9. Today is 2025-01-01.")
    c = request(system="You are a different agent.")
    assert prompt_family(a) == prompt_family(b) != prompt_family(c)
    assert len(prompt_family(a)) == 12
    for controls in (
        RoutingControls(role="triage"),
        RoutingControls(tags={"family": "triage"}),
        # The tag named the role before the control did, which now goes first.
        RoutingControls(role="triage", tags={"family": "other"}),
    ):
        assert prompt_family(a.model_copy(update={"controls": controls})) == "triage"
    unnamed = RoutingControls(role="", tags={"family": ""})
    assert prompt_family(a.model_copy(update={"controls": unnamed})) == prompt_family(a)
    with_tools = request(
        system="You are agent 7. Today is 2026-11-30.", tools=[ToolSpec(name="search")]
    )
    assert prompt_family(with_tools) != prompt_family(a)


def test_routing_text_uses_the_last_tool_step_on_a_follow_up() -> None:
    req = request(
        user("weather please"),
        Message(role="assistant", tool_calls=[ToolCall(id="c1", name="weather", arguments="{}")]),
        Message(
            role="tool",
            parts=[ToolResultPart(tool_call_id="c1", content=[TextPart(text="sunny " * 200)])],
        ),
        system="You help with weather.",
    )
    text = routing_text(req)
    assert text.startswith("You help with weather.\n\nweather\nsunny")
    assert len(text) < 600
    feats = extract(req, input_tokens={}, sensitivity="internal")
    assert feats.turn_kind == "tool_followup"
    assert feats.n_tool_results == 1
    assert feats.last_role == "tool"


def test_lexical_features() -> None:
    digits, fences, maths, questions, length = lexical("x = 1 + 2?\n```py\n```")
    assert digits > 0
    assert fences == 2.0
    assert maths > 0
    assert questions == 1.0
    assert length == pytest.approx(np.log1p(20))
    assert lexical("")[4] == 0.0


def test_features_trace_leaves_out_text_and_embedding() -> None:
    feats = extract(request(user("hello")), input_tokens={"b": 2, "a": 1}, sensitivity="private")
    trace = feats.to_trace()
    assert "routing_text" not in trace
    assert "emb" not in trace
    assert list(trace["input_tokens"]) == ["a", "b"]
    assert trace["sensitivity"] == "private"


@pytest.mark.parametrize(
    ("text", "task"),
    [
        ("Please summarize this article for me", "summarize"),
        ("Write a python function that adds two numbers", "code"),
        ("Grade this answer against the reference answer", "judge"),
        ("Extract the dates from this contract", "extract"),
        ("Classify the sentiment of this review", "classify"),
        ("Rewrite this paragraph more politely", "rewrite"),
        ("Solve for x step by step", "reason"),
        ("Make a plan for my week", "plan"),
        ("hello!", "chat"),
        ("What is the tallest mountain?", "qa"),
    ],
)
def test_rules_name_clear_tasks(text: str, task: str) -> None:
    found = rule_task(text)
    assert found is not None
    assert found[0] == task


def test_hints_win_tool_steps_are_known_and_the_rest_is_other() -> None:
    clf = TaskClassifier()
    feats = extract(request(user("zxqv blorp")), input_tokens={}, sensitivity="internal")
    assert clf.classify(feats, "code") == ("code", 1.0, "hint")
    assert clf.classify(feats) == ("other", 0.0, "none")
    assert clf.version.endswith("/rules")


def test_the_seed_set_trains_a_model_that_reads_its_own_examples(tmp_path: Path) -> None:
    texts, tasks = read_seed(SEED)
    assert len(texts) == 88
    assert set(tasks) == set(TAXONOMY) - {"other"}
    embedder = HashEmbedder()
    model = train(texts, tasks, embedder, version="t1")
    rows = embedder.embed(texts)
    correct = sum(model.predict(row)[0] == task for row, task in zip(rows, tasks, strict=True))
    assert correct / len(tasks) > 0.9
    model.save(tmp_path / "tasks" / "v1")
    loaded = load_classifier(tmp_path, "tasks@v1", embedder.name)
    assert loaded.model is not None
    assert loaded.model.classes == model.classes
    np.testing.assert_allclose(loaded.model.weights, model.weights)
    assert load_classifier(tmp_path, "tasks@v1", "fastembed:other").model is None
    assert load_classifier(tmp_path, "tasks@v2", embedder.name).model is None
    feats = extract(request(user("zxqv blorp")), input_tokens={}, sensitivity="internal")
    unsure = TaskClassifier(model).classify(
        type(feats)(**{**feats.__dict__, "emb": embedder.embed(["zxqv blorp"])[0]})
    )
    assert unsure[2] in ("model", "none")
    with pytest.raises(ValueError, match="unknown tasks"):
        train(["x"], ["poetry"], embedder, version="bad")


def test_task_model_probabilities_sum_to_one() -> None:
    model = TaskModel(
        classes=("a", "b"),
        weights=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        bias=np.zeros(2, dtype=np.float32),
        embedder="hash@2",
        version="t",
    )
    probs = model.probabilities(np.array([3.0, 0.0], dtype=np.float32))
    assert probs.sum() == pytest.approx(1.0)
    assert model.predict(np.array([3.0, 0.0], dtype=np.float32))[0] == "a"


def test_tool_arguments_are_read_into_objects_or_refused() -> None:
    assert read_tool_arguments("") == ({}, False)
    assert read_tool_arguments('{"a": 1}') == ({"a": 1}, False)
    assert read_tool_arguments('{"a": 1') == ({"a": 1}, True)
    assert read_tool_arguments("[1, 2]") == (None, False)
    assert read_tool_arguments("[1, 2") == (None, False)
