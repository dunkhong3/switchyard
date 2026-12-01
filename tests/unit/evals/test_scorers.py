from __future__ import annotations

from typing import Any

import pytest

from switchyard.evals.scorers import Answer, acceptable, score
from switchyard.evals.scorers import code as code_scorer
from switchyard.evals.scorers.basic import boxed, math_text
from switchyard.evals.suites import Item, Suite


def suite(scorer: dict[str, Any], rule: str = "score == 1") -> Suite:
    return Suite(
        name="t", source={"synthetic": "x"}, license="test", scorer=scorer, acceptable=rule
    )


def run(text: str, gold: Any, scorer: dict[str, Any], **item: Any) -> dict[str, Any]:
    return score(
        Answer(text=text, tool_calls=item.pop("calls", [])),
        Item(id="i", messages=[], gold=gold, **item),
        suite(scorer),
    )


def test_exact_and_numeric() -> None:
    assert run("  Positive. ", "positive", {"type": "exact"})["score"] == 1
    assert run("negative", "positive", {"type": "exact"})["score"] == 0
    numeric = {"type": "numeric", "extract": r"Answer:\s*(-?[\d,.]+)"}
    assert run("so 3 x 4\nAnswer: 1,234", "1234", numeric)["score"] == 1
    assert run("I think 12 then 72", "72", numeric)["score"] == 1
    assert run("Answer: 71", "72", numeric)["score"] == 0
    assert run("no idea", "72", numeric)["score"] == 0


def test_math_equivalence_uses_sympy_only_on_safe_text() -> None:
    m = {"type": "math_equiv"}
    assert run("so the answer is \\boxed{\\frac{1}{2}}", "0.5", m)["score"] == 1
    assert run("\\boxed{2\\sqrt{2}}", "\\sqrt{8}", m)["score"] == 1
    assert run("\\boxed{x^2 + 2x + 1}", "(x+1)^2", m)["score"] == 1
    assert run("\\boxed{3}", "4", m)["score"] == 0
    assert run("\\boxed{__import__('os')}", "1", m)["score"] == 0
    assert boxed("a \\boxed{b{c}} d") == "b{c}"
    assert boxed("no box") is None
    assert math_text("Answer: 42.") == "42"


def test_multiple_choice_letters() -> None:
    m = {"type": "mcq"}
    assert run("Thinking... Answer: (C)", "C", m)["score"] == 1
    assert run("B. because", "B", m)["score"] == 1
    assert run("The answer is D", "C", m)["score"] == 0
    assert run("nothing", "C", m)["score"] == 0


def test_schema_fields_reports_validity_and_f1() -> None:
    schema = {
        "type": "object",
        "properties": {"a": {"type": "string"}, "b": {"type": "number"}},
        "required": ["a", "b"],
    }
    spec = {"type": "schema_fields", "schema": schema}
    gold = {"a": "Paris", "b": 2}
    assert run('{"a": "paris", "b": 2.0}', gold, spec) == {"valid": True, "f1": 1.0, "score": 1}
    half = run('{"a": "Lyon", "b": 2}', gold, spec)
    assert half["valid"] is True
    assert half["f1"] == pytest.approx(0.5)
    assert run('{"a": "Paris"}', gold, spec)["valid"] is False
    assert run("not json", gold, spec) == {"valid": False, "f1": 0.0, "score": 0}
    assert run('```json\n{"a": "Paris", "b": 2}\n```', gold, spec)["score"] == 1


def test_ast_match_with_exact_and_possible_values() -> None:
    m = {"type": "ast_match"}
    gold = [{"name": "get_weather", "arguments": {"city": "Paris"}}]
    assert (
        run("", gold, m, calls=[{"name": "get_weather", "arguments": '{"city": "paris"}'}])["score"]
        == 1
    )
    assert (
        run("", gold, m, calls=[{"name": "get_time", "arguments": '{"city": "Paris"}'}])["score"]
        == 0
    )
    assert run("", gold, m, calls=[])["score"] == 0
    bfcl = [{"name": "area", "arguments": {"base": [10], "height": [5], "unit": ["units", ""]}}]
    assert (
        run(
            "",
            bfcl,
            m,
            calls=[{"name": "area", "arguments": '{"base": 10, "height": 5}'}],
            meta={"possible": True},
        )["score"]
        == 1
    )
    assert (
        run(
            "",
            bfcl,
            m,
            calls=[{"name": "area", "arguments": '{"base": 10}'}],
            meta={"possible": True},
        )["score"]
        == 0
    )
    extra = [{"name": "area", "arguments": '{"base": 10, "height": 5, "colour": "red"}'}]
    assert run("", bfcl, m, calls=extra, meta={"possible": True})["score"] == 0


def test_ifeval_checks_strict_and_loose() -> None:
    meta = {
        "instructions": [
            "punctuation:no_comma",
            "length_constraints:number_words",
            "language:response_language",
        ],
        "kwargs": [{}, {"relation": "less than", "num_words": 5}, {"language": "fr"}],
    }
    out = run("hello there friend", None, {"type": "ifeval"}, meta=meta)
    assert out["all_passed"] is True
    assert out["unsupported"] == 1
    failed = run("hello, there friend", None, {"type": "ifeval"}, meta=meta)
    assert failed["share_passed"] == pytest.approx(0.5)
    loose = {"instructions": ["change_case:english_lowercase"], "kwargs": [{}]}
    out = run("Sure!\nall lower case here", None, {"type": "ifeval"}, meta=loose)
    assert (out["all_passed"], out["loose_all_passed"]) == (False, True)


def test_acceptability_rules_cannot_run_code() -> None:
    assert acceptable("valid and f1 >= 0.95", {"valid": True, "f1": 0.97})
    assert not acceptable("valid and f1 >= 0.95", {"valid": True, "f1": 0.9})
    assert acceptable("judge in ('win', 'tie')", {"judge": "tie"})
    assert acceptable("not skipped", {"skipped": False})
    for rule in ("__import__('os')", "score.real == 1", "[x for x in y]", "missing == 1"):
        with pytest.raises(ValueError):
            acceptable(rule, {"score": 1})


def test_code_tests_are_skipped_without_docker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(code_scorer.shutil, "which", lambda name: None)
    out = run(
        "```python\ndef f():\n    return 1\n```",
        None,
        {"type": "code_tests"},
        meta={"test": "assert f() == 1"},
    )
    assert out == {"skipped": "Docker is not installed", "score": 0, "passed": False}
    assert code_scorer.extract_code("text\n```py\nx = 1\n```\nmore") == "x = 1\n"
    command = code_scorer.sandbox_command()
    for flag in ("--network", "none", "--read-only", "--cap-drop", "ALL", "65534:65534"):
        assert flag in command


@pytest.mark.docker
def test_the_sandbox_runs_code_without_network() -> None:
    assert code_scorer.docker_missing() is None
    ok, _ = code_scorer.run_in_sandbox("assert sum(range(4)) == 6\n")
    assert ok
    blocked, _ = code_scorer.run_in_sandbox(
        "import urllib.request\nurllib.request.urlopen('http://example.com', timeout=3)\n"
    )
    assert not blocked
