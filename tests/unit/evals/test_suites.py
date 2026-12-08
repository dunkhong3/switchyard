from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from switchyard.evals.builders import merge_answers, tool_name
from switchyard.evals.judge import grade, pairwise, verdict
from switchyard.evals.suites import (
    Item,
    SampleSpec,
    Skipped,
    build,
    load_suites,
    parse_rows,
    sample,
)

ROOT = Path(__file__).resolve().parents[3]
# Only the committed suites, never the personal ones this machine built from its own traffic.
SUITES = load_suites(ROOT / "datasets" / "suites", personal=ROOT / "tests" / "no-personal-suites")


def test_every_suite_file_loads_with_a_license() -> None:
    assert set(SUITES) == {
        "smoke",
        "extract_synth",
        "gsm8k",
        "math500",
        "mmlu_pro",
        "ifeval",
        "humaneval_plus",
        "mbpp_plus",
        "bfcl",
        "arena_hard",
        "routerbench",
    }
    assert all(s.license for s in SUITES.values())
    for name, suite in SUITES.items():
        if "hf" in suite.source or "hf_file" in suite.source:
            assert len(suite.source["revision"]) == 40, name


def test_smoke_has_sixty_items_over_five_tasks() -> None:
    items = build(SUITES["smoke"])
    assert not isinstance(items, Skipped)
    assert len(items) == 60
    assert Counter(i.task for i in items) == dict.fromkeys(
        ("extract", "classify", "reason", "tool_step", "chat"), 12
    )
    again = build(SUITES["smoke"])
    assert not isinstance(again, Skipped)
    assert [i.model_dump() for i in items] == [i.model_dump() for i in again]
    assert len({i.id for i in items}) == 60


def test_extract_synth_is_generated_with_known_fields() -> None:
    items = build(SUITES["extract_synth"])
    assert not isinstance(items, Skipped)
    assert len(items) == 300
    assert set(items[0].gold) == {"company", "person", "city", "date", "amount_million_usd"}


def test_routerbench_is_skipped_because_pickles_can_run_code() -> None:
    skipped = build(SUITES["routerbench"])
    assert isinstance(skipped, Skipped)
    assert "pickle" in skipped.reason


def test_a_suite_whose_data_cannot_be_fetched_is_skipped() -> None:
    # Unit tests run without sockets, which is what an outage looks like, and the
    # dataset name is one no local cache can hold, so the result never depends on
    # what an earlier run downloaded.
    missing = {"hf": "switchyard-tests/does-not-exist", "split": "test", "revision": "0" * 40}
    skipped = build(SUITES["gsm8k"].model_copy(update={"source": missing}))
    assert isinstance(skipped, Skipped)
    assert skipped.reason.startswith("could not fetch the data")


def test_public_builders_read_their_datasets_fields() -> None:
    gsm = build(
        SUITES["gsm8k"],
        rows=[
            {"question": "2+2", "answer": "so\n#### 1,004"},
            {"question": "bad", "answer": "none"},
        ],
    )
    assert not isinstance(gsm, Skipped)
    assert [(i.id, i.gold) for i in gsm] == [("gsm8k-0000", "1004")]
    assert gsm[0].messages[0]["role"] == "system"
    maths = build(
        SUITES["math500"],
        rows=[
            {
                "problem": "p",
                "answer": "\\frac12",
                "unique_id": "test/algebra/1.json",
                "subject": "Algebra",
            }
        ],
    )
    assert not isinstance(maths, Skipped)
    assert maths[0].id == "test-algebra-1"
    mmlu_rows = [
        {
            "question_id": i,
            "question": f"q{i}",
            "options": ["a", "b", "c"],
            "answer": "B",
            "category": cat,
        }
        for i, cat in enumerate(["law", "law", "law", "math", "math", "math"])
    ]
    mmlu = build(
        SUITES["mmlu_pro"].model_copy(
            update={"sample": SampleSpec(n=4, seed=1, stratify="subject")}
        ),
        rows=mmlu_rows,
    )
    assert not isinstance(mmlu, Skipped)
    assert Counter(i.meta["subject"] for i in mmlu) == {"law": 2, "math": 2}
    assert "A. a\nB. b\nC. c" in mmlu[0].messages[-1]["content"]
    ife = build(
        SUITES["ifeval"],
        rows=[
            {
                "key": 7,
                "prompt": "Write",
                "instruction_id_list": ["punctuation:no_comma"],
                "kwargs": [{}],
            }
        ],
    )
    assert not isinstance(ife, Skipped)
    assert ife[0].meta["instructions"] == ["punctuation:no_comma"]
    he = build(
        SUITES["humaneval_plus"],
        rows=[
            {
                "task_id": "HumanEval/0",
                "prompt": "def f():",
                "test": "def check(c): pass",
                "entry_point": "f",
            }
        ],
    )
    assert not isinstance(he, Skipped)
    assert he[0].id == "HumanEval-0"
    assert he[0].meta["test"].endswith("check(f)\n")
    mbpp = build(
        SUITES["mbpp_plus"],
        rows=[{"task_id": 2, "prompt": "Write f", "test_list": ["assert f() == 1"], "test": ""}],
    )
    assert not isinstance(mbpp, Skipped)
    assert "assert f() == 1" in mbpp[0].meta["test"]
    arena = build(
        SUITES["arena_hard"],
        rows=[{"question_id": "abc", "turns": [{"content": "Explain tides"}], "category": "x"}],
    )
    assert not isinstance(arena, Skipped)
    assert arena[0].meta["question"] == "Explain tides"


def test_bfcl_joins_answers_and_converts_types() -> None:
    rows = [
        {
            "id": "simple_0",
            "question": [[{"role": "user", "content": "Area of a triangle"}]],
            "function": [
                {
                    "name": "math.area",
                    "parameters": {"type": "dict", "properties": {"b": {"type": "float"}}},
                }
            ],
        }
    ]
    answers = [{"id": "simple_0", "ground_truth": [{"math.area": {"b": [10.0]}}]}]
    items = build(SUITES["bfcl"], rows=merge_answers(rows, answers))
    assert not isinstance(items, Skipped)
    tool = items[0].tools[0]["function"]  # type: ignore[index]
    assert tool["name"] == "math_area"
    assert tool["parameters"] == {"type": "object", "properties": {"b": {"type": "number"}}}
    assert items[0].gold == [{"name": "math_area", "arguments": {"b": [10.0]}}]
    assert tool_name("a.b-c d") == "a_b-c_d"


def test_rows_come_from_json_or_json_lines() -> None:
    assert parse_rows('[{"a": 1}]') == [{"a": 1}]
    assert parse_rows('{"a": 1}\n{"a": 2}\n') == [{"a": 1}, {"a": 2}]
    assert parse_rows('{"a": 1}') == [{"a": 1}]


def test_samples_are_seeded() -> None:
    items = [Item(id=f"i{n}", messages=[]) for n in range(10)]
    first = sample(items, SampleSpec(n=3, seed=5))
    assert first == sample(items, SampleSpec(n=3, seed=5))
    assert len(first) == 3
    assert sample(items, SampleSpec(n=None)) == items


async def test_pairwise_judging_swaps_positions() -> None:
    def scripted(reply: str):  # type: ignore[no-untyped-def]
        async def ask(prompt: str) -> str:
            assert "Answer A" in prompt
            return reply

        return ask

    win = await pairwise(
        scripted("[[A]]"), scripted("[[B]]"), question="q", candidate="c", reference="r"
    )
    assert (win.outcome, win.consistent) == ("win", True)
    loss = await pairwise(
        scripted("[[B]]"), scripted("[[A]]"), question="q", candidate="c", reference="r"
    )
    assert loss.outcome == "loss"
    # A judge that always prefers the first answer cannot make the candidate win.
    biased = await pairwise(
        scripted("[[A]]"), scripted("[[A]]"), question="q", candidate="c", reference="r"
    )
    assert (biased.outcome, biased.consistent) == ("tie", False)
    assert verdict("I pick [[tie]]") == "TIE"
    assert verdict("B") == "B"
    assert verdict("unclear") is None
    assert grade("Rating: [[7]]") == 7
    assert grade("[[11]]") is None
    assert grade("none") is None


@pytest.mark.slow
@pytest.mark.enable_socket
def test_gsm8k_downloads_at_its_pinned_revision() -> None:
    items = build(SUITES["gsm8k"])
    assert not isinstance(items, Skipped)
    assert len(items) == 250
