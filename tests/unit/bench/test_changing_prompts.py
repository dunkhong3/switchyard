from __future__ import annotations

import random
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from switchyard.agentloop.hard import hard_tasks
from switchyard.agentloop.runner import SYSTEM
from switchyard.agentloop.variants import variants
from switchyard.bench.changing_prompts import (
    FIRST_NAMES,
    LAST_NAMES,
    PROMPTS,
    SENTENCES,
    SHORT_SENTENCES,
    WORDS,
    Prompts,
)
from switchyard.bench.cold_start import RULES, Ended, mixed, run_cold_start
from switchyard.bench.labels import agent_request
from switchyard.bench.publish import cold_start_block, report_markdown
from switchyard.cost.catalog import load_catalog
from switchyard.routing.features import prompt_family, system_text

CATALOG = load_catalog("catalog/models.yaml")
RESULTS = Path("docs/results")
TASKS = [*variants(200, 1), *hard_tasks(100, 2001, 5)]
NOW = datetime(2027, 1, 2, 9, tzinfo=UTC)


def _said(held: Prompts, which: int = 0, *, hard: bool = False, n: int = 0) -> tuple[str, str, int]:
    """The role, the system prompt and the number of tools of one session."""
    fixed = agent_request("task", SYSTEM, "Count the orders.", TASKS[0].tools)
    role, request = held.session(
        f"role {which}", fixed, which, hard=hard, rng=random.Random(f"{n}"), now=NOW
    )
    return role, system_text(request), len(request.tools)


def test_each_prompt_holds_what_it_says() -> None:
    assert _said(PROMPTS["same"]) == ("role 0", SYSTEM, len(TASKS[0].tools))
    first, last = _said(PROMPTS["name"])[1].removesuffix(".").split()[-2:]
    assert first in FIRST_NAMES
    assert last in LAST_NAMES
    assert _said(PROMPTS["date"])[1] == f"Today is Saturday, January 2, 2027. {SYSTEM}"
    for name, many in (("words_40", 40), ("words_400", 400)):
        found = _said(PROMPTS[name])[1].removeprefix(f"{SYSTEM} Notes: ").removesuffix(".").split()
        assert len(found) == many
        assert set(found) <= set(WORDS)
        assert _said(PROMPTS[name], n=1) != _said(PROMPTS[name])
    assert _said(PROMPTS["hard_words_40"])[1] == SYSTEM
    assert "Notes: " in _said(PROMPTS["hard_words_40"], hard=True)[1]
    assert SYSTEM not in _said(PROMPTS["anew"])[1]
    # A passage comes back, the first of them most often, in prompts that are all different.
    passages = [_said(PROMPTS["passages"], n=n)[1].partition("Notes: ")[2] for n in range(60)]
    most = Counter(" ".join(p.split()[:15]) for p in passages).most_common(1)[0][1]
    assert 10 < most < 50
    assert len(set(passages)) > 50


def test_six_roles_with_the_same_tools_differ_in_one_sentence() -> None:
    for name, sentences in (("six_same", SENTENCES), ("six_close", SHORT_SENTENCES)):
        six = [_said(PROMPTS[name], which) for which in range(6)]
        assert [said for _, said, _ in six] == [f"{SYSTEM} {sentence}" for sentence in sentences]
        assert {tools for *_, tools in six} == {0}
    # Thirty roles are five for each of the six, which a session draws, and each keeps its sentence.
    thirty = {
        _said(PROMPTS["thirty_same"], which, n=n)[:2] for which in range(6) for n in range(60)
    }
    assert len({said for _, said in thirty}) == 30


def test_an_app_that_names_the_role_has_it_in_the_request() -> None:
    fixed = agent_request("task", SYSTEM, "Count the orders.", TASKS[0].tools)
    _, request = PROMPTS["named"].session(
        "planner", fixed, 0, hard=False, rng=random.Random(1), now=NOW
    )
    assert prompt_family(request, request.controls.tags) == "planner"


def test_a_name_that_stands_for_two_roles_mixes_the_sessions_of_the_smaller_one() -> None:
    def ended(role: str, known: str) -> Ended:
        return Ended("model", "5", True, 0.01, role=role, known=known)

    run = [ended("a", "x"), ended("a", "x"), ended("b", "x"), ended("b", "y"), ended("a", "z")]
    assert mixed(run) == 1


def _ways(tmp_path: Path, *names: str, draws: int = 4) -> tuple[dict[str, Any], dict[str, Any]]:
    """What the replay came to for each prompt and each way to know a role, and its summary."""
    summary = run_cold_start(
        CATALOG,
        RESULTS,
        TASKS,
        rules={"fading_try": RULES["fading_try"]},
        situations={},
        changes={},
        prompts={name: PROMPTS[name] for name in names},
        draws=draws,
        workers=1,
        root=tmp_path,
    )
    return {
        p["prompts"]: {w["way"]: w for w in p["ways"]} for p in summary["metrics"]["prompts"]
    }, summary


def test_a_hash_of_the_whole_prompt_loses_every_role_whose_prompt_changes(tmp_path: Path) -> None:
    """What a review of commit a7ca3b5 found (M43)."""
    names = ("same", "name", "date", "words_40", "six_name", "named")
    found, summary = _ways(tmp_path, *names)
    whole = {name: ways["whole"] for name, ways in found.items()}
    assert (whole["same"]["names"], whole["named"]["names"]) == (6, 6)
    for name in ("name", "date", "words_40", "six_name"):
        assert whole[name]["failed"] > 2.5 * whole["same"]["failed"]
        assert whole[name]["names"] > 200
        assert whole[name]["mixed"] == 0
    # An app that names the role gets what a prompt that never changes does.
    assert whole["named"] == whole["same"]
    block, report = "\n".join(cold_start_block(summary)), report_markdown(summary)
    row = "| A customer's name | a hash of the whole prompt | "
    for text in (block, report):
        [line] = [x for x in text.splitlines() if x.startswith(row)]
        assert line.count("|") == 9
