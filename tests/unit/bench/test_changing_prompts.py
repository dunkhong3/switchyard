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
    CUSTOMERS,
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
    # The details of a customer are the same whenever that one comes back.
    details = Counter(_said(PROMPTS["details"], n=n)[1] for n in range(500))
    assert len(details) == CUSTOMERS
    assert min(details.values()) > 1
    assert all(said.startswith(f"{SYSTEM} The customer is ") for said in details)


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
    assert prompt_family(request) == "planner"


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


def test_what_stays_the_same_keeps_the_roles_that_a_hash_of_the_whole_prompt_loses(
    tmp_path: Path,
) -> None:
    """Regression test for what a review of commit a7ca3b5 found (ADR 0056)."""
    changing = ("name", "date", "words_40", "six_name", "six_date")
    found, summary = _ways(tmp_path, "same", "named", "anew", "six_same", *changing, draws=2)
    metrics = summary["metrics"]
    fixed = found["same"]["whole"]
    assert fixed["names"] == 6
    for name in changing:
        whole, stable = found[name]["whole"], found[name]["stable"]
        assert whole["failed"] > 2.5 * fixed["failed"]
        assert whole["names"] > 200
        assert stable["failed"] < fixed["failed"] + 3
        assert stable["names"] < 80
    # Nothing changes for a prompt that never does, nor for an app that names its roles.
    moved = {p["prompts"]: p["moved"] for p in metrics["prompts"]}
    assert [moved[name] for name in ("same", "six_same", "named")] == [0, 0, 0]
    assert found["named"]["stable"] == found["same"]["stable"]
    checks = metrics["prompt_checks"]
    assert [c["check"] for c in checks] == [
        *("same_moved", "same_mixed", "name_more", "name_cost", "name_mixed"),
        *("date_more", "date_cost", "date_mixed", "six_same_moved", "six_same_mixed"),
        *("six_name_more", "six_name_cost", "six_name_mixed"),
        *("six_date_more", "six_date_cost", "six_date_mixed"),
        *("anew_warned", "anew_warned_by", "same_warned", "named_warned", "six_same_warned"),
    ]
    assert [c["check"] for c in checks if not c["met"]] == []
    block, report = "\n".join(cold_start_block(summary)), report_markdown(summary)
    assert "The default meets 21 of these 21 limits." in block
    # The first 50 sessions of an app do not count, so the 76th is the first that can be too much.
    assert found["anew"]["stable"]["warned_by"] == 76
    for known_by in ("a hash of the whole prompt", "what stays the same in it"):
        row = f"| A customer's name | {known_by} | "
        for text in (block, report):
            [line] = [x for x in text.splitlines() if x.startswith(row)]
            assert line.count("|") == 10
            assert line.endswith(" | never |")
        row = f"| A prompt that shares nothing with any other | {known_by} | "
        [line] = [x for x in block.splitlines() if x.startswith(row)]
        warned = known_by == "what stays the same in it"
        assert line.endswith(" | 100% of draws, by session 76 |" if warned else " | never |")
    assert report.count(" | yes |") == 21


def test_what_the_rule_gives_up_shows_in_the_replay(tmp_path: Path) -> None:
    """Two roles that hardly differ are taken for one until both come on one day, and with looked-up
    text and the same tools the first sessions of all roles count for a name that they share."""
    found, _ = _ways(tmp_path, "six_close", "six_words_40", "passages", "details")
    assert 0 < found["six_close"]["stable"]["mixed"] < 20
    assert 20 < found["six_words_40"]["stable"]["mixed"] < 80
    # A text that comes back keeps some of its prompts from counting for their role.
    passages = found["passages"]
    assert passages["stable"]["failed"] < passages["whole"]["failed"]
    # The details of customers who come back keep most of them from it, so the app has to name it.
    whole, stable = found["details"]["whole"], found["details"]["stable"]
    assert stable["names"] > 0.5 * whole["names"] > 100
    assert stable["failed"] > 0.8 * whole["failed"]
