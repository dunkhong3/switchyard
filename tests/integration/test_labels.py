"""Labelling answers by hand, then comparing the labels with the judge's (H5, design section 14.5)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import yaml
from sqlalchemy import select
from typer.testing import CliRunner, Result

from support.gateway import fake_config_dict, gateway_harness
from switchyard.cli.label_cmds import judge_items, to_grade
from switchyard.cli.main import app as cli
from switchyard.evals.labels import Item, candidates, store
from switchyard.evals.spend import Reservation, SpendGuard, worst_case_nusd
from switchyard.execution.audits import JUDGE_MAX_OUTPUT_TOKENS
from switchyard.execution.feedback import load_labels
from switchyard.telemetry.ledger.schema import feedback

QUESTIONS = ["Name a prime.", "Name a colour.", "Name a fruit.", "Name a river."]


async def invoke(args: list[str], typed: str | None = None) -> Result:
    """Run a command as a terminal would, outside this test's event loop, which it starts itself."""
    return await asyncio.to_thread(CliRunner().invoke, cli, args, input=typed)


async def captured(tmp_path: Path) -> Path:
    """A ledger with a few answered requests whose content was stored, and a config for it."""
    async with gateway_harness(tmp_path) as h:
        for q in QUESTIONS:
            resp = await h.client.post(
                "/v1/chat/completions",
                json={"model": "fake/small", "messages": [{"role": "user", "content": q}]},
            )
            assert resp.status_code == 200, resp.text
        await h.gateway.ledger.flush()
    config = tmp_path / "switchyard.yaml"
    config.write_text(yaml.safe_dump(fake_config_dict(tmp_path)))
    return config


async def human_labels(tmp_path: Path, source: str = "human") -> dict[str, str]:
    async with gateway_harness(tmp_path) as h, h.gateway.db.connect() as conn:
        rows = (await conn.execute(select(feedback).where(feedback.c.source == source))).all()
    return {r.request_id: r.label for r in rows}


async def test_a_person_labels_answers_blind_and_can_stop_and_go_on(tmp_path: Path) -> None:
    # Regression: H5 asked for 150 hand labels to calibrate the judge, and no command took them.
    config = await captured(tmp_path)
    args = ["label", "start", "--app", "default", "--n", "3", "--config", str(config)]
    first = await invoke(args, "a\nr\nq\n")
    assert first.exit_code == 0, first.output
    assert "1 of 3" in first.output
    # The person sees the whole request, as the judge reads it under rubric_v2.
    assert "Request\nUser\nName a" in first.output
    # The model that wrote an answer is never shown.
    assert "fake/small" not in first.output
    assert sorted((await human_labels(tmp_path)).values()) == ["accept", "reject"]
    again = await invoke(args, "p\n")
    assert again.exit_code == 0, again.output
    assert "2 of 3 answers" in again.output
    assert "3 of 3" in again.output
    assert sorted((await human_labels(tmp_path)).values()) == ["accept", "partial", "reject"]


async def test_the_judge_grades_what_a_person_labelled_within_its_cap(tmp_path: Path) -> None:
    config = await captured(tmp_path)
    args = ["label", "start", "--app", "default", "--n", "4", "--config", str(config)]
    await invoke(args, "a\na\nr\na\n")
    env = {"SWITCHYARD_ALLOW_PAID": "1", "SWITCHYARD_DEV_BUDGET_USD": "1"}
    calls: list[str] = []

    async def stub(_gw: object, prompt: str) -> tuple[str, int]:
        calls.append(prompt)
        return "A fine answer.\n[[8]]", 1_000

    async with gateway_harness(tmp_path) as h:
        items = await candidates(h.gateway.db, "default")
        # The cap fits one call's worst case, a reply as long as the judge may write.
        guard = SpendGuard(env, run_cap_nusd=100_000_000, path=tmp_path / "spend.json")
        graded, stopped = await judge_items(h.gateway, items, guard, h.gateway.catalog, ask=stub)
        assert (graded, stopped) == (4, None)
        assert all("Request\nUser\nName a" in p and "Answer" in p for p in calls)
        # A cap the next call does not fit in stops the run without calling the judge.
        broke = SpendGuard(env, run_cap_nusd=0, path=tmp_path / "spend.json")
        assert (await judge_items(h.gateway, items, broke, h.gateway.catalog, ask=stub))[0] == 0
    assert set((await human_labels(tmp_path, "judge")).values()) == {"accept"}
    report = await invoke(
        ["label", "report", "--config", str(config), "--out", str(tmp_path / "out")]
    )
    assert report.exit_code == 0, report.output
    assert "judge: 4 answers, agreement 75%" in report.output
    assert (tmp_path / "out" / "report.json").exists()


async def test_a_model_review_checks_the_judge_but_never_teaches_the_router(
    tmp_path: Path,
) -> None:
    # A model's review of answers is one model's opinion, so the prior must not learn from it,
    # while a person's label teaches the router as any other label does.
    async with gateway_harness(tmp_path) as h:
        ids = []
        for q in QUESTIONS[:2]:
            resp = await h.client.post(
                "/v1/chat/completions",
                json={
                    "model": "fake/small",
                    "messages": [{"role": "user", "content": q}],
                    "switchyard": {"task": "qa"},
                },
            )
            ids.append(resp.headers["x-switchyard-request-id"])
        await h.gateway.ledger.flush()
        now = h.gateway.clock.now()
        await store(h.gateway.db, ids[0], "accept", now)
        await store(h.gateway.db, ids[1], "reject", now, source="model_review")
        assert await load_labels(h.gateway) == 1
    config = tmp_path / "switchyard.yaml"
    config.write_text(yaml.safe_dump(fake_config_dict(tmp_path)))
    async with gateway_harness(tmp_path) as h:
        await store(h.gateway.db, ids[0], "accept", h.gateway.clock.now(), source="model_review")
        await store(h.gateway.db, ids[0], "accept", h.gateway.clock.now(), source="judge")
        await store(h.gateway.db, ids[1], "accept", h.gateway.clock.now(), source="judge")
    report = await invoke(
        [
            "label",
            "report",
            "--rater",
            "model_review",
            "--config",
            str(config),
            "--out",
            str(tmp_path),
        ]
    )
    assert report.exit_code == 0, report.output
    assert "2 answers labelled by the source 'model_review'" in report.output
    assert "judge: 2 answers, agreement 50%" in report.output
    assert "model_review reject" in report.output


async def test_the_label_judge_reserves_room_for_its_whole_reply(tmp_path: Path) -> None:
    # Regression: the judge may write 1,024 tokens, but the label tool reserved only what a
    # reply of 200 would cost, so a run could end past its cap by the difference.
    await captured(tmp_path)
    env = {"SWITCHYARD_ALLOW_PAID": "1", "SWITCHYARD_DEV_BUDGET_USD": "1"}
    held: list[int] = []

    class Watching(SpendGuard):
        def reserve(self, worst_nusd: int) -> Reservation:
            held.append(worst_nusd)
            return super().reserve(worst_nusd)

    async def stub(_gw: object, _prompt: str) -> tuple[str, int]:
        return "[[8]]", 1

    async with gateway_harness(tmp_path) as h:
        items = (await candidates(h.gateway.db, "default"))[:1]
        entry = h.gateway.catalog.get(h.gateway.config.evals.judge.model)
        assert entry is not None
        reply = worst_case_nusd(entry, input_tokens=0, max_output_tokens=JUDGE_MAX_OUTPUT_TOKENS)
        assert reply > 0
        guard = Watching(env, run_cap_nusd=100_000_000, path=tmp_path / "spend.json")
        assert (await judge_items(h.gateway, items, guard, h.gateway.catalog, ask=stub))[0] == 1
    assert held[0] >= reply


def test_a_new_rubric_grades_again_what_an_older_one_graded() -> None:
    # Regression: the judge graded only answers it had never graded, so a new rubric left
    # every earlier grade in place under the old one.
    kinds = ["internal", "internal", "internal", "private", "internal"]
    items = [Item(r, "q", "a", s) for r, s in zip("abcde", kinds, strict=True)]
    person = {"a": "accept", "b": "accept", "c": "reject", "d": "accept"}
    judged: dict[str, str | None] = {"a": "rubric_v1", "b": "rubric_v2"}
    assert [i.request_id for i in to_grade(items, person, judged, "rubric_v2")] == ["a", "c"]
