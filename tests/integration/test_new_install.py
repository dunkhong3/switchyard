"""A new install that learns from its own sessions, played on fakes (M35, ADR 0050)."""

from __future__ import annotations

import functools
import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import yaml

from support.gateway import FAST_PROFILE, fake_config
from switchyard.agentloop.variants import variants
from switchyard.bench.new_install import NEW, run_new_install
from switchyard.bench.runs import Run
from switchyard.core.clock import Deadline
from switchyard.core.config import SwitchyardConfig
from switchyard.core.errors import UpstreamServerError
from switchyard.core.types import CanonicalResponse
from switchyard.cost.catalog import load_catalog
from switchyard.providers.base import ProviderRequest
from switchyard.providers.fake.provider import FakeProvider

# One role, whose every task both fakes solve, so the cheap one only has to be tried to be proved.
TASKS = [t for t in variants(150, 30) if t.id.endswith("percent-credit")]


def able(tmp_path: Path) -> SwitchyardConfig:
    profile: dict[str, Any] = yaml.safe_load(FAST_PROFILE.read_text())
    for model in profile["models"].values():
        model["skills"]["tool_step"] = 1.0
    path = tmp_path / "able.yaml"
    path.write_text(yaml.safe_dump(profile))
    # A lower floor and more trials than a new install has, because thirty sessions are few.
    own = {"quality_floor": 0.6, "exploration": {"epsilon": 0.25}}
    return fake_config(tmp_path, overrides={"apps": {"eval": own}}, profile=path)


def named(monkeypatch: pytest.MonkeyPatch, run_id: str) -> None:
    """Give the next run an ID that the test knows, so that it can find the run's folder."""
    monkeypatch.setattr("switchyard.bench.new_install.Run", functools.partial(Run, run_id=run_id))


def ask(folder: Path, arm: str, query: str) -> list[Any]:
    with sqlite3.connect(folder / "ledgers" / arm / "ledger.db") as conn:
        return conn.execute(query).fetchall()


async def test_a_new_install_learns_from_its_own_sessions_as_they_end(tmp_path: Path) -> None:
    config = able(tmp_path)
    summary = await run_new_install(
        config,
        load_catalog(config.catalog),
        TASKS,
        single="fake/large",
        block=10,
        root=tmp_path / "results",
    )
    folder = tmp_path / "results" / "new-install" / summary["run_id"]
    new, single = summary["metrics"]["arms"]
    assert (new["arm"], single["arm"]) == (NEW, "fake/large")
    assert new["passed"] == single["passed"] == len(TASKS) == 30
    # The catalog's guess lets only the dear model serve, until one trial has proved the other. The
    # trial can be any session, even the first, since the draw comes from its first request's ID.
    rows = [json.loads(line) for line in (folder / "raw.jsonl").open()]
    mine = [r for r in rows if r["arm"] == NEW]
    assert all(len(set(r["models"])) == 1 for r in mine)
    played = [r["models"][0] for r in mine]
    trial = played.index("fake/small")
    assert played == ["fake/large"] * trial + ["fake/small"] * (len(TASKS) - trial)
    assert [r["task"] for r in mine] == [r["task"] for r in rows if r["arm"] == "fake/large"]
    [role] = new["roles"]
    assert (role["role"], role["serves"]) == ("percent-credit", "fake/small")
    assert new["tried"] == 1
    assert (single["tried"], single["served_by"]) == (0, {"fake/large": 30})
    assert [p["tasks"] for p in new["curve"].values()] == [10, 10, 10]
    assert sum(p["cost_usd"] for p in new["curve"].values()) == pytest.approx(new["cost_usd"])
    assert summary["metrics"]["verdict"]["won"]
    assert summary["metrics"]["rule"]["proof"] == "own"
    # Every answered step of the new install has the label of its session, and no other gateway
    # was told anything, least of all the ledger that the config names.
    labelled = ask(folder, NEW, "SELECT DISTINCT label, source FROM feedback")
    assert labelled == [("accept", "verifier")]
    answered = ask(folder, NEW, "SELECT count(*) FROM requests WHERE status = 'ok'")
    assert ask(folder, NEW, "SELECT count(*) FROM feedback") == answered
    assert ask(folder, "fake_large", "SELECT count(*) FROM feedback") == [(0,)]
    assert not (tmp_path / "switchyard.db").exists()


async def test_a_run_that_stopped_goes_on_with_what_it_had_learned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("switchyard.bench.resume.loop_unchanged", lambda commit: True)
    config = able(tmp_path)
    original = FakeProvider.complete
    answers = 0

    async def until_the_network_goes(
        self: FakeProvider, req: ProviderRequest, deadline: Deadline
    ) -> CanonicalResponse:
        nonlocal answers
        if answers >= 150:
            raise UpstreamServerError("the network is unreachable", backend_id=self.id)
        answers += 1
        return await original(self, req, deadline)

    play = functools.partial(
        run_new_install, config, load_catalog(config.catalog), TASKS, single="fake/large"
    )
    named(monkeypatch, "first")
    with monkeypatch.context() as patch:
        patch.setattr(FakeProvider, "complete", until_the_network_goes)
        first = await play(root=tmp_path / "results")
    folder = tmp_path / "results" / "new-install" / "first"
    before = {a["arm"]: a["tasks"] for a in first["metrics"]["arms"]}
    assert all(0 < n < len(TASKS) for n in before.values())
    assert "verdict" not in first["metrics"]
    manifest = json.loads((folder / "manifest.json").read_text())
    clean = {**manifest, "git": {"sha": "0123456789", "dirty": False}}
    (folder / "manifest.json").write_text(json.dumps(clean))
    named(monkeypatch, "second")
    second = await play(root=tmp_path / "results", resume=folder)
    after = tmp_path / "results" / "new-install" / "second"
    assert [a["tasks"] for a in second["metrics"]["arms"]] == [len(TASKS)] * 2
    rows = [json.loads(line) for line in (after / "raw.jsonl").open()]
    kept = Counter(r["arm"] for r in rows if r.get("from_run") == "first")
    assert dict(kept) == before
    # The ledger went along, so each session is labelled once, whichever run played it.
    told = (
        "SELECT count(DISTINCT r.session_id) FROM requests r JOIN feedback f ON f.request_id = r.id"
    )
    assert ask(after, NEW, told) == [(len(TASKS),)]
    assert ask(folder, NEW, told) == [(before[NEW],)]
    with pytest.raises(ValueError, match="ran new_install, fake/large with other settings"):
        await play(root=tmp_path / "results", resume=folder, seed=1)


async def test_a_saved_run_stands_in_for_playing_the_model_alone_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("switchyard.bench.resume.loop_unchanged", lambda commit: True)
    config, root = able(tmp_path), tmp_path / "results"
    play = functools.partial(
        run_new_install, config, load_catalog(config.catalog), root=root, single="fake/large"
    )
    named(monkeypatch, "first")
    first = await play(TASKS)
    folder = root / "new-install" / "first"
    manifest = json.loads((folder / "manifest.json").read_text())
    clean = {**manifest, "git": {"sha": "0123456789", "dirty": False}}
    (folder / "manifest.json").write_text(json.dumps(clean))
    named(monkeypatch, "second")
    second = await play(TASKS, beside=folder)
    after = root / "new-install" / "second"
    # Only the new install was played, and the model alone has the results that it had before.
    assert [f.name for f in (after / "ledgers").iterdir()] == [NEW]
    (_, then), (new, now) = first["metrics"]["arms"], second["metrics"]["arms"]
    assert now == then
    assert (new["tasks"], new["paired"]["fake/large"]["tasks"]) == (len(TASKS), len(TASKS))
    assert second["metrics"]["verdict"]["won"]
    assert second["metrics"]["beside"]["runs"] == "first"
    rows = [json.loads(line) for line in (after / "raw.jsonl").open()]
    assert {(r["arm"], r.get("from_run")) for r in rows} == {(NEW, None), ("fake/large", "first")}
    manifest = json.loads((after / "manifest.json").read_text())
    assert manifest["settings"]["beside"] == "first at 0123456"
    assert "fake/large was not played again" in manifest["notes"][0]
    # Results of other tasks, or of the same ones in another order, are refused before any call.
    with pytest.raises(ValueError, match="has no saved result for 1 of the tasks"):
        await play([*TASKS, *variants(1, 99)], beside=folder)
    with pytest.raises(ValueError, match="ran fake/large with other settings"):
        await play(TASKS, beside=folder, seed=1)


async def test_the_model_alone_must_be_one_that_the_config_enables(tmp_path: Path) -> None:
    config = able(tmp_path)
    with pytest.raises(ValueError, match=r"openai/gpt-6\.1-terra is not an enabled model"):
        await run_new_install(config, load_catalog(config.catalog), TASKS, root=tmp_path)
