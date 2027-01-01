"""tau-bench's agent, customer and judge, called through a door that holds the spend guard (M36).

A small script stands in for the benchmark's own command. It has the same
arguments and leaves its result in the same place, and it calls whatever
address it is given with whatever key it finds, as the benchmark does.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest

from support.gateway import FAST_PROFILE, fake_config
from switchyard.bench import tau_bench
from switchyard.bench.door import Door, Line
from switchyard.bench.new_install import NEW
from switchyard.bench.publish import new_install_block
from switchyard.bench.runs import git_state, new_run_id
from switchyard.bench.tau_bench import DOMAINS, FROZEN, ROUTED, halves, run_tau_bench
from switchyard.core.config import SwitchyardConfig
from switchyard.cost.catalog import load_catalog
from switchyard.cost.money import usd_to_nusd
from switchyard.evals.inprocess import in_process
from switchyard.evals.spend import SpendGuard

pytestmark = pytest.mark.network_loopback

SMALL, LARGE = "fake/small", "fake/large"
STAND_IN = '''#!{python}
"""One conversation, which the small model solves in two domains and the large one in all."""
import json, os, sys, time, urllib.request
from pathlib import Path

given = dict(zip(sys.argv[2::2], sys.argv[3::2]))
domain, task, out = given["--domain"], given["--task-ids"], Path(given["--save-to"])
with (Path.home() / "seen.txt").open("a") as seen:
    seen.write(json.dumps([sys.argv, dict(os.environ)]) + "\\n")

def call(address, *said):
    roles = ("system", "user", "assistant", "user")
    messages = [{{"role": r, "content": c}} for r, c in zip(roles, said)]
    asked = json.dumps({{"model": "asked", "messages": messages, "max_tokens": 9}}).encode()
    headers = {{"authorization": "Bearer " + os.environ["OPENAI_API_KEY"]}}
    request = urllib.request.Request(address + "/chat/completions", asked, headers)
    return json.load(urllib.request.urlopen(request))["model"]

if out.name in {hangs!r}:
    (Path.home() / "hanging.txt").write_text(str(os.getpid()))
    time.sleep(600)
agent = json.loads(given["--agent-llm-args"])["api_base"]
policy = "You serve the customers of the " + domain
call(agent, policy, task)
model = call(agent, policy, task, "Done.", "Thank you.")
call(json.loads(given["--user-llm-args"])["api_base"], "You are the customer", task)
if out.name in {broken!r}:
    sys.exit("the conversation broke down")
call(json.loads(os.environ["SWITCHYARD_JUDGE_ARGS"])["api_base"], "You are the judge", task)
reward = float(domain != "telecom" or "large" in model)
found = {{"termination_reason": "user_stop", "reward_info": {{"reward": reward}}}}
(out / ("en-" + domain)).mkdir(parents=True)
(out / ("en-" + domain) / "results.json").write_text(json.dumps({{"simulations": [found]}}))
'''


def clone_of(
    tmp_path: Path, broken: tuple[str, ...] = (), hangs: tuple[str, ...] = ()
) -> tuple[Path, str]:
    """A repository that looks like the benchmark's from outside, and the commit it is at."""
    clone = tmp_path / "clone"
    lists = clone / "data" / "tau2" / "task_subsets"
    lists.mkdir(parents=True)
    for domain in DOMAINS:
        ids = [f"{domain} task {i}" for i in range(FROZEN)]
        (lists / f"{domain}_{FROZEN}.json").write_text(json.dumps({"task_ids": ids}))
    tau2 = clone / ".venv" / "bin" / "tau2"
    tau2.parent.mkdir(parents=True)
    tau2.write_text(STAND_IN.format(python=sys.executable, broken=broken, hangs=hangs))
    tau2.chmod(0o755)
    who = ("-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false")
    for args in (("init", "-q"), ("add", "-A"), (*who, "commit", "-q", "-m", "all")):
        subprocess.run(["git", "-C", str(clone), *args], check=True)
    return clone, str(git_state(clone)["sha"])


def wait_for_a_name(root: Path) -> None:
    """Wait until a run would have a folder of its own, because its ID counts in seconds."""
    while (root / "tau-bench" / new_run_id()).exists():
        time.sleep(0.05)


async def play(
    config: SwitchyardConfig, clone: tuple[Path, str], part: Any, root: Path, **how: Any
) -> tuple[Path, dict[str, Any]]:
    wait_for_a_name(root)
    summary = await run_tau_bench(
        config,
        load_catalog(config.catalog),
        clone[0],
        part,
        root=root,
        commit=clone[1],
        singles=(SMALL, LARGE),
        beside=LARGE,
        customer=SMALL,
        judge=LARGE,
        **how,
    )
    folder = root / "tau-bench" / summary["run_id"]
    # Only a run of a clean tree can be built on, and a test's folder is in no tree at all.
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["git"]["dirty"] = False
    (folder / "manifest.json").write_text(json.dumps(manifest))
    return folder, summary


def ask(folder: Path, ledger: str, query: str) -> list[Any]:
    with sqlite3.connect(folder / "ledgers" / ledger / "ledger.db") as conn:
        return conn.execute(query).fetchall()


def rows_of(folder: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (folder / "raw.jsonl").read_text().splitlines()]


def cut_short(folder: Path) -> list[str]:
    """The conversations of the learning half that a run had begun when it ended, and has no row
    for, each by its arm and its task."""
    sessions = ask(folder, "learned", "SELECT DISTINCT session_id FROM requests")
    begun = {session.partition("-")[2] for (session,) in sessions}
    return sorted(begun - {f"{r['arm']}:{r['task']}" for r in rows_of(folder)})


async def test_the_router_learns_each_domain_from_its_rewards_and_is_tested_on_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "never-to-be-seen")
    # Three tasks of a domain are few, so the floor stands further under the large model.
    monkeypatch.setattr(tau_bench, "MARGIN", 0.35)
    config, clone = fake_config(tmp_path), clone_of(tmp_path)
    taught, learn = await play(config, clone, "learn", tmp_path / "results", each=3)
    small, large = learn["metrics"]["arms"]
    assert (small["passed"], large["passed"], small["tasks"]) == (6, 9, 9)
    # Every answered step has the outcome of its own conversation, and no other label.
    labels = ask(
        taught,
        "learned",
        "SELECT r.final_model, r.session_id, f.label, f.source, count(*) FROM requests r "
        "LEFT JOIN feedback f ON f.request_id = r.id GROUP BY 1, 2, 3, 4",
    )
    assert len(labels) == 18
    for model, session, label, source, steps in labels:
        solved = model == LARGE or ":telecom" not in session
        assert (label, source, steps) == ("accept" if solved else "reject", "verifier", 2)
    served = {c["domain"]: c["serves"] for c in learn["metrics"]["choices"]}
    assert served == {"airline": SMALL, "retail": SMALL, "telecom": LARGE}
    assert not learn["metrics"]["one_model"]
    assert "verdict" not in learn["metrics"]

    tested, test = await play(config, clone, "test", tmp_path / "results", each=3, learned=taught)
    metrics = test["metrics"]
    arms = {a["arm"]: a for a in metrics["arms"]}
    assert {name: a["passed"] for name, a in arms.items()} == {SMALL: 6, LARGE: 9, ROUTED: 9}
    assert arms[ROUTED]["steps_by_model"] == {SMALL: 12, LARGE: 6}
    # It cost what the large model cost in the one domain that it was needed for.
    by_domain = {d["domain"]: d["cost_usd"] for d in arms[ROUTED]["domains"]}
    assert by_domain["airline"] == by_domain["retail"] == 0 < by_domain["telecom"]
    split = {"airline": SMALL, "retail": SMALL, "telecom": LARGE}
    assert metrics["best_split"]["models"] == split
    assert metrics["default_floor"]["passed"] == 9
    # One task fewer is allowed for every twenty-five, so with nine of them none is.
    assert (metrics["verdict"]["fewer"], metrics["verdict"]["model"]) == (0, LARGE)
    [routed] = metrics["verdict"]["routed"]
    assert (routed["passed"], routed["won"]) == (9, True)
    # The two halves share no task, and the test taught nobody anything.
    assert not {r["task"] for r in rows_of(taught)} & {r["task"] for r in rows_of(tested)}
    count = "SELECT count(*) FROM feedback"
    assert ask(tested, ROUTED, count) == ask(taught, "learned", count) == [(36,)]
    assert ask(tested, "small", count) == ask(tested, "large", count) == [(0,)]
    # The customer and the judge named their model, so the router had no part in their calls.
    others = ask(tested, "others", "SELECT DISTINCT final_model, requested_model FROM requests")
    assert sorted(others) == [(LARGE, LARGE), (SMALL, SMALL)]


async def test_a_new_install_plays_both_halves_beside_saved_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    own = {"quality_floor": 0.6, "exploration": {"epsilon": 0.25}}
    config = fake_config(tmp_path, overrides={"apps": {"eval": own}})
    clone, root = clone_of(tmp_path), tmp_path / "results"
    with pytest.raises(ValueError, match="the runs that have fake/large's saved results"):
        await play(config, clone, "default", root, each=2)
    taught, _ = await play(config, clone, "learn", root, each=2)
    with pytest.raises(ValueError, match="has no saved result for 6 of the tasks"):
        await play(config, clone, "default", root, each=2, saved=[taught])
    tested, _ = await play(config, clone, "test", root, each=2, learned=taught)
    folder, summary = await play(
        config, clone, "default", root, each=2, parallel=1, saved=[taught, tested]
    )
    metrics = summary["metrics"]
    new, large = metrics["arms"]
    assert (new["arm"], new["tasks"], large["arm"], large["tasks"]) == (NEW, 12, LARGE, 12)
    # It may call every model that the config has, and the large one was not played again.
    assert new["models"] == sorted(b.id for b in config.models if b.enabled)
    assert {f.name for f in (folder / "ledgers").iterdir()} == {NEW, "others", "choices"}
    saved = [r for run in (taught, tested) for r in rows_of(run) if r["arm"] == LARGE]
    assert large["passed"] == sum(r["passed"] for r in saved) == 12
    assert large["cost_usd"] == pytest.approx(sum(r["cost_usd"] for r in saved))
    # It learned from its own sessions as they ended, whichever of them were trials.
    told = "SELECT count(DISTINCT r.session_id) FROM requests r JOIN feedback f"
    assert ask(folder, NEW, f"{told} ON f.request_id = r.id") == [(12,)]
    explored = "SELECT count(DISTINCT r.session_id) FROM requests r JOIN decisions d"
    tried = ask(folder, NEW, f"{explored} ON d.request_id = r.id WHERE d.explored = 1")
    assert tried == [(new["tried"],)]
    assert {r["role"] for r in new["roles"]} == set(DOMAINS)
    assert {c["domain"] for c in metrics["choices"]} == set(DOMAINS)
    assert (metrics["rule"]["tries"], metrics["rule"]["floor"]) == (0.25, 0.6)
    # Of twelve tasks five points are less than one, so it may solve none fewer.
    assert (metrics["verdict"]["fewer"], metrics["verdict"]["saving"]) == (0, 0.0)
    assert metrics["beside"]["runs"] == f"{taught.name} and {tested.name}"
    text = "\n".join(new_install_block(summary, folder.name))
    assert "A gateway with an empty ledger played 12 tasks of tau-bench" in text
    # A run that is carried on counts what it has and pays for nothing again.
    _, same = await play(
        config, clone, "default", root, each=2, saved=[taught, tested], resume=folder
    )
    assert same["metrics"]["spent_usd"] == 0
    assert same["metrics"]["arms"] == metrics["arms"]


async def test_the_benchmark_sees_the_door_and_none_of_our_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "never-to-be-seen")
    monkeypatch.setenv("SWITCHYARD_ALLOW_PAID", "1")
    folder, _ = await play(
        fake_config(tmp_path), clone_of(tmp_path), "learn", tmp_path / "results", each=1
    )
    seen = [json.loads(line) for line in (folder / "home" / "seen.txt").read_text().splitlines()]
    assert len(seen) == 6
    for argv, environ in seen:
        assert "never-to-be-seen" not in json.dumps([argv, environ])
        assert "SWITCHYARD_ALLOW_PAID" not in environ
        # The door's key is in the environment and in no argument, which any user could list.
        assert environ["OPENAI_API_KEY"] not in " ".join(argv)
        assert environ["PYTHON_DOTENV_DISABLED"] == "1"
        assert environ["HOME"] == str((folder / "home").resolve())
        assert environ["OPENAI_BASE_URL"].startswith("http://127.0.0.1:")
        assert argv[argv.index("--max-retries") + 1] == "0"


async def test_a_conversation_that_breaks_down_is_played_again_and_then_counts_as_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    [once, *_], [always, *_] = halves("airline")[0], halves("retail")[0]
    broken = (
        f"airline-{once:02d}",
        *(f"retail-{always:02d}{again}" for again in ("", ".2", ".3", ".4")),
    )
    folder, summary = await play(
        fake_config(tmp_path), clone_of(tmp_path, broken), "learn", tmp_path / "results", each=1
    )
    rows = {(r["arm"], r["domain"]): r for r in rows_of(folder)}
    again, failed, clean = (rows[LARGE, d] for d in DOMAINS)
    assert (again["passed"], again["attempts"], again["ended"]) == (True, 2, "user_stop")
    assert (failed["passed"], failed["attempts"]) == (False, 4)
    assert failed["ended"] == "infrastructure_error"
    # Every attempt was paid for, and only the last one's steps are labelled.
    assert again["cost_usd"] > clean["cost_usd"]
    labelled = ask(
        folder,
        "learned",
        "SELECT DISTINCT r.session_id FROM requests r JOIN feedback f ON f.request_id = r.id "
        f"WHERE r.final_model = '{LARGE}' AND r.session_id LIKE '%airline%'",
    )
    assert labelled == [(f"{summary['run_id']}-{LARGE}:airline-{once:02d}.2",)]
    assert summary["metrics"]["arms"][1]["played_again"] == 4
    assert summary["metrics"]["arms"][1]["endings"] == {"infrastructure_error": 1, "user_stop": 2}


async def test_a_conversation_that_hangs_is_stopped_and_not_played_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tau_bench, "TIMEOUT_S", 3.0)
    name = f"telecom-{halves('telecom')[0][0]:02d}"
    folder, _ = await play(
        fake_config(tmp_path),
        clone_of(tmp_path, hangs=(name,)),
        "learn",
        tmp_path / "results",
        each=1,
    )
    for row in rows_of(folder):
        if row["task"] == name:
            assert (row["passed"], row["ended"], row["attempts"]) == (False, "timeout", 1)
    with pytest.raises(ProcessLookupError):
        os.kill(int((folder / "home" / "hanging.txt").read_text()), 0)


async def test_a_run_ends_with_its_money_and_another_carries_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SWITCHYARD_ALLOW_PAID", "1")
    monkeypatch.setenv("SWITCHYARD_DEV_BUDGET_USD", "100")
    fake = {"kind": "fake", "profile_file": str(FAST_PROFILE)}
    providers = [{"id": "fake-local", **fake}, {"id": "fake-api", **fake, "simulate_paid": True}]
    config = fake_config(tmp_path, overrides={"providers": providers})
    clone, root = clone_of(tmp_path), tmp_path / "results"
    first, short = await play(config, clone, "learn", root, each=2, parallel=1, max_usd=0.15)
    assert "stopped" in short["metrics"]
    done = {(r["arm"], r["task"]) for r in rows_of(first)}
    assert 0 < len(done) < 12
    # What a call cost is what the guard took, and a conversation without an end has no row.
    assert short["metrics"]["spent_usd"] < 0.15
    second, whole = await play(config, clone, "learn", root, each=2, max_usd=5.0, resume=first)
    assert [a["tasks"] for a in whole["metrics"]["arms"]] == [6, 6]
    rows = rows_of(second)
    assert len(rows) == len({(r["arm"], r["task"]) for r in rows}) == 12
    assert {(r["arm"], r["task"]) for r in rows if "from_run" in r} == done
    labelled = "SELECT count(DISTINCT r.session_id) FROM requests r JOIN feedback f"
    assert ask(second, "learned", f"{labelled} ON f.request_id = r.id") == [(12,)]
    # The money ran out in the middle of a conversation, which was played again from its start,
    # and what every attempt had cost counts, as the plan says, the customer's and judge's too.
    [twice] = cut_short(first)
    arms = {a["arm"]: a for a in whole["metrics"]["arms"]}
    assert [name for name, a in arms.items() if a["played_again"]] == [twice.rpartition(":")[0]]
    assert sum(a["played_again"] for a in arms.values()) == 1
    paid = "SELECT sum(cost_nusd) / 1e9 FROM requests"
    [(agents,)], [(others,)] = ask(second, "learned", paid), ask(second, "others", paid)
    assert sum(a["cost_usd"] for a in arms.values()) == pytest.approx(agents)
    beside = sum(a["customer_usd"] + a["judge_usd"] for a in arms.values())
    assert beside == pytest.approx(others)
    assert sum(r["cost_usd"] for r in rows) < agents
    # Carrying on a run that is whole buys nothing and adds nothing up twice.
    third, same = await play(config, clone, "learn", root, each=2, max_usd=5.0, resume=second)
    assert same["metrics"]["spent_usd"] == 0
    assert same["metrics"]["arms"] == whole["metrics"]["arms"]
    assert len(rows_of(third)) == 12
    with pytest.raises(ValueError, match="another part"):
        await play(config, clone, "test", root, each=2, learned=second, resume=first)
    manifest = json.loads((second / "manifest.json").read_text())
    manifest["git"]["dirty"] = True
    (second / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="uncommitted changes"):
        await play(config, clone, "test", root, each=2, learned=second)


async def test_a_benchmark_that_is_not_the_pinned_one_is_refused(tmp_path: Path) -> None:
    config, (clone, commit) = fake_config(tmp_path), clone_of(tmp_path)
    with pytest.raises(ValueError, match="this run needs 0123"):
        await play(config, (clone, "0123"), "learn", tmp_path / "results")
    with pytest.raises(ValueError, match="run that taught the router"):
        await play(config, (clone, commit), "test", tmp_path / "results")
    with pytest.raises(ValueError, match="26 cannot be played"):
        await play(config, (clone, commit), "learn", tmp_path / "results", each=26)
    (clone / "data" / "tau2" / "task_subsets" / "airline_50.json").write_text("{}")
    with pytest.raises(ValueError, match="changes of its own"):
        await play(config, (clone, commit), "learn", tmp_path / "results")
    assert not (tmp_path / "results").exists()


async def test_the_door_answers_only_who_has_its_key_and_only_on_its_lines(tmp_path: Path) -> None:
    config = fake_config(tmp_path)
    door = Door(SpendGuard({}, 0))
    asked = {"model": "asked", "messages": [{"role": "user", "content": "Hello."}]}
    async with in_process(config, load_catalog(config.catalog), {}) as gateway:
        door.lines["agent"] = Line(gateway, SMALL, "run", "eval")
        async with door.open(), httpx.AsyncClient() as caller:
            key = {"authorization": f"Bearer {door.key}"}

            async def call(line: str, headers: dict[str, str]) -> httpx.Response:
                where = f"{door.base(line, 'talk')}/chat/completions"
                return await caller.post(where, json=asked, headers=headers)

            assert (await call("agent", {})).status_code == 401
            assert (await call("agent", {"authorization": "Bearer other"})).status_code == 401
            assert (await call("stray", key)).status_code == 404
            assert door.tallies == {}
            assert (await call("agent", key)).json()["choices"][0]["message"]["content"]
    assert door.tally("agent", "talk").calls == 1
    assert door.tally("agent", "talk").models == [SMALL]


async def test_a_door_waits_for_a_model_that_is_away_and_shuts_when_it_stays_away(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("switchyard.bench.door.LONGEST_WAIT_S", 0.0)
    left = {"back": 3, "gone": 100}

    def answer(request: httpx.Request) -> httpx.Response:
        name = json.loads(request.content)["model"]
        left[name] -= 1
        if left[name] >= 0:
            return httpx.Response(502, json={"error": {"message": "the network is down"}})
        return httpx.Response(200, json={"choices": [], "usage": {"prompt_tokens": 7}})

    door = Door(SpendGuard({}, 0))
    asked = {"model": "asked", "messages": [{"role": "user", "content": "Hello."}]}
    away = httpx.AsyncClient(transport=httpx.MockTransport(answer), base_url="http://gateway")
    async with away, door.open(), httpx.AsyncClient() as caller:
        for name, status in (("back", 200), ("gone", 502), ("back", 402)):
            door.lines[name] = Line(away, name, "run", "eval")
            said = await caller.post(
                f"{door.base(name, 'talk')}/chat/completions",
                json=asked,
                headers={"authorization": f"Bearer {door.key}"},
            )
            assert said.status_code == status
    assert door.tally("back", "talk").input_tokens == 7
    assert (door.shut or "").startswith("no model could be reached")


async def test_a_door_that_finds_no_money_shuts_and_calls_nobody(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    env = {"SWITCHYARD_ALLOW_PAID": "1", "SWITCHYARD_DEV_BUDGET_USD": "5"}
    config = fake_config(tmp_path)
    catalog = load_catalog(config.catalog)
    entry = catalog.get(LARGE)
    assert entry is not None
    door = Door(SpendGuard(env, usd_to_nusd(Decimal("0.01"))))
    asked = {"model": "asked", "messages": [{"role": "user", "content": "Hello."}]}
    async with in_process(config, catalog, {}) as gateway:
        door.lines["paid"] = Line(gateway, LARGE, "run", "eval", paid=(entry,))
        door.lines["free"] = Line(gateway, SMALL, "run", "eval")
        async with door.open(), httpx.AsyncClient() as caller:
            for line in ("paid", "free"):
                said = await caller.post(
                    f"{door.base(line, 'talk')}/chat/completions",
                    json=asked,
                    headers={"authorization": f"Bearer {door.key}"},
                )
                # Once it is shut it turns away every call, so that no conversation goes on.
                assert said.status_code == 402
    assert door.shut is not None
    assert door.tally("paid", "talk").calls == door.tally("free", "talk").calls == 0
