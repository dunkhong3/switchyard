"""Publishing benchmark results and generating the README's tables from them (design section 15.2).

`publish` copies a run's summary, manifest, report and plots to
`docs/results/<experiment>/`, and refuses a run whose manifest is incomplete
or whose tree had uncommitted changes, because such a number could not be
traced to the code that made it. The copies give paths relative to the
checkout and write the home folder as '~', so they name no local user, and
they name the commit by its first 7 hex digits. The results tables of
`docs/results.md` are generated from those summaries by `readme_block` and
never typed by hand, and a test regenerates them and fails on any difference.
An experiment that has only passed a dry run is listed as not measured yet.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

from switchyard.bench.runs import missing_from_manifest

DOCS_RESULTS = Path("docs/results")
COMMIT_DIGITS = 7
TITLES = {
    "e1": "E1, gateway overhead",
    "e2": "E2, local serving",
    "e3": "E3, the quality cost of quantization",
    "e4": "E4, speculative decoding",
    "e6": "E6, what caching and stickiness save in agent sessions",
    "e7": "E7, whether routing helps agents",
    "e8": "E8, spillover under load, in simulation",
    "e9": "E9, self-hosting against a hosted API",
    "parity": "Parity, whether routing changes what reaches the model",
    "signs": "Signs of trouble, whether they mark the sessions that fail",
    "finish": "Finish check, whether it catches the sessions that a cheap model ends too early",
    "labels": "Labels, how much the router should ask before it trusts an agent role's own record",
    "cold-start": "Cold start, what a new install learns from its own sessions",
    "new-install": "New install, the same start played live beside the best single model",
    "tau-bench": "tau-bench, whether routing wins on agent work that others wrote",
    "latency": "Latency, how far off our estimate of a hosted call's time is",
    "m17": "M17, a specialist adapter trained on the local model's verified answers",
}
NEEDS = {
    "e2": "an NVIDIA GPU (H3)",
    "e3": "an NVIDIA GPU (H3)",
    "e4": "an NVIDIA GPU (H3)",
    "e9": "E2's numbers, so an NVIDIA GPU (H3)",
    "e6": "real models and our agents' captured sessions (H6)",
    "e7": "real models and our agents' captured prompts (H6)",
    "m17": "an NVIDIA GPU (H3)",
}


class PublishRefused(Exception):
    pass


def publish(
    run_folder: Path, docs_root: Path = DOCS_RESULTS, name: str | None = None
) -> list[Path]:
    """Copy a finished run to `docs_root/<experiment>/`, or to a folder of the given name,
    which keeps a run beside its experiment's current one, such as a run from before a
    change that the current run measures after it."""
    manifest_path = run_folder / "manifest.json"
    if not manifest_path.exists():
        raise PublishRefused(f"{run_folder} has no manifest.json")
    manifest: dict[str, Any] = json.loads(manifest_path.read_text())
    missing = missing_from_manifest(manifest)
    if missing:
        raise PublishRefused(f"the manifest lacks {', '.join(missing)}")
    if manifest["git"]["dirty"]:
        raise PublishRefused("the tree had uncommitted changes during the run")
    target = docs_root / (name or str(manifest["experiment"]))
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    copied: list[Path] = []
    for path in sorted(run_folder.iterdir()):
        if path.name in ("summary.json", "manifest.json"):
            doc: dict[str, Any] = json.loads(without_local_paths(path.read_text()))
            (target / path.name).write_text(
                json.dumps(short_commits(doc), indent=2, sort_keys=True) + "\n"
            )
            copied.append(target / path.name)
        elif path.name == "report.md":
            (target / path.name).write_text(without_local_paths(path.read_text()))
            copied.append(target / path.name)
        elif path.suffix in (".png", ".svg"):
            copied.append(Path(shutil.copy2(path, target / path.name)))
    return copied


def short_commits(doc: dict[str, Any]) -> dict[str, Any]:
    """The document with its commit given by its first 7 hex digits, git's default short form, whose
    entropy stays below what the secret scanner flags as a key, while a longer hash can exceed it."""
    if isinstance(doc.get("git_sha"), str):
        doc["git_sha"] = doc["git_sha"][:COMMIT_DIGITS]
    git = doc.get("git")
    if isinstance(git, dict) and isinstance(git.get("sha"), str):
        git["sha"] = git["sha"][:COMMIT_DIGITS]
    return doc


# A temporary folder, whose name on macOS spells out the home folder, such as
# /private/tmp/<user>-Users-<name>-.../x or /var/folders/ab/xyz/T/x.
TEMP_PATH = re.compile(r"(?<![\w:/.])/(?:private/)?(?:tmp|var/folders)/[^\s'\",\]]*")


def without_local_paths(text: str, root: Path | None = None, home: Path | None = None) -> str:
    """The text with this checkout's path made relative, the home folder written as '~' and any
    temporary folder as '<tmp>', so a published manifest says what ran without saying whose
    machine it ran on."""
    base = str((root or Path.cwd()).resolve())
    user = str(home or Path.home())
    text = text.replace(base + "/", "").replace(base, ".").replace(user, "~")
    return TEMP_PATH.sub("<tmp>", text)


def _ms(cell: dict[str, float] | None) -> str:
    return "" if cell is None else f"{cell['median']:.2f}"


def _at(points: list[dict[str, Any]], config: str, concurrency: int) -> dict[str, Any] | None:
    return next(
        (p for p in points if p["config"] == config and p["concurrency"] == concurrency), None
    )


def e1_block(summary: dict[str, Any]) -> list[str]:
    m = summary["metrics"]
    points: list[dict[str, Any]] = m["points"]
    levels = sorted({p["concurrency"] for p in points})
    low, high = levels[0], levels[-1] if len(levels) < 3 else levels[-2]
    lines = [
        f"**{TITLES['e1']}.** Measured on {summary['hardware']}, in run `{summary['run_id']}` at commit "
        f"`{str(summary.get('git_sha') or '')[:7]}`, as the median over repetitions.",
        "",
        f"| config | added p50 at {low} (ms) | added p99 at {low} (ms) | added p50 at {high} (ms) "
        f"| added p99 at {high} (ms) | peak requests/s | gateway CPU per request at {high} (ms) |",
        "|---|---|---|---|---|---|---|",
    ]
    for config in dict.fromkeys(p["config"] for p in points):
        a, b = _at(points, config, low), _at(points, config, high)
        if a is None and b is None:
            continue
        peak = m["peak_requests_per_s"].get(config)
        lines.append(
            f"| {config} | {_ms((a or {}).get('added_p50_ms'))} | {_ms((a or {}).get('added_p99_ms'))} "
            f"| {_ms((b or {}).get('added_p50_ms'))} | {_ms((b or {}).get('added_p99_ms'))} "
            f"| {peak:.0f} | {_ms((b or {}).get('cpu_ms_per_request'))} |"
        )
    if (m.get("tracing") or {}).get("exports"):
        lines += [
            "",
            "The 'routed_traced' row is 'routed' with every request traced and its spans sent over "
            "OTLP, which is OpenTelemetry's wire format, to a sink that drops them.",
        ]
    embedding = m.get("embedding") or {}
    if embedding.get("measured"):
        ms = embedding["ms"]
        lines += [
            "",
            f"Embedding one routing text with `{embedding['model']}` took {ms['p50']:.2f} ms at p50 and {ms['p99']:.2f} ms at p99.",
        ]
    return lines


def parity_block(summary: dict[str, Any]) -> list[str]:
    """Each case of the parity check, with how many of its requests were the same routed and pinned."""
    m = summary["metrics"]
    lines = [
        f"{_measured_at('parity', summary)} Each case ran routed and pinned "
        f"on gateways whose app allows one model, and {m['identical']} of its {m['requests']} "
        "requests were the same byte for byte, apart from each request's own trace headers.",
        "",
        "| adapter | case | requests | the same | cache breakpoints | cache keys | streams | tool results |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in m["rows"]:
        lines.append(
            f"| {r['adapter']} | {r['what']} | {r['requests']} | {r['identical']} "
            f"| {r['cache_breakpoints']} | {r['cache_keys']} | {r['streams']} | {r['tool_results']} |"
        )
    return lines


def _each(row: dict[str, Any], field: str) -> str:
    """A cost of some tasks as cents for each of them."""
    return f"{100 * row[field] / row['tasks']:.2f}" if row["tasks"] else ""


def _tau_tables(m: dict[str, Any]) -> list[list[str]]:
    """What each arm of tau-bench solved and cost, in all and by domain, and the model that the
    router serves in each domain by what it learned."""
    arms: list[dict[str, Any]] = m["arms"]
    names = {a["arm"]: model_name(a["arm"]) if "/" in a["arm"] else f"'{a['arm']}'" for a in arms}
    totals = [
        "| Agent | Tasks | Solved [95% interval] | Cents a task | Customer, cents a task "
        "| Judge, cents a task | Steps a task | Model time, seconds a task |",
        "|---|---|---|---|---|---|---|---|",
        *(
            f"| {names[a['arm']]} | {a['tasks']} | {_solved(a)} | {_each(a, 'cost_usd')} "
            f"| {_each(a, 'customer_usd')} | {_each(a, 'judge_usd')} "
            f"| {_cell(a['steps_per_task'], 1)} | {_cell(a['seconds_per_task'], 1)} |"
            for a in arms
        ),
    ]
    domains = [str(d["domain"]) for d in arms[0]["domains"]]
    by_domain = [
        "| Agent | " + " | ".join(f"{d}, solved | {d}, cents a task" for d in domains) + " |",
        "|---|" + "---|---|" * len(domains),
        *(
            f"| {names[a['arm']]} | "
            + " | ".join(
                f"{d['passed']} of {d['tasks']} | {_each(d, 'cost_usd')}" for d in a["domains"]
            )
            + " |"
            for a in arms
        ),
    ]
    beside = model_name(m["rule"]["beside"])
    served = [
        f"| Domain | Served with the floor beside {beside} | Served with the default floor "
        "| Estimated to solve |",
        "|---|---|---|---|",
        *(
            f"| {c['domain']} | {model_name(c['serves'])} | {model_name(c['default_serves'])} | "
            + ", ".join(
                f"{model_name(e['model'])} {e['q']:.2f}"
                for e in sorted(c["estimates"], key=lambda e: (-e["q"], e["model"]))
            )
            + " |"
            for c in m["choices"]
        ),
    ]
    return [totals, by_domain, served]


def _by_domain(models: dict[str, str]) -> str:
    """Which model each domain has, as prose, such as 'GPT-6 Luna in retail and ...'."""
    if len(set(models.values())) == 1:
        return f"{model_name(next(iter(models.values())))} in every domain"
    parts = [f"{model_name(model)} in {domain}" for domain, model in models.items()]
    return f"{', '.join(parts[:-1])} and {parts[-1]}"


def tau_block(summary: dict[str, Any], folder: str) -> list[str]:
    """A part of the test on tau-bench, with what the router learned or whether it won (M36)."""
    m = summary["metrics"]
    totals, by_domain, served = _tau_tables(m)
    singles = [a for a in m["arms"] if "alone" in a]
    beside, customer = model_name(m["rule"]["beside"]), model_name(m["customer"])
    intro = _measured_at("tau-bench", summary, folder)
    tables = ["", *totals, "", *by_domain, "", *served]
    if m["part"] == "learn":
        lines = [
            f"{intro} Each of {len(singles)} models served the customers of the same {m['tasks']} "
            "tasks alone, and the router was told how each conversation ended. The customer was "
            f"always {customer}, whose cost is counted apart from the agent's.",
            *tables,
        ]
        if m["one_model"]:
            lines += [
                "",
                "By these labels one model should serve all three domains, so routing had nothing "
                "to win here, and by the plan of ADR 0051 the test was not played.",
            ]
        return lines
    lines = [
        f"{intro} The same {len(singles)} models and the router, which had learned from the other "
        f"half of the benchmark, served the customers of {m['tasks']} tasks that it had not seen, "
        f"and nothing was labelled. The customer was always {customer}.",
        *tables,
    ]
    verdict = m.get("verdict")
    if verdict is None:
        return lines
    [routed] = verdict["routed"]
    best = next(a for a in m["arms"] if a["arm"] == verdict["arm"])
    plain, split = m["default_floor"], m["best_split"]
    saved = routed["saved"]
    return [
        *lines,
        "",
        f"The router {'won' if routed['won'] else 'did not win'} by the rule of ADR 0051, which "
        f"asks that it solve at most {verdict['fewer']} tasks fewer than the best single model and "
        f"cost at least {verdict['saving']:.0%} less. That model was {model_name(verdict['model'])}, "
        f"which solved {best['passed']}, and the router solved {routed['passed']} and cost "
        f"{abs(saved):.0%} {'less' if saved >= 0 else 'more'}. With the default floor in place of "
        f"one beside {beside} it would have served {_by_domain(plain['models'])}, which by their "
        f"own runs solve {plain['passed']} at {_each({**plain, 'tasks': m['tasks']}, 'cost_usd')} "
        "cents a task. The cheapest split that someone who knew every result could have picked is "
        f"{_by_domain(split['models'])}, which solves {split['passed']} at "
        f"{_each({**split, 'tasks': m['tasks']}, 'cost_usd')} cents a task.",
    ]


def _signs_table(m: dict[str, Any]) -> list[str]:
    return [
        "| sign | mean when solved | mean when failed | a failed session shows more [95% interval] |",
        "|---|---|---|---|",
        *(
            f"| {name} | {s['solved_mean']:.2f} | {s['failed_mean']:.2f} "
            f"| {_rate(s['failed_shows_more'])} |"
            for name, s in m["signs"].items()
        ),
    ]


def _latency_table(m: dict[str, Any]) -> list[str]:
    rows = [
        f"| {model_name(r['model'])} | {r['tested']} | {r['took_s']:.1f} | {r['wrote']:.0f} "
        f"| {r['guess']['off']:.0%} | {r['prior']['off']:.0%} | {r['ledger']['off']:.0%} "
        f"| {r['guess']['off_s']:.1f} | {r['ledger']['off_s']:.1f} "
        f"| {r['latency_prior']['ttft_ms_p50']:.0f} | {r['latency_prior']['output_tps_p50']:.0f} |"
        for r in m["models"]
    ]
    return [
        "| Model | Calls tested | Typical call, s | Tokens written | One guess for all, typical "
        "error | Prior | Ledger's line | One guess for all, mean error in s | Ledger's line "
        "| New prior, ms to the first token | Tokens a second |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
        *rows,
    ]


def latency_block(summary: dict[str, Any]) -> list[str]:
    """How far off the time we predict for a hosted call is, before and after it is learned (M37)."""
    m = summary["metrics"]
    off = m["typical_off"]
    return [
        f"{_measured_at('latency', summary)} The finished calls that this machine's ledgers hold "
        f"were read in the order they were made, {m['calls']:,} of them, and each estimate was "
        "tested on the later half of every model's calls. The one guess for all models was "
        "800 ms to the first token, 60 tokens a second and a little for the prompt, the prior is "
        f"a line fitted to the last {m['prior_calls']} calls of the earlier half, and the "
        f"ledger's line is fitted to the {m['window']} calls before the one it is tested on. A "
        "typical error is the middle one, as a share of the time that the call took.",
        "",
        *_latency_table(m),
        "",
        f"For the middle model the typical error falls from {off['guess']:.0%} to "
        f"{off['ledger']:.0%}. These errors take the length of the answer as known, which it is "
        "not when a request is routed. With the length that the catalog expects they are "
        f"{off['guess_expected']:.0%} before and {off['ledger_expected']:.0%} after, so what is "
        "left comes from guessing how much a model will write.",
    ]


def signs_block(summary: dict[str, Any]) -> list[str]:
    """How much of each sign of trouble the solved and the failed sessions of one model showed."""
    m = summary["metrics"]
    moved = m["would_move"]
    return [
        f"{_measured_at('signs', summary)} The arm {m['arm']} of run `{m['run_id']}` had "
        f"`{m['model']}` play {m['sessions']} sessions alone, of which it solved {m['solved']}, and "
        "each sign was counted at a session's last request. The escalation arm's thresholds would "
        f"have moved {moved['solved']} of the {m['solved']} solved sessions and {moved['failed']} "
        f"of the {m['failed']} failed ones. A sign that says nothing about failing would show "
        "more in the failed session of a pair half of the time, with a tie counting as half.",
        "",
        *_signs_table(m),
    ]


def _count(value: float) -> str:
    """A count that is an average over passes, without decimals when it is whole."""
    return f"{value:.0f}" if value == round(value) else f"{value:.1f}"


def _finish_row(name: str, c: dict[str, Any], half: str) -> str:
    return (
        f"| {name} | {half} | {_count(c['caught'])} of {c['failed']} "
        f"| {_count(c['flagged'])} of {c['solved']} | {100 * c['check_cost_usd']:.3f} "
        f"| {_count(c['solved_at_best'])} of {c['sessions']} "
        f"| {100 * c['cost_per_task_usd']:.2f} |"
    )


def _finish_tables(m: dict[str, Any]) -> list[str]:
    """What each check caught and flagged on the first tasks, and the chosen one on the others,
    beside what the model to beat solved and cost on the same tasks."""
    lines = [
        "| check | tasks | failed sessions caught | solved sessions flagged "
        "| cents a check | solved at best | cents a task |",
        "|---|---|---|---|---|---|---|",
    ]
    halves = (("choose", "to choose on"), ("confirm", "to confirm on"))
    for half, said in halves:
        found = m[half]
        for c in found.get("checks") or [{"check": m["chosen"], **found["check"]}]:
            lines.append(_finish_row(c["check"], c, said))
        rival, sessions = found["to_beat"], (found.get("checks") or [found["check"]])[0]["sessions"]
        lines.append(
            f"| `{m['to_beat']}` alone | {said} | - | - | - | {rival['solved']} of {sessions} "
            f"| {100 * rival['cost_per_task_usd']:.2f} |"
        )
    return lines


def finish_block(summary: dict[str, Any]) -> list[str]:
    """Whether a check at a session's end would catch the ones that the cheap model failed."""
    m = summary["metrics"]
    c, rival = m["confirm"]["check"], m["confirm"]["to_beat"]
    verdict = (
        "so a live run was earned."
        if m["earned"]
        else "so it cannot match that model for less, and no live run was bought."
    )
    return [
        f"{_measured_at('finish', summary)} Each check read the end of sessions that "
        f"`{m['model']}` played alone in run `{m['run_id']}`, {m['passes']} times each. The one "
        f"chosen, '{m['chosen']}', then caught {_count(c['caught'])} of the {c['failed']} failed "
        f"sessions on the tasks it was not chosen on, and flagged {_count(c['flagged'])} of the "
        f"{c['solved']} solved ones. If every session it moves were solved, {_count(c['solved_at_best'])} "
        f"of the {c['sessions']} would be, for about {100 * c['cost_per_task_usd']:.2f} cents a "
        f"task, where `{m['to_beat']}` alone solved {rival['solved']} for "
        f"{100 * rival['cost_per_task_usd']:.2f}, {verdict}",
        "",
        *_finish_tables(m),
    ]


def _rule_cells(rule: dict[str, Any], now: str) -> str:
    whose = "the role's own record" if rule["family_certainty"] == "own" else "the whole task"
    used = ", as the router does" if rule["rule"] == now else ""
    return f"| {rule['count']} | {rule['family_min']} | {whose}{used} "


def _labels_tables(m: dict[str, Any]) -> list[str]:
    """What each rule for counting labels sent where, once with half of every role learned and
    once with a new role that the router has seen only a few sessions of."""
    rules: list[dict[str, Any]] = m["rules"]
    floors = [(name, f"0.{name.removeprefix('floor_')}") for name in rules[0]["halves"]]
    after = rules[0]["new_role"][floors[0][0]]
    seen = sorted(int(name.removeprefix("after_")) for name in after)
    head = "| Floor | A label for each | Role used from | As sure as |"
    lines = [
        f"{head} Tasks solved | In the worst draws | Cents a task |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, floor in floors:
        for rule in rules:
            half = rule["halves"][name]
            lines.append(
                f"| {floor} {_rule_cells(rule, m['now'])}| {half['solved']:.1%} "
                f"| {half['low']:.0%} "
                f"| {100 * half['cost_per_task_usd']:.2f} |"
            )
    lines += [
        "",
        f"{head} " + " | ".join(str(n) for n in seen) + " |",
        "|---|---|---|---|" + "---|" * len(seen),
    ]
    for name, floor in floors:
        for rule in rules:
            by_seen = rule["new_role"][name]
            cells = " | ".join(f"{by_seen[f'after_{n}']['solved']:.0%}" for n in seen)
            lines.append(f"| {floor} {_rule_cells(rule, m['now'])}| {cells} |")
    return lines


def labels_block(summary: dict[str, Any]) -> list[str]:
    """How fast the router learns which model an agent role needs under several rules (M32)."""
    m = summary["metrics"]
    each = [
        f"{model_name(model)} alone solved {r['solved']:.1%} for "
        f"{100 * r['cost_per_task_usd']:.2f} cents a task"
        for model, r in m["models"].items()
    ]
    tables = _labels_tables(m)
    gap = tables.index("")
    return [
        f"**{TITLES['labels']}.** Replayed in run `{summary['run_id']}` at commit "
        f"`{str(summary.get('git_sha') or '')[:7]}`, from published results and without calling "
        f"a model. On the {m['tasks']} tasks of {m['known_roles'] + 1} roles, "
        f"{', '.join(each[:-1])} and {each[-1]}. In the first table the router learned from a "
        "random half of each role's tasks and chose a model for the other half, "
        f"{m['draws']} times over, and the worst draws are the worst twentieth of them.",
        "",
        *tables[:gap],
        "",
        f"In the second it had learned every task of the {m['known_roles']} known roles and then "
        "met a new and harder one, and the table shows the share of that role's other tasks "
        "solved by the model it chose after the number of sessions that heads each column.",
        "",
        *tables[gap + 1 :],
    ]


def _cold_start_tables(m: dict[str, Any]) -> list[str]:
    """What a new install's first sessions came to under each rule, and how its cost fell."""
    first, rest = m["sessions"]["first"], m["sessions"]["all"] - m["sessions"]["first"]
    lines = [
        f"| Rule | Policy | Floor | First {first} solved | Failed | In the worst draws "
        f"| Cents a task | Trials | Next {rest} solved | Cents a task | Beats one model |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in m["rules"]:
        a, b = r["first"], r["next"]
        lines.append(
            f"| {r['says']} | {r['policy']} | {r['floor']:.2f} | {a['solved']:.1%} "
            f"| {a['failed']:.1f} | {a['failed_high']} | {100 * a['cost_per_session_usd']:.2f} "
            f"| {a['tried']:.0f} | {b['solved']:.1%} | {100 * b['cost_per_session_usd']:.2f} "
            f"| {r['beats_single']:.0%} |"
        )
    block = m["sessions"]["block"]
    ends = range(block, m["sessions"]["all"] + 1, block)
    lines += [
        "",
        "| Sessions so far | " + " | ".join(str(end) for end in ends) + " |",
        "|---|" + "---|" * len(ends),
    ]
    # The last two rules are the default, without trials and with them.
    for r in m["rules"][-2:]:
        curve = [100 * r["curve"][f"to_{end}"]["cost_per_session_usd"] for end in ends]
        cells = " | ".join(f"{cents:.2f}" for cents in curve)
        lines.append(f"| {r['says']}, cents a task | {cells} |")
    return lines


def _points(fewer: float) -> str:
    """How many points of the tasks a rule solved beyond or under one model alone."""
    if abs(fewer) < 0.05:
        return "as many"
    return f"{abs(fewer):.1f} {'fewer' if fewer > 0 else 'more'}"


def _situation_table(m: dict[str, Any]) -> list[str]:
    """What the rules to compare came to in each situation, beside the best single model. Each rule
    has a column, and a row for an app without trials and one for an app with them."""
    columns: dict[str, str] = {}
    for r in m["situations"][0]["rules"]:
        says = str(r["says"]).partition(",")[0]
        columns.setdefault(str(r["rule"]).removesuffix("_try"), says[0].upper() + says[1:])
    lines = [
        f"| Situation | Trials | {' | '.join(columns.values())} | Its cost in most draws |",
        "|---|---|" + "---|" * (len(columns) + 1),
    ]
    for s in m["situations"]:
        rules = {r["rule"]: r for r in s["rules"]}
        for tries, suffix in (("without", ""), ("with", "_try")):
            each = [rules.get(name + suffix) for name in columns]
            cells = [
                f"{r['times_single']:.2f} times, {_points(r['points_fewer'])}" if r else ""
                for r in each
            ]
            last = each[-1]
            most = f"{last['times_low']:.2f} to {last['times_high']:.2f}" if last else ""
            lines.append(f"| {s['says']} | {tries} | {' | '.join(cells)} | {most} |")
    return lines


def _checks_table(m: dict[str, Any]) -> list[str]:
    """What the owner asked of the default rule, and what it came to (M39, M40 and M43)."""
    each = ("checks", "fading_checks", "prompt_checks")
    found: list[dict[str, Any]] = [c for name in each for c in m.get(name) or []]
    if not found:
        return []
    return [
        "",
        "| What the owner asked for | Limit | It comes to | Met |",
        "|---|---|---|---|",
        *(
            f"| {c['says']} | {c['how']} {c['limit']:.2f} "
            f"| {'it stays' if c['value'] is None else format(c['value'], '.2f')} "
            f"| {'yes' if c['met'] else 'no'} |"
            for c in found
        ),
    ]


def _situations(m: dict[str, Any]) -> list[str]:
    """What the rules to compare do in the two situations that a review found, and what the default
    costs where only a dearer model is good enough, in words and as a table (M39)."""
    if not m.get("situations"):
        return []
    late = next((s["before"] for s in m["situations"] if s["before"]), 0)
    known = next((s["known"] for s in m["situations"] if s["known"]), 0)
    single = model_name(m["single"]["model"])
    checks: list[dict[str, Any]] = m.get("checks") or []
    said: list[str] = []
    if checks:
        met, limits = sum(bool(c["met"]) for c in checks), m["limits"]
        said = [
            "",
            "Before the rule of `v1.2.1` was written, the owner asked it to cost at most "
            f"{limits['without']:.1f} times the one model in the first four situations without "
            f"trials and less than it with them, to solve at most {limits['points']:.0f} points "
            "fewer where no model reaches the floor, and to cost no more on a fresh install than "
            f"the rule of `v1.2.0` and fail at most {limits['tasks']:.0f} more tasks. The default "
            f"meets {met} of these {len(checks)} limits.",
        ]
    return [
        "",
        "An empty ledger and work that a cheap model can do are only one way to begin, so some of "
        f"the rules also play other situations, over {m['sessions']['first']} sessions and "
        f"{m['draws']} times each. The first four are those in which a review found that the rule "
        "of `v1.2.0` overspends. In two of them no model reaches the floor. Their sessions come "
        "from the three domains of tau-bench, a public benchmark of agents, where each of the "
        "three cheapest models solves as many as it did in both published halves of our test, and "
        f"the dearer ones, which nobody played there, are taken to cost as much more than {single} "
        "as they did on AgentLoop's hard tasks. In the other two a cheaper model arrives after a "
        f"dearer one has proved itself, either because the first {late} sessions, which are not "
        "counted, had an Anthropic key alone, or because the ledger comes from `v1.1.0` and holds "
        f"{known} solved sessions of each role for Claude Fable 5.2 and nothing else. The last "
        "three are tau-bench's sessions again, where only the dearer models are good enough. Each "
        f"cell says what a task cost beside {single} alone, and how many more or fewer points of "
        "the tasks were solved, and the last column leaves out the cheapest and the dearest "
        "twentieth of the draws.",
        "",
        *_situation_table(m),
        *said,
    ]


def _until(failures: int | None) -> str:
    return "it stays" if failures is None else str(failures)


def _changes(m: dict[str, Any]) -> list[str]:
    """What the router does once a model stops doing what it has learned of it, and what it costs
    to forget where nothing changes, in words and as two tables (ADR 0054)."""
    found: list[dict[str, Any]] = m.get("changes") or []
    worse = [c for c in found if c["solves"] is not None and c["rules"][0]["left"]]
    rest = [c for c in found if c not in worse]
    single, first = model_name(m["single"]["model"]), m["sessions"]["first"]
    lines: list[str] = []
    if worse:
        fades = next((r for r in m["rules"] if r["max_labels"]), None)
        forgets = (
            "Under the rule of `v1.2.1` a label counts for ever, where the default counts a "
            f"model's last {fades['max_labels']} on each role, and none that is older than "
            f"{fades['max_age_days']} days. An install has {m['sessions']['a_day']} sessions a day "
            "unless its name says otherwise. "
            if fades
            else ""
        )
        lines += [
            "",
            "All of this plays models that go on as they began. The next situations change one on "
            "the way, on the mix of a fresh install, and for an app that lets the router try "
            "cheaper models. The model is GPT-6 Luna, the cheapest, which serves the easy roles by "
            f"then and gets worse at them. {forgets}The table says how many of a role's sessions "
            "fail before the router picks another model for it, in the median and in the worst "
            "twentieth of all roles and draws, how many roles never leave in the "
            f"{worse[0]['after']} sessions after the change, and what the first {first} of those "
            f"come to beside {single} alone.",
            "",
            "| What changes | Rule | Failures until a role leaves | In the worst twentieth "
            f"| Roles that stay | Failed of the next {first} | By {single} | Times its cost |",
            "|---|---|---|---|---|---|---|---|",
            *(
                f"| {c['says']} | {r['says']} | {_until(r['left']['median'])} "
                f"| {_until(r['left']['high'])} | {r['left']['stayed']:.0%} "
                f"| {r['soon']['failed']:.0f} | {c['single']['soon']['failed']:.0f} "
                f"| {r['soon']['times_single']:.2f} |"
                for c in worse
                for r in c["rules"]
            ),
        ]
    if rest:
        lines += [
            "",
            "The last situations are a model that gets better, and some in which nothing changes, "
            "which say what it costs to forget. The last two columns say how many of the sessions "
            "GPT-6 Luna served in either half of them, out of those of the hard role where it "
            "gets better at that and of the easy roles in the others.",
            "",
            f"| Situation | Rule | Sessions | Failed | By {single} | Times its cost "
            "| GPT-6 Luna serves, first half | Second half |",
            "|---|---|---|---|---|---|---|---|",
            *(
                f"| {c['says']} | {r['says']} | {c['after']:,} | {r['failed']:.0f} "
                f"| {c['single']['failed']:.0f} | {r['times_single']:.2f} "
                f"| {r['serves']['first_half']:.0%} | {r['serves']['second_half']:.0%} |"
                for c in rest
                for r in c["rules"]
            ),
        ]
    checks: list[dict[str, Any]] = m.get("fading_checks") or []
    if checks:
        limits = m["limits"]
        lines += [
            "",
            "Before the rule was written, the owner asked that a role leaves a model that got "
            f"worse after at most {limits['leaves']:.0f} failures in the median and "
            f"{limits['leaves_late']:.0f} in the worst twentieth, that a fresh install costs at "
            f"most {limits['more_cost'] - 1:.0%} more than under the rule of `v1.2.1` and fails at "
            f"most {limits['more_failed']:.0f} more of its sessions, and that a model that gets "
            f"better serves at least {limits['comes_back']:.0%} of the role once its old failures "
            "have lapsed, which they have by the second half of those sessions. The default meets "
            f"{sum(bool(c['met']) for c in checks)} of these {len(checks)} limits.",
        ]
    return lines


def _warned(way: dict[str, Any]) -> str:
    if not way.get("warned"):
        return "never"
    return f"{way['warned']:.0%} of draws, by session {way['warned_by']}"


def _prompts(m: dict[str, Any]) -> list[str]:
    """What the default rule makes of prompts that hold something new with every session, by how the
    router knows their roles, in words and as a table (ADR 0056)."""
    found: list[dict[str, Any]] = m.get("prompts") or []
    if not found:
        return []
    first, every = m["sessions"]["first"], m["sessions"]["all"]
    lines = [
        "",
        "So far a role sends the same prompt every time, which few apps do. Here the same mix "
        "comes with prompts that hold something new with every session, and the default rule "
        "serves it for an app that lets the router try cheaper models. `v1.2.1` knew a role by a "
        "hash of the whole prompt, in which only the digits may change, where the default goes by "
        "what stays the same in the prompts of an app. The table says how many of the "
        f"{every} sessions fail, how many of them in the last {every - first}, what a session "
        "costs, how many names the router ends up with for the roles, how many sessions count for "
        "a name that stands mostly for another role, and whether the gateway warns the operator "
        "that it can't recognize the roles, which `v1.2.1` never did, and by which session.",
        "",
        "| What the prompts hold | A role is known by | Failed | In the worst draws "
        f"| In the last {every - first} | Cents a session | Names | Mixed up | Warned |",
        "|---|---|---|---|---|---|---|---|---|",
        *(
            f"| {p['says']} | {w['says']} | {w['failed']:.1f} | {w['failed_high']} "
            f"| {w['failed_last']:.1f} | {100 * w['cost_per_session_usd']:.2f} "
            f"| {w['names']:.0f} | {w['mixed']:.0f} | {_warned(w)} |"
            for p in found
            for w in p["ways"]
        ),
    ]
    if checks := m.get("prompt_checks") or []:
        limits = m["limits"]
        lines += [
            "",
            "Before the rule was written, the owner asked that with a name or a date in the prompt "
            f"at most {limits['changes_failed']:.0f} more sessions fail than with the same prompt "
            f"every time, at a cost within {limits['changes_cost'] - 1:.0%} of it, that no session "
            "of six roles with the same tools counts for another of them, that nothing changes for "
            "a prompt that is always the same, that an app whose prompts share nothing is warned "
            f"within {limits['warned_by']} sessions and one whose prompts never change is not. The "
            "default meets "
            f"{sum(bool(c['met']) for c in checks)} of these {len(checks)} limits.",
        ]
    return lines


def cold_start_block(summary: dict[str, Any]) -> list[str]:
    """How a new install serves its first sessions under several rules (M35), how some of them do in
    the situations of M39, what they make of a model that changes (ADR 0054), and what the default
    makes of prompts that do (ADR 0056)."""
    m = summary["metrics"]
    s, single, beating = m["sessions"], m["single"], m["beating"]
    tables = _cold_start_tables(m)
    gap = tables.index("")
    return [
        f"**{TITLES['cold-start']}.** Replayed in run `{summary['run_id']}` at commit "
        f"`{str(summary.get('git_sha') or '')[:7]}`, from published results and without calling "
        f"a model. An install with an empty ledger gets {s['first']} sessions, {s['easy']} of "
        f"them from {s['easy_roles']} easy roles and {s['hard']} from a hard one, and then the "
        f"same mix again, {m['draws']} times over. The router serves each session whole, learns "
        "how it ended, and a model solves as many as it did alone in the published runs. "
        f"{model_name(single['model'])} alone solved {single['solved']:.1%} of the first "
        f"{s['first']} for {100 * single['cost_per_session_usd']:.2f} cents a task. The worst "
        "draws are the worst twentieth of them, and the last column is the share of draws in "
        f"which the router cost at least {beating['saving']:.0%} less than that model and solved "
        f"at most {beating['fewer']} fewer.",
        "",
        *tables[:gap],
        "",
        f"This is how the cost of a task falls as the sessions go by, over each {s['block']}.",
        "",
        *tables[gap + 1 :],
        *_situations(m),
        *_changes(m),
        *_prompts(m),
    ]


def _cents(part: dict[str, Any]) -> str:
    each = part["cost_per_session_usd"]
    return "" if each is None else f"{100 * each:.2f}"


def new_install_tables(m: dict[str, Any]) -> list[list[str]]:
    """What a new install and one model alone came to, by block of sessions and by role."""
    new, single = m["arms"]
    names = {new["arm"]: "a new install", single["arm"]: f"{model_name(m['single'])} alone"}
    totals = [
        "| Gateway | Tasks | Solved [95% interval] | Cents a task | Trials |",
        "|---|---|---|---|---|",
        *(
            f"| {names[a['arm']]} | {a['tasks']} | {_solved(a)} | {_cents(a)} | {a['tried']} |"
            for a in (new, single)
        ),
    ]
    # A saved summary sorts the names of a mapping, so the blocks are put back in their order.
    ends = sorted(new["curve"], key=lambda name: int(name.removeprefix("to_")))
    curve = [
        "| Sessions so far | " + " | ".join(e.removeprefix("to_") for e in ends) + " |",
        "|---|" + "---|" * len(ends),
    ]
    for arm in (new, single):
        parts = [arm["curve"].get(e) for e in ends]
        curve += [
            f"| {names[arm['arm']]}, cents a task | "
            + " | ".join("" if p is None else _cents(p) for p in parts)
            + " |",
            f"| {names[arm['arm']]}, failed | "
            + " | ".join("" if p is None else str(p["tasks"] - p["passed"]) for p in parts)
            + " |",
        ]
    # Both played the same tasks, so their ratio does not move with how hard a block's tasks were.
    beside_single = [
        mine["cost_usd"] / theirs["cost_usd"] if mine and theirs and theirs["cost_usd"] else None
        for mine, theirs in ((new["curve"].get(e), single["curve"].get(e)) for e in ends)
    ]
    curve.append(
        f"| {names[new['arm']]}, share of what {names[single['arm']]} cost | "
        + " | ".join("" if share is None else f"{share:.0%}" for share in beside_single)
        + " |"
    )
    other = {r["role"]: r for r in single["roles"]}
    roles = [
        f"| Role | Tasks | Solved | By {names[single['arm']]} | Cents a task "
        f"| Of {names[single['arm']]} | Trials | Serves at the end | Sessions by model |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in new["roles"]:
        beside = other.get(r["role"])
        by_model = ", ".join(
            f"{model_name(model)} {n}"
            for model, n in sorted(r["served_by"].items(), key=lambda kv: (-kv[1], kv[0]))
        )
        roles.append(
            f"| {r['role']} | {r['tasks']} | {r['passed']} | {beside['passed'] if beside else ''} "
            f"| {_cents(r)} | {_cents(beside) if beside else ''} | {r['tried']} "
            f"| {model_name(r['serves']) if r['serves'] else ''} | {by_model} |"
        )
    return [totals, curve, roles]


def new_install_block(summary: dict[str, Any], folder: str | None = None) -> list[str]:
    """A live test of what a new install learns, with its verdict and its learning curve, where the
    single model played beside it (M35) or had played the same tasks before (M41)."""
    m, key = summary["metrics"], str(summary["experiment"])
    totals, curve, roles = new_install_tables(m)
    verdict, single, then = m.get("verdict"), model_name(m["single"]), m.get("beside")
    # The tasks that a saved run had played before are new to the router and not to us.
    new = "new tasks" if then is None else "tasks"
    work = "tasks of tau-bench" if key == "tau-bench" else f"{new} of AgentLoop"
    played = (
        f"{_measured_at(key, summary, folder)} A gateway with an empty ledger played {m['tasks']} "
        f"{work} and was told how each ended, "
    )
    if then is None:
        played += (
            f"beside one that can call {single} and no other, on the same tasks in the same order "
            "at the same time."
        )
    else:
        played += (
            "with the default config and with `explore` on for its app. It is compared with what "
            f"{single} alone did with the same tasks in {then['runs']}, the last of which ended on "
            f"{then['played_on']}."
            if " and " in then["runs"]
            else "with the default config and with `explore` on for its app. It is compared with "
            f"what {single} alone did with the same tasks in run {then['runs']} on "
            f"{then['played_on']}."
        )
    lines = [
        f"{played} A trial is a session that the router gave, whole, to a cheaper model that had "
        "not proved itself yet.",
        "",
        *totals,
    ]
    if verdict is not None:
        came = "won" if verdict["won"] else "did not win"
        asks = f"at least {verdict['saving']:.0%} less" if verdict["saving"] else "no more"
        lines += [
            "",
            f"The new install {came} by the rule of {'ADR 0050' if then is None else 'ADR 0055'}, "
            f"which asks that it cost {asks} and solve at most {verdict['fewer']} fewer. It cost "
            f"{abs(verdict['saved']):.0%} {'less' if verdict['saved'] >= 0 else 'more'} and solved "
            f"{abs(verdict['solved_fewer'])} {'fewer' if verdict['solved_fewer'] >= 0 else 'more'}.",
        ]
    return [
        *lines,
        "",
        f"This is the learning curve, over each {m['block']} sessions.",
        "",
        *curve,
        "",
        "These are the roles, with which model served each at the end.",
        "",
        *roles,
    ]


def m17_block(summary: dict[str, Any]) -> list[str]:
    """The specialist against its base on the held-out items, with what it was trained on."""
    m = summary["metrics"]
    registered = m.get("registered") or {}
    lines = [
        f"{_measured_at('m17', summary)} The base `{m['base']}` answered the "
        f"{m['items']['train']} training items of `{m['family']}`, {m['verified']} of its "
        f"answers passed the family's scorer and trained the adapter `{m['adapter']}`, and both "
        f"answered the {m['items']['heldout']} held-out items.",
        "",
        "| model | acceptable on held-out items [95% interval] |",
        "|---|---|",
        *(
            f"| {r['model']} | {r['acceptable']:.1%} [{r['interval'][0]:.1%}, {r['interval'][1]:.1%}] |"
            for r in m["shares"]
        ),
    ]
    for d in m.get("differences", []):
        lines += [
            "",
            f"The adapter's difference from its base is {d['difference']:+.1%} "
            f"[{d['interval'][0]:+.1%}, {d['interval'][1]:+.1%}] on {d['items']} items, with a "
            f"McNemar p of {d['mcnemar_p']:.2f}, and it was "
            + (
                "registered."
                if registered.get("done")
                else f"not registered, because {registered.get('why')}."
            ),
        ]
    return lines


def e8_block(summary: dict[str, Any]) -> list[str]:
    m = summary["metrics"]
    lines = [
        f"**{TITLES['e8']}.** Simulated in run `{summary['run_id']}` at commit "
        f"`{str(summary.get('git_sha') or '')[:7]}`, with a local backend that serves about "
        f"{m['capacity_rps']:.1f} requests a second and an interactive target of {m['target_ms']:g} ms "
        "to the first token.",
        "",
        "| policy | load | interactive p95 TTFT (ms) | share meeting targets | cost per request (USD) | served locally |",
        "|---|---|---|---|---|---|",
    ]
    for r in m["rows"]:
        lines.append(
            f"| {r['variant']} | {r['load']:g}x | {_cell(r['interactive_p95_ttft_ms'], 0)} "
            f"| {r['met_targets_share']:.1%} | {r['cost_per_request_usd']:.5f} | {r['local_share']:.0%} |"
        )
    return lines


def _rate(cell: dict[str, float]) -> str:
    return f"{cell['value']:.1%} [{cell['low']:.1%}, {cell['high']:.1%}]"


def _usd(value: float | None, digits: int = 4) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def _measured_at(key: str, summary: dict[str, Any], folder: str | None = None) -> str:
    kept = f", kept in `docs/results/{folder}/`" if folder and folder != key else ""
    return (
        f"**{TITLES[key]}.** Measured in run `{summary['run_id']}` at commit "
        f"`{str(summary.get('git_sha') or '')[:7]}`{kept}."
    )


def _captured_intro(c: dict[str, Any]) -> str:
    text = (
        f"It replayed {c['sessions']} sessions that the app '{c['app']}' ran, as the gateway "
        f"captured them, and scored the {c['scored']} of their {c['steps']} requests whose "
        "answers the app's verifier had accepted by whether the replayed answer made the same "
        "tool calls"
    )
    arms = c.get("arms") or c.get("variants") or []
    if arms and "outcome_rate" in arms[0]:
        text += (
            f", while the {arms[0]['checked']} requests that ended their step were also scored "
            "by their outcome, which is whether the replayed answer was right by the step's "
            "own rules, judged from the facts and tool results its request held"
        )
    return text + "."


def _solved(row: dict[str, Any]) -> str:
    """An AgentLoop arm's success rate, or that it never ran, which is no rate of zero."""
    return "not run" if row.get("tasks") == 0 else _rate(row["success_rate"])


def _p(value: float) -> str:
    """A p-value, which two decimals would show as zero when the difference is clear."""
    return "< 0.001" if value < 0.001 else f"{value:.3f}"


def _against(row: dict[str, Any], other: str) -> str:
    """How an arm and another fared on the same tasks, as the tasks only each solved and the
    p-value of McNemar's exact test, or a dash when they were not compared."""
    found = (row.get("paired") or {}).get(other)
    if not found:
        return "-"
    p = _p(found["p"])
    return f"+{found['this_only']} / -{found['other_only']}, p {p}"


def model_name(model: str) -> str:
    """A model's catalog ID as people write it, so 'openai/gpt-6.1-terra' is GPT-6.1 Terra."""
    first, *rest = model.rpartition("/")[2].split("-")
    if first == "gpt" and rest:
        first, rest = f"GPT-{rest[0]}", rest[1:]
    words = [first if first.startswith("GPT") else first.capitalize()]
    for part in rest:
        # A version such as 5-5 is one number whose parts the ID joins with a dash.
        if part.isdigit() and words[-1].isdigit():
            words[-1] += f".{part}"
        else:
            # A size such as e4b or 20b is written in capitals.
            words.append(
                part.upper() if part[-1:] == "b" and part[:-1][-1:].isdigit() else part.capitalize()
            )
    return " ".join(words)


def alone(row: dict[str, Any]) -> str | None:
    """The one model an arm of E7 played by itself, which a run from before M31 says only by the
    arm's name and the model that answered its steps, or None when a router chose."""
    if row.get("alone"):
        return str(row["alone"])
    models = list(row.get("steps_by_model") or {})
    return models[0] if str(row["arm"]).startswith("always_") and len(models) == 1 else None


def _played_by(row: dict[str, Any]) -> str:
    """Who played an arm, in words, from the models that answered its steps."""
    if model := alone(row):
        return f"{model_name(model)} alone"
    names = [model_name(m) for m in row.get("steps_by_model") or {}]
    if len(names) == 1:
        return f"'{row['arm']}', which sent every step to {names[0]}"
    if not names:
        return f"'{row['arm']}'"
    if len(names) == 2:
        return f"'{row['arm']}', which moved between {names[0]} and {names[1]}"
    return f"'{row['arm']}', which moved among {', '.join(names[:-1])} and {names[-1]}"


# What the docs call the tiers of AgentLoop's tasks that E7 has mixed, by their level.
TIERS = {"5": "easier tasks", "6": "hard tasks"}


def arms_table(summary: dict[str, Any]) -> list[str]:
    """Every arm of E7 that played a task, from the cheapest to the dearest, with what it cost
    a task and how many times what the model to beat cost on the tasks both played. A run that
    mixed two tiers of tasks also says what each arm solved on each, and at what cost."""
    m = summary["metrics"]
    # A run made to judge a router names the single model that its rule compares it with.
    beat = m.get("verdict") or m.get("to_beat") or {}
    title = f"Cost beside {model_name(beat['model'])}'s" if beat else "Cost beside the best"

    def beside(row: dict[str, Any]) -> str:
        if row["arm"] == beat.get("arm"):
            return "the model to beat"
        pair = (row.get("paired") or {}).get(beat.get("arm"))
        if not pair or not pair["other_cost_usd"]:
            return "-"
        times = f"{pair['this_cost_usd'] / pair['other_cost_usd']:.1f} times"
        return times if pair["tasks"] == m["tasks"] else f"{times}, on {pair['tasks']} tasks"

    def on_tier(row: dict[str, Any], tier: str) -> str:
        found = (row.get("by_level") or {}).get(tier)
        if not found:
            return "-"
        cents = 100 * found["cost_usd"] / found["tasks"]
        return f"{found['passed']} of {found['tasks']} at {cents:.2f} cents"

    rows = sorted(
        (r for r in m.get("arms") or [] if r["tasks"]), key=lambda r: r["cost_usd"] / r["tasks"]
    )
    tiers = sorted({tier for r in rows for tier in r.get("by_level") or {}})
    if len(tiers) < 2:
        tiers = []
    named = "".join(f" On the {TIERS.get(t, f'tasks of level {t}')} |" for t in tiers)
    return [
        f"| Played by | Tasks solved [95% interval] | Cents a task | {title} |{named}",
        "|---" * (4 + len(tiers)) + "|",
        *(
            f"| {_played_by(r)} | {r['passed']} of {r['tasks']} "
            f"[{r['success_rate']['low']:.0%}, {r['success_rate']['high']:.0%}] "
            f"| {100 * r['cost_usd'] / r['tasks']:.2f} | {beside(r)} |"
            + "".join(f" {on_tier(r, t)} |" for t in tiers)
            for r in rows
        ),
    ]


def _arm_name(row: dict[str, Any]) -> str:
    """An arm as the tables name it, which for one that played a single model says which."""
    model = row.get("alone")
    if not model:
        return str(row["arm"])
    return f"{model} alone" if model == row["arm"] else f"{row['arm']}, {model} alone"


def _kept(row: dict[str, Any]) -> str:
    """The sentence that says which runs an arm's tasks came from."""
    kept = row["kept"]
    # Runs published before ADR 0043 name the one run they carried on.
    runs = kept.get("runs") or {
        kept.get("run_id"): {"commit": kept.get("commit"), "tasks": kept["tasks"]}
    }
    counts = " and ".join(
        f"{found['tasks']} {'task' if found['tasks'] == 1 else 'tasks'} that run `{run}` "
        f"finished at commit `{found['commit']}`"
        for run, found in runs.items()
    )
    rest = ", and no more were bought for it" if kept.get("only") else ""
    return f"The arm {row['arm']} counts {counts}{rest}."


def _verdict(m: dict[str, Any]) -> list[str]:
    """Whether each router beat the best single model, by the rule set before the run."""
    v = m.get("verdict")
    if not v:
        return []
    results = " ".join(
        f"'{r['arm']}' solved {r['passed']} and "
        + (f"cost {r['saved']:.0%} less" if r["saved"] >= 0 else f"cost {-r['saved']:.0%} more")
        + (", so it won." if r["won"] else ", so it did not win.")
        for r in v["routed"]
        if r["saved"] is not None
    )
    return [
        "",
        f"A router wins by the rule of ADR 0045 when it solves at least {v['bar']} of the "
        f"{m['tasks']} tasks, which is {v['fewer']} fewer than the single model that solved the "
        f"most, and costs at least {v['saving']:.0%} less than the best single model, which is "
        f"the cheapest one that solved as many and is `{v['model']}` here. {results}".rstrip(),
    ]


def e7_block(summary: dict[str, Any], folder: str | None = None) -> list[str]:
    m = summary["metrics"]
    lines = [_measured_at("e7", summary, folder)]
    if m.get("arms"):
        others = {"always-cheap": "always_cheap", "always-frontier": "always_frontier"}
        if beat := m.get("to_beat"):
            others["the model to beat"] = beat["arm"]
            lines[0] += (
                f" The model to beat is `{beat['model']}`, which is the cheapest single model that "
                f"solved at least {beat['bar']} of the {m['tasks']} tasks."
            )
        lines += [
            "",
            "| arm | tasks | AgentLoop success [95% interval] | cost per task (USD) | cost per success (USD) "
            "| cascade escalations | sessions escalated "
            + "".join(f"| against {name} " for name in others)
            + "|",
            "|---" * (7 + len(others)) + "|",
            *(
                f"| {_arm_name(r)} | {r['tasks']} | {_solved(r)} "
                f"| {_usd(r['cost_usd'] / r['tasks'] if r['tasks'] else None)} "
                f"| {_usd(r['cost_per_success_usd'])} "
                f"| {r['escalations']} | {r.get('sessions_escalated', '-')} "
                + "".join(f"| {_against(r, other)} " for other in others.values())
                + "|"
                for r in m["arms"]
            ),
            *_verdict(m),
        ]
        for r in m["arms"]:
            if r.get("kept"):
                lines += ["", _kept(r)]
            if r.get("stopped"):
                lines += [
                    "",
                    f"The arm {r['arm']} stopped after {r['tasks']} of its {m['tasks']} tasks, "
                    f"because {r['stopped']}.",
                ]
    c = m.get("captured")
    if c and c["arms"] and "outcome_rate" in c["arms"][0]:
        lines += [
            "",
            _captured_intro(c),
            "",
            "| arm | right by the step's rules [95% interval] | agreement [95% interval] | cost per session (USD) | cost per right answer (USD) | errors |",
            "|---|---|---|---|---|---|",
            *(
                f"| {r['arm']} | {_rate(r['outcome_rate'])} | {_rate(r['agreement_rate'])} "
                f"| {_usd(r['cost_per_session_usd'])} | {_usd(r['cost_per_verified_usd'])} "
                f"| {r['errors']} |"
                for r in c["arms"]
            ),
        ]
    elif c:
        lines += [
            "",
            _captured_intro(c),
            "",
            "| arm | agreement [95% interval] | cost per session (USD) | cost per agreeing step (USD) | errors |",
            "|---|---|---|---|---|",
            *(
                f"| {r['arm']} | {_rate(r['agreement_rate'])} | {_usd(r['cost_per_session_usd'])} "
                f"| {_usd(r['cost_per_agreement_usd'])} | {r['errors']} |"
                for r in c["arms"]
            ),
        ]
    lines += [""] + [
        f"The arm {name} was skipped, because {why}." for name, why in m["skipped"].items()
    ]
    return lines


def e6_block(summary: dict[str, Any], folder: str | None = None) -> list[str]:
    m = summary["metrics"]
    lines = [_measured_at("e6", summary, folder)]
    for title, rows, rate in (
        ("AgentLoop success", m.get("variants"), "success_rate"),
        ("agreement", (m.get("captured") or {}).get("variants"), "agreement_rate"),
    ):
        if not rows:
            continue
        if rate == "agreement_rate":
            lines += ["", _captured_intro(m["captured"])]
        lines += [
            "",
            f"| variant | cost per session (USD) | cached share of input | {title} [95% interval] |",
            "|---|---|---|---|",
            *(
                f"| {r['variant']} | {_usd(r['cost_per_session_usd'], 5)} "
                f"| {r['cache_hit_rate']:.1%} | {_rate(r[rate])} |"
                for r in rows
            ),
        ]
    return lines


GPU_INTROS = {
    "e2": "It sent each workload to one server at each rate, where TTFT is the time to the first "
    "token, TPOT the time per output token after it, and the goodput share is the share of "
    "requests that met their latency targets.",
    "e3": "It served each form of one model in turn on the same GPU and compared it with the "
    "first form in the table on the same items, where an acceptable answer is one that its "
    "suite's scorer passed.",
    "e4": "It started the server once for each way of drafting tokens, where TPOT is the time "
    "per output token, the speedup compares it with no drafts, and the acceptance is the share "
    "of drafted tokens that the model kept.",
    "e9": "It compared a GPU's fixed cost an hour, at the throughput that E2 measured, with a "
    "hosted API's price for the same requests, where the break-even utilization is the share of "
    "the GPU's capacity above which serving the model ourselves costs less.",
}


def _forms_table(m: dict[str, Any]) -> list[str]:
    against = {(d["suite"], d["variant"]): d for d in m.get("differences", [])}
    per_gpu = {(g["suite"], g["model"]): g for g in m.get("per_gpu_second", [])}
    rows: list[str] = []
    for share in sorted(m["shares"], key=lambda r: (r["suite"], r["model"] != m["reference"])):
        key = (share["suite"], share["model"])
        d, g = against.get(key), per_gpu.get(key, {})
        low, high = share["interval"]
        rows.append(
            f"| {share['suite']} | {share['model']} | {share['n']} "
            f"| {share['acceptable']:.1%} [{low:.1%}, {high:.1%}] "
            + (
                f"| {d['difference']:+.1%} [{d['interval'][0]:+.1%}, {d['interval'][1]:+.1%}] "
                f"| {_p(d['mcnemar_p'])} "
                if d
                else "| - | - "
            )
            + f"| {_cell(g.get('acceptable_per_gpu_second'))} "
            f"| {_cell(g.get('acceptable_per_usd'), 0)} |"
        )
    return [
        "| suite | form | items | acceptable [95% interval] | against the reference "
        "[95% interval] | McNemar p | acceptable per GPU-second | acceptable per USD |",
        "|---|---|---|---|---|---|---|---|",
        *rows,
    ]


def _gpu_table(key: str, m: dict[str, Any]) -> list[str]:
    """The main numbers of an experiment that needs a GPU, for its report and the results page."""
    if key == "e2":
        return [
            "| workload | rate (req/s) | TTFT p50 (ms) | TPOT p50 (ms) | output tokens/s "
            "| goodput share |",
            "|---|---|---|---|---|---|",
            *(
                f"| {name} | {r['rate']:g} | {_cell(r.get('ttft_p50_ms'))} "
                f"| {_cell(r.get('tpot_p50_ms'))} | {_cell(r.get('output_tokens_per_s'), 0)} "
                f"| {_cell(r.get('goodput_share'))} |"
                for name, rows in m.get("workloads", {}).items()
                for r in rows
            ),
        ]
    if key == "e3":
        return _forms_table(m)
    if key == "e4":
        return [
            "| method | concurrency | TPOT p50 (ms) | speedup | acceptance |",
            "|---|---|---|---|---|",
            *(
                f"| {method} | {r['concurrency']} | {_cell(r.get('tpot_p50_ms'))} "
                f"| {_cell(r.get('speedup'))} | {_cell(r.get('acceptance_rate'))} |"
                for method, rows in sorted(
                    m.get("methods", {}).items(), key=lambda kv: kv[0] != "none"
                )
                for r in rows
            ),
        ]
    return [
        "| workload | hosted cost per request (USD) | break-even utilization "
        "| monthly requests at break-even |",
        "|---|---|---|---|",
        *(
            f"| {name} | {w['hosted_usd_per_request']:.6f} "
            f"| {_cell(w.get('break_even_utilization'), 3)} "
            f"| {_cell(w.get('monthly_requests'), 0)} |"
            if w is not None
            else f"| {name} | - | no rate that E2 sent met the latency targets | - |"
            for name, w in m.get("workloads", {}).items()
        ),
    ]


def gpu_block(summary: dict[str, Any]) -> list[str]:
    """A measured GPU experiment on the results page, with what its run left out."""
    key = str(summary["experiment"])
    notes = " ".join(f"{note.rstrip('.')}." for note in summary.get("notes", []))
    intro = f"{_measured_at(key, summary)} {GPU_INTROS[key]} {notes}".rstrip()
    return [intro, "", *_gpu_table(key, summary["metrics"])]


def readme_block(docs_root: Path = DOCS_RESULTS) -> str:
    runs: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for path in sorted(docs_root.glob("*/summary.json")):
        summary: dict[str, Any] = json.loads(path.read_text())
        runs.setdefault(str(summary["experiment"]), []).append((path.parent.name, summary))
    # The folder named after an experiment holds its published run, and another folder, such
    # as a run kept from before a change or a rerun of some of its arms, comes after it.
    for experiment, found in runs.items():
        found.sort(key=lambda kv: (kv[0] != experiment, kv[0]))
    summaries = {experiment: found[0][1] for experiment, found in runs.items()}
    lines = [
        "_Generated by `switchyard report docs` from `docs/results/*/summary.json`, never edited by hand._",
        "",
    ]
    if "e1" in summaries and summaries["e1"]["status"] == "measured":
        lines += [*e1_block(summaries["e1"]), ""]
    if "e8" in summaries and summaries["e8"]["status"] == "simulated":
        lines += [*e8_block(summaries["e8"]), ""]
    if "parity" in summaries and summaries["parity"]["status"] == "measured":
        lines += [*parity_block(summaries["parity"]), ""]
    if "signs" in summaries and summaries["signs"]["status"] == "measured":
        lines += [*signs_block(summaries["signs"]), ""]
    if "finish" in summaries and summaries["finish"]["status"] == "measured":
        lines += [*finish_block(summaries["finish"]), ""]
    if "labels" in summaries and summaries["labels"]["status"] == "simulated":
        lines += [*labels_block(summaries["labels"]), ""]
    if "cold-start" in summaries and summaries["cold-start"]["status"] == "simulated":
        lines += [*cold_start_block(summaries["cold-start"]), ""]
    for folder, summary in [*runs.get("new-install", []), *runs.get("tau-bench", [])]:
        if summary["status"] == "measured":
            block = new_install_block if "single" in summary["metrics"] else tau_block
            lines += [*block(summary, folder), ""]
    if "latency" in summaries and summaries["latency"]["status"] == "measured":
        lines += [*latency_block(summaries["latency"]), ""]
    for key in GPU_INTROS:
        if key in summaries and summaries[key]["status"] == "measured":
            lines += [*gpu_block(summaries[key]), ""]
    if "m17" in summaries and summaries["m17"]["status"] == "measured":
        lines += [*m17_block(summaries["m17"]), ""]
    for key, block in (("e6", e6_block), ("e7", e7_block)):
        for folder, summary in runs.get(key, []):
            if summary["status"] == "measured":
                lines += [*block(summary, folder), ""]
    waiting = [
        k
        for k in ("e2", "e3", "e4", "e6", "e7", "e9", "m17")
        if k in summaries and summaries[k]["status"] != "measured"
    ]
    if waiting:
        lines += ["| experiment | status |", "|---|---|"]
        for key in waiting:
            s = summaries[key]
            date = str(s.get("finished_at", ""))[:10]
            lines.append(
                f"| {TITLES[key]} | not measured yet, because it needs {NEEDS[key]}, and its pipeline "
                f"passed a dry run against the fake server on {date} |"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _cell(value: object, digits: int = 2) -> str:
    if value is None:
        return ""
    if isinstance(value, dict) and "median" in value:
        return f"{value['median']:.{digits}f}"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def report_markdown(summary: dict[str, Any]) -> str:
    """A run's report, with its status, hardware and notes and a table of its main numbers."""
    key = str(summary["experiment"])
    m = summary["metrics"]
    lines = [
        f"# {TITLES.get(key, key)}, run {summary['run_id']}",
        "",
        f"Status {summary['status']}, on {summary['hardware']}, at commit `{str(summary.get('git_sha') or '')[:7]}`.",
        "",
        *[f"- {note}" for note in summary.get("notes", [])],
        "",
    ]
    if key == "e1":
        lines += [
            "| config | concurrency | p50 (ms) | p99 (ms) | added p50 (ms) | added p99 (ms) | requests/s | CPU per request (ms) |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for p in m["points"]:
            lines.append(
                f"| {p['config']} | {p['concurrency']} | {_cell(p.get('p50_ms'))} | {_cell(p.get('p99_ms'))} "
                f"| {_cell(p.get('added_p50_ms'))} | {_cell(p.get('added_p99_ms'))} "
                f"| {_cell(p.get('requests_per_s'), 0)} | {_cell(p.get('cpu_ms_per_request'), 3)} |"
            )
    elif key in GPU_INTROS:
        lines += _gpu_table(key, m)
    elif key in ("e6", "e7"):
        lines += _agent_tables(key, m)
    elif key == "signs":
        lines += _signs_table(m)
    elif key == "finish":
        lines += _finish_tables(m)
    elif key == "labels":
        lines += _labels_tables(m)
    elif key == "cold-start":
        lines += [*_cold_start_tables(m), *_situations(m), *_changes(m), *_prompts(m)]
        lines += _checks_table(m)
    elif key in ("new-install", "tau-bench"):
        for table in new_install_tables(m) if "single" in m else _tau_tables(m):
            lines += [*table, ""]
    elif key == "latency":
        lines += _latency_table(m)
    elif key == "e8":
        lines += [
            "| policy | load | interactive p95 TTFT (ms) | met targets | cost per request (USD) | local share | local utilization |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in m.get("rows", []):
            lines.append(
                f"| {r['variant']} | {r['load']:g} | {_cell(r['interactive_p95_ttft_ms'], 0)} "
                f"| {r['met_targets_share']:.3f} | {r['cost_per_request_usd']:.5f} | {r['local_share']:.2f} "
                f"| {r['local_utilization']:.2f} |"
            )
    return "\n".join(lines).rstrip() + "\n"


def _agent_tables(key: str, m: dict[str, Any]) -> list[str]:
    """E6's and E7's tables, for AgentLoop and for captured sessions, which hold only counts and rates."""
    lines: list[str] = []
    c = m.get("captured") or {}
    if key == "e7":
        if m.get("arms"):
            lines += [
                "| arm | tasks | success [95% interval] | cost per success (USD) | steps "
                "| escalations | sessions escalated | steps escalated | seconds per task |",
                "|---|---|---|---|---|---|---|---|---|",
                *(
                    f"| {r['arm']} | {r['tasks']} | {_solved(r)} "
                    f"| {_usd(r['cost_per_success_usd'])} | {r['steps']['mean']:.1f} "
                    f"| {r['escalations']} | {r.get('sessions_escalated', '-')} "
                    f"| {r.get('escalated_steps', '-')} | {r['seconds']['mean']:.1f} |"
                    for r in m["arms"]
                ),
                "",
            ]
        if c:
            lines += [
                "| arm | sessions | scored steps | agreement [95% interval] | cost per session (USD) | cost per agreeing step (USD) | cached share of input | escalations | errors |",
                "|---|---|---|---|---|---|---|---|---|",
                *(
                    f"| {r['arm']} | {r['sessions']} | {r['scored']} | {_rate(r['agreement_rate'])} "
                    f"| {_usd(r['cost_per_session_usd'])} | {_usd(r['cost_per_agreement_usd'])} "
                    f"| {r['cache_hit_rate']:.1%} | {r['escalations']} | {r['errors']} |"
                    for r in c["arms"]
                ),
            ]
        return lines
    for title, rows, rate in (
        ("success", m.get("variants"), "success_rate"),
        ("agreement", c.get("variants"), "agreement_rate"),
    ):
        if rows:
            lines += [
                f"| variant | cost per session (USD) | cached share of input | {title} [95% interval] |",
                "|---|---|---|---|",
                *(
                    f"| {r['variant']} | {_usd(r['cost_per_session_usd'], 5)} "
                    f"| {r['cache_hit_rate']:.1%} | {_rate(r[rate])} |"
                    for r in rows
                ),
                "",
            ]
    return lines


def write_report(folder: Path, summary: dict[str, Any]) -> Path:
    path = folder / "report.md"
    path.write_text(report_markdown(summary))
    return path
