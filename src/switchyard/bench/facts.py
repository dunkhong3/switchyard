"""Named numbers for the generated docs, each read from a saved result (ADR 0031).

The README, the write-up and the guides are rendered from templates in
`docs/templates/`, whose numbers are all placeholders such as
`{{e1.points.routed.c64.added_p50_ms.median:.0f}}`, so no number in them is
typed by hand. `load` reads every saved result under `docs/results/` and the
defaults of the config, and flattens each into dotted names, where a list of
rows is keyed by the field that names a row, such as an E1 point's config and
concurrency, and a list with no such field by its position. `render` fills a
template's placeholders, refusing a name it does not know and a fraction that
names no format, so a template can neither show a number nobody saved nor
round one by accident, and `hand_typed` lists the digits a template's prose
holds outside placeholders, code, pointers, links, dates and names, which a
test requires to be none.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

DOCS_RESULTS = Path("docs/results")
Facts = dict[str, Any]

# The field that names a row in a list of rows, so a template can say which row it means.
ROW_KEYS: tuple[tuple[tuple[str, ...], Callable[[Mapping[str, Any]], str]], ...] = (
    (("config", "concurrency"), lambda r: f"{r['config']}.c{r['concurrency']}"),
    (("variant", "load"), lambda r: f"{r['variant']}.load{round(float(r['load']) * 100)}"),
    (("epsilon",), lambda r: "eps_" + f"{float(r['epsilon']):g}".replace(".", "_")),
    (("arm",), lambda r: str(r["arm"])),
    (("check",), lambda r: str(r["check"])),
    (("rule",), lambda r: str(r["rule"])),
    (("situation",), lambda r: str(r["situation"])),
    (("change",), lambda r: str(r["change"])),
    (("prompts",), lambda r: str(r["prompts"])),
    (("way",), lambda r: str(r["way"])),
    (("variant",), lambda r: str(r["variant"])),
    (("seed",), lambda r: f"seed{r['seed']}"),
    (("model",), lambda r: str(r["model"]).replace("/", "_")),
    (("role",), lambda r: str(r["role"])),
    (("domain",), lambda r: str(r["domain"])),
)


# The arms whose sessions taught the routers of M32's test how each model does in each role, by
# the published run that played them (ADR 0045), because learning is not free.
TAUGHT_BY: dict[str, tuple[str, ...]] = {
    "e7": (
        "openai/gpt-6.1-terra",
        "anthropic/claude-sonnet-5-5",
        "openai/gpt-6-luna",
        "balanced",
        "openai/gpt-6.2-sol",
    ),
    "e7-m32-haiku": ("anthropic/claude-haiku-5-5",),
    "e7-m32-variants": (
        "anthropic/claude-haiku-5-5",
        "openai/gpt-6-luna",
        "openai/gpt-6.1-terra",
        "anthropic/claude-sonnet-5-5",
    ),
}


# How much of the work is easy in each mix that the saving is worked out for.
MIXES = {"none": 0.0, "quarter": 0.25, "half": 0.5, "two_thirds": 2 / 3, "all": 1.0}


class DocError(ValueError):
    pass


def _row_key(row: Any, index: int) -> str:
    if isinstance(row, Mapping):
        fields: Mapping[str, Any] = row
        for needed, key in ROW_KEYS:
            if all(f in fields for f in needed):
                return key(fields)
    return str(index)


def flatten(value: Any, prefix: str, out: Facts) -> None:
    """Put every number and string under `value` into `out`, named by its dotted path."""
    if isinstance(value, Mapping):
        mapping: Mapping[Any, Any] = value
        for k, v in mapping.items():
            flatten(v, f"{prefix}.{k}", out)
    elif isinstance(value, list):
        items: list[Any] = value
        for i, v in enumerate(items):
            flatten(v, f"{prefix}.{_row_key(v, i)}", out)
    elif value is not None:
        out[prefix] = value


def _config_defaults() -> dict[str, Any]:
    """The config's defaults, with an app's under `app`, because no app is defined by default."""
    from switchyard.core.config import AppConfig, SwitchyardConfig

    found = SwitchyardConfig().model_dump(mode="json")
    found["app"] = AppConfig().model_dump(mode="json")
    return found


def _code_constants() -> dict[str, Any]:
    """Settings that live in the code rather than the config, which a doc may state."""
    import dataclasses
    import inspect

    from switchyard.agentloop import runner
    from switchyard.evals import dataset, labels, router_eval
    from switchyard.execution import drift, feedback, roles, speeds
    from switchyard.routing import latency, recognize
    from switchyard.routing.policies import simple
    from switchyard.training import bootstrap

    gate = inspect.signature(router_eval.gate).parameters
    settings = {f.name: f.default for f in dataclasses.fields(bootstrap.BootstrapSettings)}
    return {
        "labels": {"calibrated_kappa": labels.CALIBRATED_KAPPA, "min_pairs": labels.MIN_PAIRS},
        "dataset": {"similar": dataset.SIMILAR},
        "agentloop": {"max_output_tokens": runner.MAX_OUTPUT_TOKENS},
        "drift": {
            "psi_alert": drift.PSI_ALERT,
            "week_days": drift.WEEK_DAYS,
            "baseline_days": drift.BASELINE_DAYS,
        },
        "feedback": {"repeat_window_s": feedback.REPEAT_WINDOW_S},
        "serving": {"ruled_out_from": simple.RULED_OUT_FROM},
        "recognize": {
            "shared": recognize.SHARED,
            "lacking": recognize.LACKING,
            "enough": recognize.ENOUGH,
        },
        "new_roles": {"last": roles.LAST},
        "speeds": {
            "window": speeds.WINDOW,
            "least": speeds.LEAST,
            "guess_ttft_ms": latency.DEFAULT_TTFT_MS,
            "guess_output_tps": latency.DEFAULT_OUTPUT_TPS,
        },
        "gate": {
            "ece_max": gate["ece_max"].default,
            "min_contested": gate["min_contested"].default,
            "ece_max_unseen": settings["ece_max_unseen"],
        },
    }


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _review_counts(confusion: Mapping[str, Mapping[str, int]]) -> dict[str, int]:
    """Counts a sentence needs from a review's confusion matrix, whose rows are the review's
    labels and whose columns are the judge's."""
    total = sum(sum(row.values()) for row in confusion.values())
    agreed = sum(row.get(label, 0) for label, row in confusion.items())
    both_accept = confusion.get("accept", {}).get("accept", 0)
    return {
        "agreed": agreed,
        "disagreed": total - agreed,
        "review_accepted_judge_not": sum(confusion.get("accept", {}).values()) - both_accept,
        "judge_accepted_review_not": sum(
            row.get("accept", 0) for label, row in confusion.items() if label != "accept"
        ),
        "either_wanting": total - both_accept,
    }


def _derived(root: Path) -> dict[str, Any]:
    """A few values worked out from a saved result, such as the list of E1's concurrency
    levels, the number of tasks in each AgentLoop run, the counts behind a review and what
    each arm of an agent experiment spent for each task and beside another arm."""
    out: dict[str, Any] = {}
    e1 = root / "e1" / "summary.json"
    if e1.exists():
        metrics: dict[str, Any] = json.loads(e1.read_text()).get("metrics") or {}
        points: list[dict[str, Any]] = metrics.get("points") or []
        levels = sorted({int(p["concurrency"]) for p in points})
        if levels:
            out["e1"] = {"levels": _join([f"{n:,}" for n in levels])}
    runs = {p.stem: json.loads(p.read_text()) for p in sorted((root / "agentloop").glob("*.json"))}
    out["agentloop"] = {
        stem: {"tasks": len(run.get("results") or [])} for stem, run in runs.items()
    }
    out["review"] = {
        p.stem: _review_counts(json.loads(p.read_text())["judge"]["confusion"])
        for p in sorted((root / "model-review").glob("report*.json"))
    }
    for summary in sorted(root.glob("*/summary.json")):
        found = json.loads(summary.read_text()).get("metrics") or {}
        arms = _cost_per_task(found)
        for arm, against in _against(found).items():
            arms.setdefault(arm, {})["against"] = against
        if arms:
            out.setdefault(summary.parent.name, {}).update(arms)
    if learned := _learning(root):
        out["learning"] = learned
    if mixed := _mix(root):
        out["mix"] = mixed
    if halves := _halves(root):
        out["tau-bench-halves"] = halves
    return out


def _learning(root: Path) -> dict[str, Any] | None:
    """How many sessions taught the routers of M32's test, what those sessions cost, and after
    how many tasks like the test's each router has saved that much over the best single model."""
    cost, sessions = 0.0, 0
    for folder, taught in TAUGHT_BY.items():
        path = root / folder / "summary.json"
        if not path.exists():
            return None
        arms = {str(a["arm"]): a for a in json.loads(path.read_text())["metrics"].get("arms") or []}
        if any(arm not in arms for arm in taught):
            return None
        cost += sum(float(arms[arm]["cost_usd"]) for arm in taught)
        sessions += sum(int(arms[arm]["tasks"]) for arm in taught)
    out: dict[str, Any] = {"cost_usd": cost, "sessions": sessions}
    test = root / "e7-m32" / "summary.json"
    if test.exists():
        metrics: dict[str, Any] = json.loads(test.read_text())["metrics"]
        each = {name: a["cost_per_task_usd"] for name, a in _cost_per_task(metrics).items()}
        judged: dict[str, Any] = metrics["verdict"]
        out["earned_back_after"] = {
            r["arm"]: math.ceil(cost / (each[judged["arm"]] - each[r["arm"]]))
            for r in judged["routed"]
            if each[r["arm"]] < each[judged["arm"]]
        }
    return out


def _mix(root: Path) -> dict[str, Any] | None:
    """What the mix of the work decides, from what a task of each tier cost in M32's test, which
    is the share that 'economy' saves against the best single model as more of the work is easy,
    and what a rule written by hand would have come to, which sends the easy roles to the cheap
    model that 'economy' found for them and the hard one to the best single model (M38)."""
    path = root / "e7-m32" / "summary.json"
    if not path.exists():
        return None
    metrics: dict[str, Any] = json.loads(path.read_text())["metrics"]
    arms: dict[str, dict[str, Any]] = {str(a["arm"]): a for a in metrics.get("arms") or []}
    single, routed, cheap = str(metrics["verdict"]["arm"]), "economy", "openai/gpt-6-luna"
    if any(arm not in arms or "by_level" not in arms[arm] for arm in (single, routed, cheap)):
        return None
    easy, hard = sorted(arms[single]["by_level"], key=int)
    each = {
        name: {level: t["cost_usd"] / t["tasks"] for level, t in arms[name]["by_level"].items()}
        for name in (single, routed)
    }

    def cost(arm: str, share: float) -> float:
        return share * each[arm][easy] + (1 - share) * each[arm][hard]

    parts = arms[cheap]["by_level"][easy], arms[single]["by_level"][hard]
    tasks = sum(part["tasks"] for part in parts)
    return {
        "saved": {
            name: {"easy": share, "saved": 1 - cost(routed, share) / cost(single, share)}
            for name, share in MIXES.items()
        },
        "by_hand": {
            "passed": sum(part["passed"] for part in parts),
            "tasks": tasks,
            "cost_per_task_usd": sum(part["cost_usd"] for part in parts) / tasks,
        },
    }


def _halves(root: Path) -> dict[str, Any]:
    """What each model that played both halves of tau-bench alone did over the whole of it, which
    stands beside a new install that played both halves itself (M41)."""
    paths = [root / name / "summary.json" for name in ("tau-bench-learn", "tau-bench")]
    if not all(path.exists() for path in paths):
        return {}
    learned, tested = (
        {str(arm["arm"]): arm for arm in json.loads(path.read_text())["metrics"]["arms"]}
        for path in paths
    )
    out: dict[str, Any] = {}
    for name in learned.keys() & tested.keys():
        tasks = learned[name]["tasks"] + tested[name]["tasks"]
        out[name] = {
            "tasks": tasks,
            "passed": learned[name]["passed"] + tested[name]["passed"],
            "cost_per_task_usd": (learned[name]["cost_usd"] + tested[name]["cost_usd"]) / tasks,
        }
    return out


def _cost_per_task(metrics: dict[str, Any]) -> dict[str, Any]:
    """What each arm of E7 or variant of E6 spent for each AgentLoop task it ran, which for an
    arm that its budget stopped early is fewer than the run's tasks, and what it spent for each
    task of a tier when its run kept the tiers apart."""
    tasks = metrics.get("tasks")
    rows: list[dict[str, Any]] = metrics.get("arms") or metrics.get("variants") or []
    if not isinstance(tasks, int) or tasks <= 0:
        return {}
    out: dict[str, Any] = {}
    for row in rows:
        if "cost_usd" not in row or row.get("tasks") == 0:
            continue
        found = {"cost_per_task_usd": float(row["cost_usd"]) / (row.get("tasks") or tasks)}
        tiers: dict[str, dict[str, Any]] = row.get("by_level") or {}
        out[str(row.get("arm") or row.get("variant"))] = found | {
            f"level_{level}": {"cost_per_task_usd": float(tier["cost_usd"]) / tier["tasks"]}
            for level, tier in tiers.items()
            if "cost_usd" in tier
        }
    return out


def _against(metrics: dict[str, Any]) -> dict[str, dict[str, dict[str, float]]]:
    """What an arm spent beside another on the tasks both played, which is the cost of a task
    under each, the share the arm saved, how many times the other's cost its own was and, when
    it solved more of them, what it paid on top for each task that only it could add. E7 has
    the pairs of an arm in its row, and tau-bench, where only the arm that routes is compared,
    has them beside its arms."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    arms: list[dict[str, Any]] = metrics.get("arms") or []
    beside: dict[str, dict[str, Any]] = metrics.get("paired") or {}
    for row in arms:
        pairs: dict[str, dict[str, Any]] = row.get("paired") or ({} if "alone" in row else beside)
        for other, pair in pairs.items():
            theirs = float(pair.get("other_cost_usd") or 0)
            if theirs <= 0:
                continue
            mine, tasks = float(pair["this_cost_usd"]), int(pair["tasks"])
            found = {
                "cost_per_task_usd": mine / tasks,
                "other_cost_per_task_usd": theirs / tasks,
                "saved": 1 - mine / theirs,
                "times": mine / theirs,
            }
            more = int(pair["this_passed"]) - int(pair["other_passed"])
            if more > 0:
                found["extra_success_usd"] = (mine - theirs) / more
            out.setdefault(str(row["arm"]), {})[other] = found
    return out


def load(root: Path = DOCS_RESULTS) -> Facts:
    """Every saved result under `root`, the config's defaults and a few settings that live in
    the code, as named values."""
    facts: Facts = {}
    for path in sorted(root.glob("*/*.json")):
        folder, stem = path.parent.name, path.stem
        # A folder's summary or metrics are the folder itself, and any other file is named too.
        name = folder if stem in ("summary", "metrics") else f"{folder}.{stem}"
        flatten(json.loads(path.read_text()), name, facts)
    for path in sorted(root.glob("*.json")):
        flatten(json.loads(path.read_text()), path.stem, facts)
    flatten(_config_defaults(), "config", facts)
    flatten(_code_constants(), "code", facts)
    flatten(_derived(root), "derived", facts)
    return facts


NAMED_FORMATS: dict[str, Callable[[float], str]] = {
    "pct0": lambda v: f"{v:.0%}",
    "pct1": lambda v: f"{v:.1%}",
    "pct2": lambda v: f"{v:.2%}",
    "cents0": lambda v: f"{v * 100:.0f}",
    "cents1": lambda v: f"{v * 100:.1f}",
    "cents2": lambda v: f"{v * 100:.2f}",
    "int": lambda v: f"{round(v):,}",
    # A change in a share of answers, as points of quality, and its loss as a positive number.
    "pts0": lambda v: f"{v * 100:.0f}",
    "pts1": lambda v: f"{v * 100:.1f}",
    "negpts0": lambda v: f"{-v * 100:.0f}",
    "negpts1": lambda v: f"{-v * 100:.1f}",
}
PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z0-9_.\-/]+)\s*(?::\s*([^{}]*?))?\s*\}\}")


def show(name: str, value: Any, spec: str | None) -> str:
    """A value as a template asks for it, where a fraction must say how to round."""
    if spec:
        if spec in NAMED_FORMATS:
            return NAMED_FORMATS[spec](float(value))
        return format(value, spec)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    raise DocError(f"{name} is a fraction, so its placeholder must name a format")


def render(template: str, facts: Mapping[str, Any]) -> str:
    """Fill every placeholder, or say which names no saved result gives."""
    unknown: list[str] = []

    def fill(m: re.Match[str]) -> str:
        name, spec = m.group(1), m.group(2)
        if name not in facts:
            unknown.append(name)
            return m.group(0)
        return show(name, facts[name], spec)

    text = PLACEHOLDER.sub(fill, template)
    if unknown:
        raise DocError("no saved result gives " + ", ".join(sorted(set(unknown))))
    return text


# What a template's prose may hold with digits in it, because none of it is a measurement.
NOT_MEASUREMENTS = (
    r"```.*?```",
    r"\{\{.*?\}\}",
    r"<!--.*?-->",
    r"\(`[^`]+`, lines? \d+(?:–\d+)?\)",
    r"`[^`]*`",
    r"\]\([^)]*\)",
    r"https?://\S+",
    r"\d{4}-\d{2}-\d{2}(?:T[\d:]+Z?)?",
    r"\bADRs? \d{4}(?:(?:, | and )\d{4})*",
    r"\bsections? \d+(?:\.\d+)*(?:(?:, | and )\d+(?:\.\d+)*)*",
    r"\b(?:Opus|Sonnet|Haiku|Fable|Mythos|Gemma|Python|GPT)[ -]\d+(?:\.\d+)?\b",
    r"(?m)^\s*\d+\. ",
    r"(?m)^#{1,6} \d+\. ",
    r"\b95% intervals?\b",
)
DIGITS = re.compile(r"(?<![\w.\-])\d[\d,]*(?:\.\d+)?")


def hand_typed(template: str) -> list[str]:
    """The numbers a template's prose states outside placeholders, code, pointers, links,
    dates and names, each of which would be a number nobody's saved result gave."""
    text = template
    for pattern in NOT_MEASUREMENTS:
        text = re.sub(pattern, " ", text, flags=re.S)
    return DIGITS.findall(text)
