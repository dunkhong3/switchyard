"""Eval suites, their items and where the items come from (design sections 14.1 and 14.2).

A suite is a YAML file in `datasets/suites/` that names its source, sample,
task, prompt, scorer and acceptability rule. Synthetic suites are generated
in the repository, public ones are read from the Hugging Face Hub at a
pinned revision, and a suite whose data cannot be had, because there is no
network or because its files are unsafe to load, is skipped with the reason
recorded rather than failing the run.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field

SUITES_DIR = Path("datasets/suites")
# Personal suites built from captured traffic, which are git-ignored and never leave
# the machine (design section 16.3).
PERSONAL_DIR = Path("datasets/personal")


class SampleSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n: int | None = None
    seed: int = 7
    stratify: str | None = None


class PromptSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    system: str | None = None
    template: str = "{question}"


class Suite(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    version: int = 1
    source: dict[str, Any]
    builder: str | None = None
    license: str
    url: str | None = None
    sample: SampleSpec = Field(default_factory=SampleSpec)
    task: str = "other"
    prompt: PromptSpec = Field(default_factory=PromptSpec)
    scorer: dict[str, Any] = Field(default_factory=lambda: {"type": "exact"})
    acceptable: str = "score == 1"
    params: dict[str, Any] = Field(
        default_factory=lambda: {"temperature": 0, "max_output_tokens": 1024}
    )
    needs: list[str] = Field(default_factory=lambda: list[str]())


class Item(BaseModel):
    """One question, in OpenAI chat format, with what scoring needs to judge the answer."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    response_format: dict[str, Any] | None = None
    gold: Any = None
    choices: list[str] = Field(default_factory=lambda: list[str]())
    task: str | None = None
    scorer: dict[str, Any] | None = None
    acceptable: str | None = None
    meta: dict[str, Any] = Field(default_factory=lambda: dict[str, Any]())

    def gold_text(self) -> str | None:
        if self.gold is None:
            return None
        return self.gold if isinstance(self.gold, str) else json.dumps(self.gold, sort_keys=True)


@dataclass(frozen=True)
class Skipped:
    suite: str
    reason: str


Rows = list[dict[str, Any]]
Builder = Callable[[Rows, Suite], list[Item]]
Generator = Callable[[Suite], list[Item]]
BUILDERS: dict[str, Builder] = {}
GENERATORS: dict[str, Generator] = {}


def builder(name: str) -> Callable[[Builder], Builder]:
    def register(fn: Builder) -> Builder:
        BUILDERS[name] = fn
        return fn

    return register


def generator(name: str) -> Callable[[Generator], Generator]:
    def register(fn: Generator) -> Generator:
        GENERATORS[name] = fn
        return fn

    return register


def load_suite(path: Path) -> Suite:
    raw: Any = yaml.safe_load(path.read_text())
    return Suite.model_validate(cast(dict[str, Any], raw))


def load_suites(folder: Path = SUITES_DIR, personal: Path = PERSONAL_DIR) -> dict[str, Suite]:
    """The suites in the repository, and the personal ones this machine built from its traffic."""
    paths = sorted(folder.glob("*.yaml")) + sorted(personal.glob("*/suite.yaml"))
    return {s.name: s for s in (load_suite(p) for p in paths)}


def user_message(suite: Suite, **fields: Any) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if suite.prompt.system:
        messages.append({"role": "system", "content": suite.prompt.system})
    messages.append({"role": "user", "content": suite.prompt.template.format(**fields)})
    return messages


def sample(
    items: Sequence[Item], spec: SampleSpec, key: Callable[[Item], str] | None = None
) -> list[Item]:
    """A seeded sample of n items, spread evenly over strata when the spec names a key."""
    if spec.n is None or spec.n >= len(items):
        return list(items)
    rng = random.Random(spec.seed)
    if key is None:
        return sorted(rng.sample(list(items), spec.n), key=lambda i: i.id)
    strata: dict[str, list[Item]] = {}
    for item in items:
        strata.setdefault(key(item), []).append(item)
    names = sorted(strata)
    for name in names:
        rng.shuffle(strata[name])
    chosen: list[Item] = []
    while len(chosen) < spec.n:
        for name in names:
            if strata[name] and len(chosen) < spec.n:
                chosen.append(strata[name].pop())
    return sorted(chosen, key=lambda i: i.id)


def fetch_rows(source: dict[str, Any]) -> Rows:
    """Rows of a public dataset at its pinned revision, which needs the network on first use."""
    if "hf" in source:
        from datasets import load_dataset

        data: Any = load_dataset(
            source["hf"],
            source.get("config"),
            split=source.get("split", "test"),
            revision=source.get("revision"),
        )
        return [dict(row) for row in data]
    if "jsonl" in source:
        lines = Path(str(source["jsonl"])).read_text().splitlines()
        return [cast(dict[str, Any], json.loads(line)) for line in lines if line.strip()]
    if "hf_file" in source:
        rows = _hub_rows(source["hf_file"], source["file"], source.get("revision"))
        if "answers" in source:
            from switchyard.evals.builders import merge_answers

            answers = _hub_rows(source["hf_file"], source["answers"], source.get("revision"))
            rows = merge_answers(rows, answers)
        return rows
    raise ValueError(f"unknown source {sorted(source)}")


def _hub_rows(repo: str, file: str, revision: str | None) -> Rows:
    """One JSON or JSON Lines file from a dataset repository, which is plain data and safe to read."""
    import huggingface_hub

    hub: Any = huggingface_hub
    path = hub.hf_hub_download(repo, file, repo_type="dataset", revision=revision)
    return parse_rows(Path(path).read_text())


def parse_rows(text: str) -> Rows:
    """Rows from a JSON array or from JSON Lines, which some datasets keep under a .json name."""
    try:
        loaded: Any = json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return cast(Rows, loaded if isinstance(loaded, list) else [loaded])


def build(suite: Suite, *, rows: Rows | None = None) -> list[Item] | Skipped:
    """The suite's items, sampled, or the reason it cannot be built here."""
    from switchyard.evals import builders as _builders  # registers the builders
    from switchyard.evals.synth import extract as _extract
    from switchyard.evals.synth import families as _families
    from switchyard.evals.synth import smoke as _smoke

    del _builders, _extract, _families, _smoke
    if "unavailable" in suite.source:
        return Skipped(suite.name, str(suite.source["unavailable"]))
    if "synthetic" in suite.source:
        gen = GENERATORS.get(str(suite.source["synthetic"]))
        if gen is None:
            return Skipped(suite.name, f"no generator named {suite.source['synthetic']}")
        items = gen(suite)
    else:
        make = BUILDERS.get(suite.builder or suite.name)
        if make is None:
            return Skipped(suite.name, f"no builder named {suite.builder or suite.name}")
        if rows is None:
            try:
                rows = fetch_rows(suite.source)
            except Exception as exc:  # no network, a gated dataset or a missing file all mean skip
                return Skipped(suite.name, f"could not fetch the data: {type(exc).__name__}: {exc}")
        items = make(rows, suite)
    strata = suite.sample.stratify
    key = (lambda i: str(i.meta.get(strata, ""))) if strata else None
    return sample(items, suite.sample, key)
