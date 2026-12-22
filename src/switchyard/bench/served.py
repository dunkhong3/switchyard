"""A model served for one run, which E3 and the specialist of M17 share (M26, M29).

Each of them starts a server from a deploy profile, points a gateway inside the process at that
server alone, scores the eval suites through it and stops the server again, so a run needs no
config of the machine's own and leaves nothing running. The catalog that a run reads is the
repository's with the run's own models added, which is how an adapter or a quantized form gets
a catalog ID.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import yaml

from switchyard.core.config import SwitchyardConfig
from switchyard.core.config_load import parse_config
from switchyard.evals.suites import Item, SampleSpec, Suite
from switchyard.local import launcher

CATALOG = Path("catalog/models.yaml")
START_TIMEOUT_S = 3600.0
"""How long a server may take to become healthy, which is long because vLLM downloads a
model's weights the first time it starts, while one that exits is noticed at once."""


@dataclass(frozen=True)
class Answering:
    """A model that a run's server answers for, by its catalog ID and the server's own name."""

    model: str
    upstream: str
    window: int | None = None


@dataclass
class Served:
    """A server the run starts and stops, with how long it was up, which is GPU time."""

    name: str
    server: dict[str, Any]
    folder: Path
    seconds: float = 0.0
    started: float = field(default=0.0)

    @property
    def url(self) -> str:
        return f"{launcher.render(self.server).base_url}/v1"

    def start(self, timeout_s: float) -> None:
        if self.server.get("server") == "llamacpp":
            launcher.fetch_gguf(self.server)
        command = launcher.render(self.server)
        if command.server == "vllm":
            launcher.validate_vllm(command)
        launcher.up(
            self.name,
            command,
            timeout_s=timeout_s,
            logs=self.folder / "logs",
            fleet_file=self.folder / "fleet.json",
        )
        self.started = time.perf_counter()

    def stop(self) -> None:
        launcher.down(self.name, grace_s=30, fleet_file=self.folder / "fleet.json")
        self.seconds += time.perf_counter() - self.started


def catalog_entries(path: Path) -> list[dict[str, Any]]:
    raw: Any = yaml.safe_load(path.read_text()) or []
    return cast(list[dict[str, Any]], raw)


def run_catalog(folder: Path, source: Path, extra: list[dict[str, Any]]) -> Path:
    """The catalog the run's gateway reads, which is the real one with the run's models added."""
    entries = [e for e in catalog_entries(source) if e["model"] not in {x["model"] for x in extra}]
    path = folder / "catalog.yaml"
    path.write_text(yaml.safe_dump([*entries, *extra], sort_keys=False))
    return path


def written(suite: Suite, name: str, items: list[Item], folder: Path) -> Suite:
    """A suite of some of another's items, which the eval runner reads from a file."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.jsonl"
    path.write_text("".join(json.dumps(i.model_dump(mode="json")) + "\n" for i in items))
    source = {"jsonl": str(path)}
    return suite.model_copy(
        update={"name": name, "source": source, "builder": "items", "sample": SampleSpec()}
    )


def gateway_config(
    folder: Path,
    provider: str,
    served: Served,
    catalog: Path,
    answering: Sequence[Answering],
    *,
    fake: bool,
) -> SwitchyardConfig:
    """A gateway whose only backend is the run's server, for the eval runner."""
    models = [
        {
            "id": a.model,
            "provider": provider,
            "upstream": a.upstream,
            **({"overrides": {"context_window": a.window}} if a.window else {}),
        }
        for a in answering
    ]
    raw: dict[str, Any] = {
        "version": 1,
        "seed": 1234,
        "auth": {"mode": "none"},
        "storage": {"db_url": f"sqlite+aiosqlite:///{folder / 'gateway.db'}"},
        "telemetry": {"logging": {"level": "warning", "file": None}},
        "catalog": str(catalog),
        "providers": [
            {
                "id": provider,
                "kind": "openai_compat",
                "profile": "llamacpp" if served.server.get("server") == "llamacpp" else "vllm",
                "base_url": served.url,
                # vLLM asks for this key when its environment holds one, so we send the same.
                "api_key": "${env:VLLM_API_KEY:-}",
                "local": True,
                # Only a fake reads the eval metadata, which tells it each item's gold answer.
                "pass_eval_metadata": fake,
            }
        ],
        "models": models,
        "apps": {
            "default": {},
            "eval": {
                "cache": {"exact": False, "semantic": False},
                "loop_guard": False,
                "limits": {"rpm": None, "tpm": None, "concurrent": None},
                "budgets": [],
            },
        },
        "router": {"embedder": {"model": "hash"}, "artifacts_dir": str(folder / "artifacts")},
        "evals": {"judge_audit_rate": 0.0},
    }
    return parse_config(raw, env=dict(os.environ))
