"""The dashboards and the compose stack of design section 13.5 (acceptance checks of M14)."""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from switchyard.local.scraper import NAMES
from switchyard.telemetry.metrics import Metrics

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "deploy"
_spec = importlib.util.spec_from_file_location("dashboards", ROOT / "scripts" / "dashboards.py")
assert _spec is not None
assert _spec.loader is not None
dashboards = importlib.util.module_from_spec(_spec)
sys.modules["dashboards"] = dashboards
_spec.loader.exec_module(dashboards)

METRIC = re.compile(r"\b(switchyard_[a-z0-9_]+|vllm:[a-z0-9_:]+)")
SUFFIXES = ("_bucket", "_sum", "_count", "_created", "_total")
DIGEST = re.compile(r"@sha256:[0-9a-f]{64}$")


def family(series: str) -> str:
    """The metric family a series belongs to, which is how a registry names it."""
    for suffix in SUFFIXES:
        if series.endswith(suffix):
            return series[: -len(suffix)]
    return series


def queried() -> dict[str, set[str]]:
    """Every metric each committed dashboard queries."""
    out: dict[str, set[str]] = {}
    for path in sorted((DEPLOY / "grafana" / "dashboards").glob("*.json")):
        board = json.loads(path.read_text())
        exprs = [t["expr"] for p in board["panels"] for t in p["targets"]]
        out[path.name] = {m for e in exprs for m in METRIC.findall(e)}
    return out


def test_the_committed_dashboards_are_what_the_script_writes() -> None:
    committed = {p.name: p.read_text() for p in (DEPLOY / "grafana" / "dashboards").glob("*.json")}
    assert committed == dashboards.render(), "run `uv run python scripts/dashboards.py`"


def test_there_is_one_dashboard_for_each_area_of_the_design() -> None:
    titles = {
        json.loads(p.read_text())["title"]
        for p in (DEPLOY / "grafana" / "dashboards").glob("*.json")
    }
    assert titles == {
        f"Switchyard {t}"
        for t in ("Overview", "Routing", "Budgets", "Local fleet", "Providers", "Gateway")
    }


def test_every_metric_a_dashboard_queries_exists() -> None:
    ours = Metrics().names()
    vllm = set(NAMES.values())
    missing = {
        (board, m)
        for board, metrics in queried().items()
        for m in metrics
        if family(m) not in (vllm if m.startswith("vllm:") else ours)
    }
    assert not missing


def test_the_suffix_rule_cannot_hide_a_misspelt_metric() -> None:
    assert family("switchyard_requests_total") in Metrics().names()
    assert family("switchyard_request_total") not in Metrics().names()


def test_every_panel_reads_a_provisioned_data_source() -> None:
    sources = yaml.safe_load(
        (DEPLOY / "grafana" / "provisioning" / "datasources" / "datasources.yaml").read_text()
    )
    uids = {s["uid"] for s in sources["datasources"]}
    for path in (DEPLOY / "grafana" / "dashboards").glob("*.json"):
        for panel in json.loads(path.read_text())["panels"]:
            assert panel["datasource"]["uid"] in uids


def test_every_image_is_pinned_by_digest() -> None:
    compose = yaml.safe_load((DEPLOY / "compose.yaml").read_text())
    images = [s["image"] for s in compose["services"].values() if "build" not in s]
    assert len(images) == 3
    assert all(DIGEST.search(i) for i in images)
    bases = [
        line.split()[1]
        for line in (ROOT / "Dockerfile").read_text().splitlines()
        if line.startswith("FROM ")
    ]
    assert len(bases) == 2
    assert all(DIGEST.search(b) for b in bases)


def test_every_service_binds_to_loopback_on_the_host_network() -> None:
    compose = yaml.safe_load((DEPLOY / "compose.yaml").read_text())
    for service in compose["services"].values():
        assert service["network_mode"] == "host"
        assert "ports" not in service


def test_secrets_stay_out_of_the_image() -> None:
    ignored = (ROOT / ".dockerignore").read_text().splitlines()
    assert ".env" in ignored
    assert "config/switchyard.yaml" in ignored


def test_compose_validates_where_docker_compose_exists(tmp_path: Path) -> None:
    docker = shutil.which("docker")
    if docker is None:
        pytest.skip("docker is not installed, so compose cannot be validated here")
    if subprocess.run([docker, "compose", "version"], capture_output=True).returncode != 0:
        pytest.skip("the docker compose plugin is not installed")
    # A copy, so the check never reads the repository's own .env.
    shutil.copytree(DEPLOY, tmp_path / "deploy")
    shutil.copy(ROOT / "Dockerfile", tmp_path / "Dockerfile")
    (tmp_path / "config").mkdir()
    done = subprocess.run(
        [docker, "compose", "-f", str(tmp_path / "deploy" / "compose.yaml"), "config", "--quiet"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert done.returncode == 0, done.stderr
