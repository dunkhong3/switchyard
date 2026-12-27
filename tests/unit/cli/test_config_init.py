"""`switchyard config init` (M18, design section 0.8)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from switchyard.cli.config_init import HEADER, local_profile, machine_config
from switchyard.cli.main import app as cli
from switchyard.core.config_load import parse_config
from switchyard.cost.catalog import load_catalog
from switchyard.execution.validate import validate

ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = yaml.safe_load((ROOT / "config" / "switchyard.example.yaml").read_text())
CATALOG = load_catalog(ROOT / "catalog" / "models.yaml")
DEPLOY = ROOT / "deploy" / "llamacpp"
# Values only for interpolation in this test, never real keys.
ENV = {"ANTHROPIC_API_KEY": "test-value"}  # pragma: allowlist secret


def generated(env: dict[str, str], models_dir: Path) -> tuple[dict, list[str]]:
    return machine_config(EXAMPLE, env, CATALOG, models_dir=models_dir, deploy_dir=DEPLOY)


def test_a_set_key_enables_its_provider_and_the_fakes_go(tmp_path: Path) -> None:
    raw, notes = generated(ENV, tmp_path)
    ids = [p["id"] for p in raw["providers"]]
    assert "anthropic" in ids
    assert not any(p["kind"] == "fake" for p in raw["providers"])
    assert "openai" not in ids
    bound = {b["id"]: b for b in raw["models"]}
    assert bound["anthropic/claude-haiku-5-5"]["upstream"] == "claude-haiku-5-5"
    assert not any(m.startswith("fake/") for m in bound)
    assert raw["evals"]["judge"]["model"] == "anthropic/claude-sonnet-5-5"
    assert raw["context"]["compaction"]["compactor_model"] == "anthropic/claude-haiku-5-5"
    steps = raw["policies"]["extract-cascade"]["steps"]
    assert [s["model"] for s in steps] == [
        "anthropic/claude-haiku-5-5",
        "anthropic/claude-opus-5-5",
    ]
    assert raw["approvals"]["rules"] == []
    assert raw["providers"][-1]["api_key"] == "${env:ANTHROPIC_API_KEY}"
    assert any("OPENAI_API_KEY is not set" in n for n in notes)
    assert not any("test-value" in n for n in notes)
    config = parse_config(raw, env=ENV)
    assert validate(config, CATALOG).errors == []


def test_unmeasured_models_are_left_out_and_the_notes_name_them(tmp_path: Path) -> None:
    # Regression: a new config turned on three models that no run of ours had ever called.
    both = {**ENV, "OPENAI_API_KEY": "test-value"}  # pragma: allowlist secret
    raw, notes = generated(both, tmp_path)
    bound = {b["id"] for b in raw["models"]}
    unmeasured = {e.model for e in CATALOG.entries.values() if e.unmeasured}
    left_out = {m for m in unmeasured if m.startswith(("anthropic/", "openai/"))}
    assert left_out == {
        "anthropic/claude-opus-5-6",
        "anthropic/claude-sonnet-5-6",
        "openai/gpt-6.3-astra",
    }
    assert not bound & unmeasured
    assert {"openai/gpt-6.1-terra", "openai/gpt-6-luna", "anthropic/claude-haiku-5-5"} <= bound
    said = [n for n in notes if "left out, because no run of ours has measured" in n]
    assert all(any(m in n for n in said) for m in left_out)


def test_the_notes_say_how_an_app_lets_the_router_find_cheaper_models(tmp_path: Path) -> None:
    raw, notes = generated(ENV, tmp_path)
    assert raw["apps"]["default"]["explore"] is False
    said = [n for n in notes if "`explore: true`" in n and "`POST /v1/feedback`" in n]
    assert len(said) == 1
    on = {**EXAMPLE, "apps": {**EXAMPLE["apps"], "default": {"explore": True}}}
    _, notes = machine_config(on, ENV, CATALOG, models_dir=tmp_path, deploy_dir=DEPLOY)
    assert not any("explore" in n for n in notes)


def test_a_provider_with_no_measured_model_keeps_what_it_has(tmp_path: Path) -> None:
    raw, notes = generated({"GEMINI_API_KEY": "test-value"}, tmp_path)  # pragma: allowlist secret
    bound = {b["id"] for b in raw["models"] if b["provider"] == "gemini"}
    assert bound == {
        e.model for e in CATALOG.entries.values() if e.provider_family == "google" and e.unmeasured
    }
    assert "no run of ours has measured a model of gemini, so their priors are guesses" in notes


def test_a_local_model_on_disk_is_served_by_llama_cpp(tmp_path: Path) -> None:
    (tmp_path / "gemma-4-E4B_q4_0-it.gguf").write_bytes(b"")
    raw, notes = generated({}, tmp_path)
    local = [p for p in raw["providers"] if p.get("local") and p["kind"] == "openai_compat"]
    assert [p["id"] for p in local if p["id"].startswith("llamacpp-")] == ["llamacpp-small"]
    small = yaml.safe_load((DEPLOY / f"{local_profile()}.yaml").read_text())["servers"]["small"]
    # Regression: without a window the router sent llama.cpp prompts longer than one of its
    # parallel slots, and every one of them came back from upstream as a 400.
    assert {
        "id": "local/gemma-4-e4b",
        "provider": "llamacpp-small",
        "upstream": "gemma-4-e4b",
        "overrides": {"context_window": small["context"] // small["parallel"]},
    } in raw["models"]
    assert not any(p["kind"] == "fake" for p in raw["providers"])
    assert raw["evals"]["judge"]["local_model_for_private"] == "local/gemma-4-e4b"
    assert any("fleet up" in n for n in notes)
    assert validate(parse_config(raw, env={}), CATALOG).errors == []


def test_without_keys_or_local_models_it_keeps_the_fakes(tmp_path: Path) -> None:
    raw, _ = generated({}, tmp_path)
    assert any(p["kind"] == "fake" for p in raw["providers"])
    assert validate(parse_config(raw, env={}), CATALOG).errors == []


def test_the_command_writes_once_and_refuses_to_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(ROOT)
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("switchyard.cli.admin_cmds.load_env", lambda: None)
    out = tmp_path / "switchyard.yaml"
    first = CliRunner().invoke(cli, ["config", "init", "--out", str(out)])
    assert first.exit_code == 0, first.output
    assert out.read_text().startswith(HEADER)
    again = CliRunner().invoke(cli, ["config", "init", "--out", str(out)])
    assert again.exit_code != 0
