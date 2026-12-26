from __future__ import annotations

from pathlib import Path

from switchyard.core.config_load import load_config, resolve_app
from switchyard.cost.catalog import load_catalog
from switchyard.execution.validate import validate

ROOT = Path(__file__).resolve().parents[3]


def test_committed_example_loads_with_only_fakes_enabled() -> None:
    config = load_config(ROOT / "config" / "switchyard.example.yaml", env={})
    enabled = [p.id for p in config.providers if p.enabled]
    assert enabled == ["fake-local", "fake-api"]
    report = validate(config, load_catalog(ROOT / config.catalog))
    assert report.errors == []
    assert any("disabled" in w for w in report.warnings)
    trading = resolve_app(config, "trading")
    assert trading.capture is True
    assert trading.budgets == ["global-month", "trading-month"]
    assert trading.aliases["claude-sonnet-5-5"].target == "switchyard/auto"
    lha = resolve_app(config, "lha")
    assert (lha.explore, lha.exploration.epsilon, lha.exploration.max_failures) == (True, 0.1, 2.0)
    assert config.policies["balanced"].lambda_.init == 40.0
    assert config.policies["extract-cascade"].steps[0].verifiers == ["schema", "logprob"]
