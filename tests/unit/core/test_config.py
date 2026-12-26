from __future__ import annotations

from pathlib import Path

import pytest

from switchyard.core.config_load import (
    apply_overrides,
    config_hash,
    deep_merge,
    interpolate,
    load_config,
    parse_config,
    resolve_app,
)
from switchyard.core.errors import ConfigError

ROOT = Path(__file__).resolve().parents[3]


def test_interpolation_substitutes_defaults_and_names_missing_keys() -> None:
    env = {"A": "one", "EMPTY": ""}
    assert interpolate("x-${env:A}-y", env) == "x-one-y"
    assert interpolate("${env:MISSING:-fallback}", env) == "fallback"
    assert interpolate("${env:MISSING:-}", env) is None
    assert interpolate("${env:EMPTY:-d}", env) == "d"
    with pytest.raises(
        ConfigError, match=r"providers\[0\].api_key needs environment variable MISSING"
    ):
        interpolate({"providers": [{"api_key": "${env:MISSING}"}]}, env)


def test_disabled_provider_tolerates_missing_variables() -> None:
    tree = {"providers": [{"id": "p", "enabled": False, "api_key": "${env:NOPE}"}]}
    assert interpolate(tree, {}) == {"providers": [{"id": "p", "enabled": False, "api_key": None}]}


def test_env_overrides_parse_yaml_scalars() -> None:
    raw: dict[str, object] = {"server": {"port": 8088}}
    out = apply_overrides(
        raw,
        {
            "SWITCHYARD__SERVER__PORT": "9000",
            "SWITCHYARD__AUTH__MODE": "none",
            "OTHER": "x",
            "SWITCHYARD__": "y",
        },
    )
    assert out == {"server": {"port": 9000}, "auth": {"mode": "none"}}


def test_deep_merge_recurses_into_mappings() -> None:
    assert deep_merge({"a": {"b": 1, "c": 2}, "d": 1}, {"a": {"c": 3}, "d": 2}) == {
        "a": {"b": 1, "c": 3},
        "d": 2,
    }


def test_parse_config_resolves_apps_and_rejects_typos() -> None:
    cfg = parse_config(
        {"apps": {"default": {"quality_floor": 0.7}, "x": {"max_cost_usd": 1.0}}}, env={}
    )
    app = resolve_app(cfg, "x")
    assert app.quality_floor == 0.7
    assert app.max_cost_usd == 1.0
    assert resolve_app(cfg, "default").max_cost_usd == 0.25
    with pytest.raises(ConfigError):
        parse_config({"servr": {}}, env={})
    with pytest.raises(ConfigError):
        parse_config({"apps": {"x": {"quality_flor": 1}}}, env={})


def test_a_config_that_still_limits_exploration_as_before_loads() -> None:
    """Regression test, since a config written for v1.1.0 names two settings that are gone, and an
    unknown one is an error."""
    old = {"epsilon": 0.03, "explore_margin": 0.05, "daily_budget_usd": 0.5}
    config = parse_config({"apps": {"lha": {"explore": True, "exploration": old}}}, env={})
    found = resolve_app(config, "lha").exploration
    assert found.model_dump() == {"epsilon": 0.03, "max_failures": 2.0}
    for wrong in ({"epsilon": 0.5}, {"max_failures": 0}, {"margin": 0.05}):
        with pytest.raises(ConfigError):
            parse_config({"apps": {"lha": {"exploration": wrong}}}, env={})


def test_config_hash_ignores_secrets() -> None:
    base = {
        "providers": [
            {"id": "p", "kind": "openai_compat", "base_url": "http://x", "api_key": "${env:K}"}
        ]
    }
    a = parse_config(base, env={"K": "one-secret-value"})
    b = parse_config(base, env={"K": "two-secret-value"})
    assert config_hash(a) == config_hash(b)
    c = parse_config({**base, "seed": 9}, env={"K": "one-secret-value"})
    assert config_hash(a) != config_hash(c)


def test_load_config_from_files(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="does not exist"):
        load_config(tmp_path / "nope.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("- just\n- a list\n")
    with pytest.raises(ConfigError, match="mapping"):
        load_config(bad)
    good = tmp_path / "good.yaml"
    good.write_text("seed: 7\n")
    assert load_config(good, env={}).seed == 7


def test_provider_and_binding_lookup() -> None:
    cfg = parse_config(
        {
            "providers": [{"id": "p", "kind": "fake"}],
            "models": [{"id": "fake/small", "provider": "p"}],
        },
        env={},
    )
    assert cfg.provider("p") is not None
    assert cfg.provider("q") is None
    assert cfg.binding("fake/small") is not None
    assert cfg.binding("fake/large") is None
