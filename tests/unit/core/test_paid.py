"""Which providers cost money, and the gateway refusing them without both spend flags (design rule 1)."""

from __future__ import annotations

from pathlib import Path

import pytest

from support.gateway import fake_config
from switchyard.core.config import ProviderConfig
from switchyard.core.config_load import parse_config
from switchyard.cost.catalog import load_catalog
from switchyard.execution.gateway import Gateway, spending_blocked

FLAGS = {"SWITCHYARD_ALLOW_PAID": "1", "SWITCHYARD_DEV_BUDGET_USD": "1.00"}


@pytest.mark.parametrize(
    ("raw", "paid"),
    [
        ({"kind": "fake"}, False),
        ({"kind": "fake", "simulate_paid": True}, True),
        ({"kind": "anthropic", "base_url": "https://api.anthropic.com"}, True),
        ({"kind": "openai_compat", "base_url": "http://127.0.0.1:8000/v1"}, False),
        ({"kind": "openai_compat", "base_url": "http://localhost:9000"}, False),
        ({"kind": "anthropic", "base_url": "http://fake.test"}, False),
        ({"kind": "openai_compat", "base_url": "https://api.openai.com/v1", "local": True}, False),
    ],
)
def test_which_providers_cost_money(raw: dict[str, object], paid: bool) -> None:
    assert ProviderConfig.model_validate({"id": "p", **raw}).paid is paid


def test_spending_needs_both_flags() -> None:
    assert spending_blocked({}) == "SWITCHYARD_ALLOW_PAID is not 1"
    assert (
        spending_blocked({"SWITCHYARD_ALLOW_PAID": "yes", "SWITCHYARD_DEV_BUDGET_USD": "5"})
        is not None
    )
    assert (
        spending_blocked({"SWITCHYARD_ALLOW_PAID": "1"})
        == "SWITCHYARD_DEV_BUDGET_USD is not above zero"
    )
    assert (
        spending_blocked({"SWITCHYARD_ALLOW_PAID": "1", "SWITCHYARD_DEV_BUDGET_USD": "x"})
        is not None
    )
    assert spending_blocked(FLAGS) is None


def test_the_gateway_builds_no_adapter_for_a_paid_provider_without_both_flags(
    tmp_path: Path,
) -> None:
    """Regression test, since the gateway used to call paid providers whatever the flags said."""
    config = fake_config(tmp_path)
    raw = config.model_dump(mode="json", by_alias=True, exclude_none=True)
    raw["providers"][1]["simulate_paid"] = True
    paid = parse_config(raw, env={})
    catalog = load_catalog(paid.catalog)
    blocked = Gateway(paid, catalog, env={})
    assert blocked.disabled_providers == {"fake-api": "SWITCHYARD_ALLOW_PAID is not 1"}
    assert "fake-api" not in blocked.adapters
    assert "fake-local" in blocked.adapters
    allowed = Gateway(paid, catalog, env=FLAGS)
    assert allowed.disabled_providers == {}
    assert "fake-api" in allowed.adapters
