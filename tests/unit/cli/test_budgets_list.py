"""`switchyard budgets list` beside a running gateway, which must only read the budget book."""

from __future__ import annotations

from pathlib import Path

import yaml
from typer.testing import CliRunner

from support.gateway import fake_config_dict
from switchyard.cli.main import app as cli
from switchyard.core.config import BudgetConfig
from switchyard.governance.budgets import Budget, Scope
from switchyard.governance.reservations import BudgetBook
from switchyard.governance.store import GovernanceStore

BUDGET = {"id": "agents-month", "scope": "app:agents", "period": "month", "limit_usd": 20.0}
AGENTS_MONTH = Budget.from_config(BudgetConfig.model_validate(BUDGET))


async def test_listing_budgets_beside_a_running_gateway_leaves_its_calls_open(
    tmp_path: Path,
) -> None:
    raw = fake_config_dict(tmp_path)
    raw["budgets"] = [BUDGET]
    config = tmp_path / "switchyard.yaml"
    config.write_text(yaml.safe_dump(raw))
    store = GovernanceStore(tmp_path / "switchyard.governance.db")
    # The running gateway holds 1.41 dollars for a call that is still in flight.
    running = BudgetBook(store, [AGENTS_MONTH])
    held = await running.reserve("r1#1", Scope(app="agents", key_id="k1"), 1_410_000_000)

    result = CliRunner().invoke(cli, ["budgets", "list", "--config", str(config)])
    assert result.exit_code == 0, result.output
    row = next(line for line in result.output.splitlines() if "agents-month" in line)
    assert "$1.41" in row  # shown as reserved, not spent
    settled = store.query("SELECT COUNT(*) AS n FROM budget_events WHERE kind = 'settle'")
    assert settled[0]["n"] == 0

    await running.settle(held, 36_110_000)
    later = BudgetBook(GovernanceStore(tmp_path / "switchyard.governance.db"), [AGENTS_MONTH])
    later.recover()
    assert later.status("agents-month")["spent_nusd"] == 36_110_000
