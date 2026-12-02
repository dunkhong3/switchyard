"""The nightly refit of a bandit policy and its promotion draft (M15, design section 14.8)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from support.gateway import gateway_harness
from switchyard.execution.feedback import record
from switchyard.execution.learning import MIN_ROWS, learn

OPEN = {
    "loop_guard": False,
    "quality_floor": 0.0,
    "cache": {"exact": False, "semantic": False},
    "limits": {"rpm": None, "tpm": None, "concurrent": None},
}
OVERRIDES = {
    "policies": {"learner": {"type": "bandit", "base": "balanced"}},
    "apps": {"default": {**OPEN, "policy": "learner"}},
}


async def send(h: object, n: int) -> None:
    for i in range(n):
        body = {
            "model": "switchyard/auto",
            "messages": [{"role": "user", "content": f"Extract the date from note {i}."}],
            "max_tokens": 10,
        }
        sent = await h.client.post("/v1/chat/completions", json=body)  # type: ignore[attr-defined]
        assert sent.status_code == 200, sent.text
        await record(
            h.gateway,  # type: ignore[attr-defined]
            request_id=sent.headers["x-switchyard-request-id"],
            source="user",
            label="accept" if i % 4 else "reject",
        )


async def test_too_few_labels_skip_the_night(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path, overrides=OVERRIDES) as h:
        await send(h, 5)
        await h.gateway.ledger.flush()
        [found] = await learn(h.gateway, datetime.now(UTC))
    assert found == {"policy": "learner", "skipped": "5 labelled requests"}


async def test_a_refit_posterior_is_saved_and_drafted_with_an_offline_report(
    tmp_path: Path,
) -> None:
    async with gateway_harness(tmp_path, overrides=OVERRIDES) as h:
        await send(h, MIN_ROWS + 10)
        await h.gateway.ledger.flush()
        [found] = await learn(h.gateway, datetime.now(UTC))
        assert found["rows"] == MIN_ROWS + 10
        root = Path(h.gateway.config.router.artifacts_dir) / "lin_ts" / "learner"
        assert (root / f"{found['posterior']}.json").exists()
        draft = h.gateway.governance.registry.get("learner", found["version"])
        assert draft is not None
        assert draft.config["posterior"] == found["posterior"]
        report = draft.reports["offline"]
        assert report["kind"] == "offpolicy"
        assert report["passed"] == found["passed"]
        assert report["estimates"]["labelled"] == MIN_ROWS + 10
        assert draft.stage == ("shadow" if found["passed"] else "draft")
        assert h.gateway.router.bandit_for("learner", found["posterior"]) is not None
