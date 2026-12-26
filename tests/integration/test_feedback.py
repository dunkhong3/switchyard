"""Feedback, implicit rejects and stored routing embeddings (M15, design sections 5.8 and 14.8)."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from support.gateway import GatewayHarness, gateway_harness
from switchyard.execution.feedback import RepeatWatch

ASK = {
    "model": "fake/small",
    "messages": [{"role": "user", "content": "Name a colour."}],
    "temperature": 0.7,
}


def rows(h: GatewayHarness, sql: str, *params: Any) -> list[tuple[Any, ...]]:
    path = str(h.gateway.config.storage.db_url).split("///", 1)[1]
    conn = sqlite3.connect(path)
    try:
        return list(conn.execute(sql, params).fetchall())
    finally:
        conn.close()


async def settle(h: GatewayHarness) -> None:
    await h.gateway.ledger.flush()
    if h.gateway.background:
        await asyncio.gather(*h.gateway.background, return_exceptions=True)


async def test_feedback_labels_only_the_keys_own_answers_and_replaces_itself(
    tmp_path: Path,
) -> None:
    async with gateway_harness(tmp_path, auth="keys") as h:
        assert h.keys is not None
        sent = await h.client.post("/v1/chat/completions", json=ASK, headers=h.headers())
        request_id = sent.headers["x-switchyard-request-id"]
        first = await h.client.post(
            "/v1/feedback",
            json={"request_id": request_id, "label": "reject", "reason": "json_parse_failed"},
            headers=h.headers(),
        )
        assert first.status_code == 200, first.text
        assert first.json()["source"] == "user"
        again = await h.client.post(
            "/v1/feedback",
            json={"request_id": request_id, "label": "accept", "score": 0.9},
            headers=h.headers(),
        )
        assert again.status_code == 200
        assert rows(h, "SELECT label, score, reason FROM feedback") == [("accept", 0.9, None)]
        other, _ = await h.keys.create("other", scopes=("chat", "feedback"))
        foreign = await h.client.post(
            "/v1/feedback",
            json={"request_id": request_id, "label": "reject"},
            headers={"authorization": f"Bearer {other}"},
        )
        assert foreign.status_code == 404
        unknown = await h.client.post(
            "/v1/feedback", json={"request_id": "nope", "label": "accept"}, headers=h.headers()
        )
        assert unknown.status_code == 404
        bad = await h.client.post(
            "/v1/feedback",
            json={"request_id": request_id, "label": "great"},
            headers=h.headers(),
        )
        assert bad.status_code == 422


async def test_asking_again_within_a_minute_marks_the_earlier_answer_rejected(
    tmp_path: Path,
) -> None:
    async with gateway_harness(tmp_path) as h:
        body = {**ASK, "switchyard": {"session_id": "s-1"}}
        first = await h.client.post("/v1/chat/completions", json=body)
        second = await h.client.post("/v1/chat/completions", json=body)
        other = {**body, "messages": [{"role": "user", "content": "Name a fruit."}]}
        await h.client.post("/v1/chat/completions", json=other)
        await settle(h)
        found = rows(h, "SELECT request_id, source, label, reason FROM feedback")
        assert found == [
            (first.headers["x-switchyard-request-id"], "implicit", "reject", "repeated_within_60s")
        ]
        assert second.headers["x-switchyard-request-id"] not in {r[0] for r in found}


def test_a_repeat_counts_only_within_its_window_and_after_an_answer() -> None:
    watch = RepeatWatch()
    assert watch.observe("s", "f", "r1", 0.0, answered=False) is None
    assert watch.observe("s", "f", "r2", 10.0, answered=True) is None
    assert watch.observe("s", "f", "r3", 69.0, answered=True) == "r2"
    assert watch.observe("s", "f", "r4", 130.0, answered=True) is None
    assert watch.observe("t", "f", "r5", 131.0, answered=True) is None


class NeedsEmbedding:
    """A predictor that asks for the routing embedding and otherwise predicts like the one it wraps."""

    needs_embedding = True

    def __init__(self, inner: Any) -> None:
        self.inner = inner

    @property
    def name(self) -> str:
        return str(self.inner.name)

    @property
    def version(self) -> str:
        return str(self.inner.version)

    def predict(self, features: Any, models: Sequence[str]) -> Any:
        return self.inner.predict(features, models)


async def test_the_routing_embedding_is_kept_as_float16(tmp_path: Path) -> None:
    async with gateway_harness(tmp_path) as h:
        router = h.gateway.router
        router.predictor = NeedsEmbedding(router.predictor)
        router.predictors = {k: NeedsEmbedding(v) for k, v in router.predictors.items()}
        sent = await h.client.post("/v1/chat/completions", json={**ASK, "model": "switchyard/auto"})
        assert sent.status_code == 200
        pinned = await h.client.post("/v1/chat/completions", json=ASK)
        await settle(h)
        [(request_id, model, dim, blob)] = rows(
            h, "SELECT request_id, model, dim, vector FROM request_embeddings"
        )
        assert request_id == sent.headers["x-switchyard-request-id"]
        assert request_id != pinned.headers["x-switchyard-request-id"]
        assert model == "hash"
        assert len(blob) == dim * 2
        vector = np.frombuffer(blob, dtype=np.float16)
        assert np.isfinite(vector).all()


def asking(n: int, model: str = "fake/small") -> dict[str, Any]:
    """A request whose words differ from every other one, so no cache or repeat watch joins them."""
    return {**ASK, "model": model, "messages": [{"role": "user", "content": f"Name colour {n}."}]}


EXTRACT = {"x-switchyard-task": "extract"}


async def test_a_label_moves_the_prior_at_once_and_a_replacement_takes_the_first_ones_place(
    tmp_path: Path,
) -> None:
    async with gateway_harness(tmp_path, auth="keys") as h:
        hinted = await h.client.post(
            "/v1/chat/completions", json=asking(1), headers=h.headers() | EXTRACT
        )
        untasked = await h.client.post("/v1/chat/completions", json=asking(2), headers=h.headers())
        await settle(h)
        stats = h.gateway.label_stats
        for label in ("accept", "reject"):
            body = {
                "request_id": hinted.headers["x-switchyard-request-id"],
                "label": label,
                "source": "verifier",
            }
            sent = await h.client.post("/v1/feedback", json=body, headers=h.headers())
            assert sent.status_code == 200, sent.text
        # The reject replaced the accept, so it counts once and the accept not at all.
        assert stats.by_task[("extract", "fake/small")] == (0.0, 1)
        assert stats.by_model["fake/small"] == (0.0, 1)
        body = {"request_id": untasked.headers["x-switchyard-request-id"], "label": "accept"}
        assert (await h.client.post("/v1/feedback", json=body, headers=h.headers())).is_success
        # A pinned request with no task hint cannot say which task its label is evidence for.
        assert stats.by_model["fake/small"] == (0.0, 1)


async def test_the_labels_in_the_ledger_move_the_prior_when_the_gateway_starts(
    tmp_path: Path,
) -> None:
    async with gateway_harness(tmp_path, auth="keys") as h:
        sent = await h.client.post(
            "/v1/chat/completions", json=asking(1), headers=h.headers() | EXTRACT
        )
        await settle(h)
        body = {"request_id": sent.headers["x-switchyard-request-id"], "label": "partial"}
        assert (await h.client.post("/v1/feedback", json=body, headers=h.headers())).is_success
    async with gateway_harness(tmp_path, auth="keys") as again:
        assert again.gateway.label_stats.by_task[("extract", "fake/small")] == (0.5, 1)


async def test_the_steps_of_a_session_count_as_one_label_now_and_after_a_restart(
    tmp_path: Path,
) -> None:
    async with gateway_harness(tmp_path, auth="keys") as h:
        for n, session in enumerate(("long", "long", "long", "short")):
            headers = h.headers() | EXTRACT | {"x-switchyard-session": session}
            sent = await h.client.post("/v1/chat/completions", json=asking(n), headers=headers)
            body = {
                "request_id": sent.headers["x-switchyard-request-id"],
                "label": "accept" if session == "long" else "reject",
                "source": "verifier",
            }
            assert (await h.client.post("/v1/feedback", json=body, headers=h.headers())).is_success
        assert h.gateway.label_stats.by_task[("extract", "fake/small")] == (1.0, 2)
    async with gateway_harness(tmp_path, auth="keys") as again:
        assert again.gateway.label_stats.by_task[("extract", "fake/small")] == (1.0, 2)


async def test_a_model_is_credited_only_with_the_steps_of_a_session_it_answered(
    tmp_path: Path,
) -> None:
    """Regression test, since a label on one step gave its model a whole session's credit, so a
    cheap model that answered the last of four steps was paid for the work of the strong one."""
    async with gateway_harness(tmp_path, auth="keys") as h:
        headers = h.headers() | EXTRACT | {"x-switchyard-session": "mixed"}
        ids = []
        for n, model in enumerate(("fake/large", "fake/large", "fake/large", "fake/small")):
            body = {**asking(n), "model": model}
            sent = await h.client.post("/v1/chat/completions", json=body, headers=headers)
            assert sent.headers["x-switchyard-model"] == model
            ids.append(sent.headers["x-switchyard-request-id"])
        label = {"request_id": ids[-1], "label": "accept"}
        assert (await h.client.post("/v1/feedback", json=label, headers=h.headers())).is_success
        assert h.gateway.label_stats.by_task == {("extract", "fake/small"): (0.25, 0.25)}
    async with gateway_harness(tmp_path, auth="keys") as again:
        assert again.gateway.label_stats.by_task == {("extract", "fake/small"): (0.25, 0.25)}


async def test_labels_teach_economy_to_send_a_task_to_the_cheaper_model(tmp_path: Path) -> None:
    routed = {**ASK, "model": "switchyard/economy"}
    async with gateway_harness(tmp_path, auth="keys") as h:
        before = await h.client.post(
            "/v1/chat/completions", json=routed, headers=h.headers() | EXTRACT
        )
        # On the catalog's priors alone only the dearer model clears the default floor of 0.85.
        assert before.headers["x-switchyard-model"] == "fake/large"
        ids = []
        for n in range(20):
            sent = await h.client.post(
                "/v1/chat/completions", json=asking(n), headers=h.headers() | EXTRACT
            )
            ids.append(sent.headers["x-switchyard-request-id"])
        await settle(h)
        for request_id in ids:
            body = {"request_id": request_id, "label": "accept", "source": "verifier"}
            assert (await h.client.post("/v1/feedback", json=body, headers=h.headers())).is_success
        after = await h.client.post(
            "/v1/chat/completions",
            json={**routed, "messages": [{"role": "user", "content": "Name a shade."}]},
            headers=h.headers() | EXTRACT,
        )
        assert after.headers["x-switchyard-model"] == "fake/small"


async def test_a_label_that_arrives_before_its_request_is_stored_still_moves_the_prior(
    tmp_path: Path,
) -> None:
    async with gateway_harness(tmp_path, auth="keys") as h:
        sent = await h.client.post(
            "/v1/chat/completions", json=asking(1), headers=h.headers() | EXTRACT
        )
        # No settle here, so the ledger's writer may not have stored the request yet.
        body = {"request_id": sent.headers["x-switchyard-request-id"], "label": "accept"}
        assert (await h.client.post("/v1/feedback", json=body, headers=h.headers())).is_success
        assert h.gateway.label_stats.by_task[("extract", "fake/small")] == (1.0, 1)
