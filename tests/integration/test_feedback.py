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
