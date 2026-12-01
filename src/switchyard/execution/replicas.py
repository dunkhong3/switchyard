"""Putting a model's local replicas in order before a request goes out (design section 10.6).

This is the gateway's half of replica scoring, which gathers what
`local/replicas.py` scores. The expected prefix hits come from each
backend's index of the prompts sent to it, the queue delay comes from the
model's local latency predictor, or from the catalog-based predictor's fixed
step per waiting request when there is none, and the running and waiting
counts come from `Gateway.backend_load`. Only models served by more than
one local backend are ordered or recorded, so a single backend per model
costs nothing.
"""

from __future__ import annotations

from switchyard.context.sessions import rolling_hashes
from switchyard.core.types import CanonicalRequest
from switchyard.execution.gateway import Gateway
from switchyard.execution.plan import Target
from switchyard.local.replicas import Replica, order
from switchyard.routing.latency import PREFILL_TPS, QUEUE_STEP_MS


def order_replicas(gw: Gateway, req: CanonicalRequest, targets: list[Target]) -> list[Target]:
    """The same targets with one model's local backends sorted by score, the rest left in place."""
    local = [t for t in targets if t.local]
    if len(local) < 2 or local[0].model not in gw.replicated:
        return targets
    hashes, tokens = rolling_hashes(local[0].request or req)
    model = gw.router.local_latency.get(local[0].model)
    cfg = gw.config.local.replicas
    w_prefix = cfg.w_prefix
    if w_prefix is None:
        w_prefix = 1000.0 / (model.prefill_tps if model is not None else PREFILL_TPS)
    views: list[Replica] = []
    for t in local:
        running, waiting, _, _ = gw.backend_load(t.provider_id, t.model)
        queue = model.queue_ms(running, waiting) if model is not None else waiting * QUEUE_STEP_MS
        hits = gw.prefix_index(t.provider_id).hit_tokens(hashes, tokens)
        views.append(Replica(t.provider_id, hits, queue, running + waiting))
    by_id = {t.provider_id: t for t in local}
    ranked = iter(
        [by_id[r.provider_id] for r in order(views, w_prefix=w_prefix, w_load=cfg.w_load)]
    )
    return [next(ranked) if t.local else t for t in targets]


def note_sent(gw: Gateway, req: CanonicalRequest, target: Target) -> None:
    """Remember a prompt sent to a replicated local model, whose backend now likely caches its prefix."""
    if not target.local or target.model not in gw.replicated:
        return
    hashes, tokens = rolling_hashes(target.request or req)
    kv = gw.backend_load(target.provider_id, target.model)[2]
    gw.prefix_index(target.provider_id).record(hashes, tokens, kv)
