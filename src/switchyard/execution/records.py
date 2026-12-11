"""Building ledger rows for one request, its attempts and its stored payload.

Rows are complete dictionaries with one shape per table, so the batched
writer can insert them in bulk. Content is stored according to the app's
`store_content` setting, compressed with zstd, and with secrets redacted
when the app asks for redaction (design sections 13.1 and 16.3).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import zstandard

from switchyard.core import jsonio
from switchyard.core.clock import utc_iso
from switchyard.core.redact import redact_value
from switchyard.core.types import CanonicalRequest, CanonicalResponse, Usage

_COMPRESSOR = zstandard.ZstdCompressor(level=3)


@dataclass
class AttemptRecord:
    n: int
    backend_id: str
    model: str
    started_at: str
    status: str = "ok"
    step: int = 0
    ttft_ms: float | None = None
    total_ms: float | None = None
    error_class: str | None = None
    usage: Usage | None = None
    provider_request_id: str | None = None
    est_cost_nusd: int | None = None
    cost_nusd: int | None = None
    cache_savings_nusd: int | None = None
    gpu_seconds: float | None = None
    energy_j: float | None = None
    # What translation lost on the way to this attempt's model (design section 6.3).
    transforms: list[str] = field(default_factory=lambda: list[str]())
    extra: dict[str, Any] = field(default_factory=lambda: dict[str, Any]())


def _ms(value: float | None) -> int | None:
    return None if value is None else round(value)


def attempt_row(request_id: str, attempt: AttemptRecord) -> dict[str, Any]:
    usage = attempt.usage
    row: dict[str, Any] = {
        "request_id": request_id,
        "n": attempt.n,
        "step": attempt.step,
        "backend_id": attempt.backend_id,
        "model": attempt.model,
        "started_at": attempt.started_at,
        "ttft_ms": _ms(attempt.ttft_ms),
        "total_ms": _ms(attempt.total_ms),
        "status": attempt.status,
        "error_class": attempt.error_class,
        "input_tokens": usage.input_tokens if usage else None,
        "cached_input_tokens": usage.cached_input_tokens if usage else None,
        "cache_write_tokens": usage.cache_write_tokens if usage else None,
        "output_tokens": usage.output_tokens if usage else None,
        "reasoning_tokens": usage.reasoning_tokens if usage else None,
        "provider_request_id": attempt.provider_request_id,
        "est_cost_nusd": attempt.est_cost_nusd,
        "cost_nusd": attempt.cost_nusd,
        "cache_savings_nusd": attempt.cache_savings_nusd,
        "gpu_alloc_nusd": None,
        "gpu_seconds": attempt.gpu_seconds,
        "energy_j": attempt.energy_j,
        "transforms_json": json.dumps(attempt.transforms) if attempt.transforms else None,
    }
    row.update(attempt.extra)
    return row


def request_row(
    req: CanonicalRequest,
    *,
    sensitivity: str,
    catalog_version: str,
    config_hash: str,
    final_model: str | None,
    status: str,
    http_status: int,
    error_code: str | None = None,
    usage: Usage | None = None,
    ttft_ms: float | None = None,
    total_ms: float | None = None,
    overhead_us: float | None = None,
    cache_result: str = "miss",
    est_cost_nusd: int | None = None,
    cost_nusd: int | None = None,
    cache_savings_nusd: int | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    tags = req.controls.tags
    row: dict[str, Any] = {
        "id": req.request_id,
        "received_at": utc_iso(req.received_at),
        "app": req.app,
        "key_id": req.key_id,
        "session_id": req.controls.session_id,
        "lease_id": req.controls.lease_id,
        "inbound": req.inbound,
        "requested_model": req.requested_model,
        "stream": int(req.stream),
        "task": req.controls.task,
        "prompt_family": None,
        "sensitivity": sensitivity,
        "policy_name": None,
        "policy_version": None,
        "router_version": None,
        "catalog_version": catalog_version,
        "config_hash": config_hash,
        "cache_result": cache_result,
        "final_model": final_model,
        "status": status,
        "error_code": error_code,
        "http_status": http_status,
        "input_tokens": usage.input_tokens if usage else None,
        "cached_input_tokens": usage.cached_input_tokens if usage else None,
        "cache_write_tokens": usage.cache_write_tokens if usage else None,
        "output_tokens": usage.output_tokens if usage else None,
        "reasoning_tokens": usage.reasoning_tokens if usage else None,
        "usage_estimated": int(bool(usage and usage.estimated)),
        "ttft_ms": _ms(ttft_ms),
        "total_ms": _ms(total_ms),
        "overhead_us": None if overhead_us is None else round(overhead_us),
        "tags_json": json.dumps(tags, sort_keys=True) if tags else None,
        "est_cost_nusd": est_cost_nusd,
        "cost_nusd": cost_nusd,
        "gpu_alloc_nusd": None,
        "cache_savings_nusd": cache_savings_nusd,
    }
    if extra:
        row.update(extra)
    return row


def compress(obj: Any) -> bytes:
    return _COMPRESSOR.compress(jsonio.dumps(obj))


def decompress(blob: bytes) -> Any:
    return jsonio.loads(zstandard.ZstdDecompressor().decompress(blob))


def payload_row(
    req: CanonicalRequest, resp: CanonicalResponse | None, *, store_content: str
) -> dict[str, Any] | None:
    """Return the payload row for a request, or None when the app stores no content."""
    if store_content == "none":
        return None
    request_doc: Any = req.model_dump(mode="json")
    response_doc: Any = resp.model_dump(mode="json") if resp is not None else None
    redacted = store_content == "redacted"
    if redacted:
        request_doc = redact_value(request_doc)
        response_doc = redact_value(response_doc)
    return {
        "request_id": req.request_id,
        "created_at": utc_iso(req.received_at),
        "request_zst": compress(request_doc),
        "response_zst": compress(response_doc) if response_doc is not None else None,
        "redacted": int(redacted),
    }
