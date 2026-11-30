"""The fake serving engine, which adds a queue, latency, a prefix cache and failures to fake answers.

A queue with `max_num_seqs` slots approximates continuous batching, which is
how vLLM serves many requests at once. Time to first token is queue wait,
plus a base, plus prompt tokens over prefill throughput, and each output
token takes `tpot_ms` stretched by how many requests run at the same time.
Every sleep is scaled by `time_scale`, so tests run fast. The engine keeps
the counters a vLLM server would expose, so the metrics scraper and the
latency model can be tested against it (design section 10.7).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
from collections import OrderedDict
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from switchyard.core.clock import Clock, SystemClock
from switchyard.core.errors import Overloaded, RateLimited, StreamInterrupted, UpstreamServerError
from switchyard.core.rng import stable_unit
from switchyard.core.types import (
    CanonicalRequest,
    CanonicalResponse,
    Finish,
    Message,
    Part,
    ReasoningDelta,
    ReasoningPart,
    StreamEvent,
    StreamStart,
    TextDelta,
    TextPart,
    Timings,
    ToolCallDelta,
    Usage,
    UsageEvent,
)
from switchyard.providers.fake.answers import FakeAnswer, decide, estimate_tokens, prompt_tokens
from switchyard.providers.fake.profile import FakeModelProfile, FakeProfile


@dataclass
class ModelState:
    running: int = 0
    waiting: int = 0
    asleep: bool = False
    running_tokens: int = 0
    requests_total: int = 0
    preemptions: int = 0
    prefix_queries: int = 0
    prefix_hits: int = 0
    ttft_samples: list[float] = field(default_factory=lambda: list[float]())
    queue_samples: list[float] = field(default_factory=lambda: list[float]())
    itl_samples: list[float] = field(default_factory=lambda: list[float]())
    changed: asyncio.Condition | None = None


class FakeEngine:
    def __init__(
        self,
        profile: FakeProfile,
        *,
        clock: Clock | None = None,
        seed: int | None = None,
        failure_seed: int | None = None,
    ):
        self.profile = profile
        self.clock = clock or SystemClock()
        self.seed = profile.seed if seed is None else seed
        # Replicas of one fake share their answers but not their failures, so
        # an injected outage on one backend is not mirrored on the others.
        self.failure_seed = self.seed if failure_seed is None else failure_seed
        self.state: dict[str, ModelState] = {name: ModelState() for name in profile.models}
        self._prefix: OrderedDict[tuple[str, str], int] = OrderedDict()
        self._prefix_capacity = 50_000
        self._attempts = 0

    def model(self, name: str) -> FakeModelProfile:
        if name in self.profile.models:
            return self.profile.models[name]
        short = name.split("/")[-1]
        for key, prof in self.profile.models.items():
            if key.split("/")[-1] == short:
                return prof
        raise UpstreamServerError(f"fake server does not serve {name}")

    def _state(self, name: str) -> ModelState:
        key = (
            name
            if name in self.state
            else next((k for k in self.state if k.split("/")[-1] == name.split("/")[-1]), name)
        )
        return self.state.setdefault(key, ModelState())

    # Prefix cache, which counts the longest message-boundary prefix seen before.

    def _cached_tokens(self, model: str, req: CanonicalRequest) -> int:
        digest = hashlib.sha256()
        boundaries: list[tuple[str, int]] = []
        tokens = 0
        for block in req.system:
            digest.update(json.dumps(block.model_dump(), sort_keys=True).encode())
            tokens += 4 + sum(estimate_tokens(p.text) for p in block.parts)
            boundaries.append((digest.hexdigest(), tokens))
        for message in req.messages:
            digest.update(json.dumps(message.model_dump(), sort_keys=True).encode())
            tokens += 4 + estimate_tokens(message.text())
            boundaries.append((digest.hexdigest(), tokens))
        cached = 0
        for digest_hex, count in boundaries[:-1]:
            key = (model, digest_hex)
            if key in self._prefix:
                cached = count
                self._prefix.move_to_end(key)
        for digest_hex, count in boundaries:
            self._prefix[(model, digest_hex)] = count
            if len(self._prefix) > self._prefix_capacity:
                self._prefix.popitem(last=False)
        state = self._state(model)
        state.prefix_queries += tokens
        state.prefix_hits += cached
        return cached

    # The load model.

    async def _admit(self, model: str, prof: FakeModelProfile) -> float:
        state = self._state(model)
        if state.changed is None:
            state.changed = asyncio.Condition()
        start = self.clock.monotonic()
        async with state.changed:
            state.waiting += 1
            try:
                await state.changed.wait_for(lambda: state.running < prof.capacity.max_num_seqs)
            finally:
                state.waiting -= 1
            state.running += 1
        return (self.clock.monotonic() - start) * 1000.0

    async def _release(self, model: str) -> None:
        state = self._state(model)
        assert state.changed is not None
        async with state.changed:
            state.running -= 1
            state.changed.notify_all()

    async def _sleep_ms(self, ms: float) -> None:
        scaled = ms * self.profile.time_scale / 1000.0
        if scaled > 0:
            await self.clock.sleep(scaled)

    def _jitter(self, prof: FakeModelProfile, *parts: object) -> float:
        u = stable_unit(self.seed, "jitter", *parts)
        z = math.sqrt(2) * _erfinv(2 * min(max(u, 1e-6), 1 - 1e-6) - 1)
        return math.exp(prof.latency.jitter_sigma * z - prof.latency.jitter_sigma**2 / 2)

    def _maybe_fail(self, model: str, prof: FakeModelProfile, meta: dict[str, str]) -> str | None:
        """Pick this attempt's injected failure, if any, from the profile or the eval runner's request."""
        self._attempts += 1
        forced = meta.get("eval_fault")
        if forced in ("error", "rate_limit", "timeout", "drop", "early", "overloaded", "slow"):
            return forced
        u = stable_unit(self.failure_seed, model, "fail", self._attempts)
        f = prof.failures
        if u < f.error_rate:
            return "error"
        u -= f.error_rate
        if u < f.rate_limit_rate:
            return "rate_limit"
        u -= f.rate_limit_rate
        if u < f.timeout_rate:
            return "timeout"
        u -= f.timeout_rate
        if u < f.midstream_drop_rate:
            return "drop"
        u -= f.midstream_drop_rate
        if u < f.early_drop_rate:
            return "early"
        return None

    async def _run(
        self, req: CanonicalRequest, model: str, meta: dict[str, str], limit: int | None
    ) -> tuple[FakeAnswer, Usage, float, float, str | None, FakeModelProfile]:
        prof = self.model(model)
        state = self._state(model)
        if state.asleep:
            raise Overloaded(f"{model} is asleep")
        failure = self._maybe_fail(model, prof, meta)
        if failure == "overloaded":
            raise Overloaded(f"fake {model} is overloaded on purpose")
        if failure == "error":
            raise UpstreamServerError(f"fake {model} failed on purpose")
        if failure == "rate_limit":
            raise RateLimited(
                f"fake {model} is rate limited", retry_after_s=prof.failures.retry_after_s
            )
        if failure == "timeout":
            await self.clock.sleep(prof.failures.hang_s)
        if failure == "slow":
            await self.clock.sleep(prof.failures.slow_s)
        answer = decide(req, model, prof, meta, self.seed, max_output_tokens=limit)
        n_prompt = prompt_tokens(req)
        cached = min(self._cached_tokens(model, req), n_prompt)
        n_out = estimate_tokens(answer.text) + sum(
            estimate_tokens(c.name + c.arguments) for c in answer.tool_calls
        )
        reasoning_tokens = estimate_tokens(answer.reasoning or "")
        usage = Usage(
            input_tokens=n_prompt,
            cached_input_tokens=cached,
            output_tokens=max(n_out + reasoning_tokens, 1),
            reasoning_tokens=reasoning_tokens,
        )
        jitter = self._jitter(prof, model, req.request_id)
        ttft = (
            prof.latency.ttft_ms_base + (n_prompt - cached) / prof.latency.prefill_tps * 1000.0
        ) * jitter
        tpot = (
            prof.latency.tpot_ms
            * (1 + prof.capacity.decode_slowdown_per_seq * max(state.running - 1, 0))
            * jitter
        )
        return answer, usage, ttft, tpot, failure, prof

    async def complete(
        self,
        req: CanonicalRequest,
        model: str,
        meta: dict[str, str] | None = None,
        *,
        max_output_tokens: int | None = None,
    ) -> CanonicalResponse:
        meta = meta or {}
        prof = self.model(model)
        queue_ms = await self._admit(model, prof)
        state = self._state(model)
        added = 0
        try:
            answer, usage, ttft, tpot, failure, _ = await self._run(
                req, model, meta, max_output_tokens
            )
            added = usage.input_tokens
            state.running_tokens += added
            await self._sleep_ms(ttft + tpot * usage.output_tokens)
            if failure in ("drop", "early"):
                raise UpstreamServerError(f"fake {model} dropped the connection")
            state.requests_total += 1
            state.ttft_samples.append(ttft / 1000.0)
            state.queue_samples.append(queue_ms / 1000.0)
            return self._response(
                req,
                model,
                answer,
                usage,
                Timings(
                    queue_ms=queue_ms, ttft_ms=ttft, total_ms=ttft + tpot * usage.output_tokens
                ),
            )
        finally:
            state.running_tokens = max(0, state.running_tokens - added)
            await self._release(model)

    def _response(
        self, req: CanonicalRequest, model: str, answer: FakeAnswer, usage: Usage, timings: Timings
    ) -> CanonicalResponse:
        parts: list[Part] = []
        if answer.reasoning:
            parts.append(
                ReasoningPart(
                    origin_provider="fake",
                    origin_model=model,
                    text=answer.reasoning,
                    opaque={"signature": answer.signature},
                )
            )
        if answer.text:
            parts.append(TextPart(text=answer.text))
        rid = (
            "fake-"
            + hashlib.sha256(f"{req.request_id}:{model}:{self._attempts}".encode()).hexdigest()[:24]
        )
        return CanonicalResponse(
            id=rid,
            model=model,
            backend_id="fake",
            message=Message(role="assistant", parts=parts, tool_calls=answer.tool_calls),
            finish_reason=answer.finish_reason,
            usage=usage,
            timings=timings,
            provider_request_id=rid,
            logprobs=answer.logprobs,
            stop_sequence=answer.stop_sequence,
        )

    async def stream(
        self,
        req: CanonicalRequest,
        model: str,
        meta: dict[str, str] | None = None,
        *,
        max_output_tokens: int | None = None,
    ) -> AsyncIterator[StreamEvent]:
        meta = meta or {}
        prof = self.model(model)
        await self._admit(model, prof)
        state = self._state(model)
        try:
            answer, usage, ttft, tpot, failure, _ = await self._run(
                req, model, meta, max_output_tokens
            )
            rid = (
                "fake-"
                + hashlib.sha256(f"{req.request_id}:{model}:{self._attempts}".encode()).hexdigest()[
                    :24
                ]
            )
            yield StreamStart(id=rid, model=model, provider_request_id=rid)
            if failure == "early":
                raise StreamInterrupted(
                    f"fake {model} dropped before its first token", tokens_sent=0
                )
            await self._sleep_ms(ttft)
            state.ttft_samples.append(ttft / 1000.0)
            if answer.reasoning:
                yield ReasoningDelta(text=answer.reasoning)
                yield ReasoningDelta(signature=answer.signature)
            words = answer.text.split(" ") if answer.text else []
            chunks = [
                " ".join(words[i : i + 4]) + (" " if i + 4 < len(words) else "")
                for i in range(0, len(words), 4)
            ]
            drop_at = len(chunks) // 2 if failure == "drop" else -1
            for i, chunk in enumerate(chunks):
                if i == drop_at and i > 0:
                    raise StreamInterrupted(f"fake {model} dropped mid-stream", tokens_sent=i)
                yield TextDelta(text=chunk)
                await self._sleep_ms(tpot * estimate_tokens(chunk))
                state.itl_samples.append(tpot / 1000.0)
            if failure == "drop" and drop_at <= 0:
                raise StreamInterrupted(f"fake {model} dropped mid-stream", tokens_sent=len(chunks))
            for index, call in enumerate(answer.tool_calls):
                half = len(call.arguments) // 2
                yield ToolCallDelta(
                    index=index, id=call.id, name=call.name, arguments=call.arguments[:half]
                )
                yield ToolCallDelta(index=index, arguments=call.arguments[half:])
            yield Finish(finish_reason=answer.finish_reason, stop_sequence=answer.stop_sequence)
            yield UsageEvent(usage=usage)
            state.requests_total += 1
        finally:
            await self._release(model)

    # Sleep mode, as vLLM exposes it.

    async def sleep_model(self, model: str | None = None) -> None:
        for name in [model] if model else list(self.state):
            self._state(name).asleep = True

    async def wake_model(self, model: str | None = None) -> None:
        for name in [model] if model else list(self.state):
            if self._state(name).asleep:
                await self._sleep_ms(self.model(name).sleep.wake_ms)
                self._state(name).asleep = False

    def kv_usage(self, model: str) -> float:
        prof = self.model(model)
        return min(1.0, self._state(model).running_tokens / max(prof.capacity.kv_tokens, 1))


def _erfinv(y: float) -> float:
    """Inverse error function by Winitzki's approximation, refined with two Newton steps."""
    a = 0.147
    ln = math.log(1 - y * y)
    first = 2 / (math.pi * a) + ln / 2
    x = math.copysign(math.sqrt(math.sqrt(first * first - ln / a) - first), y)
    for _ in range(2):
        err = math.erf(x) - y
        x -= err / (2 / math.sqrt(math.pi) * math.exp(-x * x))
    return x
