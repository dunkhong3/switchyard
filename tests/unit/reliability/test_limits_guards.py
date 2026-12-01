from __future__ import annotations

import asyncio
import math
from datetime import UTC, datetime

import pytest

from switchyard.core.clock import ManualClock
from switchyard.core.errors import LoopDetected, RequestTooLarge, ShedOverloaded, UpstreamTimeout
from switchyard.core.types import (
    CanonicalRequest,
    ImagePart,
    Message,
    TextPart,
    ToolCall,
    ToolResultPart,
    ToolSpec,
)
from switchyard.reliability.admission import Admission, check_size, watch_loop_lag
from switchyard.reliability.hedge import hedged
from switchyard.reliability.loopguard import LoopGuard, LoopGuardSettings
from switchyard.reliability.ratelimit import (
    ClientLimiter,
    ClientLimits,
    TokenBucket,
    UpstreamLimiter,
    _parse_duration,
)
from switchyard.reliability.timeouts import next_within, request_deadline_s


def test_token_bucket_refills_and_reports_waits() -> None:
    clock = ManualClock()
    bucket = TokenBucket(clock, 60.0)
    assert bucket.wait_s(60) == 0.0
    bucket.take(60)
    assert bucket.wait_s(1) == pytest.approx(1.0)
    clock.advance(30)
    assert bucket.wait_s(30) == 0.0
    assert bucket.wait_s(61) == math.inf
    bucket.give_back(100)
    assert bucket.tokens == 60
    bucket.clamp(5)
    assert bucket.tokens == 5


def test_upstream_limiter_admits_within_a_budget_and_reads_headers() -> None:
    clock = ManualClock()
    limiter = UpstreamLimiter(clock, rpm=2, tpm=1000, family="openai")
    assert limiter.admit(100, within_s=0)
    assert limiter.admit(100, within_s=0)
    assert not limiter.admit(100, within_s=1)
    assert limiter.admit(100, within_s=31)
    seen = limiter.observe(
        {
            "x-ratelimit-remaining-requests": "0",
            "x-ratelimit-remaining-tokens": "10",
            "retry-after": "7",
        }
    )
    assert seen == {"requests": 0.0, "tokens": 10.0}
    assert limiter.wait_s(1) >= 7.0
    assert limiter.observe({"retry-after": "soon", "x-ratelimit-remaining-tokens": "many"}) == {}


def test_header_resets_block_a_limiter_without_buckets() -> None:
    clock = ManualClock()
    now = datetime(2026, 1, 1, tzinfo=UTC)
    anthropic = UpstreamLimiter(clock, family="anthropic")
    anthropic.observe(
        {
            "anthropic-ratelimit-requests-remaining": "0",
            "anthropic-ratelimit-requests-reset": "2026-01-01T00:00:20Z",
        },
        now=now,
    )
    assert anthropic.wait_s(1) == pytest.approx(20.0)
    openai = UpstreamLimiter(clock, family="openai")
    openai.observe({"x-ratelimit-remaining-tokens": "0", "x-ratelimit-reset-tokens": "1m30s"})
    assert openai.wait_s(1) == pytest.approx(90.0)
    assert UpstreamLimiter(clock, family="other").observe({"x": "1"}) == {}


@pytest.mark.parametrize(
    ("text", "seconds"),
    [
        ("1.5s", 1.5),
        ("150ms", 0.15),
        ("2m30s", 150.0),
        ("1h", 3600.0),
        ("7", 7.0),
        ("", None),
        ("5x", None),
        ("not-a-time", None),
    ],
)
def test_duration_parsing(text: str, seconds: float | None) -> None:
    assert _parse_duration(text, None) == seconds


def test_rfc3339_reset_needs_a_reference_time() -> None:
    assert _parse_duration("2026-01-01T00:00:10Z", None) is None
    assert _parse_duration("2026-01-01T00:00:10Z", datetime(2026, 1, 1, tzinfo=UTC)) == 10.0


def test_client_limiter_enforces_rpm_tpm_and_concurrency() -> None:
    clock = ManualClock()
    limiter = ClientLimiter(clock)
    key = ("k", "app")
    limits = ClientLimits(rpm=2, tpm=100, concurrent=5)
    assert limiter.check(key, limits, 10) is None
    assert limiter.check(key, limits, 10) is None
    wait = limiter.check(key, limits, 10)
    assert wait is not None
    assert wait >= 1.0
    clock.advance(60)
    assert limiter.check(key, limits, 10) is None
    busy = ClientLimits(rpm=None, tpm=None, concurrent=1)
    other = ("k2", "app")
    assert limiter.check(other, busy, 1) is None
    assert limiter.check(other, busy, 1) == 1.0
    limiter.release(other)
    assert limiter.check(other, busy, 1) is None
    tokens = ClientLimits(rpm=None, tpm=50, concurrent=None)
    assert limiter.check(("k3", "a"), tokens, 500) is None
    assert limiter.check(("k3", "a"), tokens, 1) is not None


def test_admission_caps_priority_and_lag() -> None:
    adm = Admission(global_max=2, shed_lag_s=0.2)
    adm.enter()
    adm.enter()
    with pytest.raises(ShedOverloaded) as info:
        adm.enter()
    assert 1 <= (info.value.retry_after_s or 0) <= 5
    adm.inflight = 2
    adm.enter("high")
    with pytest.raises(ShedOverloaded):
        adm.enter("high")
    adm.global_max = 10
    adm.inflight = 10
    adm.enter("high")
    adm.inflight = 0
    adm.lag_s = 0.5
    with pytest.raises(ShedOverloaded, match="lagging"):
        adm.enter()
    adm.enter("high")
    adm.exit()
    adm.exit()
    assert adm.inflight == 0
    adm.backend_enter("b")
    assert adm.backend_load("b") == 1
    adm.backend_exit("b")
    adm.backend_exit("b")
    assert adm.backend_load("b") == 0


def _req(messages: list[Message], tools: int = 0) -> CanonicalRequest:
    return CanonicalRequest(
        request_id="r",
        received_at=datetime(2026, 1, 1, tzinfo=UTC),
        app="a",
        key_id="k",
        inbound="openai_chat",
        requested_model="m",
        messages=messages,
        tools=[ToolSpec(name=f"t{i}") for i in range(tools)],
    )


def test_size_limits() -> None:
    small = [Message(role="user", parts=[TextPart(text="x")])]
    check_size(_req(small), max_messages=2, max_tools=1, max_message_mb=1)
    with pytest.raises(RequestTooLarge):
        check_size(_req(small * 3), max_messages=2, max_tools=1, max_message_mb=1)
    with pytest.raises(RequestTooLarge):
        check_size(_req(small, tools=2), max_messages=2, max_tools=1, max_message_mb=1)
    big = [
        Message(
            role="user",
            parts=[TextPart(text="x" * 2000), ImagePart(source="base64", data="y" * 10)],
        )
    ]
    with pytest.raises(RequestTooLarge, match="message 0"):
        check_size(_req(big), max_messages=5, max_tools=1, max_message_mb=0.001)
    results = [
        Message(role="assistant", tool_calls=[ToolCall(id="c", name="f", arguments="{}")]),
        Message(
            role="tool",
            parts=[
                ToolResultPart(
                    tool_call_id="c",
                    content=[TextPart(text="z" * 2000), ImagePart(source="url", data="u")],
                )
            ],
        ),
    ]
    with pytest.raises(RequestTooLarge, match="message 1"):
        check_size(_req(results), max_messages=5, max_tools=1, max_message_mb=0.001)


def test_loop_guard_counts_repeats_turns_and_rate() -> None:
    clock = ManualClock()
    guard = LoopGuard(
        clock,
        LoopGuardSettings(
            repeat_count=5, window_s=60, max_turns_per_session=10, max_requests_per_minute=8
        ),
        max_sessions=2,
    )
    for _ in range(4):
        guard.check("s", "same")
    with pytest.raises(LoopDetected, match="repeated 5 times"):
        guard.check("s", "same")
    guard.reset("s")
    for _ in range(4):
        guard.check("s", "same")
        clock.advance(20)
    guard.check("s", "same")
    for i in range(8):
        guard.check("fast", f"f{i}")
    with pytest.raises(LoopDetected, match="more than 8 requests"):
        guard.check("fast", "f8")
    for i in range(10):
        clock.advance(10)
        guard.check("long", f"l{i}")
    clock.advance(10)
    with pytest.raises(LoopDetected, match="passed 10 turns"):
        guard.check("long", "l10")
    guard.check("derived", "x", explicit=False, request_turns=3)
    with pytest.raises(LoopDetected, match="passed 10 turns"):
        guard.check("derived", "y", explicit=False, request_turns=11)
    assert len(guard.sessions) <= 2


def test_request_deadlines() -> None:
    assert (
        request_deadline_s(request_slo_ms=2000, app_slo_ms=20000, pinned=True, reasoning=False)
        == 6.0
    )
    assert (
        request_deadline_s(request_slo_ms=None, app_slo_ms=20000, pinned=True, reasoning=False)
        == 600.0
    )
    assert (
        request_deadline_s(request_slo_ms=None, app_slo_ms=20000, pinned=False, reasoning=False)
        == 60.0
    )
    assert (
        request_deadline_s(
            request_slo_ms=None, app_slo_ms=20000, pinned=False, reasoning=True, attempt_s=300
        )
        == 300.0
    )
    assert (
        request_deadline_s(request_slo_ms=10_000_000, app_slo_ms=1, pinned=False, reasoning=False)
        == 600.0
    )


async def test_next_within_times_out_with_its_phase() -> None:
    async def slow():  # type: ignore[no-untyped-def]
        await asyncio.sleep(1)
        yield 1

    with pytest.raises(UpstreamTimeout) as info:
        await next_within(slow(), 0.01, phase="idle", backend_id="b")
    assert info.value.phase == "idle"

    async def quick():  # type: ignore[no-untyped-def]
        yield 2

    assert await next_within(quick(), 1, phase="ttft", backend_id="b") == 2


async def test_hedging_races_and_discards() -> None:
    discarded: list[str] = []

    async def discard(value: str) -> None:
        discarded.append(value)

    async def after(delay: float, value: str, fail: bool = False) -> str:
        await asyncio.sleep(delay)
        if fail:
            raise RuntimeError(value)
        return value

    assert await hedged(lambda: after(0, "fast"), lambda: after(0, "never"), 0.05, discard) == (
        "fast",
        0,
    )
    assert await hedged(lambda: after(0.2, "slow"), lambda: after(0, "second"), 0.01, discard) == (
        "second",
        1,
    )
    assert await hedged(lambda: after(0.05, "late"), None, 0.01) == ("late", 0)
    assert await hedged(
        lambda: after(0.02, "primary"), lambda: after(0.01, "x", fail=True), 0.01, discard
    ) == ("primary", 0)
    with pytest.raises(RuntimeError):
        await hedged(lambda: after(0.02, "a", fail=True), lambda: after(0.01, "b", fail=True), 0.01)
    with pytest.raises(RuntimeError):
        await hedged(lambda: after(0, "boom", fail=True), lambda: after(0, "x"), 0.05)
    assert discarded == []


async def test_loop_lag_watcher_reports_and_cancels() -> None:
    seen: list[float] = []
    task = asyncio.create_task(watch_loop_lag(seen.append, interval_s=0.001))
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=1)
    assert seen


def test_a_single_lag_spike_does_not_shed_but_lasting_lag_does() -> None:
    """Regression test, since one paused moment used to shed every request until the next sample."""
    adm = Admission(global_max=10, shed_lag_s=0.2)
    adm.observe_lag(0.5)
    adm.enter()
    adm.exit()
    for _ in range(3):
        adm.observe_lag(0.5)
    with pytest.raises(ShedOverloaded, match="lagging"):
        adm.enter()
    for _ in range(10):
        adm.observe_lag(0.0)
    adm.enter()
    big = Admission(global_max=10, shed_lag_s=0.2)
    big.observe_lag(2.0)
    with pytest.raises(ShedOverloaded):
        big.enter()
