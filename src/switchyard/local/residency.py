"""Model residency, which keeps one model of a group awake on a shared GPU and the rest asleep (design section 10.8).

vLLM's sleep mode moves a model's weights to host memory and frees its KV
cache, so one GPU can hold several models and serve whichever is awake. A
request for a sleeping model switches the group to it, and a switch never
loses a request, because the awake model first finishes everything it has
started, waiting at most `max_drain_s`, and requests that arrive for it in
the meantime wait for the switch and then wake it again in turn. Demand is
an exponentially weighted count per model, including requests that went
elsewhere only because the model was asleep, and the switch rule compares
the expected gain over the next window with the cost of switching. Each
wake is timed, and the running average of those times is what the latency
predictor adds to a sleeping model's time to first token.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import time
from collections import defaultdict
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Protocol

import httpx


class SleepControl(Protocol):
    async def sleep(self, model: str) -> None: ...

    async def wake(self, model: str) -> None: ...


@dataclass
class HttpSleepControl:
    """vLLM's sleep endpoints, which need `--enable-sleep-mode` and `VLLM_SERVER_DEV_MODE=1` on loopback."""

    client: httpx.AsyncClient
    base_url: str
    level: int = 1

    async def sleep(self, model: str) -> None:
        resp = await self.client.post(
            f"{self.base_url}/sleep", params={"level": self.level}, timeout=120
        )
        resp.raise_for_status()

    async def wake(self, model: str) -> None:
        resp = await self.client.post(f"{self.base_url}/wake_up", timeout=600)
        resp.raise_for_status()


class Sleeper(Protocol):
    async def sleep_model(self, model: str | None = None) -> None: ...

    async def wake_model(self, model: str | None = None) -> None: ...


@dataclass
class EngineSleepControl:
    """An in-process engine, such as the fake one, that sleeps and wakes its models directly."""

    engines: dict[str, Sleeper]

    async def sleep(self, model: str) -> None:
        await self.engines[model].sleep_model()

    async def wake(self, model: str) -> None:
        await self.engines[model].wake_model()


@dataclass
class Demand:
    """An exponentially weighted rate of requests per model, with the given half-life in seconds."""

    half_life_s: float = 300.0
    rates: dict[str, float] = field(default_factory=lambda: dict[str, float]())
    at: dict[str, float] = field(default_factory=lambda: dict[str, float]())

    def observe(self, model: str, now: float, weight: float = 1.0) -> None:
        self.rates[model] = self.rate(model, now) + weight
        self.at[model] = now

    def rate(self, model: str, now: float) -> float:
        if model not in self.rates:
            return 0.0
        return self.rates[model] * math.exp(
            -math.log(2) * (now - self.at[model]) / self.half_life_s
        )

    def per_second(self, model: str, now: float) -> float:
        """The weighted count as a rate, since a count with half-life h holds about rate x h / ln 2."""
        return self.rate(model, now) * math.log(2) / self.half_life_s


def should_switch(
    gain_per_request: float,
    rate_awake: float,
    rate_other: float,
    window_s: float,
    switch_cost: float,
    hysteresis: float = 0.1,
) -> bool:
    """Wake the other model when its extra requests per second over the window, valued per request,
    beat the switch cost by the hysteresis margin, so the group does not thrash."""
    return (rate_other - rate_awake) * gain_per_request * window_s > switch_cost * (
        1.0 + hysteresis
    )


@dataclass
class ResidencyGroup:
    """Backends that share one GPU, each serving one model, of which one is awake at a time."""

    models: Sequence[str]
    control: SleepControl
    awake: str
    max_drain_s: float = 30.0
    switches: int = 0
    # Measured wake times in seconds, which an in-process fake leaves alone,
    # because its sleeps are scaled by its profile's `time_scale`.
    wake_s: dict[str, float] = field(default_factory=lambda: dict[str, float]())
    measure: bool = True
    timer: Callable[[], float] = time.monotonic
    # Told of every switch, which the gateway writes to the audit log (design section 11.7).
    on_switch: Callable[[str, str], None] | None = None
    _active: dict[str, int] = field(default_factory=lambda: defaultdict[str, int](int))
    _changed: asyncio.Condition | None = None
    _switching: bool = False

    def _condition(self) -> asyncio.Condition:
        if self._changed is None:
            self._changed = asyncio.Condition()
        return self._changed

    def is_awake(self, model: str) -> bool:
        return model == self.awake and not self._switching

    @asynccontextmanager
    async def serving(self, model: str) -> AsyncIterator[None]:
        """Hold the model awake for one request, switching the group to it first when it sleeps."""
        if model not in self.models:
            yield
            return
        changed = self._condition()
        async with changed:
            while self.awake != model or self._switching:
                if self._switching:
                    await changed.wait()
                    continue
                await self._switch(model, changed)
            self._active[model] += 1
        try:
            yield
        finally:
            async with changed:
                self._active[model] -= 1
                changed.notify_all()

    async def _switch(self, model: str, changed: asyncio.Condition) -> None:
        self._switching = True
        old = self.awake
        try:
            # Design section 10.8 waits at most max_drain_s, then sleeps the model anyway.
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(
                    changed.wait_for(lambda: self._active[old] == 0), timeout=self.max_drain_s
                )
            await self.control.sleep(old)
            began = self.timer()
            await self.control.wake(model)
            if self.measure:
                took = self.timer() - began
                before = self.wake_s.get(model)
                self.wake_s[model] = took if before is None else 0.7 * before + 0.3 * took
            self.awake = model
            self.switches += 1
            if self.on_switch is not None:
                self.on_switch(old, model)
        finally:
            self._switching = False
            changed.notify_all()
