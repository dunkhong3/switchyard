from __future__ import annotations

import asyncio

import pytest

from switchyard.local.residency import Demand, ResidencyGroup, should_switch


class Recorder:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def sleep(self, model: str) -> None:
        self.calls.append(("sleep", model))

    async def wake(self, model: str) -> None:
        self.calls.append(("wake", model))


def test_demand_decays_by_half_life_and_reads_as_a_rate() -> None:
    demand = Demand(half_life_s=100)
    for _ in range(10):
        demand.observe("a", now=0.0)
    assert demand.rate("a", now=100.0) == pytest.approx(5.0)
    assert demand.rate("b", now=0.0) == 0.0
    assert demand.per_second("a", now=0.0) == pytest.approx(10 * 0.6931 / 100, rel=1e-3)


def test_switching_needs_a_gain_beyond_the_cost_and_hysteresis() -> None:
    assert should_switch(0.1, rate_awake=0.01, rate_other=0.2, window_s=600, switch_cost=5.0)
    assert not should_switch(0.1, rate_awake=0.1, rate_other=0.2, window_s=600, switch_cost=6.0)
    assert not should_switch(0.1, rate_awake=0.2, rate_other=0.1, window_s=600, switch_cost=0.0)


async def test_a_switch_waits_for_the_awake_model_to_drain() -> None:
    control = Recorder()
    group = ResidencyGroup(models=["a", "b"], control=control, awake="a", max_drain_s=5)
    order: list[str] = []

    async def long_a() -> None:
        async with group.serving("a"):
            await asyncio.sleep(0.05)
            order.append("a done")

    async def then_b() -> None:
        await asyncio.sleep(0.01)
        async with group.serving("b"):
            order.append("b served")

    await asyncio.gather(long_a(), then_b())
    assert order == ["a done", "b served"]
    assert control.calls == [("sleep", "a"), ("wake", "b")]
    assert group.is_awake("b")
    async with group.serving("other"):
        pass


async def test_a_stuck_model_is_slept_after_the_drain_limit() -> None:
    control = Recorder()
    group = ResidencyGroup(models=["a", "b"], control=control, awake="a", max_drain_s=0.05)
    release = asyncio.Event()

    async def stuck() -> None:
        async with group.serving("a"):
            await release.wait()

    task = asyncio.create_task(stuck())
    await asyncio.sleep(0.01)
    async with group.serving("b"):
        assert group.awake == "b"
    release.set()
    await task
