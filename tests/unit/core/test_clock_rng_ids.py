from __future__ import annotations

import asyncio
import random
from datetime import UTC, datetime

import pytest
from ulid import ULID

from switchyard.core.clock import Deadline, ManualClock, SystemClock, parse_utc_iso, utc_iso
from switchyard.core.ids import IdGenerator, decode_ulid_time_ms, encode_ulid, is_ulid, secure_ids
from switchyard.core.rng import derive_seed, make_rng, request_rng, stable_unit


async def test_manual_clock_auto_advance_records_sleeps() -> None:
    clock = ManualClock()
    start = clock.monotonic()
    await clock.sleep(1.5)
    await clock.sleep(-1)
    assert clock.sleeps == [1.5, 0.0]
    assert clock.monotonic() == pytest.approx(start + 1.5)


async def test_manual_clock_waits_for_advance_when_not_auto() -> None:
    clock = ManualClock(auto_advance=False)
    task = asyncio.create_task(clock.sleep(2.0))
    await asyncio.sleep(0)
    assert not task.done()
    clock.advance(1.0)
    await asyncio.sleep(0)
    assert not task.done()
    clock.advance(1.0)
    await asyncio.sleep(0)
    assert task.done()


def test_manual_clock_wall_and_monotonic_move_together() -> None:
    clock = ManualClock()
    wall = clock.now()
    clock.advance(60)
    assert (clock.now() - wall).total_seconds() == 60
    clock.set_wall(datetime(2030, 1, 1, tzinfo=UTC))
    assert clock.now().year == 2030


async def test_system_clock_is_sane() -> None:
    clock = SystemClock()
    assert clock.now().tzinfo is not None
    a = clock.monotonic()
    await clock.sleep(0)
    assert clock.monotonic() >= a


def test_deadline_remaining_cap_and_tighten() -> None:
    clock = ManualClock()
    deadline = Deadline.after(clock, 10)
    assert deadline.remaining() == pytest.approx(10)
    assert deadline.cap(3) == pytest.approx(3)
    assert deadline.cap(30) == pytest.approx(10)
    assert deadline.tightened(4).remaining() == pytest.approx(4)
    assert deadline.tightened(40).remaining() == pytest.approx(10)
    clock.advance(11)
    assert deadline.expired()
    assert deadline.remaining() == 0.0


def test_utc_iso_round_trip() -> None:
    moment = datetime(2026, 11, 29, 3, 4, 5, 678000, tzinfo=UTC)
    text = utc_iso(moment)
    assert text == "2026-11-29T03:04:05.678Z"
    assert parse_utc_iso(text) == moment


def test_rng_helpers_are_deterministic() -> None:
    assert make_rng(7).random() == make_rng(7).random()
    assert derive_seed("a", 1) == derive_seed("a", 1)
    assert derive_seed("a", 1) != derive_seed("a", 2)
    assert request_rng("r1", 1).random() == request_rng("r1", 1).random()
    assert request_rng("r1", 1).random() != request_rng("r2", 1).random()
    value = stable_unit("seed", "model", "item")
    assert 0.0 <= value < 1.0
    assert value == stable_unit("seed", "model", "item")


def test_ulid_encoding_matches_reference_library() -> None:
    encoded = encode_ulid(1_700_000_000_000, 12345)
    reference = ULID.from_bytes(
        (1_700_000_000_000).to_bytes(6, "big") + (12345).to_bytes(10, "big")
    )
    assert encoded == str(reference)
    assert decode_ulid_time_ms(encoded) == 1_700_000_000_000
    assert is_ulid(encoded)
    assert not is_ulid("not-a-ulid")


def test_ulid_rejects_out_of_range_parts() -> None:
    with pytest.raises(ValueError):
        encode_ulid(1 << 48, 0)
    with pytest.raises(ValueError):
        encode_ulid(0, 1 << 80)


def test_id_generator_is_seeded_sorted_and_unique() -> None:
    clock = ManualClock()
    first = IdGenerator(clock=clock, rng=random.Random(1))
    second = IdGenerator(clock=clock, rng=random.Random(1))
    ids = [first.new() for _ in range(50)]
    assert ids == [second.new() for _ in range(50)]
    assert ids == sorted(ids)
    assert len(set(ids)) == len(ids)
    assert all(is_ulid(i) for i in ids)


def test_id_generator_survives_a_clock_step_back() -> None:
    clock = ManualClock()
    gen = IdGenerator(clock=clock, rng=random.Random(3))
    a = gen.new()
    clock.set_wall(datetime(2020, 1, 1, tzinfo=UTC))
    b = gen.new()
    assert b > a


def test_secure_ids_use_system_randomness() -> None:
    gen = secure_ids(ManualClock())
    assert is_ulid(gen.new())
