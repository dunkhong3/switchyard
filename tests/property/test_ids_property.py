from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from switchyard.core.ids import decode_ulid_time_ms, encode_ulid, is_ulid


@given(st.integers(0, (1 << 48) - 1), st.integers(0, (1 << 80) - 1))
def test_ulid_round_trips_its_timestamp(ms: int, rand: int) -> None:
    ulid = encode_ulid(ms, rand)
    assert is_ulid(ulid)
    assert decode_ulid_time_ms(ulid) == ms


@given(
    st.tuples(st.integers(0, (1 << 48) - 1), st.integers(0, (1 << 80) - 1)),
    st.tuples(st.integers(0, (1 << 48) - 1), st.integers(0, (1 << 80) - 1)),
)
def test_ulid_order_matches_numeric_order(a: tuple[int, int], b: tuple[int, int]) -> None:
    assert (encode_ulid(*a) < encode_ulid(*b)) == (a < b)
