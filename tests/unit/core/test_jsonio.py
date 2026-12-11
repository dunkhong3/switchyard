"""JSON from the standard library in place of orjson (ADR 0030)."""

from __future__ import annotations

import math

import pytest

from switchyard.core import jsonio


def test_dumps_writes_compact_utf8_as_orjson_did() -> None:
    obj = {"a": [1, 2.5, "caf\u00e9", None, True], "b": {}}
    assert jsonio.dumps(obj) == '{"a":[1,2.5,"café",null,true],"b":{}}'.encode()


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_a_number_that_is_not_finite_is_refused_both_ways(value: float) -> None:
    with pytest.raises(ValueError):
        jsonio.dumps({"x": value})
    with pytest.raises(ValueError):
        jsonio.loads(f'{{"x": {jsonio.json.dumps(value)}}}')


def test_loads_reads_bytes_and_text_and_refuses_bad_bytes() -> None:
    assert jsonio.loads(b'{"a": 1}') == {"a": 1} == jsonio.loads('{"a": 1}')
    with pytest.raises(ValueError):
        jsonio.loads(b'{"a": "\xff"}')
    with pytest.raises(ValueError):
        jsonio.loads(b"{not json")
