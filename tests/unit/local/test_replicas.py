"""Replica scoring by expected prefix hits and queue delay (design section 10.6)."""

from __future__ import annotations

from switchyard.local.replicas import INDEX_BLOCKS, PrefixIndex, Replica, order, score


def test_hits_count_up_to_the_longest_boundary_seen() -> None:
    index = PrefixIndex()
    index.record(["a", "ab", "abc"], [100, 400, 900])
    assert index.hit_tokens(["a", "ab", "abc"], [100, 400, 900]) == 900
    assert index.hit_tokens(["a", "ab", "abX"], [100, 400, 950]) == 400
    assert index.hit_tokens(["Z"], [100]) == 0
    # The blocks a prompt adds are its new tokens over 16, at least one per boundary.
    assert index.size_blocks == 7 + 19 + 32


def test_shared_prefixes_outlive_the_prompts_that_extend_them() -> None:
    index = PrefixIndex(capacity_blocks=1_000)
    index.record(["sys", "sys+u1"], [160, 800])
    index.record(["sys", "sys+u2"], [160, 15_500])
    # The second prompt adds 959 blocks, which passes the 1,000-block floor, so
    # the oldest entry goes, and recording longest first made the first long
    # prompt older than the shared prefix that both prompts start with.
    assert "sys+u1" not in index.entries
    assert index.hit_tokens(["sys", "sys+u3"], [160, 900]) == 160


def test_a_full_kv_cache_shrinks_the_index() -> None:
    index = PrefixIndex()
    hashes = [f"h{i}" for i in range(200)]
    tokens = [(i + 1) * 1_600 for i in range(200)]
    index.record(hashes, tokens, kv_usage=0.0)
    assert index.size_blocks == 20_000
    index.record(["x"], [16], kv_usage=0.9)
    assert index.size_blocks <= INDEX_BLOCKS // 10
    assert index.hit_tokens(hashes[:1], tokens[:1]) == 1_600


def test_ordering_weighs_saved_prefill_against_queueing() -> None:
    warm = Replica("a", hit_tokens=4_000, queue_ms=0.0, load=3)
    cold = Replica("b", hit_tokens=0, queue_ms=0.0, load=0)
    # At 0.05 ms per cached token, 4,000 tokens save 200 ms.
    assert score(warm, w_prefix=0.05, w_load=1.0) == 200.0
    assert [r.provider_id for r in order([cold, warm], w_prefix=0.05, w_load=1.0)] == ["a", "b"]
    queued = Replica("a", hit_tokens=4_000, queue_ms=500.0, load=40)
    assert [r.provider_id for r in order([queued, cold], w_prefix=0.05, w_load=1.0)] == ["b", "a"]
    # A tie goes to the less loaded replica, then to config order.
    busy = Replica("c", hit_tokens=0, queue_ms=0.0, load=5)
    idle = Replica("d", hit_tokens=0, queue_ms=0.0, load=1)
    assert [r.provider_id for r in order([busy, idle], w_prefix=0.05, w_load=1.0)] == ["d", "c"]
