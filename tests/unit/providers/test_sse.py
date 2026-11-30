from __future__ import annotations

from collections.abc import AsyncIterator

from switchyard.providers.sse import SseEvent, iter_sse, sse_line


async def _chunks(*parts: bytes) -> AsyncIterator[bytes]:
    for part in parts:
        yield part


async def test_split_chunks_comments_names_and_multiline_data() -> None:
    raw = b'data: {"a"\r\n\r\n: keepalive\n\nevent: ping\ndata: one\ndata: two\n\ndata: tail'
    split = [raw[i : i + 3] for i in range(0, len(raw), 3)]
    events = [e async for e in iter_sse(_chunks(*split))]
    assert events == [SseEvent(None, '{"a"'), SseEvent("ping", "one\ntwo"), SseEvent(None, "tail")]


def test_sse_line_encodes_event_names() -> None:
    assert sse_line("x") == b"data: x\n\n"
    assert sse_line("x", "ping") == b"event: ping\ndata: x\n\n"
