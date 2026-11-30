"""A reader for server-sent events, which is the `data:` line format both APIs stream in.

It turns a stream of byte chunks into (event, data) pairs, ignoring comment
lines such as our own `: keepalive`, and it copes with chunks that split a
line or an event anywhere.
"""

from __future__ import annotations

from collections.abc import AsyncIterable, AsyncIterator
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SseEvent:
    event: str | None
    data: str


async def iter_sse(chunks: AsyncIterable[bytes]) -> AsyncIterator[SseEvent]:
    buffer = b""
    event: str | None = None
    data_lines: list[str] = []
    async for chunk in chunks:
        buffer += chunk
        while True:
            newline = buffer.find(b"\n")
            if newline < 0:
                break
            raw = buffer[:newline].rstrip(b"\r")
            buffer = buffer[newline + 1 :]
            line = raw.decode("utf-8")
            if line == "":
                if data_lines:
                    yield SseEvent(event, "\n".join(data_lines))
                event, data_lines = None, []
                continue
            if line.startswith(":"):
                continue
            name, _, value = line.partition(":")
            value = value[1:] if value.startswith(" ") else value
            if name == "event":
                event = value
            elif name == "data":
                data_lines.append(value)
    tail = buffer.decode("utf-8").rstrip("\r")
    if tail.startswith("data:"):
        data_lines.append(tail[6:] if tail[5:6] == " " else tail[5:])
    if data_lines:
        yield SseEvent(event, "\n".join(data_lines))


def sse_line(data: str, event: str | None = None) -> bytes:
    """Encode one event, with an optional event name, as SSE bytes."""
    head = f"event: {event}\n" if event else ""
    return f"{head}data: {data}\n\n".encode()


KEEPALIVE = b": keepalive\n\n"
