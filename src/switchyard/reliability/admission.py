"""Admission control, size limits and load shedding (design section 12.5).

At most `global_max` requests are in flight at once, and a request beyond
that, or any request while the event loop lags by more than 200 ms, gets 503
with a `Retry-After` of one to five seconds, unless its app has high
priority, which is shed last. Each backend also has an in-flight cap, past
which it is treated as full so traffic spills to other candidates.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable
from dataclasses import dataclass, field

from switchyard.core.errors import RequestTooLarge, ShedOverloaded
from switchyard.core.types import CanonicalRequest, ImagePart, TextPart, ToolResultPart

HIGH_PRIORITY_RESERVE = 1.1
# Shedding reads an exponentially weighted average of the lag samples, so a
# single pause, such as a garbage collection, cannot turn away the requests
# that arrive just after it, while lag that lasts still sheds within a few
# samples, and a lag of a second or more sheds at once.
LAG_ALPHA = 0.3


@dataclass
class Admission:
    global_max: int = 512
    shed_lag_s: float = 0.2
    inflight: int = 0
    lag_s: float = 0.0
    backend_inflight: dict[str, int] = field(default_factory=lambda: dict[str, int]())

    def retry_after(self) -> float:
        over = max(0.0, self.inflight / max(self.global_max, 1) - 1.0)
        return float(min(5, max(1, math.ceil(1 + 4 * over))))

    def enter(self, priority: str = "normal") -> None:
        cap = self.global_max * (HIGH_PRIORITY_RESERVE if priority == "high" else 1.0)
        lagging = self.lag_s > self.shed_lag_s and priority != "high"
        if self.inflight >= cap or lagging:
            reason = "event loop is lagging" if lagging else "too many requests in flight"
            raise ShedOverloaded(f"gateway overloaded, {reason}", retry_after_s=self.retry_after())
        self.inflight += 1

    def observe_lag(self, sample_s: float) -> None:
        """Fold one lag sample into the average that shedding compares with its threshold."""
        self.lag_s = LAG_ALPHA * max(0.0, sample_s) + (1.0 - LAG_ALPHA) * self.lag_s

    def exit(self) -> None:
        self.inflight = max(0, self.inflight - 1)

    def backend_load(self, backend: str) -> int:
        return self.backend_inflight.get(backend, 0)

    def backend_enter(self, backend: str) -> None:
        self.backend_inflight[backend] = self.backend_inflight.get(backend, 0) + 1

    def backend_exit(self, backend: str) -> None:
        self.backend_inflight[backend] = max(0, self.backend_inflight.get(backend, 0) - 1)


def check_size(
    req: CanonicalRequest, *, max_messages: int, max_tools: int, max_message_mb: float
) -> None:
    """Refuse requests over the size limits with 413, naming the limit that was passed."""
    if len(req.messages) + len(req.system) > max_messages:
        raise RequestTooLarge(f"more than {max_messages} messages", param="messages")
    if len(req.tools) > max_tools:
        raise RequestTooLarge(f"more than {max_tools} tools", param="tools")
    limit = max_message_mb * 1024 * 1024
    for i, message in enumerate(req.messages):
        size = 0
        for part in message.parts:
            if isinstance(part, TextPart):
                size += len(part.text)
            elif isinstance(part, ImagePart):
                size += len(part.data)
            elif isinstance(part, ToolResultPart):
                size += sum(
                    len(c.text) if isinstance(c, TextPart) else len(c.data) for c in part.content
                )
        if size > limit:
            raise RequestTooLarge(
                f"message {i} is over {max_message_mb:g} MB", param=f"messages[{i}]"
            )


async def watch_loop_lag(on_lag: Callable[[float], None], interval_s: float = 0.1) -> None:
    """Measure event-loop lag as timer drift and report it, which is how shedding knows the loop is busy.

    It runs until it is cancelled, and it must let the cancellation through,
    because the gateway waits for it to finish when it shuts down.
    """
    loop = asyncio.get_running_loop()
    while True:
        start = loop.time()
        await asyncio.sleep(interval_s)
        on_lag(max(0.0, loop.time() - start - interval_s))
