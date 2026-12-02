"""The loop guard, which stops runaway agent loops at the gateway (design section 12.8).

If the same request fingerprint, which is a hash of the last two messages
and the tools, repeats five times within 60 seconds in a session, or a
session passes its turn or per-minute limits, further requests get 403
`loop_detected`. That is not a 429, because SDKs retry a 429 on their own and
would keep the loop going. Counting is per session and lease, and continuing
needs a human, because the answer carries an approval whose approval resets
the session's count.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field

from switchyard.core.clock import Clock
from switchyard.core.errors import LoopDetected


@dataclass
class LoopGuardSettings:
    repeat_count: int = 5
    window_s: float = 60.0
    max_turns_per_session: int = 200
    max_requests_per_minute: int = 60


@dataclass
class _Session:
    seen: deque[tuple[float, str]] = field(default_factory=lambda: deque[tuple[float, str]]())
    turns: int = 0


@dataclass
class LoopGuard:
    clock: Clock
    settings: LoopGuardSettings = field(default_factory=LoopGuardSettings)
    max_sessions: int = 50_000
    sessions: OrderedDict[str, _Session] = field(
        default_factory=lambda: OrderedDict[str, _Session]()
    )

    def check(
        self, key: str, fingerprint: str, *, explicit: bool = True, request_turns: int = 0
    ) -> None:
        """Count one request for a session and raise `LoopDetected` when it crosses a limit.

        A session the client named counts its requests as turns. A session we
        derived from the conversation's opening, which many independent
        callers can share, is judged by the turns in the request itself, so a
        busy app with one fixed system prompt is never mistaken for a loop.
        """
        now = self.clock.monotonic()
        state = self.sessions.get(key)
        if state is None:
            state = _Session()
            self.sessions[key] = state
            if len(self.sessions) > self.max_sessions:
                self.sessions.popitem(last=False)
        self.sessions.move_to_end(key)
        horizon = now - max(self.settings.window_s, 60.0)
        while state.seen and state.seen[0][0] < horizon:
            state.seen.popleft()
        state.seen.append((now, fingerprint))
        state.turns += 1
        repeats = sum(
            1 for t, f in state.seen if f == fingerprint and t >= now - self.settings.window_s
        )
        last_minute = sum(1 for t, _ in state.seen if t >= now - 60.0)
        reason = None
        if repeats >= self.settings.repeat_count:
            reason = (
                f"the same request repeated {repeats} times within {self.settings.window_s:g} s"
            )
        elif (state.turns if explicit else request_turns) > self.settings.max_turns_per_session:
            reason = f"the session passed {self.settings.max_turns_per_session} turns"
        elif explicit and last_minute > self.settings.max_requests_per_minute:
            reason = f"the session sent more than {self.settings.max_requests_per_minute} requests in a minute"
        if reason is not None:
            raise LoopDetected(
                f"loop detected, {reason}; continuing needs an approval or a new lease", session=key
            )

    def reset(self, key: str) -> None:
        self.sessions.pop(key, None)
