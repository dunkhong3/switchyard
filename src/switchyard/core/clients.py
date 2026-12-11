"""The HTTP clients that requests go out through, kept small per pool (ADR 0034).

The httpcore library, which is the one under httpx that owns the connections, goes over
every connection in a client's pool each time a request starts and each time one ends, and
for each idle connection it asks the operating system whether the server has closed it,
which is a system call. So the time a request spends in the pool grows with the number of
connections the pool holds, and at a concurrency of 64 our profile found that walk to be
the largest single cost in the gateway. A server that speaks HTTP/1.1 needs a connection
for each request in flight, so the requests to it are spread over several clients in turn,
and each pool walks a few connections where one pool would walk them all. A server reached
over HTTPS gets a single client that speaks HTTP/2, which carries every request in flight
over one connection, so it has nothing to spread, and neither has a test's transport unless
the test asks for several clients.
"""

from __future__ import annotations

import itertools
from typing import Any, Self

import httpx

SHARDS = 8
"""How many clients the requests to a server over plain HTTP are spread over."""

MAX_CONNECTIONS = 256
"""The most connections each client opens, and also the most it keeps alive.

The httpcore library closes an idle connection whenever its pool holds more connections
than it may keep alive, and it counts the busy ones too, so a pool that may keep fewer
alive than it opens closes and reopens connections under load.
"""


class Clients:
    """A fixed set of httpx clients for one server, handed out in turn."""

    def __init__(
        self,
        base_url: str,
        *,
        count: int | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        **kwargs: Any,
    ) -> None:
        self.http2 = transport is None and base_url.startswith("https://")
        if count is None:
            count = SHARDS if transport is None and not self.http2 else 1
        self.limits = httpx.Limits(
            max_connections=MAX_CONNECTIONS, max_keepalive_connections=MAX_CONNECTIONS
        )
        self.all = tuple(
            httpx.AsyncClient(transport=transport, http2=self.http2, limits=self.limits, **kwargs)
            for _ in range(count)
        )
        self._turn = itertools.cycle(self.all)

    def next(self) -> httpx.AsyncClient:
        """The client for the next request, each in turn."""
        return next(self._turn)

    async def aclose(self) -> None:
        for client in self.all:
            await client.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()
