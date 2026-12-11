"""The HTTP clients that requests go out through, spread so that no pool grows large."""

from __future__ import annotations

import httpx

from switchyard.core.clients import MAX_CONNECTIONS, SHARDS, Clients


def ok(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"path": request.url.path})


async def test_a_server_over_plain_http_gets_several_clients_used_in_turn() -> None:
    async with Clients("http://127.0.0.1:8000") as clients:
        assert len(clients.all) == SHARDS
        assert not clients.http2
        turns = [clients.next() for _ in range(2 * SHARDS)]
        assert turns == [*clients.all, *clients.all]


async def test_a_server_over_https_gets_one_client_that_speaks_http2() -> None:
    async with Clients("https://api.example.com") as clients:
        assert len(clients.all) == 1
        assert clients.http2
        assert clients.next() is clients.next()


async def test_a_test_transport_gets_one_client_unless_it_asks_for_more() -> None:
    transport = httpx.MockTransport(ok)
    async with Clients("http://upstream.test", transport=transport) as one:
        assert len(one.all) == 1
        assert (await one.next().get("http://upstream.test/v1/models")).json() == {
            "path": "/v1/models"
        }
    async with Clients("http://upstream.test", count=3, transport=transport) as three:
        assert len(three.all) == 3
        assert not three.http2


def test_each_client_keeps_alive_as_many_connections_as_it_opens() -> None:
    # httpcore closes an idle connection whenever its pool holds more connections than it
    # may keep alive, busy ones included, so a lower keep-alive limit churns connections.
    clients = Clients("http://127.0.0.1:8000")
    assert clients.limits.max_connections == MAX_CONNECTIONS
    assert clients.limits.max_keepalive_connections == MAX_CONNECTIONS


async def test_closing_closes_every_client() -> None:
    clients = Clients("http://127.0.0.1:8000")
    await clients.aclose()
    assert all(client.is_closed for client in clients.all)
