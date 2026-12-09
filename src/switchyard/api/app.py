"""The FastAPI app factory, which wires routes, error handlers and the gateway's lifecycle."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from switchyard.api import (
    anthropic_routes,
    feedback_routes,
    governance_routes,
    openai_routes,
    requests_routes,
    system_routes,
)
from switchyard.api.errors import error_response
from switchyard.api.keys import KeyStore
from switchyard.api.state import AppState
from switchyard.api.ui import routes as ui_routes
from switchyard.api.ui.auth import UiAuth
from switchyard.core.errors import GatewayError
from switchyard.execution.gateway import Gateway


def create_app(
    gateway: Gateway, keys: KeyStore | None = None, *, manage_lifecycle: bool = True
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if manage_lifecycle:
            await gateway.start()
        if keys is not None:
            await keys.load()
        await _app.state.sy.ui.restore()
        try:
            yield
        finally:
            if manage_lifecycle:
                await gateway.stop()

    app = FastAPI(
        lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None, title="switchyard"
    )
    # Admin logins live in the ledger database too, so a restart keeps them.
    logins = UiAuth(db=gateway.db if gateway.config.storage.ledger else None)
    app.state.sy = AppState(gateway=gateway, keys=keys, ui=logins)

    @app.exception_handler(GatewayError)
    async def _gateway_error(request: Request, exc: GatewayError) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        return error_response(exc, path=request.url.path, request_id=request_id)

    app.include_router(system_routes.router)
    app.include_router(openai_routes.router)
    app.include_router(anthropic_routes.router)
    app.include_router(requests_routes.router)
    app.include_router(governance_routes.router)
    app.include_router(feedback_routes.router)
    app.include_router(ui_routes.router)
    app.mount("/ui/static", StaticFiles(directory=ui_routes.STATIC), name="ui-static")
    app.add_middleware(PageHeaders)
    return app


# Sent with every admin page and its stylesheet. The pages use no scripts and
# no inline styles, so the policy allows nothing but this server's own files.
PAGE_HEADERS = {
    "content-security-policy": (
        "default-src 'self'; script-src 'none'; object-src 'none'; base-uri 'none'; "
        "form-action 'self'; frame-ancestors 'none'"
    ),
    "x-frame-options": "DENY",
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
    "cache-control": "no-store",
}


class PageHeaders:
    """Adds the security headers to every response under `/ui`, and leaves the API alone.

    It is plain ASGI, which is the interface between the server and the app,
    rather than a request middleware, so streamed API responses pass through
    without being buffered.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not str(scope["path"]).startswith("/ui"):
            await self.app(scope, receive, send)
            return

        async def with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in PAGE_HEADERS.items():
                    headers[name] = value
            await send(message)

        await self.app(scope, receive, with_headers)
