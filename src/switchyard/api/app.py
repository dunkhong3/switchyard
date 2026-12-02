"""The FastAPI app factory, which wires routes, error handlers and the gateway's lifecycle."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from switchyard.api import (
    anthropic_routes,
    governance_routes,
    openai_routes,
    requests_routes,
    system_routes,
)
from switchyard.api.errors import error_response
from switchyard.api.keys import KeyStore
from switchyard.api.state import AppState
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
        try:
            yield
        finally:
            if manage_lifecycle:
                await gateway.stop()

    app = FastAPI(
        lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None, title="switchyard"
    )
    app.state.sy = AppState(gateway=gateway, keys=keys)

    @app.exception_handler(GatewayError)
    async def _gateway_error(request: Request, exc: GatewayError) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        return error_response(exc, path=request.url.path, request_id=request_id)

    app.include_router(system_routes.router)
    app.include_router(openai_routes.router)
    app.include_router(anthropic_routes.router)
    app.include_router(requests_routes.router)
    app.include_router(governance_routes.router)
    return app
