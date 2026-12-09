"""`switchyard serve` and `switchyard fake-backend`."""

from __future__ import annotations

import contextlib
import os
import sys
from collections.abc import Callable
from typing import Any

import typer
import uvicorn

from switchyard.api.app import create_app
from switchyard.cli.runtime import config_path, key_store, load_all
from switchyard.execution.gateway import Gateway
from switchyard.providers.fake.engine import FakeEngine
from switchyard.providers.fake.profile import load_profile
from switchyard.providers.fake.server import create_fake_app
from switchyard.telemetry.logging import configure_logging


def serve(
    config: str | None = typer.Option(
        None, "--config", help="Config file, by default config/switchyard.yaml"
    ),
    host: str | None = typer.Option(None, help="Override server.host"),
    port: int | None = typer.Option(None, help="Override server.port"),
) -> None:
    """Run the gateway with one uvicorn worker (ADR 0001)."""
    cfg, catalog = load_all(config)
    overrides: dict[str, Any] = {}
    if host is not None or port is not None:
        overrides["server"] = cfg.server.model_copy(
            update={k: v for k, v in (("host", host), ("port", port)) if v is not None}
        )
        cfg = cfg.model_copy(update=overrides)
    configure_logging(cfg.telemetry.logging.level, cfg.telemetry.logging.file)
    # The gateway watches its config file and reloads what it can (design section 12.10).
    gateway = Gateway(cfg, catalog, config_path=config_path(config), config_overrides=overrides)
    app = create_app(gateway, key_store(gateway))
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host=cfg.server.host,
            port=cfg.server.port,
            loop="uvloop",
            http="httptools",
            workers=1,
            log_level="warning",
            ssl_certfile=cfg.server.tls_certfile,
            ssl_keyfile=cfg.server.tls_keyfile,
            timeout_graceful_shutdown=30,
        )
    )
    reason: list[str] = []
    gateway.on_restart = restart_hook(server, reason)
    # As `uvicorn.run` does, a second Ctrl-C during the graceful shutdown only ends it sooner.
    with contextlib.suppress(KeyboardInterrupt):
        server.run()
    if reason:
        # Requests have finished and the state is saved, so the same command starts again
        # in this process, which reads the new config and catalog (ADR 0029).
        typer.echo(f"restarting for a change to {reason[0]}", err=True)
        os.execv(sys.executable, sys.orig_argv)


def restart_hook(server: uvicorn.Server, reason: list[str]) -> Callable[[str], None]:
    """What a reload calls to restart, which stops the server as Ctrl-C would and keeps why."""

    def restart(sections: str) -> None:
        reason[:] = [sections]
        server.should_exit = True

    return restart


def fake_backend(
    profile: str = typer.Option(
        "tests/fixtures/fake_profiles/default.yaml", help="Fake profile YAML"
    ),
    port: int = typer.Option(8001, help="Port to listen on"),
    host: str = typer.Option("127.0.0.1", help="Address to bind"),
    time_scale: float | None = typer.Option(None, help="Override the profile's time_scale"),
    seed: int | None = typer.Option(None, help="Override the profile's seed"),
) -> None:
    """Run a fake OpenAI-compatible backend that looks like vLLM (design section 10.7)."""
    prof = load_profile(profile)
    if time_scale is not None:
        prof = prof.model_copy(update={"time_scale": time_scale})
    engine = FakeEngine(prof, seed=seed)
    uvicorn.run(
        create_fake_app(engine),
        host=host,
        port=port,
        log_level="warning",
        loop="uvloop",
        http="httptools",
    )
