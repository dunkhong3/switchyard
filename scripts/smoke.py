"""`make smoke`, which runs the SDK conformance suite against real processes (design section 20.4).

It starts two fake backends and a gateway on `tests/fixtures/smoke.yaml`,
each as its own `switchyard` process on a free loopback port, creates a
client key into a private temporary file, runs `tests/conformance`, and stops
everything whatever happens. The key is never printed.
"""

from __future__ import annotations

import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
PROFILE = ROOT / "tests" / "fixtures" / "fake_profiles" / "default.yaml"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_ready(url: str, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if httpx.get(url, timeout=1.0).status_code < 500:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    raise RuntimeError(f"{url} did not become ready")


def main() -> int:
    work = Path(tempfile.mkdtemp(prefix="switchyard-smoke-"))
    ports = [free_port() for _ in range(3)]
    env = {
        **os.environ,
        "SWITCHYARD_KEY_PEPPER": secrets.token_urlsafe(32),
        "SWITCHYARD_SMOKE_DB": f"sqlite+aiosqlite:///{work}/smoke.db",
        "SWITCHYARD_SMOKE_FAKE1": f"http://127.0.0.1:{ports[0]}/v1",
        "SWITCHYARD_SMOKE_FAKE2": f"http://127.0.0.1:{ports[1]}/v1",
    }
    cli = [sys.executable, "-m", "switchyard.cli.main"]
    procs: list[subprocess.Popen[bytes]] = []
    logs = [open(work / f"server{i}.log", "wb") for i in range(3)]  # noqa: SIM115
    try:
        for i in range(2):
            procs.append(
                subprocess.Popen(
                    [
                        *cli,
                        "fake-backend",
                        "--profile",
                        str(PROFILE),
                        "--port",
                        str(ports[i]),
                        "--time-scale",
                        "0.02",
                    ],
                    env=env,
                    stdout=logs[i],
                    stderr=subprocess.STDOUT,
                )
            )
        key_file = work / "key.txt"
        config = str(ROOT / "tests" / "fixtures" / "smoke.yaml")
        subprocess.run(
            [
                *cli,
                "keys",
                "create",
                "--config",
                config,
                "--name",
                "smoke",
                "--allow-app",
                "eval",
                "--allow-app",
                "limited",
                "--output",
                str(key_file),
            ],
            env=env,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        procs.append(
            subprocess.Popen(
                [*cli, "serve", "--config", config, "--port", str(ports[2])],
                env=env,
                stdout=logs[2],
                stderr=subprocess.STDOUT,
            )
        )
        for port, path in ((ports[0], "/health"), (ports[1], "/health"), (ports[2], "/readyz")):
            wait_ready(f"http://127.0.0.1:{port}{path}")
        test_env = {
            **env,
            "SWITCHYARD_SMOKE_URL": f"http://127.0.0.1:{ports[2]}",
            "SWITCHYARD_SMOKE_KEY_FILE": str(key_file),
        }
        return subprocess.call(
            [sys.executable, "-m", "pytest", "tests/conformance", "-q", "-p", "no:cacheprovider"],
            env=test_env,
            cwd=ROOT,
        )
    finally:
        for proc in procs:
            proc.terminate()
        for proc in procs:
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        for log in logs:
            log.close()


if __name__ == "__main__":
    sys.exit(main())
