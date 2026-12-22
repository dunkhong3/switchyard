"""`switchyard fleet` against a real fake-server process (design section 10.3)."""

from __future__ import annotations

import socket
from pathlib import Path

import httpx
import pytest
import yaml
from typer.testing import CliRunner

from support.gateway import DEFAULT_PROFILE
from switchyard.cli.main import app
from switchyard.local import launcher


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def fake_profile(folder: Path, port: int) -> Path:
    path = folder / "two-fakes.yaml"
    server = {
        "server": "fake",
        "profile_file": str(Path(DEFAULT_PROFILE).resolve()),
        "time_scale": 0.01,
    }
    path.write_text(
        yaml.safe_dump(
            {
                "hardware": "test",
                "servers": {
                    "small": {**server, "port": port, "enable_sleep_mode": True},
                    "large": {**server, "port": free_port()},
                },
            },
            sort_keys=False,
        )
    )
    return path


def test_up_waits_for_health_and_down_stops_the_process(tmp_path: Path) -> None:
    port = free_port()
    command = launcher.render(
        {"server": "fake", "profile_file": str(DEFAULT_PROFILE), "port": port, "name": "t"}
    )
    fleet_file = tmp_path / "fleet.json"
    pid = launcher.up(
        "t-small", command, timeout_s=60, logs=tmp_path / "logs", fleet_file=fleet_file
    )
    try:
        assert launcher.is_running(pid)
        assert httpx.get(f"http://127.0.0.1:{port}/health").status_code == 200
        entry = launcher.fleet(fleet_file)["t-small"]
        assert entry["pid"] == pid
        assert entry["base_url"] == f"http://127.0.0.1:{port}"
        assert (tmp_path / "logs" / "fake-t-small.log").exists()
        with pytest.raises(RuntimeError, match="already running"):
            launcher.up(
                "t-small", command, timeout_s=5, logs=tmp_path / "logs", fleet_file=fleet_file
            )
    finally:
        assert launcher.down("t-small", grace_s=10, fleet_file=fleet_file)
    assert not launcher.is_running(pid)
    assert launcher.fleet(fleet_file) == {}
    assert not launcher.down("t-small", fleet_file=fleet_file)


def test_a_server_that_exits_early_fails_fast(tmp_path: Path) -> None:
    # Regression: a server that stopped at once was said to be unhealthy after the whole timeout.
    code = "print('loading', flush=True); raise SystemExit('ValueError: no such model')"
    command = launcher.Command(
        "fake", [launcher.sys.executable, "-c", code], free_port(), "127.0.0.1"
    )
    with pytest.raises(RuntimeError, match=r"stopped before it was healthy.*: ValueError: no such"):
        launcher.up("dies", command, timeout_s=30, logs=tmp_path, fleet_file=tmp_path / "f.json")
    code = "import time; time.sleep(60)"
    slow = launcher.Command("fake", [launcher.sys.executable, "-c", code], free_port(), "127.0.0.1")
    with pytest.raises(TimeoutError, match="did not become healthy within 1 s"):
        launcher.up("slow", slow, timeout_s=1, logs=tmp_path, fleet_file=tmp_path / "f.json")
    missing = launcher.Command("vllm", ["vllm-not-installed-here"], 1, "127.0.0.1")
    with pytest.raises(FileNotFoundError):
        launcher.up("none", missing, logs=tmp_path, fleet_file=tmp_path / "f.json")


def test_the_fleet_commands_bring_a_profile_up_and_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    port = free_port()
    profile = fake_profile(tmp_path, port)
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    printed = runner.invoke(app, ["fleet", "up", str(profile), "--print"])
    assert printed.exit_code == 0, printed.output
    assert "fake-backend --profile" in printed.output
    assert not Path("var/fleet.json").exists()
    started = runner.invoke(app, ["fleet", "up", str(profile), "--timeout-s", "60"])
    try:
        assert started.exit_code == 0, started.output
        assert "put to sleep" in started.output
        # The first server sleeps so that the next one would have the GPU.
        sleeping = httpx.get(f"http://127.0.0.1:{port}/is_sleeping").json()
        assert sleeping["is_sleeping"] is True
        listed = runner.invoke(app, ["fleet", "status"])
        assert "two-fakes-small" in listed.output
        assert "two-fakes-large" in listed.output
    finally:
        stopped = runner.invoke(app, ["fleet", "down", str(profile)])
    assert stopped.exit_code == 0, stopped.output
    assert stopped.output.count("stopped") == 2
    assert launcher.fleet(Path("var/fleet.json")) == {}
    bad = runner.invoke(app, ["fleet", "up", str(profile), "--role", "huge"])
    assert bad.exit_code != 0
