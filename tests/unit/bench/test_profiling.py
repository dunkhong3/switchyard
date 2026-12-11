"""How a profile of the gateway is summed by package (M24)."""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest
from typer.testing import CliRunner

from switchyard.bench.profiling import own_times, package, shares
from switchyard.cli.main import app

VENV = "/repo/.venv/lib/python3.12/site-packages"
STDLIB = "/home/me/.local/share/uv/python/cpython-3.12/lib/python3.12"


@dataclass
class F:
    """A frame of the shape pyinstrument gives, with a time that includes its children's."""

    function: str
    file_path: str | None
    time: float
    children: list[F] = field(default_factory=lambda: list[F]())
    class_name: str | None = None


def test_a_file_belongs_to_its_package_and_a_c_call_to_none() -> None:
    assert package(f"{VENV}/httpcore/_async/connection_pool.py") == "httpcore"
    assert package(f"{VENV}/typing_extensions.py") == "typing_extensions"
    assert package("/repo/src/switchyard/execution/pipeline.py") == "switchyard"
    assert package(f"{STDLIB}/asyncio/runners.py") == "stdlib-asyncio"
    assert package(f"{STDLIB}/dataclasses.py") == "stdlib-dataclasses"
    assert package("<built-in>") is None
    assert package(None) is None


def test_own_time_of_a_c_call_goes_to_the_python_frame_that_made_it() -> None:
    poll = F("poll.poll", "<built-in>", 3.0)
    readable = F("is_socket_readable", f"{VENV}/httpcore/_utils.py", 4.0, [poll])
    ours = F("complete", "/repo/src/switchyard/providers/openai_compat.py", 6.0, [readable])
    loop = F("run", f"{STDLIB}/asyncio/runners.py", 10.0, [ours], class_name="Runner")
    imports = F("<module>", f"{VENV}/scipy/__init__.py", 2.0)
    root = F("<module>", "/repo/src/switchyard/cli/main.py", 12.0, [imports, loop])
    packages, functions = own_times(root)
    # The imports before the event loop runs are left out, and so is the root's own time.
    assert packages == pytest.approx({"stdlib-asyncio": 4.0, "switchyard": 2.0, "httpcore": 4.0})
    assert functions["httpcore is_socket_readable"] == pytest.approx(4.0)
    assert functions["switchyard complete"] == pytest.approx(2.0)


def test_every_frame_that_runs_the_event_loop_counts_and_without_one_everything_does() -> None:
    first = F("run", f"{STDLIB}/asyncio/runners.py", 1.0, class_name="Runner")
    second = F("run", f"{STDLIB}/asyncio/runners.py", 2.0, class_name="Runner")
    split = F("main", "/repo/src/switchyard/cli/main.py", 4.0, [first, second])
    assert sum(own_times(split)[0].values()) == pytest.approx(3.0)
    alone = F("main", "/repo/src/switchyard/cli/main.py", 2.0)
    assert own_times(alone)[0] == pytest.approx({"switchyard": 2.0})


def test_shares_name_the_largest_and_sum_the_rest() -> None:
    times = {"httpcore": 5.0, "switchyard": 3.0, "h11": 1.0, "other": 1.0}
    assert shares(times, 10.0, top=2) == pytest.approx(
        {"httpcore": 0.5, "switchyard": 0.3, "other": 0.2}
    )


def test_the_command_says_how_to_run_it_when_pyinstrument_is_missing() -> None:
    result = CliRunner().invoke(app, ["bench", "profile", "--label", "now"])
    assert result.exit_code == 2
    assert "uv run --with pyinstrument" in result.output
