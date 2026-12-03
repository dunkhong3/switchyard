"""A stopped router bootstrap resumes from its cached answers (design section 14.11)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from switchyard.cli.router_cmds import FINISHED, run_folder

NOW = datetime(2026, 12, 3, 10, 0, tzinfo=UTC)


def test_a_stopped_run_is_resumed_and_a_finished_one_is_not(tmp_path: Path) -> None:
    # Regression: every run made a new stamped folder, so stopping a bootstrap threw
    # away every answer it had cached and the next run asked for them all again.
    assert run_folder(tmp_path, fresh=False, now=NOW) == tmp_path / "20261203T100000Z"
    stopped = tmp_path / "20261203T091802Z"
    stopped.mkdir()
    (tmp_path / "20261201T080000Z").mkdir()
    assert run_folder(tmp_path, fresh=False, now=NOW) == stopped
    assert run_folder(tmp_path, fresh=True, now=NOW) == tmp_path / "20261203T100000Z"
    (stopped / FINISHED).write_text("done\n")
    assert run_folder(tmp_path, fresh=False, now=NOW) == tmp_path / "20261203T100000Z"
