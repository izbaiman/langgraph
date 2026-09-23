from __future__ import annotations

import sys

from app.tools.terminal import run_command, run_tests


def test_captures_stdout_and_exit_code(tmp_path):
    result = run_command([sys.executable, "-c", "print('hello')"], cwd=tmp_path)
    assert result.exit_code == 0
    assert result.succeeded
    assert "hello" in result.stdout


def test_captures_failure(tmp_path):
    result = run_command([sys.executable, "-c", "import sys; sys.exit(3)"], cwd=tmp_path)
    assert result.exit_code == 3
    assert not result.succeeded


def test_times_out(tmp_path):
    result = run_command(
        [sys.executable, "-c", "import time; time.sleep(30)"], cwd=tmp_path, timeout=1
    )
    assert result.timed_out
    assert not result.succeeded


def test_no_shell_interpretation(tmp_path):
    """A shell metacharacter must be an argument, not a command separator."""
    marker = tmp_path / "pwned.txt"
    result = run_command(
        [sys.executable, "-c", "import sys; print(sys.argv[1])", f"; touch {marker}"],
        cwd=tmp_path,
    )
    assert result.exit_code == 0
    assert not marker.exists()


def test_run_tests_reports_failure(tmp_path):
    (tmp_path / "test_x.py").write_text("def test_fails():\n    assert 1 == 2\n")
    result = run_tests(cwd=tmp_path, timeout=60)
    assert result.exit_code == 1
    assert not result.succeeded


def test_run_tests_no_tests_is_not_a_pass(tmp_path):
    result = run_tests(cwd=tmp_path, timeout=60)
    assert result.exit_code == 5
    assert not result.succeeded


def test_combined_output_truncates():
    from app.tools.terminal import CommandResult

    result = CommandResult(command=["x"], exit_code=0, stdout="a" * 5000, stderr="")
    assert "truncated" in result.combined_output(limit=1000)
