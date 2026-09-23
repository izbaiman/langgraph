"""Command execution.

Two deliberate restrictions in Phase 1:

1. Commands are passed as an argument LIST and run with ``shell=False``. There
   is no shell, so there is nothing for shell metacharacters to inject into.
2. The LLM does not choose the command. ``run_tests`` builds the pytest
   invocation itself. The model can influence *what the code does*, never
   *what command runs*.

This is still not a sandbox -- the command runs as you, with your permissions.
See the SAFETY section of the README. Phase 4 moves this into Docker.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import time
from pathlib import Path

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class CommandResult(BaseModel):
    """Everything we know about one command run. Nothing is inferred."""

    command: list[str]
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    duration_seconds: float = 0.0

    @property
    def succeeded(self) -> bool:
        return self.exit_code == 0 and not self.timed_out

    def combined_output(self, limit: int | None = None) -> str:
        parts = []
        if self.stdout.strip():
            parts.append(self.stdout.rstrip())
        if self.stderr.strip():
            parts.append("--- stderr ---\n" + self.stderr.rstrip())
        text = "\n".join(parts) or "(no output)"
        if limit is not None and len(text) > limit:
            head = text[: limit // 2]
            tail = text[-limit // 2 :]
            text = f"{head}\n\n... [{len(text) - limit} characters truncated] ...\n\n{tail}"
        return text


def run_command(
    command: list[str],
    cwd: Path,
    timeout: int = 120,
    env: dict[str, str] | None = None,
) -> CommandResult:
    """Run one command with no shell, capturing everything."""
    logger.info("run_command %s (cwd=%s)", " ".join(command), cwd)
    started = time.monotonic()
    try:
        completed = subprocess.run(  # noqa: S603 - shell=False, argv list, fixed command
            command,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
            shell=False,
            env=env,
        )
        result = CommandResult(
            command=command,
            exit_code=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
            duration_seconds=round(time.monotonic() - started, 2),
        )
    except subprocess.TimeoutExpired as exc:
        result = CommandResult(
            command=command,
            exit_code=-1,
            stdout=exc.stdout or "",
            stderr=(exc.stderr or "") + f"\nCommand timed out after {timeout}s.",
            timed_out=True,
            duration_seconds=round(time.monotonic() - started, 2),
        )
    logger.info(
        "run_command -> exit=%s timed_out=%s in %.2fs",
        result.exit_code, result.timed_out, result.duration_seconds,
    )
    return result


def run_tests(cwd: Path, timeout: int = 120) -> CommandResult:
    """Run pytest inside the workspace.

    ``sys.executable`` is the interpreter running the agent, so the target repo
    is tested with the same environment the agent runs in. That is fine for
    Phase 1's toy repo; a real target repo would need its own environment.
    """
    command = [
        sys.executable, "-m", "pytest",
        "-q",
        "--no-header",
        "--tb=short",
        "-p", "no:cacheprovider",  # don't litter the target repo with .pytest_cache
        # Without this, pytest can emit ANSI colour codes that show up as
        # literal escape sequences in the UI -- and, worse, as noise in the
        # failure text the Phase 2 Debugger has to read.
        "--color=no",
    ]
    return run_command(command, cwd=cwd, timeout=timeout)
