"""Sandboxed filesystem access.

The agent may only touch files underneath a single root directory (the
"workspace"). Every path coming from the LLM goes through ``Workspace._resolve``
first, which fully resolves it (following any symlinks) and then refuses
anything that lands outside the root.

This is the one place where path safety is enforced. No other module should
build a path from LLM output by hand.
"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Directories we never show to the model or walk into.
IGNORED_DIRS = {
    ".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache",
    ".ruff_cache", "node_modules", ".idea", ".vscode", "dist", "build",
    ".tox", ".eggs",
}

# Files we never read, even inside the workspace.
IGNORED_NAMES = {".env", ".env.local", "id_rsa", "id_ed25519", ".netrc", ".npmrc"}

MAX_READ_BYTES = 100_000


class WorkspaceError(RuntimeError):
    """Raised when a requested path is unsafe or unusable."""


class Workspace:
    """A rooted, read/write view of one directory tree."""

    def __init__(self, root: Path | str) -> None:
        root_path = Path(root).expanduser()
        if not root_path.is_dir():
            raise WorkspaceError(f"Workspace root does not exist or is not a directory: {root_path}")
        # resolve() normalises the root itself, so the containment check below
        # compares two fully-resolved paths.
        self.root = root_path.resolve()
        logger.info("Workspace rooted at %s", self.root)

    # -- path safety ------------------------------------------------------

    def _resolve(self, relative_path: str) -> Path:
        """Turn an LLM-supplied path into a real path inside the workspace."""
        if not relative_path or not relative_path.strip():
            raise WorkspaceError("Empty path.")

        raw = Path(relative_path.strip().replace("\\", "/"))
        if raw.is_absolute() or raw.drive:
            raise WorkspaceError(f"Absolute paths are not allowed: {relative_path!r}")

        candidate = (self.root / raw).resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError:
            raise WorkspaceError(
                f"Path escapes the workspace: {relative_path!r} -> {candidate}"
            ) from None

        if candidate.name in IGNORED_NAMES:
            raise WorkspaceError(f"Refusing to touch a sensitive file: {candidate.name}")

        return candidate

    def normalize(self, relative_path: str) -> str:
        """Validate an LLM-supplied path and return its canonical relative form.

        ``./pkg//mod.py`` and ``pkg/mod.py`` are the same file; keying state by
        the canonical form stops one file being tracked twice.
        """
        return self.relative(self._resolve(relative_path))

    def relative(self, path: Path) -> str:
        """Present an absolute path back to the model as a workspace-relative one."""
        return path.relative_to(self.root).as_posix()

    # -- tools ------------------------------------------------------------

    def list_files(self, max_files: int = 300) -> list[str]:
        """Every file in the workspace, as sorted relative POSIX paths."""
        found: list[str] = []
        for path in sorted(self.root.rglob("*")):
            if not path.is_file():
                continue
            parts = set(path.relative_to(self.root).parts)
            if parts & IGNORED_DIRS or path.name in IGNORED_NAMES:
                continue
            found.append(self.relative(path))
            if len(found) >= max_files:
                logger.warning("File listing truncated at %d entries", max_files)
                break
        logger.info("list_files -> %d file(s)", len(found))
        return found

    def read_file(self, relative_path: str) -> str:
        path = self._resolve(relative_path)
        if not path.is_file():
            raise WorkspaceError(f"Not a file: {relative_path}")
        size = path.stat().st_size
        if size > MAX_READ_BYTES:
            raise WorkspaceError(f"File too large to read ({size} bytes): {relative_path}")
        text = path.read_text(encoding="utf-8", errors="replace")
        logger.info("read_file %s (%d bytes)", relative_path, size)
        return text

    def write_file(self, relative_path: str, content: str) -> Path:
        path = self._resolve(relative_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # newline="\n" keeps generated Python files LF-terminated on Windows too.
        path.write_text(content, encoding="utf-8", newline="\n")
        logger.info("write_file %s (%d bytes)", relative_path, len(content))
        return path

    def exists(self, relative_path: str) -> bool:
        try:
            return self._resolve(relative_path).exists()
        except WorkspaceError:
            return False
