"""Helpers shared by the LLM nodes: rendering plans and file context."""

from __future__ import annotations

import logging
from typing import Callable

from app.graph.state import AgentState
from app.schemas import Plan
from app.tools.filesystem import Workspace, WorkspaceError
from app.tools.repomap import outline_file

logger = logging.getLogger(__name__)


def render_plan(plan: Plan | None) -> str:
    if not plan:
        return "(no plan available)"
    lines = [plan.summary]
    for i, step in enumerate(plan.steps, 1):
        files = f"  [files: {', '.join(step.files)}]" if step.files else ""
        lines.append(f"{i}. {step.description}{files}")
    return "\n".join(lines)


def make_reader(workspace: Workspace, state: AgentState) -> Callable[[str], str | None]:
    """Current content of a file: the agent's own latest version if it has one,
    otherwise what is on disk. None if the file does not exist (or is unsafe)."""
    working = state.get("working_files") or {}

    def read(path: str) -> str | None:
        if path in working:
            return working[path]
        try:
            return workspace.read_file(path)
        except WorkspaceError:
            return None

    return read


def unique(items) -> list:
    seen, out = set(), []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def render_files(
    paths: list[str],
    read: Callable[[str], str | None],
    max_chars: int,
) -> tuple[str, list[str]]:
    """Render files as fenced blocks within a character budget.

    Files that do not fit are shown as a structural outline instead of being
    silently dropped, so the model knows they exist and what they contain.
    Returns (context, list of paths that were actually rendered in full).
    """
    blocks: list[str] = []
    full: list[str] = []
    used = 0
    for path in unique(paths):
        content = read(path)
        if content is None:
            continue
        suffix = path.rsplit(".", 1)[-1] if "." in path else ""
        block = f"### {path}\n```{suffix}\n{content}\n```"
        if used + len(block) > max_chars:
            outline = outline_file(path, content)
            block = (
                f"### {path}\n(Too large to include in full -- {len(content)} chars. "
                f"Outline only; use search/replace edits on it.)\n{outline}"
            )
            logger.warning("Context budget: showing only an outline of %s", path)
        else:
            full.append(path)
        blocks.append(block)
        used += len(block)
    return "\n\n".join(blocks), full
