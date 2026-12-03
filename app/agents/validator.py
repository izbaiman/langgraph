"""Validator node: deterministic static checks between the Coder and the tests.

No LLM. It fails the attempt if any edit could not be applied, if any Python
file the agent produced does not parse, or if it uses a name that is never
defined (the classic "forgot ``import pytest``"). Catching these here is
faster than pytest and gives the Debugger a precise ``file:line`` instead of a
collection traceback.
"""

from __future__ import annotations

import ast
import logging
import re

from app.graph.state import AgentState
from app.tools.filesystem import Workspace
from app.tools.static_checks import check_files, import_problems

logger = logging.getLogger(__name__)


def python_view(workspace: Workspace, working: dict[str, str]) -> dict[str, str]:
    """Every Python file in the repo as the agent currently sees it."""
    view: dict[str, str] = {}
    for path in workspace.list_files():
        if path.endswith(".py") and path not in working:
            try:
                view[path] = workspace.read_file(path)
            except Exception:  # noqa: BLE001 - unreadable files are simply skipped
                continue
    view.update({p: c for p, c in working.items() if p.endswith(".py")})
    return view


_IMPORT_PROBLEM = re.compile(r"imports '(?P<name>\w+)' from (?P<module>\S+\.py), which does not define it")


def with_original_definition(problem: str, baseline: dict[str, str | None]) -> str:
    """If a top-level definition other files import was deleted, attach its
    original source so the fix is mechanical: put this back.

    Without this, small models read "test_x.py imports divide from calc.py"
    as "add divide somewhere" and add a *method*, round after round.
    """
    match = _IMPORT_PROBLEM.search(problem)
    if not match:
        return problem
    original = baseline.get(match["module"])
    if not original:
        return problem
    try:
        tree = ast.parse(original)
    except SyntaxError:
        return problem
    for node in tree.body:
        if getattr(node, "name", None) == match["name"]:
            source = ast.get_source_segment(original, node)
            if source:
                return (
                    f"{problem}\n  FIX: {match['module']} must keep its module-level "
                    f"(top-level, not inside a class) definition of '{match['name']}'. "
                    f"Restore it exactly as it was:\n{source}"
                )
    return problem


def make_validator_node(workspace: Workspace):
    def validator_node(state: AgentState) -> dict:
        logger.info("NODE validator | iteration=%s", state.get("iteration", 0))

        problems = list(state.get("edit_failures") or [])
        working = state.get("working_files") or {}
        problems += check_files(working)
        problems += [
            with_original_definition(p, state.get("baseline") or {})
            for p in import_problems(python_view(workspace, working), touched=set(working))
        ]

        if problems:
            logger.warning("Validation FAILED (%d problem(s))", len(problems))
            for p in problems:
                logger.warning("  %s", p)
        else:
            logger.info("Validation passed")

        return {"validation_passed": not problems, "validation_problems": problems}

    return validator_node
