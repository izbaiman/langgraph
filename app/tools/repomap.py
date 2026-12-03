"""A compact structural map of the repository.

The Planner and Analyst need to understand a repository they cannot afford to
read in full. A file listing alone says nothing about *where* things live; the
full source is too big. The middle ground is an outline: every class, method
and function signature, extracted with ``ast`` -- deterministic, no LLM, and
roughly 5-10% of the size of the source.
"""

from __future__ import annotations

import ast
import logging

from app.tools.filesystem import Workspace, WorkspaceError

logger = logging.getLogger(__name__)


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    try:
        args = ast.unparse(node.args)
    except Exception:  # noqa: BLE001 - best effort, never fatal
        args = "..."
    returns = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    return f"{prefix} {node.name}({args}){returns}"


def outline_python(source: str) -> list[str]:
    """Signatures of top-level classes/functions and methods. Raises SyntaxError."""
    tree = ast.parse(source)
    lines: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            lines.append(f"{_signature(node)}  [L{node.lineno}]")
        elif isinstance(node, ast.ClassDef):
            bases = ", ".join(ast.unparse(b) for b in node.bases)
            lines.append(f"class {node.name}({bases})  [L{node.lineno}]" if bases else f"class {node.name}  [L{node.lineno}]")
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    lines.append(f"    {_signature(child)}")
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name) and target.id.isupper():
                    lines.append(f"{target.id} = ...")
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
    return lines


def outline_file(path: str, content: str) -> str:
    if not path.endswith(".py"):
        return f"{path}  ({len(content.splitlines())} lines)"
    try:
        body = outline_python(content)
    except SyntaxError as exc:
        return f"{path}  (does not parse: line {exc.lineno}: {exc.msg})"
    header = f"{path}  ({len(content.splitlines())} lines)"
    return "\n".join([header] + [f"  {line}" for line in body])


def build_repo_map(workspace: Workspace, files: list[str], max_chars: int = 12_000) -> str:
    """Outline every file, stopping (with a note) once ``max_chars`` is reached."""
    blocks: list[str] = []
    used = 0
    for index, path in enumerate(files):
        try:
            block = outline_file(path, workspace.read_file(path))
        except WorkspaceError:
            block = f"{path}  (unreadable or too large)"
        if used + len(block) > max_chars:
            remaining = files[index:]
            blocks.append(
                f"... {len(remaining)} more file(s) not outlined (map size limit): "
                + ", ".join(remaining[:40])
            )
            break
        blocks.append(block)
        used += len(block) + 1
    return "\n".join(blocks)
