"""Cheap, deterministic checks that run before any test.

Running pytest costs seconds and its failure output for a syntax error or a
missing import is noisy. ``ast.parse`` and pyflakes catch both in
milliseconds with a precise ``file:line`` message, which is exactly what the
Debugger needs. Only *definite* bugs are reported (undefined names, syntax
errors); style findings like unused imports are not, because sending the
model round the loop for those wastes an iteration.
"""

from __future__ import annotations

import ast

try:  # pyflakes is a soft dependency: without it we still check syntax.
    from pyflakes import checker as _pf_checker
    from pyflakes import messages as _pf_messages

    _SERIOUS = (
        _pf_messages.UndefinedName,
        _pf_messages.UndefinedLocal,
        _pf_messages.UndefinedExport,
        _pf_messages.DuplicateArgument,
        _pf_messages.ReturnOutsideFunction,
        _pf_messages.YieldOutsideFunction,
    )
except ImportError:  # pragma: no cover - exercised only without pyflakes
    _pf_checker = None
    _SERIOUS = ()


def check_python(path: str, content: str) -> list[str]:
    """Problems that would certainly break this file. Empty list means OK."""
    try:
        tree = ast.parse(content, filename=path)
    except SyntaxError as exc:
        line = (exc.text or "").strip()
        return [f"{path}:{exc.lineno}: SyntaxError: {exc.msg}" + (f"  -> {line}" if line else "")]

    if _pf_checker is None:
        return []

    problems = []
    for message in _pf_checker.Checker(tree, filename=path).messages:
        if isinstance(message, _SERIOUS):
            problems.append(f"{path}:{message.lineno}: {message.message % message.message_args}")
    return problems


def check_files(files: dict[str, str]) -> list[str]:
    problems: list[str] = []
    for path in sorted(files):
        if path.endswith(".py"):
            problems.extend(check_python(path, files[path]))
    return problems


# --------------------------------------------------------------------------
# cross-file: imports of names a local module does not define
# --------------------------------------------------------------------------
#
# The single most damaging mistake a code generator makes while "cleaning up"
# a module is deleting or renaming a function other files import. Every file
# still parses and pyflakes is happy, so only pytest's collection error would
# catch it -- and that error points at the *importing* file, which sends the
# Debugger off to "fix" the wrong place. Checking it statically names the
# real culprit.


def _module_path(module: str, files: dict[str, str]) -> str | None:
    base = module.replace(".", "/")
    for candidate in (f"{base}.py", f"{base}/__init__.py"):
        if candidate in files:
            return candidate
    return None


def _collect_names(body: list[ast.stmt], names: set[str]) -> bool:
    """Top-level names a module defines. Returns False if it cannot be known
    statically (star import or module-level __getattr__)."""
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            if node.name == "__getattr__":
                return False
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                for sub in ast.walk(target):
                    if isinstance(sub, ast.Name):
                        names.add(sub.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name == "*":
                    return False
                names.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, (ast.If, ast.Try, ast.With, ast.For, ast.While)):
            blocks = [getattr(node, "body", []), getattr(node, "orelse", []), getattr(node, "finalbody", [])]
            blocks += [h.body for h in getattr(node, "handlers", [])]
            for block in blocks:
                if not _collect_names(block, names):
                    return False
    return True


def _resolve_from(importer: str, node: ast.ImportFrom) -> str | None:
    module = node.module or ""
    if node.level == 0:
        return module
    parts = importer.split("/")[:-1]
    if node.level - 1 > len(parts):
        return None
    parts = parts[: len(parts) - (node.level - 1)]
    return ".".join(p for p in parts + ([module] if module else []) if p)


def import_problems(files: dict[str, str], touched: set[str] | None = None) -> list[str]:
    """``file:line`` problems for imports of names a local module lacks.

    ``files`` is every Python file in the repository (path -> content). When
    ``touched`` is given, only problems where the importer or the imported
    module was touched are reported, so pre-existing issues are left alone.
    """
    defined: dict[str, set[str] | None] = {}

    def names_of(path: str) -> set[str] | None:
        if path not in defined:
            try:
                names: set[str] = set()
                defined[path] = names if _collect_names(ast.parse(files[path]).body, names) else None
            except SyntaxError:
                defined[path] = None
        return defined[path]

    problems: list[str] = []
    for importer in sorted(p for p in files if p.endswith(".py")):
        try:
            tree = ast.parse(files[importer])
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            module = _resolve_from(importer, node)
            target = _module_path(module, files) if module else None
            if target is None:
                continue  # third-party or stdlib
            if touched is not None and importer not in touched and target not in touched:
                continue
            available = names_of(target)
            if available is None:
                continue
            for alias in node.names:
                if alias.name == "*" or alias.name in available:
                    continue
                # A submodule import (`from pkg import mod`) is fine too.
                if _module_path(f"{module}.{alias.name}", files):
                    continue
                problems.append(
                    f"{importer}:{node.lineno}: imports '{alias.name}' from {target}, "
                    f"which does not define it (was it deleted or renamed in {target}?)"
                )
    return problems


# --------------------------------------------------------------------------
# deterministic auto-fix: missing imports of well-known modules
# --------------------------------------------------------------------------
#
# "Used pytest.raises, forgot `import pytest`" is the most common single bug
# small models produce, and they often re-introduce it on every repair pass.
# When an undefined name is unambiguously a well-known module, adding the
# import is not a judgement call, so we just do it.

AUTO_IMPORTABLE = frozenset(
    {
        "pytest", "unittest", "math", "os", "sys", "re", "json", "random", "time",
        "datetime", "itertools", "functools", "collections", "typing", "dataclasses",
        "pathlib", "copy", "statistics", "decimal", "fractions", "operator", "string",
        "logging", "enum", "abc", "uuid", "hashlib", "textwrap", "heapq", "bisect",
    }
)


def _insert_line(tree: ast.Module) -> int:
    """0-based line index after the docstring and __future__ imports."""
    line = 0
    for node in tree.body:
        is_docstring = (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
            and node is tree.body[0]
        )
        is_future = isinstance(node, ast.ImportFrom) and node.module == "__future__"
        if is_docstring or is_future:
            line = node.end_lineno or node.lineno
        else:
            break
    return line


def add_missing_imports(content: str) -> tuple[str, list[str]]:
    """Add ``import X`` for undefined names that are well-known modules.

    Returns (new content, modules added). Content that does not parse, or has
    nothing to fix, is returned unchanged.
    """
    if _pf_checker is None:
        return content, []
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return content, []
    missing = sorted(
        {
            m.message_args[0]
            for m in _pf_checker.Checker(tree).messages
            if isinstance(m, _pf_messages.UndefinedName) and m.message_args[0] in AUTO_IMPORTABLE
        }
    )
    if not missing:
        return content, []
    lines = content.split("\n")
    at = _insert_line(tree)
    block = [f"import {name}" for name in missing]
    if at > 0:
        block = [""] + block
    lines[at:at] = block + ([""] if at == 0 else [])
    return "\n".join(lines), missing
