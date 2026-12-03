"""Search/replace editing with exact-match anchors.

Rewriting whole files is reliable for small files but stops scaling once a file
is a few hundred lines: the model has to reproduce every untouched line
verbatim, it runs out of output budget, and it quietly "tidies" code it was
never asked to touch. For anything non-trivial the Coder instead returns a list
of ``(search, replace)`` pairs.

Why not unified diffs? Models are bad at them: line numbers drift and context
lines get paraphrased. A search block is just "copy the lines you want to
change", which models do well -- and when they get it slightly wrong
(trailing whitespace, re-indented by a level), the fallbacks below recover it
without ever guessing *where* to apply an edit. Every match must be unique;
an ambiguous anchor is an error, never a coin toss.
"""

from __future__ import annotations

from typing import Iterable, Protocol


class EditError(ValueError):
    """An edit could not be applied. The message is written for the model."""


class _Edit(Protocol):
    search: str
    replace: str


def _indent_of(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def _trim_blank_edges(lines: list[str]) -> list[str]:
    start, end = 0, len(lines)
    while start < end and not lines[start].strip():
        start += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    return lines[start:end]


def _find_unique_window(haystack: list[str], needle: list[str], key) -> int | None:
    """Index of the single window where ``key(line)`` matches; None if not unique."""
    wanted = [key(line) for line in needle]
    size = len(needle)
    hits = [
        i
        for i in range(len(haystack) - size + 1)
        if [key(line) for line in haystack[i : i + size]] == wanted
    ]
    if len(hits) > 1:
        raise EditError(
            f"search block matches {len(hits)} places; include more surrounding "
            "lines so it identifies exactly one location"
        )
    return hits[0] if hits else None


def _reindent(lines: list[str], old: str, new: str) -> list[str]:
    """Shift replacement lines from indentation ``old`` to ``new``."""
    out = []
    for line in lines:
        if line.strip() and line.startswith(old):
            out.append(new + line[len(old) :])
        else:
            out.append(line)
    return out


def _fuzzy_replace(text: str, search: str, replace: str) -> str | None:
    lines = text.split("\n")
    needle = _trim_blank_edges(search.split("\n"))
    if not needle:
        return None
    replacement = _trim_blank_edges(replace.split("\n")) if replace.strip() else []

    # 1. Ignore trailing whitespace only.
    idx = _find_unique_window(lines, needle, str.rstrip)
    if idx is not None:
        return "\n".join(lines[:idx] + replacement + lines[idx + len(needle) :])

    # 2. Ignore indentation too, then re-indent the replacement to match the
    #    file. Models often drop or add one level when copying nested code.
    idx = _find_unique_window(lines, needle, str.strip)
    if idx is not None:
        file_indent = _indent_of(lines[idx])
        search_indent = _indent_of(needle[0])
        adjusted = replacement
        if file_indent != search_indent:
            if len(file_indent) > len(search_indent):
                adjusted = [
                    (file_indent[: len(file_indent) - len(search_indent)] + line) if line.strip() else line
                    for line in replacement
                ]
            else:
                adjusted = _reindent(replacement, search_indent, file_indent)
        return "\n".join(lines[:idx] + adjusted + lines[idx + len(needle) :])

    return None


def apply_edits(original: str, edits: Iterable[_Edit]) -> str:
    """Apply edits in order. Each one sees the result of the previous one."""
    text = original
    for number, edit in enumerate(edits, start=1):
        search, replace = edit.search, edit.replace
        if not search.strip():
            raise EditError(f"edit {number}: the search text is empty")

        count = text.count(search)
        if count == 1:
            text = text.replace(search, replace, 1)
            continue
        if count > 1:
            raise EditError(
                f"edit {number}: search text matches {count} places; include more "
                "surrounding lines so it identifies exactly one location"
            )

        try:
            result = _fuzzy_replace(text, search, replace)
        except EditError as exc:
            raise EditError(f"edit {number}: {exc}") from None
        if result is None:
            preview = search.strip().splitlines()[0][:80]
            raise EditError(
                f"edit {number}: search text not found in the file (first line: "
                f"{preview!r}). Copy the search lines EXACTLY from the current file."
            )
        text = result

    if not text.endswith("\n") and text:
        text += "\n"
    return text
