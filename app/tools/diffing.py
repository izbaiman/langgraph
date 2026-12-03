"""Unified diffs between two snapshots of file contents.

Computed in Python rather than with git so the target repository does not have
to be a git repository at all. ``None`` as a "before" value means the file did
not exist.
"""

from __future__ import annotations

import difflib


def unified_diffs(
    before: dict[str, str | None], after: dict[str, str | None]
) -> list[dict[str, str]]:
    results = []
    for path in sorted(set(before) | set(after)):
        old, new = before.get(path), after.get(path)
        if (old or "") == (new or "") and (old is None) == (new is None):
            continue
        diff = difflib.unified_diff(
            (old or "").splitlines(),
            (new or "").splitlines(),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            lineterm="",
        )
        status = "added" if old is None else "deleted" if new is None else "modified"
        results.append({"path": path, "status": status, "diff": "\n".join(diff)})
    return results


def render_diffs(diffs: list[dict[str, str]], limit: int = 20_000) -> str:
    text = "\n\n".join(d["diff"] for d in diffs) or "(no changes)"
    if len(text) > limit:
        text = text[:limit] + f"\n... [{len(text) - limit} characters truncated]"
    return text
