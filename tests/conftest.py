"""Shared fixtures: a scripted model and a pristine copy of the practice repo.

Tests copy ``tests/fixtures/target_repo`` rather than ``workspace/target_repo``.
The latter is the agent's playground and is routinely left modified by real
runs; tests built on it would pass or fail depending on what you last asked
the agent to do.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from app.schemas import DebugReport, ReviewResult
from app.tools.filesystem import Workspace

FIXTURE_REPO = Path(__file__).resolve().parent / "fixtures" / "target_repo"


class _Bound:
    """One schema's scripted responses. A list is consumed in order and its
    last item repeats, so a test can script "fail, then succeed"."""

    def __init__(self, value):
        self.values = list(value) if isinstance(value, list) else [value]
        self.calls: list = []

    def invoke(self, messages, **kwargs):
        self.calls.append(messages)
        index = min(len(self.calls) - 1, len(self.values) - 1)
        value = self.values[index]
        if isinstance(value, Exception):  # simulate unparseable model output
            raise value
        return value


class ScriptedLLM:
    """Returns a canned object per requested schema. Enough for our nodes."""

    DEFAULTS = {
        DebugReport: DebugReport(root_cause="scripted", fix_instructions="scripted"),
        ReviewResult: ReviewResult(approved=True, summary="Looks good."),
    }

    def __init__(self, responses: dict):
        self.responses = {**self.DEFAULTS, **responses}
        self.bound: dict = {}

    def with_structured_output(self, schema, **kwargs):
        if schema not in self.responses:
            raise AssertionError(f"No scripted response for {schema.__name__}")
        # Lazy so a test may change self.responses after building the graph.
        llm = self

        class _Lazy:
            def invoke(self_inner, messages, **kw):
                if schema not in llm.bound:
                    llm.bound[schema] = _Bound(llm.responses[schema])
                return llm.bound[schema].invoke(messages, **kw)

        return _Lazy()

    def calls(self, schema) -> int:
        return len(self.bound[schema].calls) if schema in self.bound else 0


@pytest.fixture
def sandbox(tmp_path):
    """A throwaway copy of the practice repo, so tests never touch the real one."""
    dest = tmp_path / "target_repo"
    shutil.copytree(FIXTURE_REPO, dest, ignore=shutil.ignore_patterns("__pycache__"))
    return Workspace(dest)
