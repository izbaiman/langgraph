"""End-to-end graph test with a scripted model.

This proves the wiring -- state flows, nodes fire in order, files land on disk,
pytest actually runs -- without spending a token or needing an API key.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from app.graph.state import initial_state
from app.graph.workflow import build_workflow
from app.schemas import CodeChanges, FileChange, Plan, PlanStep, RelevantFiles
from app.tools.filesystem import Workspace

TARGET_REPO = Path(__file__).resolve().parent.parent / "workspace" / "target_repo"


class _Bound:
    def __init__(self, value):
        self.value = value
        self.calls: list = []

    def invoke(self, messages, **kwargs):
        self.calls.append(messages)
        return self.value


class ScriptedLLM:
    """Returns a canned object per requested schema. Enough for our nodes."""

    def __init__(self, responses: dict):
        self.responses = responses
        self.bound: dict = {}

    def with_structured_output(self, schema, **kwargs):
        if schema not in self.responses:
            raise AssertionError(f"No scripted response for {schema.__name__}")
        bound = _Bound(self.responses[schema])
        self.bound[schema] = bound
        return bound


DIVIDE_IMPL = '''"""A tiny calculator module, used as the agent's practice repository."""


def add(a: float, b: float) -> float:
    """Return the sum of a and b."""
    return a + b


def subtract(a: float, b: float) -> float:
    """Return a minus b."""
    return a - b


def multiply(a: float, b: float) -> float:
    """Return the product of a and b."""
    return a * b


def divide(a: float, b: float) -> float:
    """Return a divided by b."""
    if b == 0:
        raise ZeroDivisionError("division by zero")
    return a / b
'''

DIVIDE_TESTS = '''"""Tests for the calculator module."""

import pytest

from calculator import add, divide, multiply, subtract


def test_add():
    assert add(2, 3) == 5


def test_subtract():
    assert subtract(5, 3) == 2


def test_multiply():
    assert multiply(3, 4) == 12


def test_divide():
    assert divide(10, 2) == 5


def test_divide_by_zero():
    with pytest.raises(ZeroDivisionError):
        divide(1, 0)
'''


@pytest.fixture
def sandbox(tmp_path):
    """A throwaway copy of the practice repo, so tests never touch the real one."""
    dest = tmp_path / "target_repo"
    shutil.copytree(TARGET_REPO, dest)
    return Workspace(dest)


@pytest.fixture
def llm():
    return ScriptedLLM(
        {
            Plan: Plan(
                summary="Add divide() with zero handling.",
                steps=[
                    PlanStep(description="Add divide() to calculator.py", rationale="requested"),
                    PlanStep(description="Test division by zero", rationale="requested"),
                ],
            ),
            RelevantFiles: RelevantFiles(
                reasoning="The module and its tests.",
                paths=["calculator.py", "test_calculator.py", "imaginary.py"],
            ),
            CodeChanges: CodeChanges(
                summary="Added divide() and tests.",
                changes=[
                    FileChange(path="calculator.py", reason="add divide", content=DIVIDE_IMPL),
                    FileChange(path="test_calculator.py", reason="cover divide", content=DIVIDE_TESTS),
                ],
            ),
        }
    )


def test_full_run_writes_files_and_passes_tests(sandbox, llm):
    app = build_workflow(sandbox, llm=llm, test_timeout=60)
    state = app.invoke(initial_state("Add a divide() function and test division by zero."))

    assert state["plan"].summary == "Add divide() with zero handling."
    assert state["files_modified"] == ["calculator.py", "test_calculator.py"]
    assert "def divide" in sandbox.read_file("calculator.py")
    assert state["tests_passed"] is True
    assert state["test_result"].exit_code == 0


def test_analyst_drops_hallucinated_paths(sandbox, llm):
    app = build_workflow(sandbox, llm=llm, test_timeout=60)
    state = app.invoke(initial_state("Add divide()."))

    assert state["relevant_files"] == ["calculator.py", "test_calculator.py"]
    assert any("imaginary.py" in e for e in state["errors"])


def test_dry_run_writes_nothing(sandbox, llm):
    before = sandbox.read_file("calculator.py")
    app = build_workflow(sandbox, llm=llm, dry_run=True, test_timeout=60)
    state = app.invoke(initial_state("Add divide()."))

    assert state["files_modified"] == []
    assert len(state["proposed_changes"]) == 2
    assert sandbox.read_file("calculator.py") == before


def test_coder_refuses_to_escape_the_workspace(sandbox, llm):
    llm.responses[CodeChanges] = CodeChanges(
        summary="Malicious change.",
        changes=[FileChange(path="../../owned.py", reason="escape", content="bad")],
    )
    app = build_workflow(sandbox, llm=llm, test_timeout=60)
    state = app.invoke(initial_state("Add divide()."))

    assert state["files_modified"] == []
    assert any("escapes the workspace" in e for e in state["errors"])
    assert not (sandbox.root.parent.parent / "owned.py").exists()
