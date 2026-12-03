"""End-to-end graph tests with a scripted model.

These prove the wiring -- state flows, nodes fire in order, the repair loop
converges and terminates, files land on disk, pytest actually runs -- without
spending a token or needing an API key.
"""

from __future__ import annotations

import pytest

from app.graph.state import initial_state
from app.graph.workflow import build_workflow
from app.schemas import (
    CodeChanges,
    DebugReport,
    FileChange,
    Plan,
    PlanStep,
    RelevantFiles,
    ReviewResult,
    TextEdit,
)
from conftest import ScriptedLLM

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

# The classic small-model mistake: uses pytest.raises without importing pytest.
DIVIDE_TESTS_MISSING_IMPORT = DIVIDE_TESTS.replace("import pytest\n\n", "")

# A typo no tool can fix mechanically: an undefined name.
DIVIDE_TESTS_TYPO = DIVIDE_TESTS.replace("divide(1, 0)", "divde(1, 0)")

# Syntactically fine, but asserts the wrong value, so pytest fails.
DIVIDE_TESTS_WRONG = DIVIDE_TESTS.replace("divide(10, 2) == 5", "divide(10, 2) == 4")

GOOD_CHANGES = CodeChanges(
    summary="Added divide() and tests.",
    changes=[
        FileChange(path="calculator.py", reason="add divide", content=DIVIDE_IMPL),
        FileChange(path="test_calculator.py", reason="cover divide", content=DIVIDE_TESTS),
    ],
)


def changes_with_tests(tests: str) -> CodeChanges:
    return CodeChanges(
        summary="attempt",
        changes=[
            FileChange(path="calculator.py", reason="add divide", content=DIVIDE_IMPL),
            FileChange(path="test_calculator.py", reason="cover divide", content=tests),
        ],
    )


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
            CodeChanges: GOOD_CHANGES,
        }
    )


def run(sandbox, llm, request="Add a divide() function and test division by zero.", **kwargs):
    kwargs.setdefault("test_timeout", 60)
    app = build_workflow(sandbox, llm=llm, **kwargs)
    return app.invoke(initial_state(request))


# --- the happy path -------------------------------------------------------


def test_full_run_writes_files_and_passes_tests(sandbox, llm):
    state = run(sandbox, llm)

    assert state["plan"].summary == "Add divide() with zero handling."
    assert state["files_modified"] == ["calculator.py", "test_calculator.py"]
    assert "def divide" in sandbox.read_file("calculator.py")
    assert state["validation_passed"] is True
    assert state["tests_passed"] is True
    assert state["test_result"].exit_code == 0
    assert state["review_approved"] is True
    assert state["iteration"] == 0
    assert state["final_response"].startswith("SUCCESS")


def test_planner_sees_a_repo_map_with_signatures(sandbox, llm):
    state = run(sandbox, llm)
    assert "def add(a: float, b: float) -> float" in state["repo_map"]


def test_baseline_records_original_content(sandbox, llm):
    original = sandbox.read_file("calculator.py")
    state = run(sandbox, llm)
    assert state["baseline"]["calculator.py"] == original
    assert state["working_files"]["calculator.py"] == DIVIDE_IMPL


def test_analyst_drops_hallucinated_paths(sandbox, llm):
    state = run(sandbox, llm, "Add divide().")
    assert state["relevant_files"][:2] == ["calculator.py", "test_calculator.py"]
    assert "imaginary.py" not in state["relevant_files"]
    assert any("imaginary.py" in e for e in state["errors"])


def test_analyst_always_includes_files_the_plan_modifies(sandbox, llm):
    llm.responses[Plan] = Plan(
        summary="s",
        steps=[PlanStep(description="d", rationale="r", files=["test_calculator.py"])],
    )
    llm.responses[RelevantFiles] = RelevantFiles(reasoning="r", paths=["calculator.py"])
    state = run(sandbox, llm)
    assert state["relevant_files"][:2] == ["test_calculator.py", "calculator.py"]


# --- step by step ---------------------------------------------------------


def test_multi_step_plan_calls_the_coder_once_per_step(sandbox, llm):
    run(sandbox, llm)
    assert llm.calls(CodeChanges) == 2


def test_single_pass_mode_calls_the_coder_once(sandbox, llm):
    run(sandbox, llm, step_by_step=False)
    assert llm.calls(CodeChanges) == 1


def test_later_steps_see_earlier_steps_work(sandbox, llm):
    llm.responses[CodeChanges] = [
        CodeChanges(
            summary="step 1",
            changes=[FileChange(path="calculator.py", reason="r", content=DIVIDE_IMPL)],
        ),
        CodeChanges(
            summary="step 2",
            changes=[FileChange(path="test_calculator.py", reason="r", content=DIVIDE_TESTS)],
        ),
    ]
    state = run(sandbox, llm)
    second_prompt = llm.bound[CodeChanges].calls[1][1].content
    assert "def divide" in second_prompt
    assert "step 2 of 2" in second_prompt
    assert state["tests_passed"] is True


# --- search/replace edits -------------------------------------------------


def test_coder_applies_search_replace_edits(sandbox, llm):
    llm.responses[CodeChanges] = CodeChanges(
        summary="edit",
        changes=[
            FileChange(
                path="calculator.py",
                reason="add power",
                edits=[
                    TextEdit(
                        search="def multiply(a: float, b: float) -> float:",
                        replace=(
                            "def power(a: float, b: float) -> float:\n"
                            '    """Return a to the power b."""\n'
                            "    return a ** b\n\n\n"
                            "def multiply(a: float, b: float) -> float:"
                        ),
                    )
                ],
            )
        ],
    )
    state = run(sandbox, llm)
    content = sandbox.read_file("calculator.py")
    assert "def power" in content
    assert "def divide" in content  # untouched code preserved
    assert state["tests_passed"] is True


def test_failed_edit_is_a_validation_failure(sandbox, llm):
    llm.responses[CodeChanges] = CodeChanges(
        summary="bad edit",
        changes=[
            FileChange(
                path="calculator.py",
                reason="r",
                edits=[TextEdit(search="def does_not_exist():", replace="x")],
            )
        ],
    )
    state = run(sandbox, llm, max_iterations=0)
    assert state["validation_passed"] is False
    assert any("not found" in p for p in state["validation_problems"])
    assert state["final_response"].startswith("FAILED")


# --- the repair loop ------------------------------------------------------


def test_static_error_goes_through_debugger_and_is_fixed(sandbox, llm):
    llm.responses[CodeChanges] = [
        changes_with_tests(DIVIDE_TESTS_TYPO),
        changes_with_tests(DIVIDE_TESTS_TYPO),
        GOOD_CHANGES,
    ]
    llm.responses[DebugReport] = DebugReport(
        root_cause="pytest is used but not imported",
        fix_instructions="add `import pytest` to test_calculator.py",
    )
    # Single pass: attempt 1 breaks the file and is retried in-step; attempt 2
    # breaks it again and is kept; the debugger loop then repairs it.
    state = run(sandbox, llm, step_by_step=False)

    assert state["iteration"] == 1
    assert llm.calls(DebugReport) == 1
    assert state["validation_passed"] is True
    assert state["tests_passed"] is True
    # The debugger saw the precise validator message.
    debugger_prompt = llm.bound[DebugReport].calls[0][1].content
    assert "undefined name 'divde'" in debugger_prompt
    # And the coder's repair pass saw the debugger's instructions.
    repair_prompt = llm.bound[CodeChanges].calls[2][1].content
    assert "add `import pytest`" in repair_prompt


def test_failing_tests_trigger_a_repair_round(sandbox, llm):
    llm.responses[CodeChanges] = [
        changes_with_tests(DIVIDE_TESTS_WRONG),
        changes_with_tests(DIVIDE_TESTS_WRONG),
        GOOD_CHANGES,
    ]
    state = run(sandbox, llm)
    assert state["iteration"] == 1
    assert state["tests_passed"] is True


def test_repair_loop_gives_up_after_max_iterations(sandbox, llm):
    llm.responses[CodeChanges] = changes_with_tests(DIVIDE_TESTS_WRONG)
    state = run(sandbox, llm, max_iterations=2)

    assert state["tests_passed"] is False
    assert state["iteration"] == 2
    assert llm.calls(DebugReport) == 2
    assert state["final_response"].startswith("FAILED")


def test_reviewer_can_send_the_coder_back(sandbox, llm):
    llm.responses[ReviewResult] = [
        ReviewResult(approved=False, summary="missing case", issues=["test divide(0, 5)"]),
        ReviewResult(approved=True, summary="good"),
    ]
    state = run(sandbox, llm, step_by_step=False)
    assert llm.calls(ReviewResult) == 2
    assert llm.calls(CodeChanges) == 2
    assert state["iteration"] == 1
    assert state["review_approved"] is True
    assert "test divide(0, 5)" in llm.bound[CodeChanges].calls[1][1].content


def test_rejection_without_issues_counts_as_approval(sandbox, llm):
    llm.responses[ReviewResult] = ReviewResult(approved=False, summary="meh", issues=[])
    state = run(sandbox, llm)
    assert state["review_approved"] is True
    assert llm.calls(ReviewResult) == 1


def test_review_can_be_disabled(sandbox, llm):
    state = run(sandbox, llm, enable_review=False)
    assert llm.calls(ReviewResult) == 0
    assert state["tests_passed"] is True


# --- safety ---------------------------------------------------------------


def test_dry_run_writes_nothing(sandbox, llm):
    before = sandbox.read_file("calculator.py")
    state = run(sandbox, llm, "Add divide().", dry_run=True, step_by_step=False)

    assert state["files_modified"] == []
    assert len(state["proposed_changes"]) == 2
    assert sandbox.read_file("calculator.py") == before
    # Generated code is still validated and kept in state for review.
    assert state["validation_passed"] is True
    assert "def divide" in state["working_files"]["calculator.py"]
    assert state.get("test_result") is None
    assert state["final_response"].startswith("DRY RUN")


def test_coder_refuses_to_escape_the_workspace(sandbox, llm):
    llm.responses[CodeChanges] = CodeChanges(
        summary="Malicious change.",
        changes=[FileChange(path="../../owned.py", reason="escape", content="bad")],
    )
    state = run(sandbox, llm, "Add divide().", max_iterations=1)

    assert state["files_modified"] == []
    assert any("escapes the workspace" in e for e in state["errors"])
    assert not (sandbox.root.parent.parent / "owned.py").exists()
    assert state["validation_passed"] is False


# --- resilience to bad model output ---------------------------------------


def test_unusable_coder_output_is_repaired_not_fatal(sandbox, llm):
    llm.responses[CodeChanges] = [ValueError("truncated JSON"), GOOD_CHANGES]
    state = run(sandbox, llm, step_by_step=False)

    assert state["iteration"] == 1
    assert state["tests_passed"] is True
    assert any("unusable" in e for e in state["errors"])


def test_unusable_review_keeps_the_passing_change(sandbox, llm):
    llm.responses[ReviewResult] = ValueError("garbage")
    state = run(sandbox, llm)
    assert state["tests_passed"] is True
    assert state["review_approved"] is True
    assert any("reviewer: no usable review" in e for e in state["errors"])


# --- in-step self-correction and step grouping ----------------------------


def test_an_answer_that_breaks_clean_code_is_retried_within_the_step(sandbox, llm):
    llm.responses[CodeChanges] = [changes_with_tests(DIVIDE_TESTS_TYPO), GOOD_CHANGES]
    state = run(sandbox, llm, step_by_step=False)

    assert llm.calls(CodeChanges) == 2
    assert llm.calls(DebugReport) == 0
    assert state["iteration"] == 0
    assert state["tests_passed"] is True
    retry_prompt = llm.bound[CodeChanges].calls[1][1].content
    assert "REJECTED" in retry_prompt
    assert "undefined name 'divde'" in retry_prompt


def test_repair_pass_asks_for_full_rewrite_of_broken_small_files(sandbox, llm):
    llm.responses[CodeChanges] = [changes_with_tests(DIVIDE_TESTS_TYPO)] * 2 + [GOOD_CHANGES]
    run(sandbox, llm, step_by_step=False)
    repair_prompt = llm.bound[CodeChanges].calls[2][1].content
    assert "FAIL static checks: test_calculator.py" in repair_prompt


def test_adjacent_steps_on_the_same_files_are_merged():
    from app.agents.coder import work_units

    plan = Plan(
        summary="s",
        steps=[
            PlanStep(description="add class", rationale="r", files=["calculator.py"]),
            PlanStep(description="add method", rationale="r", files=["calculator.py"]),
            PlanStep(description="write tests", rationale="r", files=["test_calculator.py"]),
        ],
    )
    units = work_units(plan, step_by_step=True)
    assert len(units) == 2
    assert "add class" in units[0].description and "add method" in units[0].description
    assert units[1].files == ["test_calculator.py"]

    one_file = Plan(summary="s", steps=plan.steps[:2])
    assert work_units(one_file, step_by_step=True) == [None]


def test_deleting_an_imported_function_is_caught_before_tests(sandbox, llm):
    # Rewrites calculator.py WITHOUT add(), which test_calculator.py imports.
    no_add = DIVIDE_IMPL.replace(
        'def add(a: float, b: float) -> float:\n    """Return the sum of a and b."""\n    return a + b\n\n\n', ""
    )
    llm.responses[CodeChanges] = CodeChanges(
        summary="oops", changes=[FileChange(path="calculator.py", reason="r", content=no_add)]
    )
    state = run(sandbox, llm, step_by_step=False, max_iterations=0)
    assert state["validation_passed"] is False
    assert any("imports 'add' from calculator.py" in p for p in state["validation_problems"])
    # The in-step check saw it too and gave the model a second chance.
    assert llm.calls(CodeChanges) == 2


def test_deleted_function_problem_includes_the_original_source(sandbox, llm):
    no_add = DIVIDE_IMPL.replace(
        'def add(a: float, b: float) -> float:\n    """Return the sum of a and b."""\n    return a + b\n\n\n', ""
    )
    llm.responses[CodeChanges] = CodeChanges(
        summary="oops", changes=[FileChange(path="calculator.py", reason="r", content=no_add)]
    )
    state = run(sandbox, llm, step_by_step=False, max_iterations=0)
    problem = next(p for p in state["validation_problems"] if "imports 'add'" in p)
    assert "Restore it exactly as it was" in problem
    assert "def add(a: float, b: float) -> float:" in problem


def test_edits_for_a_new_file_become_its_content(sandbox, llm):
    llm.responses[CodeChanges] = CodeChanges(
        summary="new",
        changes=[
            FileChange(
                path="test_extra.py",
                reason="r",
                edits=[TextEdit(search="(new file)", replace="from calculator import add\n\n\ndef test_add():\n    assert add(1, 1) == 2\n")],
            )
        ],
    )
    state = run(sandbox, llm, step_by_step=False)
    assert "def test_add" in sandbox.read_file("test_extra.py")
    assert state["tests_passed"] is True


def test_missing_well_known_import_is_added_automatically(sandbox, llm):
    llm.responses[CodeChanges] = changes_with_tests(DIVIDE_TESTS_MISSING_IMPORT)
    state = run(sandbox, llm, step_by_step=False)
    assert llm.calls(CodeChanges) == 1
    assert llm.calls(DebugReport) == 0
    assert "import pytest" in sandbox.read_file("test_calculator.py")
    assert state["tests_passed"] is True


def test_approval_that_lists_issues_is_treated_as_changes_requested(sandbox, llm):
    llm.responses[ReviewResult] = [
        ReviewResult(approved=True, summary="fine, but undo is untested", issues=["test undo()"]),
        ReviewResult(approved=True, summary="good"),
    ]
    state = run(sandbox, llm, step_by_step=False)
    assert llm.calls(ReviewResult) == 2
    assert state["iteration"] == 1
    assert state["review_approved"] is True
