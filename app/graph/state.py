"""The single object that flows through the graph.

A LangGraph node receives the whole state and returns a *partial* dict;
LangGraph merges that into the state. Fields with an ``Annotated[..., reducer]``
are combined with the reducer instead of overwritten -- that is how ``errors``
accumulates across nodes rather than the last node clobbering the rest.

We use TypedDict (not a Pydantic model) for the state itself because partial
updates are the normal case, and Pydantic models for the LLM outputs carried
*inside* it, where validation is what we actually want.
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from app.schemas import CodeChanges, DebugReport, FileChange, Plan, ReviewResult
from app.tools.terminal import CommandResult


def merge_dicts(left: dict | None, right: dict | None) -> dict:
    """Later writes win, per key."""
    return {**(left or {}), **(right or {})}


def keep_first(left: dict | None, right: dict | None) -> dict:
    """Earlier writes win, per key. Used for the pre-change baseline: once we
    have recorded what a file looked like before the agent touched it, a later
    pass must never overwrite that with an intermediate version."""
    return {**(right or {}), **(left or {})}


class AgentState(TypedDict, total=False):
    # --- input -----------------------------------------------------------
    # The user's raw request. Every downstream agent re-reads this so that the
    # plan can never quietly redefine the goal.
    user_request: str

    # --- planner ---------------------------------------------------------
    plan: Plan | None
    # Structural outline (classes, functions, signatures) of the repository.
    repo_map: str

    # --- repository analyst ----------------------------------------------
    # Full file listing: cheap, and it lets us validate every path the model
    # later claims exists.
    repository_files: list[str]
    # The files the Coder is shown. Contents are re-read on every Coder pass
    # (never cached here), because after the first pass they have changed.
    relevant_files: list[str]
    repository_context: str

    # --- coder -----------------------------------------------------------
    proposed_changes: list[FileChange]
    files_modified: list[str]
    code_summary: str
    # Current content of every file the agent has produced, keyed by path.
    # This is the source of truth for later passes, so a dry run (nothing on
    # disk) still sees its own earlier work.
    working_files: Annotated[dict[str, str], merge_dicts]
    # What each touched file looked like before the run (None = did not exist).
    baseline: Annotated[dict[str, str | None], keep_first]
    # Edits/writes that failed in the latest Coder pass.
    edit_failures: list[str]

    # --- validator (static checks, no LLM) --------------------------------
    validation_passed: bool
    validation_problems: list[str]

    # --- test runner -----------------------------------------------------
    test_result: CommandResult | None
    tests_passed: bool

    # --- debug loop ------------------------------------------------------
    # Number of repair rounds so far. Bounded by settings.max_iterations.
    iteration: int
    debug_analysis: str
    debug_report: DebugReport | None

    # --- reviewer --------------------------------------------------------
    review: ReviewResult | None
    review_feedback: str  # non-empty only while a review-requested fix is pending
    review_approved: bool

    # --- output ----------------------------------------------------------
    # Recoverable problems. `operator.add` makes this append-only, so a later
    # node cannot hide an earlier node's failure.
    errors: Annotated[list[str], operator.add]
    final_response: str


def initial_state(user_request: str) -> AgentState:
    """A fully-populated starting state. Explicit beats relying on defaults."""
    return AgentState(
        user_request=user_request,
        plan=None,
        repo_map="",
        repository_files=[],
        relevant_files=[],
        repository_context="",
        proposed_changes=[],
        files_modified=[],
        code_summary="",
        working_files={},
        baseline={},
        edit_failures=[],
        validation_passed=False,
        validation_problems=[],
        test_result=None,
        tests_passed=False,
        iteration=0,
        debug_analysis="",
        debug_report=None,
        review=None,
        review_feedback="",
        review_approved=False,
        errors=[],
        final_response="",
    )


# Re-exported for convenience in the agents.
__all__ = ["AgentState", "CodeChanges", "CommandResult", "Plan", "initial_state"]
