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

from app.schemas import CodeChanges, FileChange, Plan
from app.tools.terminal import CommandResult


class AgentState(TypedDict, total=False):
    # --- input -----------------------------------------------------------
    # The user's raw request. Every downstream agent re-reads this so that the
    # plan can never quietly redefine the goal.
    user_request: str

    # --- planner ---------------------------------------------------------
    # The implementation plan. Separated from the request so the Reviewer can
    # later check the plan against the request, and the result against both.
    plan: Plan | None

    # --- repository analyst ----------------------------------------------
    # Full file listing: cheap, and it lets us validate every path the model
    # later claims exists.
    repository_files: list[str]
    # Only the files we actually read, with their contents. This is the
    # Coder's context window budget -- deliberately a subset, never the repo.
    relevant_files: list[str]
    repository_context: str

    # --- coder -----------------------------------------------------------
    # What the Coder decided to write, kept even after the files are on disk so
    # the Reviewer and the final report can explain *why* each file changed.
    proposed_changes: list[FileChange]
    files_modified: list[str]
    code_summary: str

    # --- test runner -----------------------------------------------------
    # The raw evidence (exit code, stdout, stderr) and the single boolean the
    # router will branch on in Phase 2. We never infer the boolean from text.
    test_result: CommandResult | None
    tests_passed: bool

    # --- debug loop (Phase 2) --------------------------------------------
    # How many times we have been round the Coder -> Tester -> Debugger loop.
    # Bounded by settings.max_iterations so the graph cannot spin forever.
    iteration: int
    debug_analysis: str

    # --- reviewer (Phase 3) ----------------------------------------------
    review_feedback: str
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
        repository_files=[],
        relevant_files=[],
        repository_context="",
        proposed_changes=[],
        files_modified=[],
        code_summary="",
        test_result=None,
        tests_passed=False,
        iteration=0,
        debug_analysis="",
        review_feedback="",
        review_approved=False,
        errors=[],
        final_response="",
    )


# Re-exported for convenience in the agents.
__all__ = ["AgentState", "CodeChanges", "CommandResult", "Plan", "initial_state"]
