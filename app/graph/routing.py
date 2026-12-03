"""Conditional edges: where the graph goes after each checkpoint.

Every decision here is made from a boolean a deterministic node produced
(``validation_passed``, ``tests_passed``) or from the iteration counter. The
LLM never decides whether its own work passed.

    coder -> validator --ok--> tester --pass--> reviewer --approved--> finalize
               |  fail           | fail            | changes requested
               v                 v                 v
            debugger <-----------+               coder
               |
               v
             coder

Every loop goes through a node that increments ``iteration``, and every route
into a loop checks it against ``max_iterations``, so the graph always ends.
"""

from __future__ import annotations

from app.graph.state import AgentState


def make_routers(*, max_iterations: int, dry_run: bool, enable_review: bool):
    after_success = "reviewer" if enable_review else "finalize"

    def _repair_or_give_up(state: AgentState) -> str:
        return "debugger" if state.get("iteration", 0) < max_iterations else "finalize"

    def after_validator(state: AgentState) -> str:
        if not state.get("validation_passed"):
            return _repair_or_give_up(state)
        # A dry run wrote nothing, so the tests would exercise the old code.
        return after_success if dry_run else "tester"

    def after_tester(state: AgentState) -> str:
        return after_success if state.get("tests_passed") else _repair_or_give_up(state)

    def after_reviewer(state: AgentState) -> str:
        # The reviewer only sets feedback when it wants changes AND budget remains.
        return "coder" if state.get("review_feedback") else "finalize"

    return after_validator, after_tester, after_reviewer
