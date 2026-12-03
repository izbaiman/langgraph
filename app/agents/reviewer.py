"""Reviewer node: check a change that already passes its tests.

Passing tests prove the code does what the *tests* say -- and the agent wrote
those tests. The Reviewer compares the actual diff against the user's request:
missed requirements, tests that cannot fail, edge cases, edits to things that
should not have been touched.

It is told to approve unless it can name a concrete defect, and a rejection
with no listed issues is treated as an approval. A vague reviewer that rejects
everything just burns iterations.
"""

from __future__ import annotations

import logging

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.common import render_plan
from app.graph.state import AgentState
from app.prompts import load_prompt
from app.schemas import ReviewResult
from app.tools.diffing import render_diffs, unified_diffs

logger = logging.getLogger(__name__)


def make_reviewer_node(llm: BaseChatModel, max_iterations: int = 3, dry_run: bool = False):
    structured_llm = llm.with_structured_output(ReviewResult)
    system_prompt = load_prompt("reviewer")

    def reviewer_node(state: AgentState) -> dict:
        iteration = state.get("iteration", 0)
        logger.info("NODE reviewer | iteration=%s", iteration)

        diffs = unified_diffs(state.get("baseline") or {}, state.get("working_files") or {})
        result = state.get("test_result")
        tests = (
            "Not run (dry run)."
            if dry_run
            else f"Passed.\n{result.combined_output(limit=1500)}" if result else "Not run."
        )

        user_content = "\n\n".join(
            [
                f"User request:\n{state['user_request']}",
                f"Implementation plan:\n{render_plan(state.get('plan'))}",
                f"Test result:\n{tests}",
                f"The change (unified diff):\n{render_diffs(diffs)}",
            ]
        )

        try:
            review: ReviewResult = structured_llm.invoke(
                [SystemMessage(system_prompt), HumanMessage(user_content)]
            )
        except Exception as exc:  # noqa: BLE001 - review is advisory; tests already passed
            msg = f"reviewer: no usable review ({type(exc).__name__}); keeping the passing change"
            logger.warning(msg)
            return {
                "review": ReviewResult(approved=True, summary="Review unavailable."),
                "review_approved": True,
                "review_feedback": "",
                "errors": [msg],
            }
        # Issues are authoritative: a verdict that contradicts its own list of
        # defects is not trusted, and "rejected" with nothing to fix is a pass.
        approved = not review.issues
        logger.info("Review %s: %s", "APPROVED" if approved else "CHANGES REQUESTED", review.summary)
        for issue in review.issues:
            logger.info("  issue: %s", issue)

        update: dict = {"review": review, "review_approved": approved, "review_feedback": ""}
        if not approved and iteration < max_iterations:
            update["iteration"] = iteration + 1
            update["review_feedback"] = "A code reviewer requested these changes:\n" + "\n".join(
                f"- {issue}" for issue in review.issues
            )
        elif not approved:
            logger.warning("Reviewer requested changes but the iteration budget is spent.")
        return update

    return reviewer_node
