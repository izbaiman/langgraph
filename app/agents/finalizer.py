"""Finalizer node: a plain-language summary of how the run ended. No LLM."""

from __future__ import annotations

import logging

from app.graph.state import AgentState

logger = logging.getLogger(__name__)


def make_finalizer_node(dry_run: bool = False):
    def finalizer_node(state: AgentState) -> dict:
        logger.info("NODE finalize")
        rounds = state.get("iteration", 0)
        files = sorted((state.get("working_files") or {}).keys())

        if not state.get("validation_passed"):
            outcome = "FAILED: the code did not pass static validation"
        elif dry_run:
            outcome = "DRY RUN: changes generated and validated, nothing written, tests not run"
        elif state.get("tests_passed"):
            outcome = "SUCCESS: tests pass"
            review = state.get("review")
            if review is not None and not state.get("review_approved"):
                outcome += " (reviewer still had concerns)"
        else:
            outcome = "FAILED: tests do not pass"

        lines = [
            outcome,
            f"Repair rounds used: {rounds}",
            f"Files changed: {', '.join(files) or 'none'}",
        ]
        summary = "\n".join(lines)
        logger.info(summary.replace("\n", " | "))
        return {"final_response": summary}

    return finalizer_node
