"""Test Runner node: run pytest and record what actually happened.

There is no LLM here on purpose. Whether the tests passed is a fact, decided by
pytest's exit code -- not something to ask a model about. The model's job is to
react to this result, never to produce it.
"""

from __future__ import annotations

import logging

from app.graph.state import AgentState
from app.tools.filesystem import Workspace
from app.tools.terminal import run_tests

logger = logging.getLogger(__name__)

# pytest exit codes we want to name in the logs.
PYTEST_EXIT_MEANINGS = {
    0: "all tests passed",
    1: "tests failed",
    2: "execution interrupted",
    3: "internal error",
    4: "usage error",
    5: "no tests collected",
}


def make_tester_node(workspace: Workspace, timeout: int = 120):
    def tester_node(state: AgentState) -> dict:
        iteration = state.get("iteration", 0)
        logger.info("NODE tester | iteration=%s", iteration)

        result = run_tests(cwd=workspace.root, timeout=timeout)

        # Exit code 0 and nothing else. "No tests collected" (5) is not a pass.
        passed = result.succeeded
        meaning = PYTEST_EXIT_MEANINGS.get(result.exit_code, "unknown exit code")
        logger.info(
            "Tests %s (exit=%s: %s)",
            "PASSED" if passed else "FAILED",
            result.exit_code,
            "timed out" if result.timed_out else meaning,
        )
        if not passed:
            logger.debug("Test output:\n%s", result.combined_output(limit=4000))

        return {"test_result": result, "tests_passed": passed}

    return tester_node
