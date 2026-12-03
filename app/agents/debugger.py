"""Debugger node: turn a failure into precise instructions for the Coder.

Sending raw pytest output straight back to the Coder works for trivial bugs
and fails for everything else: the Coder pattern-matches on the last line of
the traceback and patches the symptom. A separate diagnosis step -- read the
failure *and* the current code, name the root cause, then say exactly what to
change -- is what makes the repair loop converge.

The Debugger may also ask for files the Coder has not seen (the module that
defines a fixture, a base class). Those are validated against the repository
listing like every other model-supplied path.
"""

from __future__ import annotations

import logging

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.common import make_reader, render_files, render_plan, unique
from app.graph.state import AgentState
from app.prompts import load_prompt
from app.schemas import DebugReport
from app.tools.filesystem import Workspace

logger = logging.getLogger(__name__)


def failure_evidence(state: AgentState, limit: int = 8000) -> str:
    """What went wrong, as plain text, from whichever check failed."""
    if not state.get("validation_passed", True):
        problems = state.get("validation_problems") or ["(no details)"]
        return "Static validation failed before tests could run:\n" + "\n".join(
            f"- {p}" for p in problems
        )
    result = state.get("test_result")
    if result is not None:
        return (
            f"Tests failed (pytest exit code {result.exit_code}"
            f"{', timed out' if result.timed_out else ''}):\n"
            + result.combined_output(limit=limit)
        )
    return "(no failure evidence available)"


def make_debugger_node(llm: BaseChatModel, workspace: Workspace, max_context_chars: int = 40_000):
    structured_llm = llm.with_structured_output(DebugReport)
    system_prompt = load_prompt("debugger")

    def debugger_node(state: AgentState) -> dict:
        iteration = state.get("iteration", 0) + 1
        logger.info("NODE debugger | starting repair round %s", iteration)

        read = make_reader(workspace, state)
        scope = unique(list(state.get("relevant_files") or []) + list(state.get("working_files") or {}))
        context, _ = render_files(scope, read, max_context_chars)

        user_content = "\n\n".join(
            [
                f"User request:\n{state['user_request']}",
                f"Implementation plan:\n{render_plan(state.get('plan'))}",
                f"What the Coder last did:\n{state.get('code_summary') or '(unknown)'}",
                f"Failure:\n{failure_evidence(state)}",
                f"Current contents of the relevant files:\n\n{context or '(none)'}",
            ]
        )

        errors: list[str] = []
        try:
            report: DebugReport = structured_llm.invoke(
                [SystemMessage(system_prompt), HumanMessage(user_content)]
            )
        except Exception as exc:  # noqa: BLE001 - fall back to the raw evidence
            msg = f"debugger: no usable diagnosis ({type(exc).__name__}); passing raw failure on"
            logger.warning(msg)
            errors.append(msg)
            report = DebugReport(
                root_cause="See the failure output.",
                fix_instructions="Read the failure output above and fix its first error.",
            )
        logger.info("Root cause: %s", report.root_cause)
        logger.info("Fix: %s", report.fix_instructions)

        known = set(state.get("repository_files") or []) | set(state.get("working_files") or {})
        extra = [p for p in report.files_to_read if p in known]
        errors += [
            f"debugger: ignored non-existent path {p}" for p in report.files_to_read if p not in known
        ]

        return {
            "iteration": iteration,
            "debug_report": report,
            "debug_analysis": (
                f"Failure:\n{failure_evidence(state, limit=3000)}\n\n"
                f"Root cause: {report.root_cause}\n\nHow to fix it: {report.fix_instructions}"
            ),
            "review_feedback": "",
            "relevant_files": unique(list(state.get("relevant_files") or []) + extra),
            "errors": errors,
        }

    return debugger_node
