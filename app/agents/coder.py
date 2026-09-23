"""Coder node: plan + context -> files written to disk.

Design decision: the Coder returns FULL file contents, not diffs.

LLMs are unreliable at producing unified diffs that apply cleanly -- line
numbers drift, context lines get paraphrased, and a rejected hunk gives you a
half-applied change. Full-content rewrites always apply. The cost is token
usage proportional to file size, which is fine for the small files we target
now. When we outgrow that (Phase 3+), the fix is a structured search/replace
tool with exact-match anchors, not LLM-generated diffs.

Note the split: the LLM decides *what* to write; ``Workspace.write_file``
decides *whether it is allowed to*. The model never touches the filesystem.
"""

from __future__ import annotations

import logging

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.graph.state import AgentState
from app.prompts import load_prompt
from app.schemas import CodeChanges
from app.tools.filesystem import Workspace, WorkspaceError

logger = logging.getLogger(__name__)


def make_coder_node(llm: BaseChatModel, workspace: Workspace, dry_run: bool = False):
    structured_llm = llm.with_structured_output(CodeChanges)
    system_prompt = load_prompt("coder")

    def coder_node(state: AgentState) -> dict:
        iteration = state.get("iteration", 0)
        logger.info("NODE coder | iteration=%s | dry_run=%s", iteration, dry_run)

        plan = state.get("plan")
        plan_text = (
            plan.summary
            + "\n"
            + "\n".join(f"{i}. {s.description}" for i, s in enumerate(plan.steps, 1))
            if plan
            else "(no plan available)"
        )

        sections = [
            f"User request:\n{state['user_request']}",
            f"Implementation plan:\n{plan_text}",
            f"Relevant repository files:\n\n{state.get('repository_context') or '(none)'}",
        ]

        # Populated from Phase 2 onwards, when the Debugger sends us back here.
        if state.get("debug_analysis"):
            sections.append(
                "A previous attempt failed its tests. The Debugger's analysis:\n"
                f"{state['debug_analysis']}\n"
                "Fix the problem it describes. Return the full contents of every "
                "file that needs to change."
            )

        changes: CodeChanges = structured_llm.invoke(
            [SystemMessage(system_prompt), HumanMessage("\n\n".join(sections))]
        )

        logger.info("Coder: %s (%d file(s))", changes.summary, len(changes.changes))

        written: list[str] = []
        errors: list[str] = []
        for change in changes.changes:
            logger.info("  %s -- %s", change.path, change.reason)
            if dry_run:
                continue
            try:
                workspace.write_file(change.path, change.content)
                written.append(change.path)
            except WorkspaceError as exc:
                msg = f"coder: refused to write {change.path}: {exc}"
                logger.error(msg)
                errors.append(msg)

        if dry_run:
            logger.warning("Dry run: no files were written.")

        return {
            "proposed_changes": changes.changes,
            "code_summary": changes.summary,
            "files_modified": written,
            "errors": errors,
        }

    return coder_node
