"""Repository Analyst node: choose and read only the files that matter.

The whole point of this node is restraint. Dumping a repository into the
context window is expensive, slow, and makes the Coder worse, not better --
the signal gets buried. So we ask the model to *name* the files it needs, we
validate those names against the real listing (models hallucinate paths), and
only then do we read them.
"""

from __future__ import annotations

import logging

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.graph.state import AgentState
from app.prompts import load_prompt
from app.schemas import RelevantFiles
from app.tools.filesystem import Workspace, WorkspaceError

logger = logging.getLogger(__name__)


def _format_context(workspace: Workspace, paths: list[str]) -> tuple[str, list[str]]:
    """Read each file and render it as a fenced block. Returns (context, errors)."""
    blocks: list[str] = []
    errors: list[str] = []
    for path in paths:
        try:
            content = workspace.read_file(path)
        except WorkspaceError as exc:
            errors.append(f"analyst: could not read {path}: {exc}")
            logger.warning("Skipping unreadable file %s: %s", path, exc)
            continue
        suffix = path.rsplit(".", 1)[-1] if "." in path else ""
        blocks.append(f"### {path}\n```{suffix}\n{content}\n```")
    return "\n\n".join(blocks), errors


def make_analyst_node(llm: BaseChatModel, workspace: Workspace, max_files: int = 6):
    structured_llm = llm.with_structured_output(RelevantFiles)
    system_prompt = load_prompt("analyst")

    def analyst_node(state: AgentState) -> dict:
        logger.info("NODE analyst | iteration=%s", state.get("iteration", 0))

        files = state.get("repository_files") or workspace.list_files()
        plan = state.get("plan")
        plan_text = (
            plan.summary + "\n" + "\n".join(f"- {s.description}" for s in plan.steps)
            if plan
            else "(no plan available)"
        )

        user_content = (
            f"User request:\n{state['user_request']}\n\n"
            f"Implementation plan:\n{plan_text}\n\n"
            f"Repository files:\n" + "\n".join(f"- {f}" for f in files) + "\n\n"
            f"Select at most {max_files} files."
        )

        selection: RelevantFiles = structured_llm.invoke(
            [SystemMessage(system_prompt), HumanMessage(user_content)]
        )

        # Trust, but verify: drop anything that is not actually in the repo.
        known = set(files)
        valid = [p for p in selection.paths if p in known]
        hallucinated = [p for p in selection.paths if p not in known]

        errors: list[str] = []
        if hallucinated:
            msg = f"analyst: ignored non-existent path(s): {', '.join(hallucinated)}"
            logger.warning(msg)
            errors.append(msg)

        valid = valid[:max_files]
        logger.info("Relevant files (%d): %s", len(valid), ", ".join(valid) or "none")
        logger.info("Analyst reasoning: %s", selection.reasoning)

        context, read_errors = _format_context(workspace, valid)
        errors.extend(read_errors)

        if not context:
            errors.append("analyst: selected no readable files; the Coder will work blind")

        return {
            "relevant_files": valid,
            "repository_context": context,
            "errors": errors,
        }

    return analyst_node
