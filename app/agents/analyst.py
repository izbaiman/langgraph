"""Repository Analyst node: choose and read only the files that matter.

The whole point of this node is restraint. Dumping a repository into the
context window is expensive, slow, and makes the Coder worse, not better --
the signal gets buried. So we ask the model to *name* the files it needs, we
validate those names against the real listing (models hallucinate paths), and
only then do we read them.

Two deterministic safety nets sit around the LLM's choice:

- Every existing file the Plan says it will modify is always included. A Coder
  asked to edit a file it cannot see will rewrite it from imagination.
- The model sees the repo map, not just names, so it can find the module that
  *defines* something the change depends on.
"""

from __future__ import annotations

import logging

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.common import make_reader, render_files, render_plan, unique
from app.graph.state import AgentState
from app.prompts import load_prompt
from app.schemas import RelevantFiles
from app.tools.filesystem import Workspace

logger = logging.getLogger(__name__)


def make_analyst_node(
    llm: BaseChatModel,
    workspace: Workspace,
    max_files: int = 6,
    max_context_chars: int = 40_000,
):
    structured_llm = llm.with_structured_output(RelevantFiles)
    system_prompt = load_prompt("analyst")

    def analyst_node(state: AgentState) -> dict:
        logger.info("NODE analyst")

        files = state.get("repository_files") or workspace.list_files()
        plan = state.get("plan")
        repo_map = state.get("repo_map") or "\n".join(files)

        user_content = (
            f"User request:\n{state['user_request']}\n\n"
            f"Implementation plan:\n{render_plan(plan)}\n\n"
            f"Repository map:\n{repo_map}\n\n"
            f"Select at most {max_files} files."
        )

        selection: RelevantFiles = structured_llm.invoke(
            [SystemMessage(system_prompt), HumanMessage(user_content)]
        )

        # Trust, but verify: drop anything that is not actually in the repo.
        known = set(files)
        chosen = [p for p in selection.paths if p in known]
        hallucinated = [p for p in selection.paths if p not in known]

        errors: list[str] = []
        if hallucinated:
            msg = f"analyst: ignored non-existent path(s): {', '.join(hallucinated)}"
            logger.warning(msg)
            errors.append(msg)

        # Files the plan will modify come first and are never dropped.
        planned = [f for step in (plan.steps if plan else []) for f in step.files if f in known]
        valid = unique(planned + chosen[:max_files])

        logger.info("Relevant files (%d): %s", len(valid), ", ".join(valid) or "none")
        logger.info("Analyst reasoning: %s", selection.reasoning)

        context, _ = render_files(valid, make_reader(workspace, state), max_context_chars)
        if not context:
            errors.append("analyst: selected no readable files; the Coder will work blind")

        return {
            "relevant_files": valid,
            "repository_context": context,
            "errors": errors,
        }

    return analyst_node
