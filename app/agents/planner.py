"""Planner node: request -> concrete implementation plan.

Reads nothing from disk except the file listing, and writes nothing. Keeping
planning free of side effects means a bad plan costs a few tokens, not a
corrupted repository.
"""

from __future__ import annotations

import logging

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.graph.state import AgentState
from app.prompts import load_prompt
from app.schemas import Plan
from app.tools.filesystem import Workspace

logger = logging.getLogger(__name__)


def make_planner_node(llm: BaseChatModel, workspace: Workspace):
    structured_llm = llm.with_structured_output(Plan)
    system_prompt = load_prompt("planner")

    def planner_node(state: AgentState) -> dict:
        logger.info("NODE planner | iteration=%s", state.get("iteration", 0))

        files = workspace.list_files()
        user_content = (
            f"User request:\n{state['user_request']}\n\n"
            f"Repository files:\n" + "\n".join(f"- {f}" for f in files)
        )

        plan: Plan = structured_llm.invoke(
            [SystemMessage(system_prompt), HumanMessage(user_content)]
        )

        logger.info("Plan: %s", plan.summary)
        for i, step in enumerate(plan.steps, start=1):
            logger.info("  step %d: %s", i, step.description)

        return {"plan": plan, "repository_files": files}

    return planner_node
