"""Planner node: request -> concrete implementation plan.

Reads nothing but a structural map of the repository, and writes nothing.
Keeping planning free of side effects means a bad plan costs a few tokens, not
a corrupted repository.

The planner sees a *repo map* (every class/function signature, from ``ast``)
rather than a bare file listing. For a non-trivial repository that is the
difference between "add it to some file" and "add a method to
``OrderService`` in services/orders.py next to ``cancel()``".
"""

from __future__ import annotations

import logging

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.graph.state import AgentState
from app.prompts import load_prompt
from app.schemas import Plan
from app.tools.filesystem import Workspace
from app.tools.repomap import build_repo_map

logger = logging.getLogger(__name__)


def make_planner_node(llm: BaseChatModel, workspace: Workspace, repo_map_chars: int = 12_000):
    structured_llm = llm.with_structured_output(Plan)
    system_prompt = load_prompt("planner")

    def planner_node(state: AgentState) -> dict:
        logger.info("NODE planner")

        files = workspace.list_files()
        repo_map = build_repo_map(workspace, files, max_chars=repo_map_chars)
        user_content = (
            f"User request:\n{state['user_request']}\n\n"
            f"Repository map (every file, with class and function signatures):\n{repo_map}"
        )

        plan: Plan = structured_llm.invoke(
            [SystemMessage(system_prompt), HumanMessage(user_content)]
        )

        logger.info("Plan: %s", plan.summary)
        for i, step in enumerate(plan.steps, start=1):
            logger.info("  step %d: %s %s", i, step.description, step.files or "")

        return {"plan": plan, "repository_files": files, "repo_map": repo_map}

    return planner_node
