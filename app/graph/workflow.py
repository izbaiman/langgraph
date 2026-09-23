"""Graph assembly.

Phase 1 is deliberately a straight line:

    START -> planner -> analyst -> coder -> tester -> END

No branching, no loops. Get the linear path genuinely working first; conditional
routing and the debug loop arrive in Phase 2 (see graph/routing.py, which does
not exist yet).

Dependencies (the workspace, the LLM) are injected into the nodes via factory
functions rather than imported at module level. That keeps the nodes pure
functions of their state, and lets the tests build a graph against a temporary
workspace and a fake model.
"""

from __future__ import annotations

import logging

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from app.agents.analyst import make_analyst_node
from app.agents.coder import make_coder_node
from app.agents.planner import make_planner_node
from app.agents.tester import make_tester_node
from app.config import get_llm, get_settings
from app.graph.state import AgentState
from app.tools.filesystem import Workspace

logger = logging.getLogger(__name__)


def build_workflow(
    workspace: Workspace,
    llm: BaseChatModel | None = None,
    *,
    dry_run: bool = False,
    max_relevant_files: int | None = None,
    test_timeout: int | None = None,
):
    settings = get_settings()
    llm = llm or get_llm()
    max_relevant_files = max_relevant_files or settings.max_relevant_files
    test_timeout = test_timeout or settings.test_timeout_seconds

    graph = StateGraph(AgentState)

    graph.add_node("planner", make_planner_node(llm, workspace))
    graph.add_node("analyst", make_analyst_node(llm, workspace, max_files=max_relevant_files))
    graph.add_node("coder", make_coder_node(llm, workspace, dry_run=dry_run))
    graph.add_node("tester", make_tester_node(workspace, timeout=test_timeout))

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "analyst")
    graph.add_edge("analyst", "coder")
    graph.add_edge("coder", "tester")
    graph.add_edge("tester", END)

    compiled = graph.compile()
    logger.info("Workflow compiled: planner -> analyst -> coder -> tester")
    return compiled
