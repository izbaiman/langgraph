"""Graph assembly.

    START -> planner -> analyst -> coder -> validator -> tester -> reviewer -> finalize -> END
                                     ^         |            |          |
                                     |         +--fail--+   |fail      | changes requested
                                     |                  v   v          |
                                     +---------------- debugger        |
                                     +---------------------------------+

See ``graph/routing.py`` for the exact rules. Loops are bounded by
``max_iterations``.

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
from app.agents.debugger import make_debugger_node
from app.agents.finalizer import make_finalizer_node
from app.agents.planner import make_planner_node
from app.agents.reviewer import make_reviewer_node
from app.agents.tester import make_tester_node
from app.agents.validator import make_validator_node
from app.config import get_llm, get_settings
from app.graph.routing import make_routers
from app.graph.state import AgentState
from app.tools.filesystem import Workspace

logger = logging.getLogger(__name__)

NODE_SEQUENCE = [
    "planner",
    "analyst",
    "coder",
    "validator",
    "tester",
    "reviewer",
    "debugger",
    "finalize",
]


def build_workflow(
    workspace: Workspace,
    llm: BaseChatModel | None = None,
    *,
    dry_run: bool = False,
    max_relevant_files: int | None = None,
    test_timeout: int | None = None,
    max_iterations: int | None = None,
    enable_review: bool | None = None,
    step_by_step: bool | None = None,
    checkpointer=None,
):
    settings = get_settings()
    llm = llm or get_llm()
    max_relevant_files = max_relevant_files or settings.max_relevant_files
    test_timeout = test_timeout or settings.test_timeout_seconds
    max_iterations = settings.max_iterations if max_iterations is None else max_iterations
    enable_review = settings.enable_review if enable_review is None else enable_review
    step_by_step = settings.coder_step_by_step if step_by_step is None else step_by_step
    ctx = settings.max_context_chars

    graph = StateGraph(AgentState)

    graph.add_node("planner", make_planner_node(llm, workspace, settings.repo_map_chars))
    graph.add_node(
        "analyst",
        make_analyst_node(llm, workspace, max_files=max_relevant_files, max_context_chars=ctx),
    )
    graph.add_node(
        "coder",
        make_coder_node(
            llm, workspace, dry_run=dry_run, step_by_step=step_by_step, max_context_chars=ctx
        ),
    )
    graph.add_node("validator", make_validator_node(workspace))
    graph.add_node("tester", make_tester_node(workspace, timeout=test_timeout))
    graph.add_node("debugger", make_debugger_node(llm, workspace, max_context_chars=ctx))
    if enable_review:
        graph.add_node(
            "reviewer", make_reviewer_node(llm, max_iterations=max_iterations, dry_run=dry_run)
        )
    graph.add_node("finalize", make_finalizer_node(dry_run=dry_run))

    after_validator, after_tester, after_reviewer = make_routers(
        max_iterations=max_iterations, dry_run=dry_run, enable_review=enable_review
    )
    success = ["reviewer"] if enable_review else []

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "analyst")
    graph.add_edge("analyst", "coder")
    graph.add_edge("coder", "validator")
    graph.add_conditional_edges(
        "validator", after_validator, ["tester", "debugger", "finalize", *success]
    )
    graph.add_conditional_edges("tester", after_tester, ["debugger", "finalize", *success])
    graph.add_edge("debugger", "coder")
    if enable_review:
        graph.add_conditional_edges("reviewer", after_reviewer, ["coder", "finalize"])
    graph.add_edge("finalize", END)

    # Each repair round is up to five node runs; leave generous headroom over
    # LangGraph's default recursion limit of 25.
    compiled = graph.compile(checkpointer=checkpointer).with_config(
        {"recursion_limit": 20 + 8 * (max_iterations + 1)}
    )
    logger.info(
        "Workflow compiled: max_iterations=%s review=%s step_by_step=%s dry_run=%s",
        max_iterations, enable_review, step_by_step, dry_run,
    )
    return compiled
