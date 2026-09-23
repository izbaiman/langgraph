"""CLI entry point.

    python -m app.main "Add a divide() function to calculator.py"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.config import ProviderNotReadyError, get_settings
from app.graph.state import AgentState, initial_state
from app.graph.workflow import build_workflow
from app.logging_setup import setup_logging
from app.tools.filesystem import Workspace, WorkspaceError

RULE = "=" * 72


def render_report(state: AgentState) -> str:
    lines: list[str] = ["", RULE, "RESULT", RULE]

    plan = state.get("plan")
    if plan:
        lines += ["", f"Plan: {plan.summary}"]
        for i, step in enumerate(plan.steps, 1):
            lines.append(f"  {i}. {step.description}")

    if state.get("relevant_files"):
        lines += ["", "Files read: " + ", ".join(state["relevant_files"])]

    changes = state.get("proposed_changes") or []
    if changes:
        lines += ["", f"Changes ({len(changes)}):"]
        for change in changes:
            marker = "written" if change.path in state.get("files_modified", []) else "NOT written"
            lines.append(f"  - {change.path}  [{marker}]")
            lines.append(f"      {change.reason}")

    result = state.get("test_result")
    if result is not None:
        verdict = "PASSED" if state.get("tests_passed") else "FAILED"
        lines += ["", f"Tests: {verdict} (exit code {result.exit_code})", ""]
        lines.append(result.combined_output(limit=4000))

    errors = state.get("errors") or []
    if errors:
        lines += ["", "Warnings:"]
        lines += [f"  - {e}" for e in errors]

    lines += ["", RULE]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()

    parser = argparse.ArgumentParser(
        prog="autonomous-coding-agent",
        description="Run the coding agent against a local repository.",
    )
    parser.add_argument("request", help="What you want the agent to do, in plain English.")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=settings.workspace_dir,
        help=f"Repository the agent may modify (default: {settings.workspace_dir}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Plan and generate code, but do not write any file.",
    )
    parser.add_argument("--log-level", default=settings.log_level)
    args = parser.parse_args(argv)

    setup_logging(args.log_level)

    try:
        workspace = Workspace(args.workspace)
    except WorkspaceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        app = build_workflow(workspace, dry_run=args.dry_run)
        final_state: AgentState = app.invoke(initial_state(args.request))
    except ProviderNotReadyError as exc:
        print(f"\nerror: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130

    print(render_report(final_state))
    return 0 if final_state.get("tests_passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
