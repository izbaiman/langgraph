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
from app.tools.diffing import render_diffs, unified_diffs
from app.tools.filesystem import Workspace, WorkspaceError

RULE = "=" * 72


def render_report(state: AgentState, show_diff: bool = False) -> str:
    lines: list[str] = ["", RULE, "RESULT", RULE]

    if state.get("final_response"):
        lines += ["", state["final_response"]]

    plan = state.get("plan")
    if plan:
        lines += ["", f"Plan: {plan.summary}"]
        for i, step in enumerate(plan.steps, 1):
            files = f"  [{', '.join(step.files)}]" if step.files else ""
            lines.append(f"  {i}. {step.description}{files}")

    if state.get("relevant_files"):
        lines += ["", "Files in context: " + ", ".join(state["relevant_files"])]

    working = state.get("working_files") or {}
    baseline = state.get("baseline") or {}
    if working:
        written = set(state.get("files_modified") or [])
        lines += ["", f"Files changed ({len(working)}):"]
        for path in sorted(working):
            kind = "new" if baseline.get(path) is None else "modified"
            marker = "written" if path in written else "NOT written"
            lines.append(f"  - {path}  [{kind}, {marker}]")

    problems = state.get("validation_problems") or []
    if problems:
        lines += ["", "Validation problems (last attempt):"]
        lines += [f"  - {p}" for p in problems]

    result = state.get("test_result")
    if result is not None:
        verdict = "PASSED" if state.get("tests_passed") else "FAILED"
        lines += ["", f"Tests: {verdict} (exit code {result.exit_code})", ""]
        lines.append(result.combined_output(limit=4000))

    review = state.get("review")
    if review is not None:
        verdict = "approved" if state.get("review_approved") else "changes requested"
        lines += ["", f"Review: {verdict} -- {review.summary}"]
        lines += [f"  - {issue}" for issue in review.issues]

    if show_diff and working:
        lines += ["", "Diff:", render_diffs(unified_diffs(baseline, working))]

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
        help="Plan, generate and statically validate code, but do not write any file.",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=settings.max_iterations,
        help=f"Repair rounds before giving up (default: {settings.max_iterations}).",
    )
    parser.add_argument("--no-review", action="store_true", help="Skip the LLM code review.")
    parser.add_argument(
        "--single-pass",
        action="store_true",
        help="Implement the whole plan in one Coder call instead of step by step.",
    )
    parser.add_argument("--diff", action="store_true", help="Print the full diff at the end.")
    parser.add_argument("--log-level", default=settings.log_level)
    args = parser.parse_args(argv)

    setup_logging(args.log_level)

    try:
        workspace = Workspace(args.workspace)
    except WorkspaceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        app = build_workflow(
            workspace,
            dry_run=args.dry_run,
            max_iterations=args.max_iterations,
            enable_review=not args.no_review,
            step_by_step=not args.single_pass,
        )
        final_state: AgentState = app.invoke(initial_state(args.request))
    except ProviderNotReadyError as exc:
        print(f"\nerror: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130

    print(render_report(final_state, show_diff=args.diff or args.dry_run))
    if args.dry_run:
        return 0 if final_state.get("validation_passed") else 1
    return 0 if final_state.get("tests_passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
