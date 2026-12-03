"""Coder node: plan + context -> file changes.

Three design decisions make this work on changes bigger than a toy:

1. **Two edit modes.** New and small files are written in full. Existing
   files are changed with search/replace edits (``tools/editing.py``) so the
   model never has to reproduce hundreds of untouched lines -- which is where
   full rewrites fail: truncation, and "tidying" code nobody asked to change.

2. **Step by step.** A multi-step plan is implemented one step per LLM call,
   each call seeing the files *as left by the previous step*. One focused
   generation per step is far more reliable than one enormous generation for
   the whole plan, especially on a local model.

3. **Fresh context every pass.** File contents are re-read for every call --
   from the agent's own working copy (``working_files``) first, then disk --
   never from a cached string. On a repair pass the files have changed, and a
   Coder editing a stale copy produces edits that no longer match.

As before, the LLM decides *what* to write; ``Workspace`` decides *whether it is
allowed to*. The model never touches the filesystem.
"""

from __future__ import annotations

import logging
import re

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.common import make_reader, render_files, render_plan, unique
from app.graph.state import AgentState
from app.prompts import load_prompt
from app.schemas import CodeChanges, FileChange, Plan, PlanStep
from app.tools.editing import EditError, apply_edits
from app.tools.filesystem import Workspace, WorkspaceError
from app.tools.static_checks import add_missing_imports, check_python, import_problems

logger = logging.getLogger(__name__)


def materialize(change: FileChange, original: str | None) -> str:
    """The new content of a file after applying ``change``. Raises EditError."""
    if change.edits:
        if original is None:
            # Small models often send "edits" for a brand-new file. There is
            # nothing to search, so the replacements ARE the file.
            if change.content.strip():
                return change.content
            body = "\n\n".join(e.replace.strip("\n") for e in change.edits if e.replace.strip())
            if not body:
                raise EditError("edits for a new file contained no text")
            return body + "\n"
        return apply_edits(original, change.edits)
    if not change.content.strip():
        raise EditError("no content and no edits were provided")
    return change.content


def work_units(plan: Plan | None, *, step_by_step: bool) -> list[PlanStep | None]:
    """How to split the Coder's work into LLM calls.

    ``[None]`` means one call for the whole plan. Otherwise adjacent steps
    that touch the same files are merged: small models love to plan "one step
    per method", and eight calls that each rewrite the same file are slower
    and riskier than one call that writes the class.
    """
    if not step_by_step or not plan or len(plan.steps) <= 1:
        return [None]
    units: list[PlanStep] = []
    for step in plan.steps:
        previous = units[-1] if units else None
        if previous is not None and step.files and set(step.files) == set(previous.files):
            units[-1] = PlanStep(
                description=previous.description + "\n" + step.description,
                rationale=previous.rationale,
                files=previous.files,
            )
        else:
            units.append(step)
    return units if len(units) > 1 else [None]


def _problem_free(path: str, content: str | None) -> bool:
    return content is not None and not check_python(path, content)


def newly_broken(
    paths: list[str], originals: dict[str, str | None], staged: dict[str, str]
) -> list[str]:
    """Static problems in files that were clean (or new) before this answer."""
    problems: list[str] = []
    for path in paths:
        if not path.endswith(".py"):
            continue
        before = originals.get(path)
        if before is not None and not _problem_free(path, before):
            continue  # already broken; the repair loop owns it
        problems.extend(check_python(path, staged[path]))
    return problems


def rewrite_hint(state: AgentState, read, max_lines: int = 400) -> str:
    """On a repair pass, ask for full rewrites of small files that fail checks.

    Search/replace on a file that does not even parse is where small models
    go round in circles; rewriting a 100-line file in full is easy for them.
    """
    def culprit(problem: str) -> str:
        # For a broken cross-file import the file to fix is the module that
        # lost the name, not the (correct) file importing it.
        match = re.search(r" from (\S+\.py), which does not define it", problem)
        return match.group(1) if match else problem.split(":", 1)[0]

    paths = unique(
        culprit(p)
        for p in state.get("validation_problems") or []
        if not p.startswith("coder:") and ":" in p
    )
    small = [p for p in paths if (c := read(p)) is not None and len(c.splitlines()) <= max_lines]
    if not small:
        return ""
    return (
        "\n\nThese files currently FAIL static checks: "
        + ", ".join(small)
        + ". Return each of them in full using `content` (the complete corrected "
        "file), not `edits`."
    )


def make_coder_node(
    llm: BaseChatModel,
    workspace: Workspace,
    dry_run: bool = False,
    *,
    step_by_step: bool = True,
    max_context_chars: int = 40_000,
):
    structured_llm = llm.with_structured_output(CodeChanges)
    system_prompt = load_prompt("coder")

    def coder_node(state: AgentState) -> dict:
        iteration = state.get("iteration", 0)
        logger.info("NODE coder | iteration=%s | dry_run=%s", iteration, dry_run)

        plan = state.get("plan")
        feedback = state.get("debug_analysis") or state.get("review_feedback") or ""
        known_baseline = set((state.get("baseline") or {}).keys())

        # Local working copy for this pass. Starts from everything produced so
        # far so successive steps (and dry runs) build on each other.
        overlay: dict[str, str] = dict(state.get("working_files") or {})
        read_disk = make_reader(workspace, state)

        def read(path: str) -> str | None:
            return overlay[path] if path in overlay else read_disk(path)

        scope = unique(list(state.get("relevant_files") or []) + list(overlay))

        units = work_units(plan, step_by_step=step_by_step and not feedback)
        repair_hint = rewrite_hint(state, read) if feedback else ""

        all_changes: list[FileChange] = []
        summaries: list[str] = []
        touched: list[str] = []
        new_baseline: dict[str, str | None] = {}
        failures: list[str] = []
        errors: list[str] = []

        for index, step in enumerate(units, start=1):
            label = f"step {index}/{len(units)}" if step is not None else "pass"
            retry_note = ""
            # Up to two attempts per unit: if an answer breaks a file that was
            # clean, it is discarded and the model is told exactly what broke.
            # Catching a bad edit here stops it cascading through later steps.
            for attempt in (1, 2):
                step_files = [f for f in (step.files if step else []) if read(f) is not None]
                context, _ = render_files(scope + step_files, read, max_context_chars)

                sections = [
                    f"User request:\n{state['user_request']}",
                    f"Full implementation plan:\n{render_plan(plan)}",
                ]
                if step is not None:
                    sections.append(
                        f"Implement ONLY step {index} of {len(units)} now:\n{step.description}\n"
                        + (f"Files: {', '.join(step.files)}\n" if step.files else "")
                        + "Earlier steps are already applied in the files below. Do not "
                        "implement later steps yet."
                    )
                sections.append(f"Current contents of the relevant files:\n\n{context or '(none)'}")
                if feedback:
                    sections.append(
                        "The previous attempt was NOT accepted. Fix the problem described here; "
                        "the files above already contain the previous attempt:\n" + feedback
                        + repair_hint
                    )
                if retry_note:
                    sections.append(retry_note)

                logger.info("Coder %s: calling model (attempt %d)", label, attempt)
                try:
                    changes: CodeChanges = structured_llm.invoke(
                        [SystemMessage(system_prompt), HumanMessage("\n\n".join(sections))]
                    )
                except Exception as exc:  # noqa: BLE001 - any bad output becomes repairable
                    # Typically output cut off at the token cap, or JSON that does
                    # not fit the schema. Record it and let the repair loop retry
                    # rather than crashing the whole run.
                    msg = (
                        f"coder: the model's output for {label} was unusable "
                        f"({type(exc).__name__}: {str(exc)[:300]}). Keep the response "
                        "shorter: prefer search/replace edits and fewer files per change."
                    )
                    logger.error(msg)
                    errors.append(msg)
                    failures.append(msg)
                    break
                logger.info("Coder %s: %s (%d file(s))", label, changes.summary, len(changes.changes))

                # Stage the answer on a copy; commit only if it does not break anything.
                staged = dict(overlay)
                staged_paths: list[str] = []
                staged_originals: dict[str, str | None] = {}
                step_failures: list[str] = []
                for change in changes.changes:
                    try:
                        path = workspace.normalize(change.path)
                    except WorkspaceError as exc:
                        step_failures.append(f"coder: refused to write {change.path}: {exc}")
                        continue
                    original = staged[path] if path in staged else read_disk(path)
                    try:
                        new_content = materialize(change, original)
                    except EditError as exc:
                        step_failures.append(f"coder: could not change {path}: {exc}")
                        continue
                    if path.endswith(".py"):
                        new_content, added = add_missing_imports(new_content)
                        if added:
                            logger.info("  %s: auto-added import(s): %s", path, ", ".join(added))
                    mode = f"{len(change.edits)} edit(s)" if change.edits else "full content"
                    logger.info("  %s -- %s [%s]", path, change.reason, mode)
                    staged_originals.setdefault(path, original)
                    staged[path] = new_content
                    staged_paths = unique(staged_paths + [path])

                broken = newly_broken(staged_paths, staged_originals, staged)
                if staged_paths:
                    from app.agents.validator import python_view

                    touched_set = set(staged_paths)
                    before_imports = set(
                        import_problems(python_view(workspace, overlay), touched=touched_set)
                    )
                    broken += [
                        p
                        for p in import_problems(python_view(workspace, staged), touched=touched_set)
                        if p not in before_imports
                    ]
                if broken and attempt == 1:
                    logger.warning("Coder %s broke the code; retrying once: %s", label, broken)
                    retry_note = (
                        "Your previous answer for this step was REJECTED because it broke "
                        "code that was correct before:\n" + "\n".join(f"- {b}" for b in broken)
                        + "\nThe files above are unchanged from before that answer. Try again. "
                        "Make sure each `replace` keeps every surrounding `def`/`class` line "
                        "intact, or return the whole file with `content`."
                    )
                    continue

                for msg in step_failures:
                    logger.error(msg)
                errors.extend(step_failures)
                failures.extend(step_failures)
                summaries.append(changes.summary)
                for path in staged_paths:
                    if path not in known_baseline and path not in new_baseline:
                        # What the file looked like before the agent first touched it.
                        new_baseline[path] = staged_originals[path]
                overlay = staged
                touched = unique(touched + staged_paths)
                scope = unique(scope + staged_paths)
                all_changes.extend(changes.changes)
                break

        written: list[str] = []
        if dry_run:
            logger.warning("Dry run: no files were written.")
        else:
            for path in touched:
                try:
                    workspace.write_file(path, overlay[path])
                    written.append(path)
                except WorkspaceError as exc:
                    msg = f"coder: refused to write {path}: {exc}"
                    logger.error(msg)
                    errors.append(msg)
                    failures.append(msg)

        return {
            "proposed_changes": all_changes,
            "code_summary": " ".join(summaries),
            "files_modified": unique(list(state.get("files_modified") or []) + written),
            "working_files": {p: overlay[p] for p in touched},
            "baseline": new_baseline,
            "relevant_files": scope,
            "edit_failures": failures,
            # Feedback has been acted on; clear it so it is not re-applied.
            "debug_analysis": "",
            "review_feedback": "",
            "errors": errors,
        }

    return coder_node
