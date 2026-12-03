"""Guards on the structured-output schemas.

Under a local model, the JSON schema IS the sampling grammar. An unbounded
array lets a small model emit list items forever. These tests fail loudly if
someone removes a bound.
"""

from __future__ import annotations

import pytest

from app.schemas import (
    CodeChanges,
    DebugReport,
    FileChange,
    Plan,
    PlanStep,
    RelevantFiles,
    ReviewResult,
)


@pytest.mark.parametrize(
    ("model", "field"),
    [
        (Plan, "steps"),
        (PlanStep, "files"),
        (RelevantFiles, "paths"),
        (CodeChanges, "changes"),
        (FileChange, "edits"),
        (DebugReport, "files_to_read"),
        (ReviewResult, "issues"),
    ],
)
def test_list_fields_are_bounded(model, field):
    schema = model.model_json_schema()["properties"][field]
    assert "maxItems" in schema, f"{model.__name__}.{field} must cap maxItems"
    assert schema["maxItems"] <= 12


def test_plan_rejects_runaway_list():
    from app.schemas import PlanStep

    steps = [PlanStep(description="x", rationale="y")] * 20
    with pytest.raises(ValueError):
        Plan(summary="too many", steps=steps)


def test_plan_rejects_empty_list():
    with pytest.raises(ValueError):
        Plan(summary="nothing to do", steps=[])


# --- code-fence stripping ------------------------------------------------

FENCED = '```python\ndef f():\n    return 1\n```'
FENCED_SHORT_TAG = '```py\nX = 1\n```'
FENCED_NO_TAG = '```\nX = 1\n```'
PLAIN = 'def f():\n    return 1\n'


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (FENCED, 'def f():\n    return 1\n'),
        (FENCED_SHORT_TAG, 'X = 1\n'),
        (FENCED_NO_TAG, 'X = 1\n'),
        ('  \n```python\nX = 1\n```  \n', 'X = 1\n'),
        (PLAIN, PLAIN),
    ],
)
def test_file_change_strips_wrapping_fence(raw, expected):
    from app.schemas import FileChange

    change = FileChange(path="a.py", reason="r", content=raw)
    assert change.content == expected
    assert not change.content.startswith("```")


def test_content_containing_a_fence_is_preserved():
    """A README that merely *contains* a fence must not be mangled."""
    from app.schemas import FileChange

    body = '# Title\n\nRun it:\n\n```bash\nls\n```\n\nDone.\n'
    assert FileChange(path="README.md", reason="r", content=body).content == body


def test_path_backticks_are_stripped():
    from app.schemas import FileChange

    assert FileChange(path="`calculator.py`", reason="r", content="x\n").path == "calculator.py"
