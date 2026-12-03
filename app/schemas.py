"""Structured outputs exchanged between agents.

These Pydantic models are what we hand to ``llm.with_structured_output(...)``.
Using them instead of free-form text means the model's answer is validated
before it reaches the rest of the system: a Coder that forgets to say which
file it edited fails loudly here rather than silently doing nothing.

They live in their own module (rather than inside each agent) so that
``graph/state.py`` can reference them without importing the agents, which would
create a circular import.

Every list here has an explicit ``max_length``. That is not cosmetic. With a
local model under constrained decoding, the JSON schema becomes the sampling
grammar, and an *unbounded* array is an invitation to degenerate: a small model
will happily emit list items forever because the grammar always permits one
more. Bounding the array makes the grammar itself close the list. (We watched
llama3.2 loop "License, Disclaimer, Copyright..." for six minutes before this
was added.)
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field, field_validator

# Matches content that is ENTIRELY wrapped in one markdown code fence:
#     ```python
#     ...the actual file...
#     ```
# Anchored at both ends so a file that merely *contains* a fence (a README,
# say) is left alone.
_WRAPPING_FENCE = re.compile(
    r"\A\s*```[A-Za-z0-9_.+-]*[ \t]*\r?\n(?P<body>.*?)\r?\n?[ \t]*```\s*\Z",
    re.DOTALL,
)


def strip_wrapping_fence(text: str) -> str:
    """Remove a markdown code fence wrapped around an entire file.

    Models trained on chat transcripts reach for ```` ```python ```` reflexively,
    even when the JSON schema says "the complete contents of the file". Telling
    them not to in the prompt helps but is not reliable -- a local 7B model did
    exactly this on its first run here, producing a file whose line 1 was
    ```` ```py ````. Since only an LLM ever fills this field, normalising it at
    the schema boundary is cheap and catches every caller.
    """
    match = _WRAPPING_FENCE.match(text)
    return match.group("body") if match else text


def _clean_path(value: str) -> str:
    # Models sometimes hand back `calculator.py` with backticks attached.
    return value.strip().strip("`").strip()


# --------------------------------------------------------------------------
# planner
# --------------------------------------------------------------------------


class PlanStep(BaseModel):
    """One concrete, verifiable unit of work."""

    description: str = Field(description="What to do, concretely enough to act on.")
    rationale: str = Field(description="Why this step is needed for the request.")
    files: list[str] = Field(
        default_factory=list,
        max_length=6,
        description="Repository-relative paths this step creates or modifies.",
    )

    @field_validator("files")
    @classmethod
    def _clean_files(cls, value: list[str]) -> list[str]:
        return [_clean_path(v) for v in value if v and v.strip()]


class Plan(BaseModel):
    summary: str = Field(description="One sentence describing the overall change.")
    steps: list[PlanStep] = Field(
        min_length=1,
        max_length=8,
        description="Ordered implementation steps. Each step should be implementable on its own.",
    )


# --------------------------------------------------------------------------
# analyst
# --------------------------------------------------------------------------


class RelevantFiles(BaseModel):
    """The Analyst's file selection."""

    reasoning: str = Field(description="Why these files and not others.")
    paths: list[str] = Field(
        min_length=1,
        max_length=12,
        description=(
            "Repository-relative paths, copied exactly from the provided listing. "
            "Only files that already exist."
        ),
    )


# --------------------------------------------------------------------------
# coder
# --------------------------------------------------------------------------


class TextEdit(BaseModel):
    """Replace one exact, unique block of an existing file."""

    search: str = Field(
        description=(
            "Lines copied EXACTLY from the current file, including indentation. "
            "Must match exactly one place. Include enough lines to be unique."
        )
    )
    replace: str = Field(description="The text that replaces the search block.")


class FileChange(BaseModel):
    """A single file the Coder wants to create or change.

    Two modes: ``edits`` (search/replace on an existing file -- preferred for
    anything but small files) or ``content`` (the complete new file). If
    ``edits`` is non-empty it wins and ``content`` is ignored.
    """

    path: str = Field(description="Repository-relative path. No absolute paths, no '..'.")
    reason: str = Field(description="Why this file must change.")
    content: str = Field(
        default="",
        description=(
            "The COMPLETE new contents of the file, as raw text, for new files or "
            "full rewrites. Leave empty when using edits. Do NOT wrap in code fences."
        ),
    )
    edits: list[TextEdit] = Field(
        default_factory=list,
        max_length=12,
        description="Search/replace edits for an existing file. Leave empty when giving content.",
    )

    @field_validator("path")
    @classmethod
    def _clean_path(cls, value: str) -> str:
        return _clean_path(value)

    @field_validator("content")
    @classmethod
    def _unfence_content(cls, value: str) -> str:
        cleaned = strip_wrapping_fence(value)
        # A source file should end with exactly one newline.
        return cleaned.rstrip() + "\n" if cleaned.strip() else cleaned


class CodeChanges(BaseModel):
    summary: str = Field(description="One sentence describing what was implemented.")
    changes: list[FileChange] = Field(
        min_length=1,
        max_length=10,
        description="Every file to create or modify.",
    )


# --------------------------------------------------------------------------
# debugger
# --------------------------------------------------------------------------


class DebugReport(BaseModel):
    """The Debugger's diagnosis of a failed attempt."""

    root_cause: str = Field(description="The specific reason the attempt failed, citing file and line.")
    fix_instructions: str = Field(
        description="Concrete instructions for the Coder: which file, what to change, and how."
    )
    files_to_read: list[str] = Field(
        default_factory=list,
        max_length=6,
        description="Extra existing repository files the Coder must see to fix this. Usually empty.",
    )


# --------------------------------------------------------------------------
# reviewer
# --------------------------------------------------------------------------


class ReviewResult(BaseModel):
    """The Reviewer's verdict on a change that already passes its tests.

    Field order matters: the JSON is generated top to bottom, so the model
    writes its analysis and issues BEFORE committing to a verdict. With the
    verdict first, small models answer "approved" and then describe defects
    in the summary anyway. ``issues`` is what the graph acts on.
    """

    summary: str = Field(description="One or two sentences on the quality of the change.")
    issues: list[str] = Field(
        default_factory=list,
        max_length=8,
        description=(
            "Concrete, actionable defects: missing requirements, untested requested "
            "behaviour, bugs. Empty if there are none."
        ),
    )
    approved: bool = Field(description="True only if issues is empty.")
