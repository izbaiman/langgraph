"""Structured outputs exchanged between agents.

These Pydantic models are what we hand to ``llm.with_structured_output(...)``.
Using them instead of free-form text means the model's answer is validated
before it reaches the rest of the system: a Coder that forgets to say which
file it edited fails loudly here rather than silently doing nothing.

They live in their own module (rather than inside each agent) so that
``graph/state.py`` can reference them without importing the agents, which would
create a circular import.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class PlanStep(BaseModel):
    """One concrete, verifiable unit of work."""

    description: str = Field(description="What to do, concretely enough to act on.")
    rationale: str = Field(description="Why this step is needed for the request.")


class Plan(BaseModel):
    summary: str = Field(description="One sentence describing the overall change.")
    steps: list[PlanStep] = Field(description="Ordered implementation steps.")


class RelevantFiles(BaseModel):
    """The Analyst's file selection."""

    reasoning: str = Field(description="Why these files and not others.")
    paths: list[str] = Field(
        description=(
            "Repository-relative paths, copied exactly from the provided listing. "
            "Only files that already exist."
        )
    )


class FileChange(BaseModel):
    """A single file the Coder wants to write."""

    path: str = Field(description="Repository-relative path. No absolute paths, no '..'.")
    reason: str = Field(description="Why this file must change.")
    content: str = Field(description="The COMPLETE new contents of the file.")


class CodeChanges(BaseModel):
    summary: str = Field(description="One sentence describing what was implemented.")
    changes: list[FileChange] = Field(description="Every file to create or overwrite.")
