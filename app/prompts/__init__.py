"""Prompt loading.

Prompts are plain .txt files so they can be edited without touching Python, and
they are *static system prompts only*: no placeholders, no str.format(). All
dynamic context is assembled in Python and sent as a HumanMessage. That keeps
a literal '{' in an example snippet from blowing up string formatting.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parent


@lru_cache(maxsize=None)
def load_prompt(name: str) -> str:
    path = PROMPT_DIR / f"{name}.txt"
    if not path.is_file():
        raise FileNotFoundError(f"No prompt file named {path.name} in {PROMPT_DIR}")
    return path.read_text(encoding="utf-8").strip()
