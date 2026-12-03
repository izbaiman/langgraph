from __future__ import annotations

from app.tools.filesystem import Workspace
from app.tools.repomap import build_repo_map, outline_python


def test_outline_lists_classes_methods_and_functions():
    source = (
        "MAX = 3\n\n"
        "class Repo(Base):\n"
        "    def save(self, item: Item) -> None:\n        pass\n\n"
        "async def fetch(url: str, *, timeout: float = 1.0) -> bytes:\n    return b''\n"
    )
    lines = outline_python(source)
    assert "MAX = ..." in lines
    assert any(l.startswith("class Repo(Base)") for l in lines)
    assert "    def save(self, item: Item) -> None" in lines
    assert any("async def fetch(url: str, *, timeout: float=1.0) -> bytes" in l for l in lines)


def test_repo_map_survives_broken_files_and_respects_budget(tmp_path):
    (tmp_path / "good.py").write_text("def ok():\n    pass\n")
    (tmp_path / "bad.py").write_text("def broken(:\n")
    (tmp_path / "notes.txt").write_text("hello\n")
    ws = Workspace(tmp_path)

    full = build_repo_map(ws, ws.list_files())
    assert "def ok()" in full
    assert "does not parse" in full
    assert "notes.txt" in full

    tiny = build_repo_map(ws, ws.list_files(), max_chars=30)
    assert "more file(s) not outlined" in tiny
