"""The sandbox is the only thing standing between a hallucinated path and your
home directory, so it gets the most tests in the project."""

from __future__ import annotations

import pytest

from app.tools.filesystem import Workspace, WorkspaceError


@pytest.fixture
def ws(tmp_path):
    (tmp_path / "calculator.py").write_text("def add(a, b):\n    return a + b\n")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "util.py").write_text("X = 1\n")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "junk.pyc").write_text("junk")
    (tmp_path / ".env").write_text("SECRET=hunter2\n")
    return Workspace(tmp_path)


def test_rejects_missing_root(tmp_path):
    with pytest.raises(WorkspaceError):
        Workspace(tmp_path / "nope")


def test_lists_only_real_source_files(ws):
    assert ws.list_files() == ["calculator.py", "pkg/util.py"]


def test_read_and_write_roundtrip(ws):
    ws.write_file("pkg/new.py", "VALUE = 42\n")
    assert ws.read_file("pkg/new.py") == "VALUE = 42\n"


def test_write_creates_missing_directories(ws):
    ws.write_file("a/b/c.py", "pass\n")
    assert (ws.root / "a" / "b" / "c.py").is_file()


@pytest.mark.parametrize(
    "bad_path",
    [
        "../escape.py",
        "../../escape.py",
        "pkg/../../escape.py",
        "pkg/../../../etc/passwd",
        "",
        "   ",
    ],
)
def test_rejects_traversal(ws, bad_path):
    with pytest.raises(WorkspaceError):
        ws.write_file(bad_path, "owned")


def test_rejects_absolute_paths(ws, tmp_path):
    for bad in [str(tmp_path.parent / "escape.py"), "/etc/passwd", "C:/Windows/system.ini"]:
        with pytest.raises(WorkspaceError):
            ws.write_file(bad, "owned")


def test_rejects_backslash_traversal(ws):
    with pytest.raises(WorkspaceError):
        ws.write_file(r"..\escape.py", "owned")


def test_refuses_sensitive_filenames(ws):
    with pytest.raises(WorkspaceError):
        ws.read_file(".env")
    with pytest.raises(WorkspaceError):
        ws.write_file("id_rsa", "key")


def test_rejects_symlink_pointing_outside(ws, tmp_path):
    outside = tmp_path.parent / "outside.txt"
    outside.write_text("secret")
    link = ws.root / "link.txt"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not permitted on this machine")
    with pytest.raises(WorkspaceError):
        ws.read_file("link.txt")


def test_read_missing_file_raises(ws):
    with pytest.raises(WorkspaceError):
        ws.read_file("does_not_exist.py")


def test_exists_is_safe_for_bad_paths(ws):
    assert ws.exists("calculator.py") is True
    assert ws.exists("../escape.py") is False
