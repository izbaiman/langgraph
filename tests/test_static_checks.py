from __future__ import annotations

from app.tools.static_checks import check_files, check_python


def test_clean_code_passes():
    assert check_python("a.py", "import os\n\nprint(os.sep)\n") == []


def test_syntax_error_is_reported_with_line():
    problems = check_python("a.py", "def f(:\n    pass\n")
    assert len(problems) == 1
    assert problems[0].startswith("a.py:1: SyntaxError")


def test_undefined_name_is_reported():
    problems = check_python("test_a.py", "def test_x():\n    with pytest.raises(ValueError):\n        pass\n")
    assert problems == ["test_a.py:2: undefined name 'pytest'"]


def test_unused_import_is_not_a_problem():
    assert check_python("a.py", "import os\n") == []


def test_only_python_files_are_checked():
    assert check_files({"README.md": "def f(:", "ok.py": "x = 1\n"}) == []


# --- cross-file imports ---------------------------------------------------

from app.tools.static_checks import import_problems  # noqa: E402


def test_deleted_function_that_another_file_imports_is_reported():
    files = {
        "calculator.py": "def add(a, b):\n    return a + b\n",
        "test_calculator.py": "from calculator import add, divide\n",
    }
    problems = import_problems(files)
    assert problems == [
        "test_calculator.py:1: imports 'divide' from calculator.py, which does not define it "
        "(was it deleted or renamed in calculator.py?)"
    ]


def test_valid_and_external_imports_pass():
    files = {
        "pkg/__init__.py": "from .core import run\n",
        "pkg/core.py": "import os\nVALUE = 1\ndef run():\n    pass\nif True:\n    def later():\n        pass\n",
        "pkg/sub/mod.py": "from ..core import VALUE, later, os\n",
        "main.py": "from pkg import run, core\nfrom pathlib import Path\nimport json\n",
    }
    assert import_problems(files) == []


def test_star_import_modules_are_not_judged():
    files = {"a.py": "from b import *\n", "c.py": "from a import anything\n", "b.py": "X = 1\n"}
    assert import_problems(files) == []


def test_only_touched_files_are_reported_when_asked():
    files = {"m.py": "X = 1\n", "old.py": "from m import gone\n", "new.py": "from m import X\n"}
    assert import_problems(files, touched={"new.py"}) == []
    assert len(import_problems(files, touched={"m.py"})) == 1


# --- auto-import ----------------------------------------------------------

from app.tools.static_checks import add_missing_imports  # noqa: E402


def test_missing_pytest_import_is_added_after_docstring_and_future():
    src = '"""Tests."""\nfrom __future__ import annotations\n\nfrom calc import f\n\n\ndef test_f():\n    with pytest.raises(ValueError):\n        f(math.pi)\n'
    out, added = add_missing_imports(src)
    assert added == ["math", "pytest"]
    assert check_python("t.py", out) == []
    assert out.index("import math") > out.index("from __future__")
    assert out.index("import pytest") < out.index("from calc import f")


def test_auto_import_at_top_of_file_without_docstring():
    out, added = add_missing_imports("def test_x():\n    assert os.sep\n")
    assert added == ["os"]
    assert out.startswith("import os\n")
    assert check_python("t.py", out) == []


def test_unknown_names_are_not_guessed():
    src = "def f():\n    return numpy.zeros(3) + helper()\n"
    assert add_missing_imports(src) == (src, [])
