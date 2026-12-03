"""Search/replace editing: exact matches, tolerated drift, and refusals."""

from __future__ import annotations

import pytest

from app.schemas import TextEdit
from app.tools.editing import EditError, apply_edits

SOURCE = '''class Account:
    def __init__(self):
        self.balance = 0

    def deposit(self, amount):
        self.balance += amount
        return self.balance

    def withdraw(self, amount):
        self.balance -= amount
        return self.balance
'''


def edit(search, replace):
    return TextEdit(search=search, replace=replace)


def test_exact_edit():
    out = apply_edits(SOURCE, [edit("        self.balance -= amount\n", "        if amount > self.balance:\n            raise ValueError('insufficient funds')\n        self.balance -= amount\n")])
    assert "insufficient funds" in out
    assert "def deposit" in out


def test_edits_apply_in_order():
    out = apply_edits(SOURCE, [edit("self.balance = 0", "self.balance = 10"), edit("self.balance = 10", "self.balance = 20")])
    assert "self.balance = 20" in out


def test_ambiguous_search_is_refused():
    with pytest.raises(EditError, match="2 places"):
        apply_edits(SOURCE, [edit("        return self.balance\n", "        return 0\n")])


def test_missing_search_is_refused():
    with pytest.raises(EditError, match="not found"):
        apply_edits(SOURCE, [edit("def transfer(self):", "x")])


def test_empty_search_is_refused():
    with pytest.raises(EditError, match="empty"):
        apply_edits(SOURCE, [edit("   ", "x")])


def test_trailing_whitespace_drift_is_tolerated():
    search = "    def deposit(self, amount):   \n        self.balance += amount  "
    out = apply_edits(SOURCE, [edit(search, "    def deposit(self, amount):\n        self.balance += 2 * amount")])
    assert "self.balance += 2 * amount" in out


def test_indentation_drift_is_reindented():
    # The model copied the method without its class-level indentation.
    search = "def deposit(self, amount):\n    self.balance += amount"
    replace = "def deposit(self, amount):\n    if amount <= 0:\n        raise ValueError('positive only')\n    self.balance += amount"
    out = apply_edits(SOURCE, [edit(search, replace)])
    assert "    def deposit(self, amount):\n        if amount <= 0:\n            raise ValueError" in out
    compile(out, "account.py", "exec")


def test_result_ends_with_newline():
    assert apply_edits("x = 1", [edit("x = 1", "x = 2")]) == "x = 2\n"
