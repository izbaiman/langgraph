"""Tests for the calculator module."""

from calculator import add, multiply, subtract, divide
import pytest


def test_add():
    assert add(2, 3) == 5
    assert add(-1, 1) == 0


def test_subtract():
    assert subtract(5, 3) == 2
    assert subtract(0, 4) == -4


def test_multiply():
    assert multiply(3, 4) == 12
    assert multiply(0, 99) == 0


def test_divide():
    assert divide(10, 2) == 5
    assert divide(0, 1) == 0
    with pytest.raises(ValueError):
        divide(5, 0)
