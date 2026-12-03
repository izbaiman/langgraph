from calculator import add, multiply, subtract, divide, remainder, exponentiation, square_root, logarithm
import pytest
import math


def test_add():
    assert add(2, 3) == 5
    assert add(-1, 1) == 0


def test_subtract():
    assert subtract(5, 3) == 2
    assert subtract(0, 4) == -4


def test_multiply():
    assert multiply(3, 4) == 12
    assert multiply(0, 99) == 0
    assert multiply(-1, 1) == -1
    assert multiply(1, -1) == -1
    assert multiply(-1, -1) == 1


def test_divide():
    assert divide(10, 2) == 5
    assert divide(0, 1) == 0
    with pytest.raises(ZeroDivisionError):
        divide(5, 0)


def test_remainder():
    assert remainder(5, 2) == 1
    assert remainder(7, 3) == 1
    assert remainder(-1, 1) == 0
    with pytest.raises(ZeroDivisionError):
        remainder(5, 0)


def test_exponentiation():
    assert exponentiation(2, 3) == 8
    assert exponentiation(5, 0) == 1
    assert exponentiation(0, 5) == 0


def test_square_root():
    assert square_root(4) == 2
    assert square_root(16) == 4
    with pytest.raises(ValueError):
        square_root(-1)


def test_logarithm():
    assert logarithm(10, 10) == 1
    assert logarithm(8, 2) == 3
    with pytest.raises(ValueError):
        logarithm(0, 10)
    with pytest.raises(ValueError):
        logarithm(10, 0)
    with pytest.raises(ValueError):
        logarithm(10, 1)
