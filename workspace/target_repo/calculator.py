from typing import Tuple
import math

"""A tiny calculator module, used as the agent's practice repository."""

def add(a: float, b: float) -> float:
    """Return the sum of a and b."""
    return a + b

def subtract(a: float, b: float) -> float:
    """Return a minus b."""
    return a - b

def multiply(a: float, b: float) -> float:
    """Return the product of a and b."""
    return a * b

def divide(a: float, b: float) -> float:
    """Return a divided by b. Raises ZeroDivisionError if b is zero."""
    if b == 0:
        raise ZeroDivisionError("Cannot divide by zero")
    return a / b

def remainder(a: float, b: float) -> float:
    """Return the remainder of a divided by b. Raises ZeroDivisionError if b is zero."""
    if b == 0:
        raise ZeroDivisionError("Cannot divide by zero")
    return a % b

def exponentiation(a: float, b: float) -> float:
    """Return a raised to the power of b."""
    return a ** b

def square_root(a: float) -> float:
    """Return the square root of a. Raises ValueError if a is negative."""
    if a < 0:
        raise ValueError("Cannot take the square root of a negative number")
    return a ** 0.5

def logarithm(a: float, base: float) -> float:
    """Return the logarithm of a with the given base. Raises ValueError if a or base is non-positive."""
    if a <= 0 or base <= 0 or base == 1:
        raise ValueError("Invalid arguments for logarithm")
    return math.log(a, base)
