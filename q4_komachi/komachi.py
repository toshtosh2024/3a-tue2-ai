"""Komachi grammar, binary64 operations and independent exact verification."""
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
from math import factorial, isfinite, isqrt, sqrt
import re
from typing import NamedTuple

TARGET = sqrt(2)
with localcontext() as _ctx:
    _ctx.prec = 50
    ROOT_50 = Decimal(2).sqrt()
OPS = "+-*/"
EXAMPLES = (
    "1+2×3!÷{4!+5−6!×(7+8)÷9!}",
    "(3−.1)×{2−4÷(8!÷6+7)}÷(5−.9)",
    "(.9×(5+6))÷(7+(3!×2.4)÷(8!+1))",
)


@dataclass(frozen=True)
class Grammar:
    max_concat: int = 9
    factorial_max: int = 10
    decimals: bool = True

    def __post_init__(self):
        if not 1 <= self.max_concat <= 9 or not 0 <= self.factorial_max <= 170:
            raise ValueError("require 1..9 for concat and 0..170 for binary64 factorial")


class Entry(NamedTuple):
    value: float
    expr: str
    cost: int  # binary operations + factorials + decimal points (DP objective)


def literals(digits, grammar):
    if len(digits) <= grammar.max_concat:
        yield Entry(float(digits), digits, 0)
        if grammar.decimals:
            for i in range(len(digits)):
                token = digits[:i] + "." + digits[i:]
                yield Entry(float(token), token, 1)


def arithmetic(op, a, b):
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/":
        return a / b
    raise ValueError(op)


def combine(a, b, op):
    if op == "/" and b.value == 0:
        return None
    value = arithmetic(op, a.value, b.value)
    if isfinite(value):
        return Entry(value, f"({a.expr}{op}{b.expr})", a.cost + b.cost + 1)
    return None


def exact(expr, factorial_max=10):
    """Recursive descent on the original literal text. Never uses Python eval."""
    expr = expr.translate(str.maketrans({"×": "*", "x": "*", "÷": "/", "−": "-",
                                       "{": "(", "}": ")"}))
    tokens = re.findall(r"[0-9]+(?:\.[0-9]+)?|\.[0-9]+|[^\s]", expr)
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def atom():
        nonlocal pos
        token = peek()
        pos += 1
        if token == "(":
            value, was_fact = expression()
            if peek() != ")":
                raise ValueError("missing closing parenthesis")
            pos += 1
        elif token and re.fullmatch(r"(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)", token):
            value, was_fact = Fraction(token), False
        else:
            raise ValueError("expected a number or parenthesis")
        if peek() == "!":
            if was_fact or value.denominator != 1 or not 3 <= value <= factorial_max:
                raise ValueError("illegal factorial")
            pos += 1
            return Fraction(factorial(int(value))), True
        return value, was_fact

    def product():
        nonlocal pos
        value, was_fact = atom()
        while peek() in ("*", "/"):
            op = tokens[pos]
            pos += 1
            value, was_fact = arithmetic(op, value, atom()[0]), False
        return value, was_fact

    def expression():
        nonlocal pos
        value, was_fact = product()
        while peek() in ("+", "-"):
            op = tokens[pos]
            pos += 1
            value, was_fact = arithmetic(op, value, product()[0]), False
        return value, was_fact

    value = expression()[0]
    if pos != len(tokens):
        raise ValueError("trailing input")
    return value


@lru_cache(maxsize=4096)
def verified_integer(expr, limit):
    try:
        value = exact(expr, limit)
        if value.denominator == 1 and 3 <= value <= limit:
            return int(value)
    except (ValueError, ZeroDivisionError):
        pass
    return None


def unary(a, grammar):
    if a.expr.endswith("!") or not 2.5 <= a.value <= grammar.factorial_max + 0.5:
        return None
    if abs(a.value - round(a.value)) > 1e-10:
        return None
    integer = verified_integer(a.expr, grammar.factorial_max)
    if integer is not None:
        return Entry(float(factorial(integer)), a.expr + "!", a.cost + 1)
    return None


def quality(expr, factorial_max=10):
    value = exact(expr, factorial_max)
    with localcontext() as ctx:
        ctx.prec = 50
        d = Decimal(value.numerator) / Decimal(value.denominator)
        # Rationalization avoids losing a tiny error to cancellation.
        root = ROOT_50
        if value >= 0:
            delta = abs(value.numerator**2 - 2 * value.denominator**2)
            error = Decimal(delta) / (Decimal(value.denominator)**2 * (d + root))
        else:
            error = root - d
    # Compare truncated decimal expansions, including the leading 1 (up to 50 digits).
    matched = 0
    scale = 1
    while matched < 50 and value.numerator * scale // value.denominator == isqrt(2 * scale**2):
        matched += 1
        scale *= 10
    normalized = expr.translate(str.maketrans("×x÷−{}", "**/-()"))
    complexity = sum(normalized.count(ch) for ch in "+-*/!.")
    level = depth = 0
    for ch in normalized:
        level += (ch == "(") - (ch == ")")
        depth = max(depth, level)
    return dict(expr=expr, fraction=str(value), decimal=str(d), error=str(error),
                digits=matched, complexity=complexity, depth=depth, length=len(expr),
                beauty=complexity + depth / 10 + len(expr) / 1000)


def within(value, epsilon):
    """Strict goal decision by squaring rational endpoints of the epsilon interval."""
    eps = Fraction(str(epsilon))
    lo, hi = value - eps, value + eps
    return hi > 0 and hi * hi > 2 and (lo <= 0 or lo * lo < 2)
