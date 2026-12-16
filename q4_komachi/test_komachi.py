from contextlib import redirect_stdout
from decimal import Decimal
from fractions import Fraction
from io import StringIO
from itertools import permutations
from pathlib import Path
import re
import runpy

import pytest

from budget import Budget
from komachi import EXAMPLES, Entry, Grammar, OPS, TARGET, arithmetic, exact, literals, quality, unary, within
from precision import cell, masks, pell_targets, precision, ranking
from search import Space, START, mini_solutions, solve, state_key, suffix_distance


def budget():
    return Budget(20, 1024)


def test_reference_solutions():
    actual = mini_solutions()
    assert len(actual) == 118
    for item in actual:
        expr, rhs = item.split(" = ")
        assert rhs == "100"
        assert [ch for ch in expr if ch.isdigit()] == list("1234567")
        assert exact(expr, factorial_max=0) == 100
    materials_dir = Path(__file__).resolve().parent.parent / "materials"
    for filename in ("depth2-1234.py", "breadth2-1234.py"):
        script = materials_dir / filename
        if not script.exists():
            continue
        stream = StringIO()
        with redirect_stdout(stream):
            runpy.run_path(str(script))
        expected = set(re.findall(r"^\s*\d+個目: (.+)$", stream.getvalue(), re.M))
        assert len(expected) == 118
        assert actual == expected


@pytest.mark.parametrize("expr,ratio,digits", list(zip(EXAMPLES,
    ["6883/4867", "390050/275807", "3991779/2822614"], [6, 11, 11])))
def test_examples(expr, ratio, digits):
    info = quality(expr)
    assert info["fraction"] == ratio and info["digits"] == digits
    assert Decimal(info["error"]) > 0


@pytest.mark.parametrize("expr", ["3!!", "(3!)!", "2!", "11!", ".3!", "-1", "1.", "1**2",
                                  "1+2)", "(1", "1/0", "1+__import__('os')"])
def test_illegal(expr):
    with pytest.raises((ValueError, ZeroDivisionError)):
        exact(expr)


def test_fraction_and_factorial():
    assert exact("(.1+.2)*10") == 3
    assert unary(Entry(3.0, "(3+.00000000000000001)", 1), Grammar()) is None
    assert unary(Entry(3.0000000000000004, "((.1+.2)*10)", 2), Grammar()).value == 6
    assert exact("(3!+1)!") == 5040
    assert {e.expr for e in literals("123", Grammar())} == {"123", ".123", "1.23", "12.3"}
    assert not list(literals("123", Grammar(max_concat=2)))
    # Indistinguishable binary64 values on opposite sides of a strict boundary.
    eps = 1e-6
    inside = Fraction("1.41421456237309504880168")
    outside = Fraction("1.41421456237309504880169")
    assert float(inside) == float(outside)
    assert within(inside, eps) and not within(outside, eps)


def test_key_carries_factorial_permission():
    from search import State
    plain = State(3, (Entry(6.0, "(1+5)", 1),), 1)
    fact = State(3, (Entry(6.0, "3!", 1),), 1)
    assert state_key(plain, 12) != state_key(fact, 12)


@pytest.mark.parametrize("a", [-5., -0.1, 0., 0.1, 1., 15.])
def test_suffix_lookup(a):
    for values in ([-7., -2., 0., .1, 3., 8.], [-3., 0.], [0., 8.], [0.], []):
        expected = min((abs(arithmetic(op, a, b)-TARGET) for b in values for op in OPS
                        if op != "/" or b), default=float("inf"))
        assert suffix_distance(a, values) == expected


def test_bounds_and_search():
    g = Grammar()
    for algo in ("dfs", "bfs", "astar", "ida", "greedy", "wa2", "wa5"):
        r = solve(4, .01, algo, "h2", g, budget())
        assert r["status"] == "found" and within(exact(r["solution"]["expr"]), .01)
        assert r["expanded"] <= r["generated"] and r["max_open"] >= 1
        if algo in ("astar", "ida"):
            assert r["solution"]["g"] == 4
    assert solve(4, .01, "dfs", "none", g, Budget(10, 0))["status"] == "memory_limit"
    assert solve(4, .01, "bfs", "none", g, Budget(0, 1024))["status"] == "time_limit"


def test_minimum_cost_and_root_splits():
    # Independent RPN tree enumeration (no closed list) as an oracle for cell + join.
    grammar = Grammar()
    n = 3
    space = Space(n, grammar)
    stack = [START]
    values, best = {}, {}
    while stack:
        s = stack.pop()
        if s.pos == n and len(s.stack) == 1:
            a = s.stack[0]
            values[a.value] = min(a.cost, values.get(a.value, a.cost))
            r = quality(a.expr)
            if a.cost not in best or ranking(r) < ranking(best[a.cost]):
                best[a.cost] = r
        stack.extend(space.children(s))
    tables = {}
    for mask in masks(n, False, n):
        tables[mask] = cell(mask, False, grammar, tables, 10, float("inf"), budget())
    assert {a.value: a.cost for a in tables[7]} == values
    result = precision(n, False, grammar, budget(), 2, 10, 1e9, 16)
    assert set(result["splits"]) == {"1|23", "12|3"}
    assert ranking(result["solution"])[:2] == min(map(ranking, best.values()))[:2]
    oracle_front = []
    for cost, row in sorted(best.items()):
        if not oracle_front or row["digits"] > oracle_front[-1][1]:
            oracle_front.append((cost, row["digits"]))
    assert [(r["complexity"], r["digits"]) for r in result["pareto"]] == oracle_front


def test_free_order_and_pell():
    r = precision(3, True, Grammar(), budget(), 2, 10, 1e9, 16)
    assert r["status"] == "complete" and len(r["splits"]) == 6
    g = Grammar(3, 0, False)
    tables = {}
    for m in masks(3, True, 3):
        tables[m] = cell(m, True, g, tables, 0, 1000, budget())
    assert {e.expr for e in tables[7]} == {"".join(p) for p in permutations("123")}
    expected = {(3,2), (7,5), (140,99), (19601,13860), (390050,275807)}
    assert expected <= set(pell_targets(400000))
    assert any(Fraction(row["fraction"]) == Fraction(3, 2) for row in r["pell"])
    assert all(a["digits"] < b["digits"] and a["complexity"] < b["complexity"]
               for a, b in zip(r["pareto"], r["pareto"][1:]))


def test_binary64_false_goal_is_rejected(monkeypatch):
    from search import State
    def children(_space, state):
        if not state.stack:
            yield State(1, (Entry(TARGET, "1.5", 1),), 0)
    monkeypatch.setattr(Space, "children", children)
    result = solve(1, 1e-6, "bfs", "none", Grammar(), budget())
    assert result["rejected"] == 1 and result["status"] == "exhausted"
