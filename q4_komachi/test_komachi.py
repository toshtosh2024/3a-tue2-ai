from contextlib import redirect_stdout
from decimal import Decimal
from fractions import Fraction
from io import StringIO
from itertools import permutations
from pathlib import Path
import re
import runpy
import json
import os
import shutil

import pytest

from budget import Budget
from komachi import EXAMPLES, Entry, Grammar, OPS, TARGET, arithmetic, exact, literals, quality, unary, within
from precision import cell, masks, pell_targets, precision, ranking
from search import Space, START, mini_solutions, solve, state_key, suffix_distance


def budget():
    return Budget(20, 1024)


@pytest.fixture(scope="module")
def mini_set():
    return mini_solutions()


def test_mini_count_and_every_witness(mini_set):
    assert len(mini_set) == 118
    for line in mini_set:
        expr, rhs = line.split(" = ")
        assert rhs == "100"
        assert "".join(c for c in expr if c.isdigit()) == "1234567"
        assert exact(expr, factorial_max=0) == 100


def test_reference_solutions(mini_set):
    actual = mini_set
    materials = Path(__file__).resolve().parent.parent / "materials"
    if not all((materials / f).is_file() for f in ("depth2-1234.py", "breadth2-1234.py")):
        pytest.skip("optional course files in materials/ are not redistributed")
    for filename in ("depth2-1234.py", "breadth2-1234.py"):
        stream = StringIO()
        with redirect_stdout(stream):
            runpy.run_path(str(Path(__file__).resolve().parent.parent / "materials" / filename))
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


def test_lookahead_improves_equal_cost_result():
    old, new = [solve(9, .001, "astar", h, Grammar(), budget()) for h in ("h2", "h4")]
    assert old["status"] == new["status"] == "found"
    assert old["solution"] == new["solution"]
    assert new["solution"]["g"] == 2
    assert new["expanded"] < old["expanded"]
    assert old["lookahead_ops"] == 0 < new["lookahead_ops"]


def test_exhaustive_and_saved_search_results():
    from audit import ROOT, audit_search, mini_certificate
    checks = json.loads((ROOT / "results/certified/audit.json").read_text())
    assert audit_search() == checks["search"]
    assert [mini_certificate(4, "0.001"), mini_certificate(5, "0.0001")] == checks["exhaustive"]
    assert all(r["hits"] == 0 for r in checks["exhaustive"])


def test_saved_balanced_witnesses():
    path = Path(__file__).resolve().parent / "results/certified/balanced.json"
    data = json.loads(path.read_text())
    assert {(r["n"], r["mode"]) for r in data} >= {(9, "ordered"), (9, "free")}
    for case in data:
        n, free = case["n"], case["mode"] == "free"
        digits, cost = -1, -1
        for r in case["pareto"]:
            assert quality(r["expr"]) == r
            seq = "".join(ch for ch in r["expr"] if ch.isdigit())
            assert ("".join(sorted(seq)) if free else seq) == "123456789"[:n]
            assert r["digits"] > digits and r["complexity"] > cost
            digits, cost = r["digits"], r["complexity"]


@pytest.mark.skipif(not shutil.which(os.environ.get("CXX", "c++")), reason="C++17 not installed")
def test_balanced_against_full_cartesian_product(tmp_path):
    from audit import exact_values
    from balanced import build_binary, run_case
    from math import isqrt
    binary = build_binary(tmp_path)
    for mode in ("ordered", "free"):
        cap = 2
        exact_by_digit = {}
        orders = permutations("12345") if mode == "free" else ["12345"]
        for order in orders:
            text = "".join(order)
            for split in (2, 3):
                for a, ca in exact_values(text[:split], cap).items():
                    for b, cb in exact_values(text[split:], cap).items():
                        for op in OPS:
                            if op == "/" and not b:
                                continue
                            x = arithmetic(op, a, b)
                            d, scale = 0, 1
                            while x.numerator * scale // x.denominator == isqrt(2 * scale**2):
                                d += 1
                                scale *= 10
                            c = ca + cb + 1
                            exact_by_digit[d] = min(c, exact_by_digit.get(d, c))
        expected = sorted((c, d) for d, c in exact_by_digit.items()
                          if all(cost > c for k, cost in exact_by_digit.items() if k > d))
        case = run_case(binary, 5, cap, mode, 30)
        assert [(r["complexity"], r["digits"]) for r in case["pareto"]] == expected
