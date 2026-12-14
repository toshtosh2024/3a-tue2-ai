"""Compile the bounded rational DP and independently validate every witness."""
from decimal import Decimal
from fractions import Fraction
from math import comb
from pathlib import Path
import os
import subprocess
import tempfile
from time import monotonic

from komachi import quality


def build_binary(directory):
    binary = Path(directory) / "balanced"
    source = Path(__file__).with_suffix(".cpp")
    subprocess.run([os.environ.get("CXX", "c++"), "-O3", "-std=c++17",
                    str(source), "-o", str(binary)], check=True)
    return binary


def run_case(binary, n, cap, mode, seconds):
    start = monotonic()
    raw = subprocess.run([str(binary), str(n), str(cap), mode],
                         capture_output=True, text=True, timeout=seconds, check=True)
    elapsed = monotonic() - start
    header, *rows = raw.stdout.splitlines()
    tag, splits, pairs, tested, peak_terms = header.split()
    expected_splits = 2 * (comb(n, n//2) if mode == "free" else 1)
    if tag != "summary" or int(splits) != expected_splits:
        raise ValueError("missing root splits")
    records = []
    for line in rows:
        cost, p, q, expr = line.split()
        r = quality(expr)
        actual = "".join(ch for ch in expr if ch.isdigit())
        if mode == "free":
            actual = "".join(sorted(actual))
        if (actual != "123456789"[:n] or r["complexity"] != int(cost) or
                Fraction(r["fraction"]) != Fraction(int(p), int(q))):
            raise ValueError(f"inconsistent witness: {line}")
        records.append(r)
    if not records:
        raise ValueError("empty set of witnesses")
    # Common-prefix maximization; among equally precise formulas prefer a
    # smaller number of operators/points and only then a smaller absolute error.
    front = []
    for r in sorted(records, key=lambda r: (r["complexity"], -r["digits"],
                                             Decimal(r["error"]), r["expr"])):
        if not front or r["digits"] > front[-1]["digits"]:
            front.append(r)
    return dict(n=n, mode=mode, max_child_cost=cap, max_reduced_component=10**9,
                splits=int(splits), oriented_pairs=int(pairs), tested=int(tested),
                peak_table_terms=int(peak_terms), seconds=round(elapsed, 4),
                pareto=front)


def run_balanced(args):
    cases = []
    with tempfile.TemporaryDirectory() as tmp:
        binary = build_binary(tmp)
        for n in args.n:
            for mode in args.modes:
                r = run_case(binary, n, args.child_cost, mode, args.seconds)
                best = r["pareto"][-1]
                print(n, mode, best["digits"], best["expr"], best["fraction"], flush=True)
                cases.append(r)
    return cases
