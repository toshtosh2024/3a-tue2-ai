"""Cross-check historical results and small instances without binary64 merging."""
from csv import DictReader
from fractions import Fraction
from functools import lru_cache
from math import factorial
from pathlib import Path
import json

from komachi import OPS, arithmetic, quality, within

ROOT = Path(__file__).resolve().parent


@lru_cache(maxsize=None)
def exact_values(text, cap=None):
    """Enumerate ordered rational values without truncation; only for short inputs."""
    found = {}

    def save(v, cost):
        if cap is None or cost <= cap:
            found[v] = min(found.get(v, cost), cost)

    def add(v, cost):
        save(v, cost)
        if v.denominator == 1 and 3 <= v <= 10:
            save(Fraction(factorial(v.numerator)), cost + 1)

    add(Fraction(text), 0)
    for i in range(len(text)):
        add(Fraction(text[:i] + "." + text[i:]), 1)
    for i in range(1, len(text)):
        for a, ca in exact_values(text[:i], cap).items():
            for b, cb in exact_values(text[i:], cap).items():
                c = ca + cb + 1
                if cap is not None and c > cap:
                    continue
                for op in OPS:
                    if op != "/" or b:
                        add(arithmetic(op, a, b), c)
    return found


def mini_certificate(n, epsilon):
    values = exact_values("123456789"[:n])
    hits = sum(within(v, epsilon) for v in values)
    return dict(n=n, epsilon=epsilon, distinct_values=len(values), hits=hits)


def audit_search():
    counts = {}
    for folder, pattern in (("colab_results/production", "matrix_n*/results.csv"),
                            ("colab_results/production", "deep/results.csv"),
                            ("results", "lookahead/results.csv")):
        records = hits = 0
        for path in sorted((ROOT / folder).glob(pattern)):
            with path.open(newline="") as rows:
                for row in DictReader(rows):
                    records += 1
                    if row["status"] != "found":
                        continue
                    expr = row["expr"]
                    r = quality(expr)
                    digits = "".join(c for c in expr if c.isdigit())
                    if (digits != "123456789"[:int(row["n"])] or
                            not within(Fraction(r["fraction"]), row["epsilon"]) or
                            r["fraction"] != row["fraction"] or r["digits"] != int(row["digits"]) or
                            r["complexity"] - expr.count(".") != int(row["g"])):
                        raise ValueError(f"inconsistent search witness in {path}: {expr}")
                    hits += 1
        counts[pattern] = dict(records=records, verified=hits)
    return counts


if __name__ == "__main__":
    print(json.dumps(dict(exhaustive=[mini_certificate(4, "0.001"),
                                      mini_certificate(5, "0.0001")],
                          search=audit_search()), indent=2))
