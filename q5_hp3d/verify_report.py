"""Recompute the Q5 comparisons from saved runs, without importing the GA."""
import argparse
from collections import Counter
from itertools import combinations, product
import json
from pathlib import Path
from statistics import mean, median, stdev

from sequences import BENCHMARKS

ROOT = Path(__file__).resolve().parent
COLAB = ROOT / "colab_results/results"
METHODS = ("darwin", "baldwin", "lamarck")
H = tuple(f"H{i}" for i in range(1, 11))
SWEEP = ("UM48", "H1", "H8")


def verify(row):
    """Independent O(n²) check: count nonconsecutive H pairs directly."""
    problem = BENCHMARKS[row["name"]]
    seq = problem.sequence
    path = [tuple(p) for p in row["best_coords"]]

    def adjacent(a, b):
        return sum(abs(u - v) for u, v in zip(a, b)) == 1

    if row["sequence"] != seq or row["target"] != problem.target:
        raise ValueError("benchmark or target mismatch")
    if (len(path) != len(seq) or len(set(path)) != len(seq) or
            any(len(p) != 3 or any(type(x) != int for x in p) for p in path) or
            not all(adjacent(a, b) for a, b in zip(path, path[1:]))):
        raise ValueError("invalid lattice walk")
    energy = -sum(j > i + 1 and adjacent(path[i], path[j])
                  for i, j in combinations([i for i, c in enumerate(seq) if c == "H"], 2))
    events = row["improvements"]
    if not events or energy != row["best_E"] or energy != events[-1]["E"]:
        raise ValueError("inconsistent best energy")
    prev = dict(E=1, evals=0, generation=0, seconds=0)
    for hit in events:
        if not (hit["E"] < prev["E"] and prev["evals"] < hit["evals"] <= row["evals"]
                and prev["generation"] <= hit["generation"]
                and prev["seconds"] <= hit["seconds"] <= row["seconds"]):
            raise ValueError("invalid improvement history")
        prev = hit
    reached = problem.target is not None and energy <= problem.target
    limit = row["config"]["max_evals"]
    if (row["stop"] != ("target" if reached else "evals") or row["evals"] > limit
            or row["evals"] != (events[-1]["evals"] if reached else limit)
            or row["hit"] != (events[-1] if reached else None)):
        raise ValueError("inconsistent stopping event")


def load(path, names, methods, seeds, steps, writeback, population, limit):
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source]
    expected = Counter(product(names, methods, range(seeds), steps, writeback))
    actual = Counter()
    for r in rows:
        c = r["config"]
        actual[r["name"], r["algorithm"], r["seed"], c["steps"], c["writeback"]] += 1
        if (r["budget"] != "evals" or c["population"] != population or c["max_evals"] != limit
                or c["epsilon"] != 0.001 or c["strategy"] != "first"):
            raise ValueError(f'{r["run_id"]}: unexpected experiment settings')
        try:
            verify(r)
        except ValueError as error:
            raise ValueError(f'{r["run_id"]}: {error}') from error
    if actual != expected:
        raise ValueError(f"{path.name}: missing, duplicate or unexpected runs")
    print(f"Verified {len(rows)} runs: {path.name}")
    return rows


def crossing(rows, gap):
    """Resource needed for >= half of ALL trials to hit E <= target + gap."""
    hits = [event for r in rows if (event := next(
        (e for e in r["improvements"] if e["E"] <= r["target"] + gap), None))]
    k = (len(rows) + 1) // 2
    return len(hits), *(sorted(h[key] for h in hits)[k - 1] if len(hits) >= k else None
                        for key in ("evals", "generation", "seconds"))


def compare(rows, names, gaps):
    for method in METHODS:
        group = [r for r in rows if r["name"] in names and r["algorithm"] == method]
        print(names[0] if len(names) == 1 else "H1–H10", method, "mean best E",
              mean(r["best_E"] for r in group))
        for gap in gaps:
            n, ev, gen, sec = crossing(group, gap)
            print(f"  +{gap}: {n}/{len(group)}", f"{ev:,} evals, gen {gen}, {sec:.6f}s"
                  if sec is not None else "below 50%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", type=Path, default=ROOT / "results/strict.jsonl")
    parser.add_argument("--compact", type=Path, help="save strict runs without population logs")
    args = parser.parse_args()
    runs = load(COLAB / "main_slim.jsonl", ("easy20", "UM36", "UM48", "UM64", *H),
                METHODS, 10, [32], [.5], 100, 2_000_000)
    load(COLAB / "learning_budget.jsonl", SWEEP, METHODS[1:], 5, [1, 4, 16, 64], [.5],
         100, 1_000_000)
    load(COLAB / "partial_lamarck.jsonl", SWEEP, ["partial"], 5, [32], [.1, .25, .5],
         100, 1_000_000)
    strict = load(args.strict, ("easy20", "H1"), METHODS, 5, [100_000], [.5], 20, 100_000)
    if args.compact:
        with args.compact.open("x", encoding="utf-8") as dest:
            for row in strict:
                small = {k: v for k, v in row.items() if k != "generations"}
                print(json.dumps(small, separators=(",", ":")), file=dest)

    print("Colab: 50% attainment")
    compare(runs, ["easy20"], [0])
    compare(runs, H, [6, 3, 2, 0])
    by = {(r["name"], r["seed"], r["algorithm"]): r for r in runs if r["name"] in H}
    for a, b in combinations(METHODS, 2):
        diff = [by[n, s, a]["best_E"] - by[n, s, b]["best_E"] for n, s in product(H, range(10))]
        print(b, "vs", a, "win/tie/loss", sum(d > 0 for d in diff), diff.count(0),
              sum(d < 0 for d in diff))
    for method in METHODS:
        group = [r for r in by.values() if r["algorithm"] == method]
        if any(r["seconds"] < 30 and r["stop"] != "target" for r in group):
            raise ValueError("run censored before 30 seconds")
        print(method, "mean E gap at 30s / end",
              mean(min(h["E"] for h in r["improvements"] if h["seconds"] <= 30)
                   - r["target"] for r in group), mean(r["best_E"] - r["target"] for r in group))
        for r in group:
            if r["hit"]:
                print(r["name"], r["seed"], r["hit"])
        if method != "darwin":
            for i in (0, 20):
                gs = [next(g for g in r["generations"] if g["generation"] == i and g["complete"])
                      for r in group]
                print(method, i, "median evals / innate / learned / within-run gap",
                      median(g["evals"] for g in gs), median(g["innate_mean"] for g in gs),
                      median(g["learned_mean"] for g in gs),
                      median(g["innate_mean"] - g["learned_mean"] for g in gs))

    # Re-use the SAME budget, seeds and step limit as the partial-writeback sweep.
    for name in SWEEP:
        for method in METHODS[1:]:
            energies = [min(h["E"] for h in r["improvements"] if h["evals"] <= 1_000_000)
                        for r in runs if r["name"] == name and r["algorithm"] == method
                        and r["seed"] < 5]
            print(name, method, "1M: mean, SD, min", mean(energies), stdev(energies), min(energies))

    print("Strict local search: 50% attainment")
    compare(strict, ["easy20"], [0])
    compare(strict, ["H1"], [5, 0])


if __name__ == "__main__":
    main()
