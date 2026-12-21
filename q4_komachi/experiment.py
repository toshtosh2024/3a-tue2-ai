"""Run each experiment in a fresh interpreter and save one atomic JSON per case."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

from budget import Budget
from komachi import EXAMPLES, Grammar, quality
from search import solve

ALGORITHMS = ("dfs", "bfs", "astar", "ida", "greedy", "wa2", "wa5")
HEURISTICS = ("h0", "h1", "h2", "h3")
EPSILONS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)


def worker(c):
    budget = Budget(c["seconds_limit"], c["memory_mib"])
    grammar = Grammar(c["concat"], c["factorial_max"], c["decimals"])
    if c["kind"] == "search":
        result = solve(c["n"], c["epsilon"], c["algorithm"], c["heuristic"], grammar, budget,
                       c["round_places"], c["closed"], c["pdb_cost"])
    else:
        from precision import precision
        result = precision(c["n"], c["mode"] == "free", grammar, budget, c["max_size"],
                           c["max_cost"], c["value_limit"], c["multiple"])
    return dict(config=c, **result)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="kind", required=True)
    subs.add_parser("examples")
    b = subs.add_parser("balanced", help="exact DP on balanced groups of digits (C++17)")
    b.add_argument("--n", nargs="+", type=int, choices=(3, 5, 7, 9), default=[9])
    b.add_argument("--modes", nargs="+", choices=("ordered", "free"), default=["ordered", "free"])
    b.add_argument("--child-cost", type=int, choices=range(10), default=5)
    b.add_argument("--seconds", type=float, default=600, help="timeout per case")
    b.add_argument("--out", type=Path, required=True, help="output JSON file")
    for kind in ("search", "precision"):
        p = subs.add_parser(kind)
        p.add_argument("--n", type=int, nargs="+", default=[4], choices=range(1, 10))
        p.add_argument("--concat", type=int, default=9)
        p.add_argument("--factorial-max", type=int, default=10)
        p.add_argument("--no-decimals", dest="decimals", action="store_false")
        p.add_argument("--seconds", dest="seconds_limit", type=float, default=10)
        p.add_argument("--memory-mib", type=float, default=512)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--resume", action="store_true", help="skip already recorded configurations")
        if kind == "search":
            p.add_argument("--eps", type=float, nargs="+", default=EPSILONS)
            p.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=ALGORITHMS)
            p.add_argument("--heuristics", nargs="+", choices=HEURISTICS + ("h4",), default=HEURISTICS)
            p.add_argument("--round-places", type=int, default=12)
            p.add_argument("--no-closed", dest="closed", action="store_false")
            p.add_argument("--pdb-cost", type=int, default=2)
        else:
            p.add_argument("--modes", nargs="+", choices=("ordered", "free"), default=["ordered","free"])
            p.add_argument("--max-size", type=int, default=5)
            p.add_argument("--max-cost", type=int, default=16)
            p.add_argument("--value-limit", type=float, default=1e9)
            p.add_argument("--multiple", type=int, default=128)
    args = parser.parse_args()
    if args.kind == "balanced":
        if not math.isfinite(args.seconds) or args.seconds <= 0:
            parser.error("seconds must be positive and finite")
        return args
    if args.kind != "examples":
        try:
            Grammar(args.concat, args.factorial_max, args.decimals)
        except ValueError as exc:
            parser.error(str(exc))
        if not all(math.isfinite(v) and v > 0 for v in (args.seconds_limit, args.memory_mib)):
            parser.error("limits must be positive and finite")
        if args.kind == "search" and (not all(0 < e < 1 for e in args.eps) or
                                      args.pdb_cost < 0 or not 0 <= args.round_places <= 17):
            parser.error("require 0 < epsilon < 1, pdb-cost >= 0, round-places 0..17")
        if args.kind == "precision" and (not 1 <= args.max_size <= 8 or args.max_cost < 0 or
                not 2 <= args.value_limit <= 1e150 or args.multiple < 1):
            parser.error("require max-size 1..8, max-cost >= 0, value-limit 2..1e150 and multiple >= 1")
    return args


def configurations(args):
    shared = {k: v for k, v in vars(args).items() if k not in
              ("out", "resume", "n", "eps", "algorithms", "heuristics", "modes")}
    for n in args.n:
        if args.kind == "search":
            for eps, algo in itertools.product(args.eps, args.algorithms):
                for h in (["none"] if algo in ("dfs", "bfs") else args.heuristics):
                    yield dict(shared, n=n, epsilon=eps, algorithm=algo, heuristic=h)
        else:
            for mode in args.modes:
                yield dict(shared, n=n, mode=mode)


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with tmp.open("w", newline="") as stream:
        wr = csv.DictWriter(stream, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)
    tmp.replace(path)


def summaries(out):
    rows, front = [], []
    for path in sorted(out.glob("case-*.json")):
        case = json.loads(path.read_text())
        c = case["config"]
        metrics = {k: v for k, v in case.items() if isinstance(v, (str, int, float))}
        rows.append(dict(c, **metrics, **(case.get("solution") or {}), json=path.name))
        front.extend(dict(c, **r, status=case["status"], json=path.name) for r in case.get("pareto", []))
    write_csv(out / "results.csv", rows)
    if front:
        write_csv(out / "pareto.csv", front)


def main():
    args = arguments()
    if args.kind == "examples":
        print(json.dumps([quality(e) for e in EXAMPLES], indent=2, ensure_ascii=False))
        return
    if args.kind == "balanced":
        from balanced import run_balanced
        cases = run_balanced(args)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        save_json(args.out, cases)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    for c in configurations(args):
        encoded = json.dumps(c, sort_keys=True)
        key = hashlib.sha256(encoded.encode()).hexdigest()[:16]
        path = args.out / f"case-{key}.json"
        if args.resume and path.exists():
            continue
        start = monotonic()
        try:
            proc = subprocess.run([sys.executable, "-B", __file__, "_worker", encoded], text=True,
                                  stdout=subprocess.PIPE, timeout=c["seconds_limit"] + 5,
                                  env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"))
            if proc.returncode < 0:
                result = dict(config=c, status="worker_signal", signal=-proc.returncode,
                              seconds=monotonic()-start)
            else:
                proc.check_returncode()
                result = json.loads(proc.stdout)
        except subprocess.TimeoutExpired:
            result = dict(config=c, status="watchdog_timeout", seconds=monotonic()-start)
        save_json(path, result)
        print(path.name, c["n"], c.get("algorithm", c.get("mode")), c.get("heuristic", ""),
              c.get("epsilon", ""), result["status"], flush=True)
    summaries(args.out)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        print(json.dumps(worker(json.loads(sys.argv[2]))))
    else:
        main()
