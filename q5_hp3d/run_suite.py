"""Run a restartable Cartesian product of sequences, methods and seeds."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import fcntl
import hashlib
from itertools import product
import json
import os
from pathlib import Path

from ga import ALGORITHMS, Config, run, warmup
from sequences import BENCHMARKS

SCHEMA = 1


def identifier(settings):
    data = json.dumps(settings, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def task(settings):
    result = run(settings["sequence"], settings["algorithm"], settings["seed"],
                 Config(**settings["config"]), settings["target"])
    return {**settings, **result, "run_id": identifier(settings)}


def existing(file):
    """Repair an interrupted final append. Reject corrupted complete lines."""
    ids = set()
    file.seek(0)
    while True:
        start = file.tell()
        line = file.readline()
        if not line:
            return ids
        try:
            key = json.loads(line)["run_id"]
        except (ValueError, KeyError):
            if line.endswith(b"\n"):
                raise
            file.truncate(start)
            file.seek(0, 2)
            return ids
        ids.add(key)
        if not line.endswith(b"\n"):
            file.write(b"\n")


def execute(path, jobs, workers):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as file:
        # One suite owns the destination at a time, only the parent appends.
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = existing(file)
        pending = {identifier(job): job for job in jobs if identifier(job) not in done}
        if not pending:
            print("No pending runs.")
            return
        warmup()

        def save(row):
            file.write((json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode())
            file.flush()
            os.fsync(file.fileno())
            print(row["name"], row["algorithm"], row["seed"], row["best_E"], row["stop"], flush=True)

        if workers == 1:
            for job in pending.values():
                save(task(job))
        else:
            with ProcessPoolExecutor(workers, initializer=warmup) as pool:
                futures = {pool.submit(task, job) for job in pending.values()}
                for future in as_completed(futures):
                    futures.remove(future)
                    save(future.result())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--sequences", nargs="+", choices=BENCHMARKS, default=list(BENCHMARKS))
    p.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=list(ALGORITHMS[:3]))
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("results/runs.jsonl"))
    p.add_argument("--budget", choices=["evals", "gens", "time"], default="evals")
    p.add_argument("--max-evals", type=int)
    p.add_argument("--max-gens", type=int)
    p.add_argument("--max-seconds", type=float)
    p.add_argument("--target", type=int, help="override each selected sequence's target")
    for name in ("population", "elite", "tournament", "retries", "penalty", "steps"):
        p.add_argument("--" + name, type=int, default=getattr(Config, name))
    for name in ("mutation", "crossover", "epsilon", "writeback"):
        p.add_argument("--" + name, type=float, default=getattr(Config, name))
    p.add_argument("--strategy", choices=["first", "best"], default=Config.strategy)
    args = p.parse_args()
    if args.workers < 1 or min(args.seeds) < 0:
        p.error("workers must be positive and seeds nonnegative")
    field, default = {"evals": ("max_evals", 25000), "gens": ("max_gens", 100),
                      "time": ("max_seconds", 60.)}[args.budget]
    if getattr(args, field) is None:
        setattr(args, field, default)
    try:
        config = Config(**{k: getattr(args, k) for k in Config.__dataclass_fields__})
    except ValueError as err:
        p.error(str(err))
    jobs = []
    for name, method, seed in product(args.sequences, args.algorithms, args.seeds):
        problem = BENCHMARKS[name]
        jobs.append(dict(schema=SCHEMA, name=name, sequence=problem.sequence, algorithm=method,
                         seed=seed, target=args.target if args.target is not None else problem.target,
                         config=asdict(config), budget=args.budget))
    execute(args.out, jobs, args.workers)


if __name__ == "__main__":
    main()
