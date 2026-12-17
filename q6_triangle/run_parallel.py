"""Spawn-based parallel runner for the triangle approximation experiments.

Each worker invokes ``run_exp.py`` in an isolated output root.  Results are
validated and merged only after every shard succeeds, so a failed run never
publishes a partial ``results/<experiment>`` directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Iterable
import uuid

import pandas as pd

import run_exp


SUPPORTED_EXPERIMENTS = ("E1", "E2", "E3", "E4", "E5", "E6", "E8")
RUNNER_ARGUMENTS = {"workers", "dry_run", "keep_temp", "overwrite"}
CONTROL_ARGUMENTS = RUNNER_ARGUMENTS | {"exp", "out_dir", "images", "seeds"}


@dataclass(frozen=True)
class Task:
    """One isolated run_exp.py invocation."""

    index: int
    child_exp: str
    final_exp: str
    image: str
    seed: int
    condition: str
    overrides: dict[str, Any]

    @property
    def label(self) -> str:
        return f"{self.final_exp}:{self.image}:seed{self.seed}:{self.condition}"


@dataclass(frozen=True)
class TaskResult:
    index: int
    label: str
    returncode: int
    command: tuple[str, ...]
    shard_root: str
    stdout: str
    stderr: str
    elapsed_sec: float


def build_parser() -> argparse.ArgumentParser:
    """Extend run_exp's CLI without changing run_exp.py."""
    parser = run_exp.build_parser()
    parser.description = "Parallel, isolated experiment runner and artifact merger"
    exp_action = next(action for action in parser._actions if action.dest == "exp")
    exp_action.choices = list(SUPPORTED_EXPERIMENTS)
    parser.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    parser.add_argument("--dry-run", action="store_true", help="Print shard commands without executing them")
    parser.add_argument("--keep-temp", action="store_true", help="Keep successful shard directories")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing results/<exp> directory after all shards merge successfully",
    )
    return parser


def _task(
    tasks: list[Task],
    child_exp: str,
    final_exp: str,
    image: str,
    seed: int,
    condition: str,
    **overrides: Any,
) -> None:
    tasks.append(Task(len(tasks), child_exp, final_exp, image, seed, condition, overrides))


def plan_tasks(args: argparse.Namespace) -> list[Task]:
    """Split an experiment at every selector that run_exp.py safely exposes."""
    tasks: list[Task] = []
    for image in args.images:
        for seed in args.seeds:
            if args.exp == "E1":
                metrics = args.e1_metrics or run_exp.available_metrics(include_deep=args.include_deep)
                for metric in metrics:
                    _task(tasks, "E1", "E1", image, seed, f"metric={metric}", e1_metrics=[metric])
            elif args.exp == "E2":
                for sweep in args.e2_sweeps:
                    if sweep == "pop":
                        for value in args.e2_pop_list:
                            _task(
                                tasks,
                                "E2",
                                "E2",
                                image,
                                seed,
                                f"pop={value}",
                                e2_sweeps=["pop"],
                                e2_pop_list=[value],
                            )
                    elif sweep == "n_tri":
                        for value in args.e2_n_list:
                            _task(
                                tasks,
                                "E2",
                                "E2",
                                image,
                                seed,
                                f"n_tri={value}",
                                e2_sweeps=["n_tri"],
                                e2_n_list=[value],
                            )
                    else:
                        # Mutation configurations are hard-coded inside run_exp.py and
                        # must remain together to avoid duplicate rows and filenames.
                        _task(tasks, "E2", "E2", image, seed, "mutation-bundle", e2_sweeps=["mut"])
            elif args.exp == "E3":
                # E3 has no method selector; one child runs its five-method bundle.
                _task(tasks, "E3", "E3", image, seed, "method-bundle")
            elif args.exp == "E4":
                # Splitting lambdas would repeat the unconditional NSGA-II run.
                _task(tasks, "E4", "E4", image, seed, "lambda-and-nsga-bundle")
            elif args.exp == "E5":
                for noise in args.e5_noises:
                    for n_value in args.e5_n_list:
                        _task(
                            tasks,
                            "E5a",
                            "E5",
                            image,
                            seed,
                            f"noise={noise},N={n_value}",
                            e5_noises=[noise],
                            e5_n_list=[n_value],
                        )
                # E5b variants and transfer modes depend on a source-A run and have no selectors.
                _task(tasks, "E5b", "E5", image, seed, "transfer-bundle")
            elif args.exp == "E6":
                for method in args.e6_methods:
                    _task(tasks, "E6", "E6", image, seed, f"method={method}", e6_methods=[method])
            elif args.exp == "E8":
                # E8 may be supplied concurrently by another work item.  If it exposes
                # selectors, shard both dimensions; otherwise preserve its condition bundle.
                n_values = getattr(args, "e8_n_list", None)
                methods = getattr(args, "e8_methods", None)
                if n_values and methods:
                    for n_value in n_values:
                        for method in methods:
                            _task(
                                tasks,
                                "E8",
                                "E8",
                                image,
                                seed,
                                f"N={n_value},method={method}",
                                e8_n_list=[n_value],
                                e8_methods=[method],
                            )
                elif n_values:
                    for n_value in n_values:
                        _task(tasks, "E8", "E8", image, seed, f"N={n_value}", e8_n_list=[n_value])
                elif methods:
                    for method in methods:
                        _task(tasks, "E8", "E8", image, seed, f"method={method}", e8_methods=[method])
                else:
                    _task(tasks, "E8", "E8", image, seed, "condition-bundle")
    return tasks


def _serialize_action(option: str, value: Any, action: argparse.Action) -> list[str]:
    if value is None:
        return []
    if isinstance(action, argparse._StoreTrueAction):
        return [option] if value else []
    if isinstance(action, argparse._StoreFalseAction):
        return [option] if not value else []
    if isinstance(value, (list, tuple)):
        return [option, *(str(item) for item in value)]
    return [option, str(value)]


def build_command(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    task: Task,
    shard_root: Path,
) -> list[str]:
    """Serialize the run_exp namespace, replacing only shard dimensions."""
    values = vars(args).copy()
    values.update(task.overrides)
    command = [sys.executable, str(Path(__file__).with_name("run_exp.py"))]
    command.extend(["--exp", task.child_exp, "--out-dir", str(shard_root)])
    command.extend(["--images", task.image, "--seeds", str(task.seed)])

    for action in parser._actions:
        if action.dest in CONTROL_ARGUMENTS or action.dest == "help" or not action.option_strings:
            continue
        option = next((item for item in action.option_strings if item.startswith("--")), action.option_strings[0])
        command.extend(_serialize_action(option, values.get(action.dest), action))
    return command


def _execute_task(payload: tuple[int, str, tuple[str, ...], str, str]) -> TaskResult:
    """Spawn-safe worker that supervises one run_exp subprocess."""
    index, label, command, shard_root, cwd = payload
    started = time.perf_counter()
    proc = subprocess.run(command, cwd=cwd, text=True, capture_output=True, check=False)
    elapsed = time.perf_counter() - started
    log_dir = Path(shard_root)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "task.log").write_text(
        f"COMMAND: {' '.join(command)}\nRETURN CODE: {proc.returncode}\n\nSTDOUT\n{proc.stdout}\n\nSTDERR\n{proc.stderr}",
        encoding="utf-8",
    )
    return TaskResult(index, label, proc.returncode, command, shard_root, proc.stdout, proc.stderr, elapsed)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _copy_artifacts(shard_exp_dirs: Iterable[Path], stage_dir: Path) -> None:
    """Copy non-aggregate artifacts, accepting only byte-identical collisions."""
    for source_root in shard_exp_dirs:
        for source in sorted(source_root.rglob("*")):
            if not source.is_file():
                continue
            relative = source.relative_to(source_root)
            if source.suffix == ".csv" or relative == Path("summary.json"):
                continue
            destination = stage_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                if _hash_file(source) != _hash_file(destination):
                    raise RuntimeError(f"Conflicting artifact for {relative}: {source} != {destination}")
            else:
                shutil.copy2(source, destination)


OPTIONAL_HISTORY_COLUMNS = {"best_plastic_err", "test_err"}


def _read_merged_csv(shard_exp_dirs: list[Path], filename: str) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    expected_columns: list[str] | None = None
    is_history = "history" in filename
    for directory in shard_exp_dirs:
        source = directory / filename
        if not source.exists():
            continue
        frame = pd.read_csv(source)
        columns = frame.columns.tolist()
        if expected_columns is None:
            expected_columns = columns
        elif columns != expected_columns:
            if is_history:
                base_curr = [c for c in columns if c not in OPTIONAL_HISTORY_COLUMNS]
                base_exp = [c for c in expected_columns if c not in OPTIONAL_HISTORY_COLUMNS]
                if base_curr == base_exp:
                    for col in columns:
                        if col not in expected_columns:
                            expected_columns.append(col)
                else:
                    raise RuntimeError(f"CSV schema mismatch in {source}: {columns} != {expected_columns}")
            else:
                raise RuntimeError(f"CSV schema mismatch in {source}: {columns} != {expected_columns}")
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    merged = pd.concat(frames, ignore_index=True)
    if is_history and expected_columns is not None:
        ordered = [c for c in expected_columns if c in merged.columns]
        merged = merged[ordered]
    return merged


def _assert_unique(df: pd.DataFrame, filename: str, columns: list[str]) -> None:
    if not columns:
        return
    keys = [column for column in columns if column in df.columns]
    if df.empty or len(keys) != len(columns):
        return
    duplicate = df.duplicated(keys, keep=False)
    if duplicate.any():
        sample = df.loc[duplicate, keys].head(5).to_dict(orient="records")
        raise RuntimeError(f"Duplicate logical rows in {filename} for key {keys}: {sample}")


def _summarize(df: pd.DataFrame, groups: list[str], values: list[str]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    present_values = [column for column in values if column in df.columns]
    grouped = df.groupby(groups, sort=False).agg({column: ["mean", "std"] for column in present_values})
    grouped.columns = [f"{column}_{stat}" for column, stat in grouped.columns]
    return grouped.reset_index()


RAW_CSVS: dict[str, tuple[str, ...]] = {
    "E1": ("cross_eval_runs.csv", "history.csv"),
    "E2": ("runs.csv", "history.csv"),
    "E3": ("runs.csv", "history.csv"),
    "E4": ("lambda_runs.csv", "nsga2_pareto.csv", "nsga2_history.csv"),
    "E5": ("e5a_runs.csv", "e5a_history.csv", "e5b_runs.csv", "e5b_history.csv"),
    "E6": ("runs.csv", "history.csv"),
}

UNIQUE_KEYS: dict[tuple[str, str], list[str]] = {
    ("E1", "cross_eval_runs.csv"): ["image", "train_metric", "seed"],
    ("E2", "runs.csv"): ["sweep", "setting", "image", "seed"],
    ("E3", "runs.csv"): ["image", "method", "seed"],
    ("E4", "lambda_runs.csv"): ["image", "lambda_n", "seed"],
    ("E4", "nsga2_pareto.csv"): ["image", "seed", "n_triangles"],
    ("E5", "e5a_runs.csv"): ["image", "noise", "seed", "n_triangles"],
    ("E5", "e5b_runs.csv"): ["image", "pair_variant", "mode", "seed"],
    ("E6", "runs.csv"): ["image", "method", "seed"],
    ("E8", "runs.csv"): ["image", "seed", "n_triangles", "method"],
}


def _discover_raw_csvs(exp: str, shard_exp_dirs: list[Path]) -> tuple[str, ...]:
    if exp in RAW_CSVS:
        return RAW_CSVS[exp]
    # Future-compatible E8 support: merge all raw tables, never shard summaries.
    names = {
        path.name
        for directory in shard_exp_dirs
        for path in directory.glob("*.csv")
        if "summary" not in path.name
    }
    return tuple(sorted(names))


def _write_summaries(exp: str, frames: dict[str, pd.DataFrame], stage_dir: Path) -> None:
    metric_values = [
        "best_err",
        "best_plastic_err",
        "l2",
        "l1",
        "lab",
        "edge_l1",
        "ssim",
        "ms_l1",
        "saliency_l1",
        "lpips",
        "clip",
        "psnr",
        "elapsed_sec",
    ]
    if exp == "E1":
        summary = _summarize(frames["cross_eval_runs.csv"], ["image", "train_metric"], metric_values)
        summary.to_csv(stage_dir / "cross_eval_summary.csv", index=False)
    elif exp == "E2":
        summary = _summarize(frames["runs.csv"], ["sweep", "setting", "image"], metric_values)
        summary.to_csv(stage_dir / "summary.csv", index=False)
    elif exp in {"E3", "E6"}:
        summary = _summarize(frames["runs.csv"], ["image", "method"], metric_values)
        summary.to_csv(stage_dir / "summary.csv", index=False)
    elif exp == "E5":
        if "e5a_runs.csv" in frames:
            summary_a = _summarize(
                frames["e5a_runs.csv"],
                ["image", "noise", "n_triangles"],
                ["train_err", "test_err", "test_psnr", "elapsed_sec"],
            )
            summary_a.to_csv(stage_dir / "e5a_summary.csv", index=False)
        if "e5b_runs.csv" in frames:
            summary_b = _summarize(
                frames["e5b_runs.csv"], ["image", "pair_variant", "mode"], ["best_err", "elapsed_sec"]
            )
            summary_b.to_csv(stage_dir / "e5b_summary.csv", index=False)
    elif exp == "E8" and "runs.csv" in frames:
        runs = frames["runs.csv"]
        groups = [column for column in ["image", "n_triangles", "method"] if column in runs.columns]
        if groups:
            _summarize(runs, groups, metric_values).to_csv(stage_dir / "summary.csv", index=False)


def _summary_metadata(exp: str, args: argparse.Namespace, frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    base: dict[str, Any] = {
        "experiment": exp,
        "device": args.device,
        "size": args.size,
        "budget": args.budget,
        "pop_size": args.pop_size,
        "n_triangles": args.n_triangles,
        "seeds": args.seeds,
        "images": args.images,
        "parallel_workers": args.workers,
    }
    if exp == "E1":
        runs = frames.get("cross_eval_runs.csv", pd.DataFrame())
        base.update(
            train_metrics=args.e1_metrics or run_exp.available_metrics(include_deep=args.include_deep),
            eval_metrics=[
                col
                for col in ["l2", "l1", "lab", "edge_l1", "ssim", "ms_l1", "saliency_l1", "lpips", "clip"]
                if col in runs.columns
            ],
            n_runs=len(runs),
        )
    elif exp == "E2":
        base.update(metric=args.metric, n_runs=len(frames.get("runs.csv", [])))
    elif exp == "E3":
        base.update(methods=["none", "uniform", "spatial", "greedy_alpha05", "greedy_var_alpha"], n_runs=len(frames.get("runs.csv", [])))
    elif exp == "E4":
        base.update(lambdas=args.e4_lambdas, n_max=args.e4_n_max, metric=args.metric)
    elif exp == "E5":
        base.update(
            metric=args.metric,
            e5a_runs=len(frames.get("e5a_runs.csv", [])),
            e5b_runs=len(frames.get("e5b_runs.csv", [])),
        )
    elif exp == "E6":
        base.update(methods=args.e6_methods, metric=args.metric, n_runs=len(frames.get("runs.csv", [])))
    elif exp == "E8":
        base.update(metric=args.metric, n_runs=len(frames.get("runs.csv", [])))
        for name, value in vars(args).items():
            if name.startswith("e8_"):
                base[name] = value
    return base


def merge_shards(
    exp: str,
    args: argparse.Namespace,
    shard_roots: list[Path],
    stage_dir: Path,
) -> None:
    """Merge all shards into an unpublished staging directory."""
    shard_exp_dirs = [root / exp for root in shard_roots]
    missing = [str(directory) for directory in shard_exp_dirs if not directory.is_dir()]
    if missing:
        raise RuntimeError(f"Successful subprocess did not create expected output directories: {missing}")
    stage_dir.mkdir(parents=True, exist_ok=False)
    _copy_artifacts(shard_exp_dirs, stage_dir)

    frames: dict[str, pd.DataFrame] = {}
    for filename in _discover_raw_csvs(exp, shard_exp_dirs):
        frame = _read_merged_csv(shard_exp_dirs, filename)
        if frame.empty and not any((directory / filename).exists() for directory in shard_exp_dirs):
            continue
        _assert_unique(frame, filename, UNIQUE_KEYS.get((exp, filename), []))
        frame.to_csv(stage_dir / filename, index=False)
        frames[filename] = frame

    _write_summaries(exp, frames, stage_dir)
    metadata = _summary_metadata(exp, args, frames)
    (stage_dir / "summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def _publish(stage_dir: Path, destination: Path, overwrite: bool) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to replace existing {destination}; use --overwrite only when replacement is intended"
        )
    backup: Path | None = None
    if destination.exists():
        backup = destination.with_name(f".{destination.name}.backup-{uuid.uuid4().hex}")
        destination.rename(backup)
    try:
        stage_dir.rename(destination)
    except BaseException:
        if backup is not None and not destination.exists():
            backup.rename(destination)
        raise
    if backup is not None:
        shutil.rmtree(backup)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    tasks = plan_tasks(args)
    if not tasks:
        parser.error("The selected options produced no shards")

    repo_root = Path(__file__).resolve().parent
    out_root = Path(args.out_dir).expanduser().resolve()
    run_root = out_root / ".parallel" / f"{args.exp}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
    commands: list[tuple[Task, Path, list[str]]] = []
    for task in tasks:
        shard_root = run_root / "shards" / f"{task.index:05d}"
        commands.append((task, shard_root, build_command(args, parser, task, shard_root)))

    print(f"[PARALLEL] experiment={args.exp} shards={len(tasks)} workers={args.workers}")
    if args.dry_run:
        for task, _, command in commands:
            print(f"[{task.index:05d}] {task.label}\n  {' '.join(command)}")
        return 0

    destination = out_root / args.exp
    if destination.exists() and not args.overwrite:
        parser.error(f"{destination} already exists; choose another --out-dir or pass --overwrite")

    payloads = [
        (task.index, task.label, tuple(command), str(shard_root), str(repo_root))
        for task, shard_root, command in commands
    ]
    started = time.perf_counter()
    context = mp.get_context("spawn")
    with context.Pool(processes=min(args.workers, len(payloads))) as pool:
        results = pool.map(_execute_task, payloads)

    failures = [result for result in results if result.returncode != 0]
    for result in sorted(results, key=lambda item: item.index):
        state = "OK" if result.returncode == 0 else f"FAILED({result.returncode})"
        print(f"[{result.index:05d}] {state} {result.label} ({result.elapsed_sec:.1f}s)")
    if failures:
        first = failures[0]
        print(f"[PARALLEL] {len(failures)} shard(s) failed; partial data retained at {run_root}", file=sys.stderr)
        print(first.stderr[-4000:], file=sys.stderr)
        return 1

    stage_dir = run_root / "merged" / args.exp
    merge_shards(args.exp, args, [Path(result.shard_root) for result in results], stage_dir)
    _publish(stage_dir, destination, args.overwrite)
    elapsed = time.perf_counter() - started
    print(f"[PARALLEL] merged {len(results)} shards into {destination} in {elapsed:.1f}s")
    if not args.keep_temp:
        shutil.rmtree(run_root)
        parallel_root = run_root.parent
        try:
            parallel_root.rmdir()
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
