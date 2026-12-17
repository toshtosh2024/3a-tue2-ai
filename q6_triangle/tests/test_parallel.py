"""Lightweight planning and merge tests for run_parallel.py."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from run_parallel import build_parser, merge_shards, plan_tasks


def test_e1_and_e6_split_image_seed_and_condition() -> None:
    parser = build_parser()
    e1 = parser.parse_args(
        [
            "--exp",
            "E1",
            "--images",
            "astronaut",
            "geometric",
            "--seeds",
            "0",
            "1",
            "--e1-metrics",
            "l1",
            "lab",
        ]
    )
    tasks = plan_tasks(e1)
    assert len(tasks) == 2 * 2 * 2
    assert all(len(task.overrides["e1_metrics"]) == 1 for task in tasks)

    e6 = parser.parse_args(
        ["--exp", "E6", "--images", "geometric", "--seeds", "3", "--e6-methods", "darwin_ga", "lamarck_ga"]
    )
    tasks = plan_tasks(e6)
    assert [task.overrides["e6_methods"] for task in tasks] == [["darwin_ga"], ["lamarck_ga"]]


def test_e5_splits_a_conditions_but_keeps_transfer_bundle() -> None:
    args = build_parser().parse_args(
        [
            "--exp",
            "E5",
            "--images",
            "geometric",
            "--seeds",
            "0",
            "--e5-noises",
            "gaussian_0.1",
            "salt_pepper",
            "--e5-n-list",
            "5",
            "10",
        ]
    )
    tasks = plan_tasks(args)
    assert sum(task.child_exp == "E5a" for task in tasks) == 4
    assert sum(task.child_exp == "E5b" for task in tasks) == 1
    assert all(task.final_exp == "E5" for task in tasks)


def test_merge_concatenates_raw_rows_and_recomputes_summary(tmp_path: Path) -> None:
    shard_roots = [tmp_path / "shard0", tmp_path / "shard1"]
    for seed, root in enumerate(shard_roots):
        exp_dir = root / "E3"
        image_dir = exp_dir / "images"
        image_dir.mkdir(parents=True)
        pd.DataFrame(
            [
                {
                    "image": "geometric",
                    "method": "spatial",
                    "seed": seed,
                    "best_err": 0.2 - seed * 0.1,
                    "l1": 0.2 - seed * 0.1,
                    "elapsed_sec": 1.0 + seed,
                    "image_path": f"images/geometric_spatial_seed{seed}.png",
                }
            ]
        ).to_csv(exp_dir / "runs.csv", index=False)
        pd.DataFrame(
            [{"image": "geometric", "method": "spatial", "seed": seed, "evals": 8, "best_err": 0.2}]
        ).to_csv(exp_dir / "history.csv", index=False)
        (image_dir / "target_geometric.png").write_bytes(b"same-target")
        (image_dir / f"geometric_spatial_seed{seed}.png").write_bytes(f"seed-{seed}".encode())

    args = SimpleNamespace(
        device="cpu",
        size=32,
        budget=8,
        pop_size=4,
        n_triangles=3,
        seeds=[0, 1],
        images=["geometric"],
        workers=2,
        metric="l1",
        e6_methods=[],
    )
    stage = tmp_path / "stage" / "E3"
    merge_shards("E3", args, shard_roots, stage)

    runs = pd.read_csv(stage / "runs.csv")
    summary = pd.read_csv(stage / "summary.csv")
    assert len(runs) == 2
    assert summary.loc[0, "best_err_mean"] == pytest.approx(0.15)
    assert (stage / "images" / "target_geometric.png").read_bytes() == b"same-target"


def test_merge_e6_allows_optional_best_plastic_err_in_history(tmp_path: Path) -> None:
    """Darwin/Adam shards lack best_plastic_err in history.csv while Baldwin/Lamarck include it."""
    shard_darwin = tmp_path / "s0"
    shard_baldwin = tmp_path / "s1"
    for root, method, include_plastic in [
        (shard_darwin, "darwin_ga", False),
        (shard_baldwin, "baldwin_ga", True),
    ]:
        exp_dir = root / "E6"
        (exp_dir / "images").mkdir(parents=True)
        pd.DataFrame(
            [
                {
                    "image": "geometric",
                    "method": method,
                    "seed": 0,
                    "best_err": 0.12,
                    "best_plastic_err": 0.10 if include_plastic else 0.12,
                    "l1": 0.12,
                    "elapsed_sec": 1.5,
                    "image_path": f"images/geometric_{method}_seed0.png",
                }
            ]
        ).to_csv(exp_dir / "runs.csv", index=False)
        hist_row: dict[str, object] = {
            "image": "geometric",
            "method": method,
            "seed": 0,
            "generation": 1,
            "evals": 16,
            "elapsed_sec": 1.0,
            "best_fitness": 0.12,
            "best_err": 0.12,
        }
        if include_plastic:
            hist_row["best_plastic_err"] = 0.10
        hist_row.update({"mean_fitness": 0.15, "best_n": 10, "mean_n": 10.0})
        pd.DataFrame([hist_row]).to_csv(exp_dir / "history.csv", index=False)

    args = SimpleNamespace(
        device="cpu",
        size=32,
        budget=16,
        pop_size=8,
        n_triangles=10,
        seeds=[0],
        images=["geometric"],
        workers=2,
        metric="l1",
        e6_methods=["darwin_ga", "baldwin_ga"],
    )
    stage = tmp_path / "stage" / "E6"
    merge_shards("E6", args, [shard_darwin, shard_baldwin], stage)
    merged_hist = pd.read_csv(stage / "history.csv")
    merged_summary = pd.read_csv(stage / "summary.csv")
    assert len(merged_hist) == 2
    assert "best_plastic_err" in merged_hist.columns
    assert "best_plastic_err_mean" in merged_summary.columns

