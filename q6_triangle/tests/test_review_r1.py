"""Regression tests for the first review additions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from plot_results import plot_e8
from run_exp import build_parser, run_e2, run_e8
from tri_ga.ga import GAConfig, run_ga
from tri_ga.images import load_target_image
from tri_ga.operators import mutate_individual
from tri_ga.rasterizer import resolve_device
from tri_ga.representation import random_individual


@pytest.mark.parametrize("crossover", ["none", "uniform", "spatial"])
def test_tensor_ga_crossovers_preserve_budget_bounds_and_fixed_length(crossover: str) -> None:
    target = load_target_image("geometric", size=24)
    cfg = GAConfig(
        pop_size=8,
        max_evals=53,
        n_triangles=6,
        crossover=crossover,
        mut_mode="one_triangle",
        replacement="plus",
        seed=11,
        log_interval_gens=1,
    )
    result = run_ga(target, cfg=cfg, metric="l1", device="cpu")
    assert result.total_evals == 53
    assert result.extra["engine"] == "tensor"
    assert all(ind.n_triangles == 6 for ind in result.final_population)
    for ind in result.final_population:
        assert np.isfinite(ind.genes).all()
        assert (ind.genes[:, :9] >= 0.0).all() and (ind.genes[:, :9] <= 1.0).all()
        assert (ind.genes[:, 9] >= cfg.alpha_min).all() and (ind.genes[:, 9] <= cfg.alpha_max).all()
    best_curve = [row["best_err"] for row in result.history]
    assert all(after <= before + 1e-8 for before, after in zip(best_curve, best_curve[1:]))


def test_one_triangle_mutation_changes_exactly_one_parameter_row() -> None:
    rng = np.random.default_rng(123)
    individual = random_individual(12, rng=rng)
    before = individual.genes.copy()
    mutate_individual(
        individual,
        rng=rng,
        mut_mode="one_triangle",
        mut_rate=1.0,
        swap_prob=0.0,
        base_sigma=0.2,
    )
    changed_rows = np.any(individual.genes != before, axis=1)
    assert int(changed_rows.sum()) == 1


def test_legacy_plus_replacement_and_exact_partial_budget() -> None:
    target = load_target_image("circles", size=20)
    result = run_ga(
        target,
        GAConfig(
            pop_size=7,
            max_evals=31,
            n_triangles=5,
            tensor_ga=False,
            replacement="plus",
            mut_mode="one_triangle",
            seed=5,
            log_interval_gens=1,
        ),
    )
    assert result.total_evals == 31
    assert result.extra["engine"] == "legacy"
    best_curve = [row["best_err"] for row in result.history]
    assert all(after <= before + 1e-8 for before, after in zip(best_curve, best_curve[1:]))


def test_e2_includes_mutation_mode_and_plus_conditions(tmp_path: Path) -> None:
    args = build_parser().parse_args(
        [
            "--exp", "E2", "--device", "cpu", "--out-dir", str(tmp_path),
            "--size", "12", "--pop-size", "4", "--budget", "12", "--n-triangles", "3",
            "--seeds", "0", "--images", "geometric", "--e2-sweeps", "mut",
        ]
    )
    run_e2(args, resolve_device("cpu"), tmp_path)
    settings = set(pd.read_csv(tmp_path / "E2" / "runs.csv")["setting"])
    assert "one_triangle" in settings
    assert "plus_replacement" in settings


def test_e8_smoke_saves_snapshots_highres_and_figures(tmp_path: Path) -> None:
    args = build_parser().parse_args(
        [
            "--exp", "E8", "--device", "cpu", "--out-dir", str(tmp_path),
            "--size", "16", "--pop-size", "6", "--seeds", "0", "--images", "geometric",
            "--e8-budget", "24", "--e8-n-list", "3", "--e8-methods", "standard_ga", "lamarck_ga",
            "--e8-snapshots", "6", "12", "--e8-highres-size", "32",
            "--e8-local-steps", "1", "--e8-local-top-k", "1", "--e8-log-interval", "1",
        ]
    )
    run_e8(args, resolve_device("cpu"), tmp_path)
    runs = pd.read_csv(tmp_path / "E8" / "runs.csv")
    snapshots = pd.read_csv(tmp_path / "E8" / "snapshots.csv")
    assert set(runs["method"]) == {"standard_ga", "lamarck_ga"}
    assert len(runs) == 2
    assert set(snapshots["requested_evals"]) == {6, 12, 24}
    assert (snapshots["actual_evals"] <= 24).all()
    for relative in runs["highres_path"]:
        import cv2

        image = cv2.imread(str(tmp_path / "E8" / relative))
        assert image is not None and image.shape[:2] == (32, 32)
    generated = plot_e8(tmp_path)
    assert len(generated) == 2
    assert all(path.exists() for path in generated)
