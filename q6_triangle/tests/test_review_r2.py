"""Regression tests for the second review additions."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

from bench import build_parser as build_bench_parser
from iec import iec_init, iec_step
from run_exp import build_parser as build_exp_parser
from tri_ga.rasterizer import render_equivalence
from tri_ga.representation import random_individual


def test_compile_cli_switches_are_exposed() -> None:
    exp_args = build_exp_parser().parse_args(["--exp", "E1", "--compile", "off", "--compile-mode", "default"])
    assert exp_args.compile == "off"
    assert exp_args.compile_mode == "default"
    bench_args = build_bench_parser().parse_args(["--compile", "off", "--check-equivalence"])
    assert bench_args.compile == "off"
    assert bench_args.check_equivalence


def test_iec_init_from_preserves_seed_and_records_selection_history(tmp_path: Path) -> None:
    source = random_individual(5, rng=__import__("numpy").random.default_rng(9))
    source_path = tmp_path / "seed.json"
    source.save_json(source_path)
    session = tmp_path / "iec"
    manifest = iec_init(
        session_dir=session,
        image="geometric",
        size=24,
        pop_size=4,
        n_triangles=10,
        init_from=source_path,
        init_mutation_strength=0.03,
        seed=4,
        compile_mode="off",
    )
    assert manifest["candidates"][0]["genes"] == source.to_dict()["genes"]
    assert manifest["config"]["init_from"] == str(source_path)
    assert json.loads((session / "history.json").read_text()) == []

    iec_step(session, selected="0,2", compile_mode="off")
    history = json.loads((session / "history.json").read_text())
    assert history[0]["generation"] == 0
    assert history[0]["selected"] == [0, 2]
    assert len(history[0]["candidate_l1"]) == 4
    assert all(value >= 0.0 for value in history[0]["candidate_l1"])


@pytest.mark.skipif(os.environ.get("RUN_COMPILE_TESTS") != "1", reason="torch.compile checks are opt-in on CPU")
def test_compiled_hard_renderer_matches_eager() -> None:
    # Largely non-axis-aligned triangles exercise the edge predicate fused by Inductor.
    gen = torch.Generator().manual_seed(19)
    triangles = torch.rand((3, 5, 10), generator=gen)
    triangles[..., 9] = triangles[..., 9] * 0.8 + 0.1
    stats = render_equivalence(triangles, 32, 32, torch.tensor([0.3, 0.4, 0.5]))
    assert stats["mean_abs_diff"] < 1e-3
    assert stats["pixel_fraction_over_threshold"] < 0.005


def test_tensor_ga_pads_partial_generation_to_fixed_evaluation_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    """The final three real offspring still use the pop-size render signature."""
    import numpy as np
    import tri_ga.ga as ga_module
    from tri_ga.ga import GAConfig, run_ga
    from tri_ga.images import load_target_image

    observed_batch_sizes: list[int] = []
    original = ga_module.render_batch

    def tracked_render(batch: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        observed_batch_sizes.append(int(batch.shape[0]))
        return original(batch, *args, **kwargs)

    monkeypatch.setattr(ga_module, "render_batch", tracked_render)
    cfg = GAConfig(pop_size=8, max_evals=53, n_triangles=4, seed=3, compile_mode="off")
    result = run_ga(load_target_image("geometric", size=20), cfg, metric="l1")
    assert result.total_evals == 53
    assert observed_batch_sizes
    assert set(observed_batch_sizes) == {8}


def test_baldwin_plus_never_refines_identical_genotype_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    """Baldwinian memetic GA with plus replacement must not waste budget re-refining unchanged elites."""
    import tri_ga.memetic as memetic_module
    from tri_ga.ga import GAConfig
    from tri_ga.images import load_target_image

    seen_gene_blobs: list[bytes] = []
    original_refine = memetic_module._local_adam_refinement

    def tracked_refine(individuals: list, *args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        for ind in individuals:
            blob = ind.genes.tobytes()
            assert blob not in seen_gene_blobs, "Baldwin local search re-ran on identical unchanged genotype!"
            seen_gene_blobs.append(blob)
        return original_refine(individuals, *args, **kwargs)

    monkeypatch.setattr(memetic_module, "_local_adam_refinement", tracked_refine)
    target = load_target_image("geometric", size=20)
    cfg = GAConfig(pop_size=6, max_evals=90, n_triangles=5, replacement="plus", seed=2, log_interval_gens=1)
    res = memetic_module.run_memetic_ga(
        target, cfg=cfg, mode="baldwin", local_steps=2, local_top_k=2, metric="l1"
    )
    assert len(seen_gene_blobs) >= 4
    assert res.extra["best_plastic_err"] <= res.extra["best_geno_err"] + 1e-8


def test_e2_mutation_sweep_has_no_duplicate_configs_under_production_flags(tmp_path: Path) -> None:
    """Passing --mut-mode one_triangle --replacement plus must still keep all E2 mutation settings distinct."""
    import pandas as pd
    from run_exp import run_e2
    from tri_ga.rasterizer import resolve_device

    args = build_exp_parser().parse_args(
        [
            "--exp", "E2", "--device", "cpu", "--out-dir", str(tmp_path),
            "--size", "12", "--pop-size", "4", "--budget", "12", "--n-triangles", "3",
            "--seeds", "0", "--images", "geometric", "--e2-sweeps", "mut",
            "--mut-mode", "one_triangle", "--replacement", "plus",
        ]
    )
    run_e2(args, resolve_device("cpu"), tmp_path)
    runs = pd.read_csv(tmp_path / "E2" / "runs.csv")
    assert len(runs["setting"].unique()) == 8
    assert {"one_triangle", "plus_replacement", "one_triangle_plus"} <= set(runs["setting"])
