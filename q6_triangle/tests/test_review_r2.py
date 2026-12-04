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
