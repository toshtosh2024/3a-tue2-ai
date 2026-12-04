"""Integration smoke tests for GA, NSGA-II, Greedy baseline, Memetic/Adam, and IEC."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from iec import iec_init, iec_step
from tri_ga.baseline_greedy import GreedyConfig, run_greedy_layer_ga
from tri_ga.ga import GAConfig, run_ga
from tri_ga.images import load_target_image
from tri_ga.memetic import AdamConfig, run_adam_soft, run_memetic_ga
from tri_ga.nsga2 import NSGA2Config, run_nsga2


def test_budget_fairness_and_improvement_across_algorithms() -> None:
    """GA (different pop sizes), Greedy, Adam, and Memetic must strictly honor max_evals and reduce error."""
    target = load_target_image("geometric", size=32)
    budget = 160

    # GA with pop=16 vs pop=32 under identical budget=160
    res_p16 = run_ga(target, GAConfig(pop_size=16, max_evals=budget, n_triangles=12, seed=0), metric="l1")
    res_p32 = run_ga(target, GAConfig(pop_size=32, max_evals=budget, n_triangles=12, seed=0), metric="l1")
    assert res_p16.total_evals == budget
    assert res_p32.total_evals == budget
    assert res_p16.best_individual.err < res_p16.history[0]["best_err"]  # type: ignore[operator]

    # Greedy layer-by-layer baseline
    res_greedy = run_greedy_layer_ga(
        target,
        GreedyConfig(n_triangles=8, max_evals=budget, layer_pop_size=10, seed=0),
        metric="l1",
    )
    assert res_greedy.total_evals == budget
    assert res_greedy.best_individual.err < res_greedy.history[0]["best_err"]  # type: ignore[operator]

    # Soft rasterize + Adam
    res_adam = run_adam_soft(
        target,
        AdamConfig(n_triangles=10, max_evals=60, n_restarts=2, lr=0.06, seed=0, log_interval=10),
        metric="l1",
    )
    assert res_adam.total_evals == 60
    assert res_adam.best_individual.err < res_adam.history[0]["best_err"]  # type: ignore[operator]

    # Memetic GA (Lamarck vs Baldwin)
    m_cfg = GAConfig(pop_size=12, max_evals=120, n_triangles=10, seed=1, log_interval_gens=1)
    res_lam = run_memetic_ga(target, m_cfg, mode="lamarck", local_steps=2, local_top_k=2, metric="l1")
    res_bal = run_memetic_ga(target, m_cfg, mode="baldwin", local_steps=2, local_top_k=2, metric="l1")
    assert res_lam.total_evals <= 120
    assert res_bal.total_evals <= 120
    assert np.isfinite(res_lam.best_individual.err)  # type: ignore[arg-type]
    assert np.isfinite(res_bal.best_individual.err)  # type: ignore[arg-type]


def test_nsga2_pareto_non_domination() -> None:
    """NSGA-II should return a sorted non-dominated Pareto front within [n_min, n_max]."""
    target = load_target_image("circles", size=32)
    cfg = NSGA2Config(pop_size=20, max_evals=120, n_min=3, n_max=20, seed=3)
    res = run_nsga2(target, cfg=cfg, metric="l1")

    assert res.total_evals == 120
    assert len(res.pareto_front) >= 2
    # Since pareto_front is sorted by strictly increasing N, err must strictly decrease!
    for a, b in zip(res.pareto_front[:-1], res.pareto_front[1:]):
        assert a.n_triangles < b.n_triangles
        assert float(a.err) > float(b.err)  # type: ignore[arg-type]


def test_iec_init_and_step(tmp_path: Path) -> None:
    """IEC init and step should create HTML gallery, candidate PNGs, and advance generation."""
    sdir = tmp_path / "iec_session"
    m0 = iec_init(session_dir=sdir, image="geometric", size=32, pop_size=9, n_triangles=12, seed=7)
    assert m0["generation"] == 0
    assert (sdir / "index.html").exists()
    assert (sdir / "state.json").exists()
    assert (sdir / "gen_000" / "cand_8.png").exists()

    m1 = iec_step(session_dir=sdir, selected="1,4")
    assert m1["generation"] == 1
    assert (sdir / "gen_001" / "grid.png").exists()
    assert len(m1["candidates"]) == 9
