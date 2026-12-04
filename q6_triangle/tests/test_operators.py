"""Unit tests for genetic operators: value bounds, length constraints, spatial crossover, freeze_shapes."""

from __future__ import annotations

import numpy as np
import pytest

from tri_ga.operators import apply_crossover, mutate_individual
from tri_ga.representation import Individual, random_individual


@pytest.mark.parametrize("crossover_mode", ["none", "uniform", "spatial"])
@pytest.mark.parametrize("sigma_schedule", ["cosine", "constant", "self_adaptive"])
def test_operator_value_bounds_and_fixed_length(
    crossover_mode: str,
    sigma_schedule: str,
) -> None:
    """All crossovers and mutations must preserve [0, 1] and [alpha_min, alpha_max] bounds."""
    rng = np.random.default_rng(42)
    alpha_min, alpha_max = 0.08, 0.90
    fixed_n = 30

    pa = random_individual(fixed_n, rng=rng, alpha_min=alpha_min, alpha_max=alpha_max)
    pb = random_individual(fixed_n, rng=rng, alpha_min=alpha_min, alpha_max=alpha_max)

    for step in range(40):
        child = apply_crossover(
            pa,
            pb,
            method=crossover_mode,
            rng=rng,
            crossover_prob=1.0,
            fixed_length=True,
        )
        assert child.n_triangles == fixed_n
        mutate_individual(
            child,
            rng=rng,
            progress=step / 40.0,
            mut_rate=0.25,
            base_sigma=0.20,
            sigma_schedule=sigma_schedule,
            variable_length=False,
            alpha_min=alpha_min,
            alpha_max=alpha_max,
        )
        assert child.n_triangles == fixed_n
        assert np.isfinite(child.genes).all()
        assert (child.genes[:, :9] >= 0.0).all() and (child.genes[:, :9] <= 1.0).all()
        assert (child.genes[:, 9] >= alpha_min - 1e-6).all()
        assert (child.genes[:, 9] <= alpha_max + 1e-6).all()
        pa, pb = pb, child


def test_variable_length_bounds_and_freeze_shapes() -> None:
    """Variable-length operators stay within [n_min, n_max]; freeze_shapes leaves vertices untouched."""
    rng = np.random.default_rng(99)
    n_min, n_max = 4, 25
    pa = random_individual(6, rng=rng)
    pb = random_individual(20, rng=rng)

    lengths_seen = set()
    for _ in range(80):
        child = apply_crossover(
            pa, pb, method="spatial", rng=rng, crossover_prob=1.0, fixed_length=False, n_min=n_min, n_max=n_max
        )
        mutate_individual(
            child,
            rng=rng,
            variable_length=True,
            n_min=n_min,
            n_max=n_max,
            add_prob=0.5,
            del_prob=0.5,
        )
        assert n_min <= child.n_triangles <= n_max
        assert (child.genes[:, :9] >= 0.0).all() and (child.genes[:, :9] <= 1.0).all()
        lengths_seen.add(child.n_triangles)
        pa, pb = pb, child
    assert len(lengths_seen) >= 3

    # Test freeze_shapes=True invariant (E5b)
    template = random_individual(15, rng=rng)
    orig_shapes = template.genes[:, :6].copy()
    p1 = template.copy()
    p2 = template.copy()
    p2.genes[:, 6:9] = 1.0 - p2.genes[:, 6:9]

    for _ in range(30):
        c = apply_crossover(p1, p2, method="spatial", rng=rng, crossover_prob=1.0, freeze_shapes=True)
        mutate_individual(c, rng=rng, mut_rate=0.5, base_sigma=0.2, freeze_shapes=True)
        assert np.array_equal(c.genes[:, :6], orig_shapes)
        assert (c.genes[:, 6:9] >= 0.0).all() and (c.genes[:, 6:9] <= 1.0).all()
        p1 = c
    assert not np.allclose(p1.genes[:, 6:9], template.genes[:, 6:9])
