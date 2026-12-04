"""Unit tests for pluggable normalized fitness metrics (self-distance 0, monotonicity, scale, autograd)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tri_ga.fitness import CORE_METRICS, FitnessEvaluator
from tri_ga.images import load_target_image


@pytest.mark.parametrize("metric", CORE_METRICS)
def test_self_distance_is_zero(metric: str) -> None:
    """Every metric must yield 0 error when rendered equals target."""
    target_np = load_target_image("geometric", size=64)
    target_t = torch.from_numpy(target_np)
    ev = FitnessEvaluator(target_t, metric=metric, device="cpu")
    err = float(ev.compute_error(target_t)[0].item())
    assert abs(err) < 1e-6, f"Expected self-distance ~0 for {metric}, got {err}"


@pytest.mark.parametrize("metric", CORE_METRICS)
def test_monotonicity_along_interpolation(metric: str) -> None:
    """Error must strictly increase as candidate moves further from target toward another image."""
    target_np = load_target_image("astronaut", size=64)
    other_np = load_target_image("geometric", size=64)
    target_t = torch.from_numpy(target_np)
    other_t = torch.from_numpy(other_np)

    alphas = [0.0, 0.05, 0.15, 0.30, 0.55, 0.80, 1.0]
    batch = torch.stack([(1.0 - a) * target_t + a * other_t for a in alphas], dim=0)

    ev = FitnessEvaluator(target_t, metric=metric, device="cpu")
    errs = ev.compute_error(batch).numpy()

    assert errs[0] < 1e-6
    for i in range(len(alphas) - 1):
        assert errs[i] < errs[i + 1], (
            f"Metric {metric} violated monotonicity at step {i}: {errs.tolist()}"
        )


@pytest.mark.parametrize("metric", CORE_METRICS)
def test_normalization_scale_and_differentiability(metric: str) -> None:
    """Metrics should stay in normalized ~[0, 1.5] scale across image sizes and support autograd."""
    t32 = torch.from_numpy(load_target_image("squares", size=32))
    t64 = torch.from_numpy(load_target_image("squares", size=64))
    gray32 = torch.full_like(t32, 0.5)
    gray64 = torch.full_like(t64, 0.5)

    ev32 = FitnessEvaluator(t32, metric=metric, lambda_n=0.002, device="cpu")
    ev64 = FitnessEvaluator(t64, metric=metric, lambda_n=0.002, device="cpu")

    e32 = float(ev32.compute_error(gray32)[0].item())
    e64 = float(ev64.compute_error(gray64)[0].item())
    assert 0.0 < e32 <= 1.5
    assert 0.0 < e64 <= 1.5
    # Normalized error stays O(1) rather than scaling by 4x when pixel count quadruples
    assert 0.5 <= (e64 / max(e32, 1e-6)) <= 1.5

    # Variable-length lambda_n penalty check
    err_t, fit_t = ev64.evaluate_rendered(gray64.unsqueeze(0), lengths=[25])
    assert abs(float(fit_t[0].item() - (err_t[0].item() + 0.002 * 25))) < 1e-6

    # Autograd differentiability check
    cand = gray64.clone().unsqueeze(0).requires_grad_(True)
    loss = ev64.compute_error(cand).sum()
    loss.backward()
    assert cand.grad is not None
    assert torch.isfinite(cand.grad).all()
    assert float(cand.grad.abs().sum().item()) > 0.0
