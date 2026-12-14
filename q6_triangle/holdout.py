"""E5c: fit only the centre of each 3×3 block and test the other eight pixels.

Run from q6_triangle: python holdout.py --out-dir results/E5c
No averaged downsampling: the 32² training lattice is a subset of the 96² grid.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from tri_ga.ga import GAConfig, run_ga
from tri_ga.images import compute_mean_color, load_target_image
from tri_ga.rasterizer import render_individual

IMAGES = ("coffee", "circles")
METRICS = ("l1", "saliency_l1")
SEEDS = range(100, 105)
TRAIN_SIZE = 32
N_TRIANGLES = 25
POPULATION = 32
BUDGET = 8000


def split_pixels(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return a detached training grid and the complementary test mask."""
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or any(n % 3 for n in rgb.shape[:2]):
        raise ValueError("Expected an RGB image with both dimensions multiples of three")
    test = np.ones(rgb.shape[:2], dtype=bool)
    test[1::3, 1::3] = False
    return rgb[1::3, 1::3].copy(), test


def expand(grid: np.ndarray) -> np.ndarray:
    """Nearest-centre interpolation at the test resolution."""
    return grid.repeat(3, axis=0).repeat(3, axis=1)


def fit(train: np.ndarray, metric: str, seed: int, budget: int = BUDGET):
    """Only the observed RGB samples enter GA fitness, saliency and background."""
    cfg = GAConfig(
        pop_size=POPULATION, n_triangles=N_TRIANGLES, max_evals=budget,
        crossover="spatial", mut_mode="one_triangle", replacement="plus",
        seed=seed, compile_mode="off",
    )
    bg = compute_mean_color(train)
    result = run_ga(train, cfg=cfg, metric=metric, device="cpu", bg_color=bg)
    if result.total_evals != budget:
        raise RuntimeError(f"Used {result.total_evals} evaluations, expected {budget}")
    h, w = train.shape[:2]
    individual = result.best_individual
    # The normalized centres (3i+1.5)/(3n) and (i+0.5)/n coincide.
    pred = render_individual(individual, 3*h, 3*w, bg, device="cpu").numpy()
    coarse = render_individual(individual, h, w, bg, device="cpu").numpy()
    np.testing.assert_allclose(pred[1::3, 1::3], coarse, rtol=0, atol=1e-6)
    return pred, coarse, result


def mae(pred: np.ndarray, reference: np.ndarray) -> float:
    return float(np.abs(pred - reference).mean(dtype=np.float64))


def run(out_dir: Path) -> None:
    torch.set_num_threads(1)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for image in IMAGES:
        rgb = load_target_image(image, size=3 * TRAIN_SIZE)
        train, test = split_pixels(rgb)
        for seed in SEEDS:
            for metric in METRICS:
                pred, coarse, result = fit(train, metric, seed)
                row = dict(
                    image=image, seed=seed, train_metric=metric,
                    n_triangles=result.best_individual.n_triangles, total_evals=result.total_evals,
                    train_pixels=int((~test).sum()), test_pixels=int(test.sum()),
                    train_l1=mae(coarse, train),
                    test_l1=mae(pred[test], rgb[test]),
                    repeated_fit_l1=mae(expand(coarse)[test], rgb[test]),
                    nearest_input_l1=mae(expand(train)[test], rgb[test]),
                )
                print(row, flush=True)
                rows.append(row)
    with (out_dir / "runs.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    run(parser.parse_args().out_dir)
