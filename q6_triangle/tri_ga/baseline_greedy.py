"""Greedy sequential layer-by-layer GA baseline (inspired by materials/triangleGA2.ipynb).

Splits the total evaluation budget evenly across N layers (t = 0 .. N-1). For layer t,
evolves a single-triangle population on top of the frozen canvas formed by layers 0 .. t-1,
selects the best triangle, composites it onto the canvas, and advances to layer t + 1.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np
import torch

from .fitness import FitnessEvaluator
from .ga import EvaluationBudget, GAResult
from .images import compute_mean_color
from .rasterizer import render_batch
from .representation import (
    ALPHA_MAX_DEFAULT,
    ALPHA_MIN_DEFAULT,
    GENE_DIM,
    Individual,
    clamp_genes_np,
    random_triangles_np,
)


@dataclass
class GreedyConfig:
    n_triangles: int = 50
    max_evals: int = 12000
    layer_pop_size: int = 40
    elite_count: int = 4
    fixed_alpha: float | None = 0.5  # Set 0.5 to mirror triangleGA2.ipynb, or None for variable alpha
    alpha_min: float = ALPHA_MIN_DEFAULT
    alpha_max: float = ALPHA_MAX_DEFAULT
    ssaa: int = 1
    seed: int = 0


@torch.no_grad()
def run_greedy_layer_ga(
    target_img: np.ndarray,
    cfg: GreedyConfig,
    metric: str = "l1",
    device: torch.device | str = "cpu",
    bg_color: np.ndarray | None = None,
) -> GAResult:
    """Run sequential 1-triangle-at-a-time greedy GA within exact max_evals budget."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    rng = np.random.default_rng(cfg.seed)

    bg_np = compute_mean_color(target_img) if bg_color is None else np.asarray(bg_color, dtype=np.float32)
    bg_t = torch.as_tensor(bg_np, dtype=torch.float32, device=dev)

    evaluator = FitnessEvaluator(
        target_img=torch.as_tensor(target_img, dtype=torch.float32, device=dev),
        metric=metric,
        lambda_n=0.0,
        device=dev,
    )
    budget = EvaluationBudget(cfg.max_evals)

    h, w = evaluator.height, evaluator.width
    canvas = bg_t.view(1, 1, 1, 3).expand(1, h, w, 3).clone()
    chosen_triangles: list[np.ndarray] = []
    history: list[dict[str, Any]] = []

    init_err = float(evaluator.compute_error(canvas)[0].item())
    history.append(
        {
            "generation": 0,
            "evals": 0,
            "elapsed_sec": 0.0,
            "best_fitness": init_err,
            "best_err": init_err,
            "mean_fitness": init_err,
            "best_n": 0,
            "mean_n": 0.0,
        }
    )

    a_min = cfg.fixed_alpha if cfg.fixed_alpha is not None else cfg.alpha_min
    a_max = cfg.fixed_alpha if cfg.fixed_alpha is not None else cfg.alpha_max

    for layer_idx in range(cfg.n_triangles):
        if not budget.can_spend():
            break
        layers_left = cfg.n_triangles - layer_idx
        layer_budget = max(1, budget.remaining // layers_left)
        pop_n = min(cfg.layer_pop_size, layer_budget)

        # Initialize single-triangle candidates (pop_n, 10)
        genes = random_triangles_np(
            pop_n, rng=rng, alpha_min=a_min, alpha_max=a_max, init_mode="multiscale"
        )
        if cfg.fixed_alpha is not None:
            genes[:, 9] = float(cfg.fixed_alpha)

        spent_this_layer = 0
        best_tri = genes[0].copy()
        best_layer_err = float("inf")
        step = 0

        while spent_this_layer < layer_budget and budget.can_spend():
            batch_n = min(len(genes), layer_budget - spent_this_layer, budget.remaining)
            if batch_n <= 0:
                break
            batch_genes = genes[:batch_n]
            tri_t = torch.from_numpy(batch_genes).to(dev).unsqueeze(1)  # (B, 1, 10)
            rendered = render_batch(
                triangles=tri_t,
                height=h,
                width=w,
                bg_color=bg_t,
                ssaa=cfg.ssaa,
                soft=False,
                initial_canvas=canvas,
            )
            errs = evaluator.compute_error(rendered).cpu().numpy()
            budget.consume(batch_n)
            spent_this_layer += batch_n

            order = np.argsort(errs)
            if float(errs[order[0]]) < best_layer_err:
                best_layer_err = float(errs[order[0]])
                best_tri = batch_genes[order[0]].copy()

            if spent_this_layer >= layer_budget or not budget.can_spend():
                break

            # Evolve single-triangle population for next mini-generation
            elite_k = min(max(1, cfg.elite_count), batch_n)
            elites = batch_genes[order[:elite_k]].copy()
            n_children = max(1, min(pop_n - elite_k, layer_budget - spent_this_layer))
            parent_pool = batch_genes[order[: max(2, batch_n // 2)]]

            pa_idx = rng.integers(0, len(parent_pool), size=n_children)
            pb_idx = rng.integers(0, len(parent_pool), size=n_children)
            mask = rng.random((n_children, GENE_DIM)) < 0.5
            children = np.where(mask, parent_pool[pa_idx], parent_pool[pb_idx]).copy()

            sigma = 0.12 * (0.3 + 0.7 * max(0.0, 1.0 - spent_this_layer / float(max(1, layer_budget))))
            mut_mask = (rng.random((n_children, GENE_DIM)) < 0.45).astype(np.float32)
            children += rng.normal(0.0, sigma, size=(n_children, GENE_DIM)).astype(np.float32) * mut_mask
            clamp_genes_np(children, alpha_min=a_min, alpha_max=a_max, inplace=True)
            if cfg.fixed_alpha is not None:
                children[:, 9] = float(cfg.fixed_alpha)

            genes = np.concatenate([elites, children], axis=0)
            step += 1

        chosen_triangles.append(best_tri)
        # Update frozen canvas with chosen triangle
        best_tri_t = torch.from_numpy(best_tri).to(dev).view(1, 1, GENE_DIM)
        canvas = render_batch(
            triangles=best_tri_t,
            height=h,
            width=w,
            bg_color=bg_t,
            ssaa=cfg.ssaa,
            soft=False,
            initial_canvas=canvas,
        )
        cur_err = float(evaluator.compute_error(canvas)[0].item())
        history.append(
            {
                "generation": layer_idx + 1,
                "evals": budget.used,
                "elapsed_sec": time.perf_counter() - t0,
                "best_fitness": cur_err,
                "best_err": cur_err,
                "mean_fitness": cur_err,
                "best_n": len(chosen_triangles),
                "mean_n": float(len(chosen_triangles)),
            }
        )

    if chosen_triangles:
        final_genes = np.stack(chosen_triangles, axis=0).astype(np.float32)
    else:
        final_genes = np.zeros((0, GENE_DIM), dtype=np.float32)

    best_ind = Individual(
        genes=final_genes,
        err=history[-1]["best_err"],
        fitness=history[-1]["best_fitness"],
        objectives=(history[-1]["best_err"], len(chosen_triangles)),
    )
    return GAResult(
        best_individual=best_ind,
        final_population=[best_ind],
        history=history,
        total_evals=budget.used,
        elapsed_sec=time.perf_counter() - t0,
        bg_color=bg_np.tolist(),
    )
