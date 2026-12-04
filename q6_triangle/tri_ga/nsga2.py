"""NSGA-II multi-objective optimization for (Approximation Error vs Triangle Count N)."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Sequence

import numpy as np
import torch

from .fitness import FitnessEvaluator
from .ga import EvaluationBudget, evaluate_population_batch
from .images import compute_mean_color
from .operators import apply_crossover, mutate_individual
from .representation import (
    ALPHA_MAX_DEFAULT,
    ALPHA_MIN_DEFAULT,
    Individual,
    random_individual,
)


@dataclass
class NSGA2Config:
    pop_size: int = 80
    max_evals: int = 16000
    n_min: int = 3
    n_max: int = 120
    crossover: str = "spatial"
    crossover_prob: float = 0.85
    mut_rate: float = 0.14
    base_sigma: float = 0.10
    sigma_schedule: str = "cosine"
    add_prob: float = 0.25
    del_prob: float = 0.25
    swap_prob: float = 0.15
    alpha_min: float = ALPHA_MIN_DEFAULT
    alpha_max: float = ALPHA_MAX_DEFAULT
    ssaa: int = 1
    seed: int = 0
    log_interval_gens: int = 5


@dataclass
class NSGA2Result:
    pareto_front: list[Individual]
    final_population: list[Individual]
    history: list[dict[str, Any]]
    total_evals: int
    elapsed_sec: float
    bg_color: list[float]


def _dominates(obj_a: tuple[float, float], obj_b: tuple[float, float]) -> bool:
    return (obj_a[0] <= obj_b[0] and obj_a[1] <= obj_b[1]) and (
        obj_a[0] < obj_b[0] or obj_a[1] < obj_b[1]
    )


def fast_non_dominated_sort(population: Sequence[Individual]) -> list[list[int]]:
    """Deb et al. (2002) fast non-dominated sort minimizing (err, n_triangles)."""
    m = len(population)
    objs = [ind.objectives if ind.objectives is not None else (float(ind.err), float(ind.n_triangles)) for ind in population]  # type: ignore[arg-type]

    dom_sets: list[list[int]] = [[] for _ in range(m)]
    dom_counts = [0] * m
    fronts: list[list[int]] = [[]]

    for p in range(m):
        for q in range(m):
            if p == q:
                continue
            if _dominates(objs[p], objs[q]):
                dom_sets[p].append(q)
            elif _dominates(objs[q], objs[p]):
                dom_counts[p] += 1
        if dom_counts[p] == 0:
            fronts[0].append(p)

    i = 0
    while i < len(fronts) and fronts[i]:
        next_front: list[int] = []
        for p in fronts[i]:
            for q in dom_sets[p]:
                dom_counts[q] -= 1
                if dom_counts[q] == 0:
                    next_front.append(q)
        if next_front:
            fronts.append(next_front)
        i += 1
    return fronts


def compute_crowding_distance(
    population: Sequence[Individual],
    front_indices: Sequence[int],
) -> dict[int, float]:
    """Compute crowding distance within a front, penalizing duplicate (err, N) clones."""
    k = len(front_indices)
    if k == 0:
        return {}
    if k <= 2:
        return {idx: float("inf") for idx in front_indices}

    distances: dict[int, float] = {idx: 0.0 for idx in front_indices}

    # De-duplicate identical objective pairs so a single N does not monopolize the front
    unique_indices: list[int] = []
    seen_keys: set[tuple[float, int]] = set()
    for idx in sorted(front_indices, key=lambda i: (float(population[i].err), population[i].n_triangles)):  # type: ignore[arg-type]
        key = (round(float(population[idx].err), 6), population[idx].n_triangles)  # type: ignore[arg-type]
        if key not in seen_keys:
            seen_keys.add(key)
            unique_indices.append(idx)

    if len(unique_indices) <= 2:
        for idx in unique_indices:
            distances[idx] = float("inf")
        return distances

    for obj_dim in (0, 1):
        sorted_u = sorted(unique_indices, key=lambda i: population[i].objectives[obj_dim])  # type: ignore[index]
        distances[sorted_u[0]] = float("inf")
        distances[sorted_u[-1]] = float("inf")
        v_min = float(population[sorted_u[0]].objectives[obj_dim])  # type: ignore[index]
        v_max = float(population[sorted_u[-1]].objectives[obj_dim])  # type: ignore[index]
        span = v_max - v_min
        if span <= 1e-12:
            continue
        for pos in range(1, len(sorted_u) - 1):
            idx = sorted_u[pos]
            if math.isinf(distances[idx]):
                continue
            prev_v = float(population[sorted_u[pos - 1]].objectives[obj_dim])  # type: ignore[index]
            next_v = float(population[sorted_u[pos + 1]].objectives[obj_dim])  # type: ignore[index]
            distances[idx] += (next_v - prev_v) / span

    return distances


import math


def _crowded_tournament(
    population: Sequence[Individual],
    ranks: dict[int, int],
    crowding: dict[int, float],
    rng: np.random.Generator,
) -> Individual:
    i, j = rng.choice(len(population), size=2, replace=False)
    ii, jj = int(i), int(j)
    ri, rj = ranks[ii], ranks[jj]
    if ri < rj:
        return population[ii]
    if rj < ri:
        return population[jj]
    if crowding[ii] >= crowding[jj]:
        return population[ii]
    return population[jj]


def extract_pareto_front(population: Sequence[Individual]) -> list[Individual]:
    """Return unique-N best non-dominated Pareto front sorted by increasing N."""
    fronts = fast_non_dominated_sort(population)
    if not fronts or not fronts[0]:
        return []
    best_by_n: dict[int, Individual] = {}
    for idx in fronts[0]:
        ind = population[idx]
        n = ind.n_triangles
        if n not in best_by_n or float(ind.err) < float(best_by_n[n].err):  # type: ignore[arg-type]
            best_by_n[n] = ind.copy()
    return [best_by_n[n] for n in sorted(best_by_n.keys())]


def run_nsga2(
    target_img: np.ndarray,
    cfg: NSGA2Config,
    metric: str = "l1",
    device: torch.device | str = "cpu",
    bg_color: np.ndarray | None = None,
) -> NSGA2Result:
    """Run NSGA-II minimizing (err, n_triangles) simultaneously."""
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

    # Stratify initial triangle counts across [n_min, n_max] for immediate front coverage
    init_ns = np.linspace(cfg.n_min, cfg.n_max, cfg.pop_size).round().astype(int)
    population = [
        random_individual(
            n_triangles=int(n_val),
            rng=rng,
            alpha_min=cfg.alpha_min,
            alpha_max=cfg.alpha_max,
            init_mode="multiscale",
            sigma_pos=cfg.base_sigma,
            sigma_color=cfg.base_sigma,
            sigma_alpha=cfg.base_sigma * 0.8,
            target_img=target_img,
        )
        for n_val in init_ns
    ]
    evaluate_population_batch(
        population, evaluator=evaluator, bg_color_t=bg_t, budget=budget, ssaa=cfg.ssaa
    )
    population = [ind for ind in population if ind.err is not None]

    # Maintain an external non-dominated archive across all generations so no discovered
    # Pareto-optimal point is ever forgotten due to finite pop_size discretization.
    archive = extract_pareto_front(population)
    history: list[dict[str, Any]] = []

    def _assign_ranks_and_crowding(pop: Sequence[Individual]) -> tuple[dict[int, int], dict[int, float]]:
        fronts = fast_non_dominated_sort(pop)
        ranks: dict[int, int] = {}
        crowding: dict[int, float] = {}
        for r_idx, front in enumerate(fronts):
            cd = compute_crowding_distance(pop, front)
            for idx in front:
                ranks[idx] = r_idx
                crowding[idx] = cd[idx]
        return ranks, crowding

    def _record(gen: int) -> None:
        errs = [float(ind.err) for ind in archive]  # type: ignore[arg-type]
        ns = [ind.n_triangles for ind in archive]
        history.append(
            {
                "generation": gen,
                "evals": budget.used,
                "elapsed_sec": time.perf_counter() - t0,
                "pareto_size": len(archive),
                "min_err": float(min(errs)) if errs else float("nan"),
                "min_n": int(min(ns)) if ns else 0,
                "max_n": int(max(ns)) if ns else 0,
            }
        )

    _record(gen=0)
    gen = 0

    while budget.can_spend():
        gen += 1
        progress = budget.used / float(max(1, cfg.max_evals))
        n_offspring = min(cfg.pop_size, budget.remaining)
        if n_offspring <= 0:
            break

        ranks, crowding = _assign_ranks_and_crowding(population)
        offspring: list[Individual] = []
        for _ in range(n_offspring):
            pa = _crowded_tournament(population, ranks, crowding, rng)
            pb = _crowded_tournament(population, ranks, crowding, rng)
            child = apply_crossover(
                parent_a=pa,
                parent_b=pb,
                method=cfg.crossover,
                rng=rng,
                crossover_prob=cfg.crossover_prob,
                fixed_length=False,
                n_min=cfg.n_min,
                n_max=cfg.n_max,
                freeze_shapes=False,
            )
            mutate_individual(
                child,
                rng=rng,
                progress=progress,
                mut_rate=cfg.mut_rate,
                base_sigma=cfg.base_sigma,
                sigma_schedule=cfg.sigma_schedule,
                variable_length=True,
                n_min=cfg.n_min,
                n_max=cfg.n_max,
                add_prob=cfg.add_prob,
                del_prob=cfg.del_prob,
                swap_prob=cfg.swap_prob,
                alpha_min=cfg.alpha_min,
                alpha_max=cfg.alpha_max,
                freeze_shapes=False,
            )
            offspring.append(child)

        evaluate_population_batch(
            offspring, evaluator=evaluator, bg_color_t=bg_t, budget=budget, ssaa=cfg.ssaa
        )
        valid_offspring = [ind for ind in offspring if ind.err is not None]

        combined = population + valid_offspring
        fronts = fast_non_dominated_sort(combined)
        next_pop: list[Individual] = []
        for front in fronts:
            if len(next_pop) + len(front) <= cfg.pop_size:
                next_pop.extend(combined[idx] for idx in front)
            else:
                cd = compute_crowding_distance(combined, front)
                sorted_front = sorted(front, key=lambda idx: cd[idx], reverse=True)
                rem = cfg.pop_size - len(next_pop)
                next_pop.extend(combined[idx] for idx in sorted_front[:rem])
                break

        population = next_pop
        archive = extract_pareto_front(archive + population)

        if gen % cfg.log_interval_gens == 0 or not budget.can_spend():
            _record(gen=gen)

    return NSGA2Result(
        pareto_front=archive,
        final_population=population,
        history=history,
        total_evals=budget.used,
        elapsed_sec=time.perf_counter() - t0,
        bg_color=bg_np.tolist(),
    )
