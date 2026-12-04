"""Budget-fair genetic algorithms for fixed- and variable-length triangle images.

Fixed-length populations use a device-resident tensor engine.  The legacy
``Individual`` engine remains the reference path for variable-length genomes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable, Sequence

import numpy as np
import torch

from .fitness import FitnessEvaluator
from .images import compute_mean_color
from .operators import apply_crossover, mutate_individual, tournament_select
from .rasterizer import render_batch, render_individual
from .representation import (
    ALPHA_MAX_DEFAULT,
    ALPHA_MIN_DEFAULT,
    Individual,
    pack_population,
    random_individual,
)

CheckpointCallback = Callable[[int, Individual], None]


@dataclass
class GAConfig:
    pop_size: int = 60
    max_evals: int = 12000
    n_triangles: int = 50
    variable_length: bool = False
    n_min: int = 3
    n_max: int = 120
    init_n_min: int | None = None
    init_n_max: int | None = None
    elite_count: int = 2
    tournament_size: int = 3
    crossover: str = "spatial"  # "none", "uniform", "spatial"
    crossover_prob: float = 0.85
    mut_rate: float = 0.12
    mut_mode: str = "per_triangle"  # "per_triangle", "one_triangle"
    replacement: str = "generational"  # "generational", "plus"
    base_sigma: float = 0.10
    sigma_schedule: str = "cosine"  # "cosine", "constant", "self_adaptive"
    add_prob: float = 0.18
    del_prob: float = 0.18
    swap_prob: float = 0.15
    alpha_min: float = ALPHA_MIN_DEFAULT
    alpha_max: float = ALPHA_MAX_DEFAULT
    init_mode: str = "multiscale"
    ssaa: int = 1
    freeze_shapes: bool = False
    seed: int = 0
    log_interval_gens: int = 5
    tensor_ga: bool = True
    compile_mode: str = "auto"  # auto: CUDA only; on/off override
    compile_backend_mode: str = "default"


@dataclass
class GAResult:
    best_individual: Individual
    final_population: list[Individual]
    history: list[dict[str, Any]]
    total_evals: int
    elapsed_sec: float
    bg_color: list[float]
    extra: dict[str, Any] = field(default_factory=dict)


class EvaluationBudget:
    """Track the exact number of newly evaluated candidate individuals."""

    def __init__(self, max_evals: int) -> None:
        self.max_evals = int(max_evals)
        self.used = 0

    @property
    def remaining(self) -> int:
        return max(0, self.max_evals - self.used)

    def can_spend(self) -> bool:
        return self.used < self.max_evals

    def consume(self, count: int) -> None:
        self.used += int(count)


@torch.no_grad()
def evaluate_population_batch(
    individuals: Sequence[Individual],
    evaluator: FitnessEvaluator,
    bg_color_t: torch.Tensor,
    budget: EvaluationBudget | None = None,
    ssaa: int = 1,
    compile_mode: str = "off",
    compile_backend_mode: str = "default",
) -> list[Individual]:
    """Evaluate unevaluated legacy Individuals up to the remaining budget."""
    pending = [ind for ind in individuals if ind.fitness is None]
    if budget is not None:
        if budget.remaining <= 0:
            return []
        pending = pending[: budget.remaining]
    if not pending:
        return []

    genes_t, mask_t, lengths_t = pack_population(pending, device=evaluator.device)
    rendered = render_batch(
        genes_t,
        height=evaluator.height,
        width=evaluator.width,
        bg_color=bg_color_t,
        valid_mask=mask_t,
        ssaa=ssaa,
        soft=False,
        compile_mode=compile_mode,
        compile_backend_mode=compile_backend_mode,
    )
    errs_t, fits_t = evaluator.evaluate_rendered(rendered, lengths=lengths_t)
    errs_np = errs_t.cpu().numpy()
    fits_np = fits_t.cpu().numpy()
    for ind, err_v, fit_v in zip(pending, errs_np, fits_np):
        ind.err = float(err_v)
        ind.fitness = float(fit_v)
        ind.objectives = (float(err_v), float(ind.n_triangles))
    if budget is not None:
        budget.consume(len(pending))
    return pending


def _init_population(
    cfg: GAConfig,
    rng: np.random.Generator,
    target_np: np.ndarray,
    template_individual: Individual | None = None,
) -> list[Individual]:
    pop: list[Individual] = []
    if template_individual is not None:
        base = template_individual.copy(reset_eval=True)
        base.clamp_(alpha_min=cfg.alpha_min, alpha_max=cfg.alpha_max)
        pop.append(base)
        for i in range(1, cfg.pop_size):
            cand = base.copy(reset_eval=True)
            if cfg.freeze_shapes:
                if i < cfg.pop_size // 2:
                    noise = rng.normal(0.0, 0.20, size=(cand.n_triangles, 4)).astype(np.float32)
                    cand.genes[:, 6:10] += noise
                else:
                    cand.genes[:, 6:9] = rng.uniform(0.0, 1.0, size=(cand.n_triangles, 3)).astype(np.float32)
                    cand.genes[:, 9] = rng.uniform(
                        cfg.alpha_min, cfg.alpha_max, size=(cand.n_triangles,)
                    ).astype(np.float32)
                cand.clamp_(alpha_min=cfg.alpha_min, alpha_max=cfg.alpha_max)
            else:
                mutate_individual(
                    cand,
                    rng=rng,
                    progress=0.0,
                    mut_rate=max(0.25, cfg.mut_rate),
                    mut_mode=cfg.mut_mode,
                    base_sigma=cfg.base_sigma,
                    sigma_schedule="constant",
                    variable_length=cfg.variable_length,
                    n_min=cfg.n_min,
                    n_max=cfg.n_max,
                    alpha_min=cfg.alpha_min,
                    alpha_max=cfg.alpha_max,
                )
            pop.append(cand)
        return pop

    for _ in range(cfg.pop_size):
        if cfg.variable_length:
            lo = cfg.init_n_min if cfg.init_n_min is not None else cfg.n_min
            hi = cfg.init_n_max if cfg.init_n_max is not None else min(
                cfg.n_max, max(cfg.n_min + 1, cfg.n_triangles)
            )
            n_tri = int(rng.integers(lo, hi + 1))
        else:
            n_tri = cfg.n_triangles
        pop.append(
            random_individual(
                n_triangles=n_tri,
                rng=rng,
                alpha_min=cfg.alpha_min,
                alpha_max=cfg.alpha_max,
                init_mode=cfg.init_mode,
                sigma_pos=cfg.base_sigma,
                sigma_color=cfg.base_sigma,
                sigma_alpha=cfg.base_sigma * 0.8,
                target_img=target_np,
            )
        )
    return pop


def _validate_config(cfg: GAConfig) -> None:
    if cfg.pop_size < 1 or cfg.max_evals < 1 or cfg.n_triangles < 1:
        raise ValueError("pop_size, max_evals, and n_triangles must be positive")
    if cfg.crossover not in {"none", "uniform", "spatial"}:
        raise ValueError(f"Unknown crossover '{cfg.crossover}'")
    if cfg.mut_mode not in {"per_triangle", "one_triangle"}:
        raise ValueError(f"Unknown mut_mode '{cfg.mut_mode}'")
    if cfg.replacement not in {"generational", "plus"}:
        raise ValueError(f"Unknown replacement '{cfg.replacement}'")
    if cfg.sigma_schedule not in {"cosine", "decay", "constant", "self_adaptive"}:
        raise ValueError(f"Unknown sigma_schedule '{cfg.sigma_schedule}'")


def _gather_rows(values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather population rows from (P,N,D) with indices of shape (K,) or (K,N)."""
    if indices.ndim == 1:
        return values.index_select(0, indices)
    return torch.gather(values, 1, indices.unsqueeze(-1).expand(-1, -1, values.shape[-1]))


def _tensor_tournament(
    fitness: torch.Tensor, count: int, tournament_size: int, generator: torch.Generator
) -> torch.Tensor:
    # Legacy selection samples without replacement. Random-key top-k preserves that
    # rule while selecting every tournament in one device operation.
    pop_n = fitness.shape[0]
    k = min(max(1, tournament_size), pop_n)
    keys = torch.rand((count, pop_n), device=fitness.device, generator=generator)
    candidates = keys.topk(k, dim=1, largest=False).indices
    cand_fit = fitness[candidates]
    winners = cand_fit.argmin(dim=1)
    return candidates.gather(1, winners[:, None]).squeeze(1)


def _tensor_spatial_crossover(
    parent_a: torch.Tensor,
    parent_b: torch.Tensor,
    generator: torch.Generator,
    freeze_shapes: bool,
) -> torch.Tensor:
    """Batch the fixed-N spatial half-plane crossover without child loops."""
    count, n, _ = parent_a.shape
    p0 = 0.15 + 0.70 * torch.rand((count, 1, 2), device=parent_a.device, generator=generator)
    theta = 2.0 * math.pi * torch.rand((count, 1), device=parent_a.device, generator=generator)
    normal = torch.stack((torch.cos(theta), torch.sin(theta)), dim=-1)

    ca = parent_a[..., :6].reshape(count, n, 3, 2).mean(dim=2)
    proj_a = ((ca - p0) * normal).sum(dim=-1)
    if freeze_shapes:
        child = parent_a.clone()
        take_b = proj_a < 0.0
        child[..., 6:10] = torch.where(take_b[..., None], parent_b[..., 6:10], parent_a[..., 6:10])
        return child

    cb = parent_b[..., :6].reshape(count, n, 3, 2).mean(dim=2)
    proj_b = ((cb - p0) * normal).sum(dim=-1)
    candidates = torch.cat((parent_a, parent_b), dim=1)
    chosen = torch.cat((proj_a >= 0.0, proj_b < 0.0), dim=1)
    distance = torch.cat((proj_a.abs(), proj_b.abs()), dim=1)

    # Chosen rows always outrank unchosen rows. If overfull, retain the chosen
    # rows farthest from the seam; if underfull, fill with the closest unchosen.
    priority = torch.where(chosen, 3.0 + distance, 1.0 - distance)
    selected = priority.topk(n, dim=1, largest=True).indices
    ranks_a = (torch.arange(n, device=parent_a.device, dtype=parent_a.dtype) + 0.25) / float(n)
    ranks_b = (torch.arange(n, device=parent_a.device, dtype=parent_a.dtype) + 0.75) / float(n)
    ranks = torch.cat((ranks_a, ranks_b)).expand(count, -1)
    selected_ranks = ranks.gather(1, selected)
    selected = selected.gather(1, selected_ranks.argsort(dim=1))
    return _gather_rows(candidates, selected)


def _tensor_crossover(
    genes: torch.Tensor,
    sigma: torch.Tensor,
    parent_a_idx: torch.Tensor,
    parent_b_idx: torch.Tensor,
    cfg: GAConfig,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    pa = genes.index_select(0, parent_a_idx)
    pb = genes.index_select(0, parent_b_idx)
    child_sigma = 0.5 * (sigma.index_select(0, parent_a_idx) + sigma.index_select(0, parent_b_idx))
    if cfg.crossover == "none":
        return pa.clone(), child_sigma
    if cfg.crossover == "uniform":
        pick_b = torch.rand(pa.shape[:2], device=pa.device, generator=generator) < 0.5
        if cfg.freeze_shapes:
            child = pa.clone()
            child[..., 6:10] = torch.where(pick_b[..., None], pb[..., 6:10], pa[..., 6:10])
        else:
            child = torch.where(pick_b[..., None], pb, pa)
    else:
        child = _tensor_spatial_crossover(pa, pb, generator, cfg.freeze_shapes)
    apply_cross = torch.rand((pa.shape[0], 1, 1), device=pa.device, generator=generator) <= cfg.crossover_prob
    return torch.where(apply_cross, child, pa), child_sigma


def _tensor_mutate(
    genes: torch.Tensor,
    sigma: torch.Tensor,
    cfg: GAConfig,
    progress: float,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    count, n, _ = genes.shape
    device = genes.device

    if cfg.sigma_schedule == "self_adaptive":
        tau = 1.0 / math.sqrt(max(2.0 * n, 4.0))
        sigma = (sigma * torch.exp(tau * torch.randn(sigma.shape, device=device, generator=generator))).clamp(
            torch.tensor([0.005, 0.005, 0.005], device=device),
            torch.tensor([0.35, 0.35, 0.30], device=device),
        )
        sig_pos, sig_col, sig_alp = sigma[:, 0], sigma[:, 1], sigma[:, 2]
    else:
        if cfg.sigma_schedule in {"cosine", "decay"}:
            factor = 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
        else:
            factor = 1.0
        sig_pos = torch.full((count,), cfg.base_sigma * factor, device=device)
        sig_col = torch.full((count,), cfg.base_sigma * factor, device=device)
        sig_alp = torch.full((count,), cfg.base_sigma * 0.8 * factor, device=device)

    # Drawing-order move remains independent of parameter mutation, matching the
    # legacy operator for both mutation modes.
    if not cfg.freeze_shapes and n >= 2 and cfg.swap_prob > 0.0:
        do_move = torch.rand((count,), device=device, generator=generator) < cfg.swap_prob
        src = torch.randint(n, (count,), device=device, generator=generator)
        dst = torch.randint(n, (count,), device=device, generator=generator)
        do_move &= src != dst
        positions = torch.arange(n, device=device).expand(count, n)
        gather_idx = positions.clone()
        right = src < dst
        left = src > dst
        gather_idx = torch.where(right[:, None] & (positions >= src[:, None]) & (positions < dst[:, None]), positions + 1, gather_idx)
        gather_idx = torch.where(right[:, None] & (positions == dst[:, None]), src[:, None], gather_idx)
        gather_idx = torch.where(left[:, None] & (positions > dst[:, None]) & (positions <= src[:, None]), positions - 1, gather_idx)
        gather_idx = torch.where(left[:, None] & (positions == dst[:, None]), src[:, None], gather_idx)
        moved = _gather_rows(genes, gather_idx)
        genes = torch.where(do_move[:, None, None], moved, genes)

    if cfg.mut_mode == "one_triangle":
        selected = torch.randint(n, (count, 1), device=device, generator=generator)
        tri_mask = torch.zeros((count, n), dtype=torch.bool, device=device).scatter_(1, selected, True)
    else:
        tri_mask = torch.rand((count, n), device=device, generator=generator) < cfg.mut_rate
        missing = ~tri_mask.any(dim=1)
        selected = torch.randint(n, (count, 1), device=device, generator=generator)
        tri_mask.scatter_(1, selected, tri_mask.gather(1, selected) | missing[:, None])

    heavy = torch.where(
        torch.rand((count, n), device=device, generator=generator) < 0.15,
        torch.tensor(2.5, device=device),
        torch.tensor(1.0, device=device),
    )
    active_scale = tri_mask.to(genes.dtype) * heavy

    if not cfg.freeze_shapes:
        rigid = torch.rand((count, n), device=device, generator=generator) < 0.20
        coord_active = torch.rand((count, n, 6), device=device, generator=generator) < 0.65
        no_coord = ~coord_active.any(dim=2)
        forced_coord = torch.randint(6, (count, n, 1), device=device, generator=generator)
        coord_active.scatter_(2, forced_coord, coord_active.gather(2, forced_coord) | no_coord[..., None])
        free_delta = torch.randn((count, n, 6), device=device, generator=generator)
        free_delta *= sig_pos[:, None, None] * coord_active * active_scale[..., None]
        shift = torch.randn((count, n, 1, 2), device=device, generator=generator)
        shift *= sig_pos[:, None, None, None] * 0.7 * active_scale[..., None, None]
        rigid_delta = shift.expand(-1, -1, 3, -1).reshape(count, n, 6)
        genes[..., :6] += torch.where(rigid[..., None], rigid_delta, free_delta)

    col_prob = 0.85 if cfg.freeze_shapes else 0.55
    col_active = torch.rand((count, n, 3), device=device, generator=generator) < col_prob
    if cfg.freeze_shapes:
        no_color = ~col_active.any(dim=2)
        forced_color = torch.randint(3, (count, n, 1), device=device, generator=generator)
        col_active.scatter_(2, forced_color, col_active.gather(2, forced_color) | no_color[..., None])
    genes[..., 6:9] += (
        torch.randn((count, n, 3), device=device, generator=generator)
        * sig_col[:, None, None]
        * col_active
        * active_scale[..., None]
    )
    alp_prob = 0.65 if cfg.freeze_shapes else 0.45
    alp_active = torch.rand((count, n, 1), device=device, generator=generator) < alp_prob
    genes[..., 9:10] += (
        torch.randn((count, n, 1), device=device, generator=generator)
        * sig_alp[:, None, None]
        * alp_active
        * active_scale[..., None]
    )
    genes[..., :9].clamp_(0.0, 1.0)
    genes[..., 9].clamp_(cfg.alpha_min, cfg.alpha_max)
    return genes, sigma


def _individual_from_tensor(
    genes: torch.Tensor,
    err: torch.Tensor,
    fitness: torch.Tensor,
    sigma: torch.Tensor,
) -> Individual:
    genes_np = genes.detach().cpu().numpy().astype(np.float32, copy=True)
    sig = sigma.detach().cpu().tolist()
    err_v = float(err.detach().cpu())
    fit_v = float(fitness.detach().cpu())
    return Individual(
        genes=genes_np,
        sigma_pos=float(sig[0]),
        sigma_color=float(sig[1]),
        sigma_alpha=float(sig[2]),
        err=err_v,
        fitness=fit_v,
        objectives=(err_v, genes_np.shape[0]),
    )


@torch.no_grad()
def _run_tensor_ga(
    target_img: np.ndarray,
    cfg: GAConfig,
    metric: str,
    lambda_n: float,
    device: torch.device,
    bg_color: np.ndarray | None,
    template_individual: Individual | None,
    test_evaluator: FitnessEvaluator | None,
    checkpoint_evals: Sequence[int] | None,
    checkpoint_callback: CheckpointCallback | None,
) -> GAResult:
    t0 = time.perf_counter()
    np_rng = np.random.default_rng(cfg.seed)
    generator = torch.Generator(device=device if device.type == "cuda" else "cpu")
    generator.manual_seed(cfg.seed)
    bg_np = compute_mean_color(target_img) if bg_color is None else np.asarray(bg_color, dtype=np.float32)
    bg_t = torch.as_tensor(bg_np, dtype=torch.float32, device=device)
    evaluator = FitnessEvaluator(
        torch.as_tensor(target_img, dtype=torch.float32, device=device),
        metric=metric,
        lambda_n=lambda_n,
        device=device,
    )
    evaluator.set_compile(cfg.compile_mode, cfg.compile_backend_mode)
    budget = EvaluationBudget(cfg.max_evals)

    initial = _init_population(cfg, np_rng, target_img, template_individual)
    init_count = min(len(initial), budget.remaining)
    genes_np = np.stack([ind.genes for ind in initial[:init_count]], axis=0)
    genes = torch.as_tensor(genes_np, dtype=torch.float32, device=device)
    sigma = torch.as_tensor(
        [[ind.sigma_pos, ind.sigma_color, ind.sigma_alpha] for ind in initial[:init_count]],
        dtype=torch.float32,
        device=device,
    )

    # Keep the compilation signature fixed. The final partial generation is padded
    # with inert duplicate candidates, but only real offspring consume the budget.
    eval_batch_size = max(1, cfg.pop_size)

    def evaluate(batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        actual_count = batch.shape[0]
        if actual_count < eval_batch_size:
            pad = batch[:1].expand(eval_batch_size - actual_count, -1, -1)
            eval_batch = torch.cat((batch, pad), dim=0)
        else:
            eval_batch = batch
        rendered = render_batch(
            eval_batch,
            height=evaluator.height,
            width=evaluator.width,
            bg_color=bg_t,
            valid_mask=None,
            ssaa=cfg.ssaa,
            soft=False,
            compile_mode=cfg.compile_mode,
            compile_backend_mode=cfg.compile_backend_mode,
        )
        lengths = torch.full((eval_batch.shape[0],), cfg.n_triangles, dtype=torch.int64, device=device)
        err, fit = evaluator.evaluate_rendered(rendered, lengths=lengths)
        return err[:actual_count], fit[:actual_count]

    errs, fitness = evaluate(genes)
    budget.consume(init_count)
    order = fitness.argsort()
    genes, sigma, errs, fitness = genes[order], sigma[order], errs[order], fitness[order]
    history: list[dict[str, Any]] = []
    thresholds = sorted({int(x) for x in (checkpoint_evals or []) if int(x) > 0})
    threshold_idx = 0

    def best_individual() -> Individual:
        return _individual_from_tensor(genes[0], errs[0], fitness[0], sigma[0])

    def emit_checkpoints() -> None:
        nonlocal threshold_idx
        if checkpoint_callback is None:
            return
        while threshold_idx < len(thresholds) and budget.used >= thresholds[threshold_idx]:
            checkpoint_callback(budget.used, best_individual())
            threshold_idx += 1

    def record(gen: int) -> None:
        row: dict[str, Any] = {
            "generation": gen,
            "evals": budget.used,
            "elapsed_sec": time.perf_counter() - t0,
            "best_fitness": float(fitness[0].cpu()),
            "best_err": float(errs[0].cpu()),
            "mean_fitness": float(fitness.mean().cpu()),
            "best_n": cfg.n_triangles,
            "mean_n": float(cfg.n_triangles),
        }
        if test_evaluator is not None:
            test_img = render_batch(
                genes[:1],
                height=test_evaluator.height,
                width=test_evaluator.width,
                bg_color=bg_t,
                valid_mask=None,
                ssaa=cfg.ssaa,
                compile_mode=cfg.compile_mode,
                compile_backend_mode=cfg.compile_backend_mode,
            )
            row["test_err"] = float(test_evaluator.compute_error(test_img)[0].cpu())
        history.append(row)

    record(0)
    emit_checkpoints()
    gen = 0
    while budget.can_spend():
        gen += 1
        elite_k = min(max(1, cfg.elite_count), genes.shape[0])
        offspring_count = min(cfg.pop_size - elite_k, budget.remaining)
        if offspring_count <= 0:
            break
        progress = budget.used / float(max(1, cfg.max_evals))
        pa_idx = _tensor_tournament(fitness, offspring_count, cfg.tournament_size, generator)
        pb_idx = _tensor_tournament(fitness, offspring_count, cfg.tournament_size, generator)
        offspring, offspring_sigma = _tensor_crossover(genes, sigma, pa_idx, pb_idx, cfg, generator)
        offspring, offspring_sigma = _tensor_mutate(offspring, offspring_sigma, cfg, progress, generator)
        off_errs, off_fitness = evaluate(offspring)
        budget.consume(offspring_count)

        if cfg.replacement == "plus":
            combined_genes = torch.cat((genes, offspring), dim=0)
            combined_sigma = torch.cat((sigma, offspring_sigma), dim=0)
            combined_errs = torch.cat((errs, off_errs), dim=0)
            combined_fitness = torch.cat((fitness, off_fitness), dim=0)
            keep = combined_fitness.argsort()[: min(cfg.pop_size, combined_fitness.shape[0])]
            genes = combined_genes[keep]
            sigma = combined_sigma[keep]
            errs = combined_errs[keep]
            fitness = combined_fitness[keep]
        else:
            genes = torch.cat((genes[:elite_k], offspring), dim=0)
            sigma = torch.cat((sigma[:elite_k], offspring_sigma), dim=0)
            errs = torch.cat((errs[:elite_k], off_errs), dim=0)
            fitness = torch.cat((fitness[:elite_k], off_fitness), dim=0)
            order = fitness.argsort()
            genes, sigma, errs, fitness = genes[order], sigma[order], errs[order], fitness[order]

        emit_checkpoints()
        if gen % max(1, cfg.log_interval_gens) == 0 or not budget.can_spend():
            record(gen)

    if checkpoint_callback is not None and (not thresholds or thresholds[-1] != budget.used):
        checkpoint_callback(budget.used, best_individual())
    final_population = [
        _individual_from_tensor(genes[i], errs[i], fitness[i], sigma[i]) for i in range(genes.shape[0])
    ]
    return GAResult(
        best_individual=final_population[0].copy(),
        final_population=final_population,
        history=history,
        total_evals=budget.used,
        elapsed_sec=time.perf_counter() - t0,
        bg_color=bg_np.tolist(),
        extra={"engine": "tensor", "mut_mode": cfg.mut_mode, "replacement": cfg.replacement},
    )


def _run_legacy_ga(
    target_img: np.ndarray,
    cfg: GAConfig,
    metric: str,
    lambda_n: float,
    device: torch.device,
    bg_color: np.ndarray | None,
    template_individual: Individual | None,
    test_evaluator: FitnessEvaluator | None,
    checkpoint_evals: Sequence[int] | None,
    checkpoint_callback: CheckpointCallback | None,
) -> GAResult:
    t0 = time.perf_counter()
    rng = np.random.default_rng(cfg.seed)
    bg_np = compute_mean_color(target_img) if bg_color is None else np.asarray(bg_color, dtype=np.float32)
    bg_t = torch.as_tensor(bg_np, dtype=torch.float32, device=device)
    evaluator = FitnessEvaluator(
        torch.as_tensor(target_img, dtype=torch.float32, device=device), metric=metric, lambda_n=lambda_n, device=device
    )
    evaluator.set_compile(cfg.compile_mode, cfg.compile_backend_mode)
    budget = EvaluationBudget(cfg.max_evals)
    population = _init_population(cfg, rng, target_img, template_individual)
    evaluated = evaluate_population_batch(population, evaluator, bg_t, budget, cfg.ssaa, cfg.compile_mode, cfg.compile_backend_mode)
    population = [ind for ind in evaluated if ind.fitness is not None]
    population.sort(key=lambda ind: float(ind.fitness))  # type: ignore[arg-type]
    best = population[0].copy()
    history: list[dict[str, Any]] = []
    thresholds = sorted({int(x) for x in (checkpoint_evals or []) if int(x) > 0})
    threshold_idx = 0

    def emit_checkpoints() -> None:
        nonlocal threshold_idx
        if checkpoint_callback is None:
            return
        while threshold_idx < len(thresholds) and budget.used >= thresholds[threshold_idx]:
            checkpoint_callback(budget.used, best.copy())
            threshold_idx += 1

    def record(gen: int) -> None:
        fits = [float(ind.fitness) for ind in population if ind.fitness is not None]
        ns = [ind.n_triangles for ind in population]
        row: dict[str, Any] = {
            "generation": gen,
            "evals": budget.used,
            "elapsed_sec": time.perf_counter() - t0,
            "best_fitness": float(best.fitness),  # type: ignore[arg-type]
            "best_err": float(best.err),  # type: ignore[arg-type]
            "mean_fitness": float(np.mean(fits)),
            "best_n": best.n_triangles,
            "mean_n": float(np.mean(ns)),
        }
        if test_evaluator is not None:
            rendered = render_individual(best, test_evaluator.height, test_evaluator.width, bg_t, device, cfg.ssaa)
            row["test_err"] = float(test_evaluator.compute_error(rendered)[0].item())
        history.append(row)

    record(0)
    emit_checkpoints()
    gen = 0
    while budget.can_spend():
        gen += 1
        elite_k = min(max(1, cfg.elite_count), len(population))
        offspring_count = min(cfg.pop_size - elite_k, budget.remaining)
        if offspring_count <= 0:
            break
        progress = budget.used / float(max(1, cfg.max_evals))
        offspring: list[Individual] = []
        for _ in range(offspring_count):
            pa = tournament_select(population, rng, cfg.tournament_size)
            pb = tournament_select(population, rng, cfg.tournament_size)
            child = apply_crossover(
                pa, pb, cfg.crossover, rng, cfg.crossover_prob, not cfg.variable_length,
                cfg.n_min, cfg.n_max, cfg.freeze_shapes
            )
            mutate_individual(
                child,
                rng,
                progress,
                cfg.mut_rate,
                cfg.base_sigma,
                cfg.sigma_schedule,
                cfg.variable_length,
                cfg.n_min,
                cfg.n_max,
                cfg.add_prob,
                cfg.del_prob,
                cfg.swap_prob,
                cfg.alpha_min,
                cfg.alpha_max,
                cfg.freeze_shapes,
                cfg.mut_mode,
            )
            offspring.append(child)
        evaluate_population_batch(offspring, evaluator, bg_t, budget, cfg.ssaa, cfg.compile_mode, cfg.compile_backend_mode)
        valid = [ind for ind in offspring if ind.fitness is not None]
        if cfg.replacement == "plus":
            population = sorted(population + valid, key=lambda ind: float(ind.fitness))[: cfg.pop_size]  # type: ignore[arg-type]
        else:
            population = [population[i].copy() for i in range(elite_k)] + valid
            population.sort(key=lambda ind: float(ind.fitness))  # type: ignore[arg-type]
        if float(population[0].fitness) < float(best.fitness):  # type: ignore[arg-type]
            best = population[0].copy()
        emit_checkpoints()
        if gen % max(1, cfg.log_interval_gens) == 0 or not budget.can_spend():
            record(gen)

    if checkpoint_callback is not None and (not thresholds or thresholds[-1] != budget.used):
        checkpoint_callback(budget.used, best.copy())
    return GAResult(
        best,
        population,
        history,
        budget.used,
        time.perf_counter() - t0,
        bg_np.tolist(),
        {"engine": "legacy", "mut_mode": cfg.mut_mode, "replacement": cfg.replacement},
    )


def run_ga(
    target_img: np.ndarray,
    cfg: GAConfig,
    metric: str = "l1",
    lambda_n: float = 0.0,
    device: torch.device | str = "cpu",
    bg_color: np.ndarray | None = None,
    template_individual: Individual | None = None,
    test_evaluator: FitnessEvaluator | None = None,
    checkpoint_evals: Sequence[int] | None = None,
    checkpoint_callback: CheckpointCallback | None = None,
) -> GAResult:
    """Run a GA under an exact candidate-evaluation budget.

    Fixed-length CPU/CUDA runs use the vectorized tensor engine by default.
    Variable-length runs and unsupported devices retain the legacy engine.
    """
    _validate_config(cfg)
    dev = torch.device(device)
    if not cfg.variable_length and cfg.tensor_ga and dev.type in {"cpu", "cuda"}:
        return _run_tensor_ga(
            target_img, cfg, metric, lambda_n, dev, bg_color, template_individual,
            test_evaluator, checkpoint_evals, checkpoint_callback
        )
    return _run_legacy_ga(
        target_img, cfg, metric, lambda_n, dev, bg_color, template_individual,
        test_evaluator, checkpoint_evals, checkpoint_callback
    )
