"""Differentiable soft-rasterization Adam optimizer and Memetic GA (Lamarckian / Baldwinian) for E6."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Sequence

import numpy as np
import torch

from .fitness import FitnessEvaluator
from .ga import CheckpointCallback, EvaluationBudget, GAConfig, GAResult, evaluate_population_batch, _init_population
from .images import compute_mean_color
from .operators import apply_crossover, mutate_individual, tournament_select
from .rasterizer import render_batch
from .representation import (
    ALPHA_MAX_DEFAULT,
    ALPHA_MIN_DEFAULT,
    Individual,
    pack_population,
    random_individual,
)


def _genes_to_logits(
    genes_t: torch.Tensor,
    alpha_min: float = ALPHA_MIN_DEFAULT,
    alpha_max: float = ALPHA_MAX_DEFAULT,
) -> torch.Tensor:
    """Map bounded genes (..., 10) into unconstrained logits via logit transform."""
    eps = 1e-4
    u_coords_rgb = genes_t[..., :9].clamp(eps, 1.0 - eps)
    span = max(alpha_max - alpha_min, 1e-6)
    u_alpha = ((genes_t[..., 9:10] - alpha_min) / span).clamp(eps, 1.0 - eps)
    u = torch.cat([u_coords_rgb, u_alpha], dim=-1)
    return torch.logit(u)


def _logits_to_genes(
    logits_t: torch.Tensor,
    alpha_min: float = ALPHA_MIN_DEFAULT,
    alpha_max: float = ALPHA_MAX_DEFAULT,
) -> torch.Tensor:
    """Map unconstrained logits (..., 10) smoothly back to bounded genes."""
    sig = torch.sigmoid(logits_t)
    coords_rgb = sig[..., :9]
    alpha = alpha_min + (alpha_max - alpha_min) * sig[..., 9:10]
    return torch.cat([coords_rgb, alpha], dim=-1)


@dataclass
class AdamConfig:
    n_triangles: int = 50
    max_evals: int = 2000
    n_restarts: int = 1
    lr: float = 0.05
    tau_start: float | None = None  # defaults to 2.5 / max(H, W)
    tau_end: float | None = None    # defaults to 0.5 / max(H, W)
    alpha_min: float = ALPHA_MIN_DEFAULT
    alpha_max: float = ALPHA_MAX_DEFAULT
    ssaa: int = 1
    seed: int = 0
    log_interval: int = 25


def run_adam_soft(
    target_img: np.ndarray,
    cfg: AdamConfig,
    metric: str = "l1",
    device: torch.device | str = "cpu",
    bg_color: np.ndarray | None = None,
) -> GAResult:
    """Optimize triangle parameters directly with soft rasterization + Adam."""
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
    max_side = float(max(h, w))
    tau_start = cfg.tau_start if cfg.tau_start is not None else (2.5 / max_side)
    tau_end = cfg.tau_end if cfg.tau_end is not None else (0.5 / max_side)

    p = max(1, cfg.n_restarts)
    steps = max(1, cfg.max_evals // p)

    init_inds = [
        random_individual(
            n_triangles=cfg.n_triangles,
            rng=rng,
            alpha_min=cfg.alpha_min,
            alpha_max=cfg.alpha_max,
            init_mode="multiscale",
            target_img=target_img,
        )
        for _ in range(p)
    ]
    genes_init, mask_t, _ = pack_population(init_inds, device=dev)
    logits = torch.nn.Parameter(_genes_to_logits(genes_init, cfg.alpha_min, cfg.alpha_max))
    optimizer = torch.optim.Adam([logits], lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=cfg.lr * 0.1)

    best_ind: Individual | None = None
    history: list[dict[str, Any]] = []

    for step in range(steps):
        if budget.remaining < p:
            break
        prog = step / float(max(1, steps - 1))
        tau = tau_start * ((tau_end / tau_start) ** prog)

        optimizer.zero_grad()
        cur_genes = _logits_to_genes(logits, cfg.alpha_min, cfg.alpha_max)
        soft_rendered = render_batch(
            triangles=cur_genes,
            height=h,
            width=w,
            bg_color=bg_t,
            valid_mask=mask_t,
            ssaa=cfg.ssaa,
            soft=True,
            tau=tau,
        )
        soft_errs = evaluator.compute_error(soft_rendered)
        loss = soft_errs.sum()
        loss.backward()
        optimizer.step()
        scheduler.step()
        budget.consume(p)

        if step == 0 or (step + 1) % cfg.log_interval == 0 or step == steps - 1 or budget.remaining < p:
            with torch.no_grad():
                eval_genes = _logits_to_genes(logits, cfg.alpha_min, cfg.alpha_max)
                hard_rendered = render_batch(
                    triangles=eval_genes,
                    height=h,
                    width=w,
                    bg_color=bg_t,
                    valid_mask=mask_t,
                    ssaa=cfg.ssaa,
                    soft=False,
                )
                hard_errs = evaluator.compute_error(hard_rendered).cpu().numpy()
                best_idx = int(np.argmin(hard_errs))
                cand_err = float(hard_errs[best_idx])
                if best_ind is None or cand_err < float(best_ind.err):  # type: ignore[arg-type]
                    best_np = eval_genes[best_idx].detach().cpu().numpy().astype(np.float32)
                    best_ind = Individual(
                        genes=best_np,
                        err=cand_err,
                        fitness=cand_err,
                        objectives=(cand_err, cfg.n_triangles),
                    )
                history.append(
                    {
                        "generation": step + 1,
                        "evals": budget.used,
                        "elapsed_sec": time.perf_counter() - t0,
                        "best_fitness": float(best_ind.fitness),  # type: ignore[arg-type]
                        "best_err": float(best_ind.err),  # type: ignore[arg-type]
                        "mean_fitness": float(np.mean(hard_errs)),
                        "best_n": cfg.n_triangles,
                        "mean_n": float(cfg.n_triangles),
                    }
                )

    assert best_ind is not None
    return GAResult(
        best_individual=best_ind,
        final_population=[best_ind],
        history=history,
        total_evals=budget.used,
        elapsed_sec=time.perf_counter() - t0,
        bg_color=bg_np.tolist(),
    )


def _local_adam_refinement(
    individuals: list[Individual],
    evaluator: FitnessEvaluator,
    bg_t: torch.Tensor,
    budget: EvaluationBudget,
    local_steps: int = 5,
    lr: float = 0.035,
    alpha_min: float = ALPHA_MIN_DEFAULT,
    alpha_max: float = ALPHA_MAX_DEFAULT,
    ssaa: int = 1,
    write_back: bool = True,
) -> Individual | None:
    """Run K steps of soft-rasterizer Adam on a batch of individuals.

    - Lamarckian (`write_back=True`): Updates `ind.genes` and `ind.err`/`ind.fitness` if improved.
    - Baldwinian (`write_back=False`): Updates `ind.fitness` to the locally-refined phenotype's
      hard fitness for selection, WITHOUT modifying `ind.genes` (`ind.err` stores true phenotype
      error if needed, while best learned phenotype is also returned for tracking).
    """
    b = len(individuals)
    if b == 0 or local_steps <= 0 or budget.remaining < b:
        return None

    dev = evaluator.device
    h, w = evaluator.height, evaluator.width
    tau = 1.0 / float(max(h, w))

    genes_init, mask_t, lengths_t = pack_population(individuals, device=dev)
    logits = torch.nn.Parameter(_genes_to_logits(genes_init, alpha_min, alpha_max))
    opt = torch.optim.Adam([logits], lr=lr)

    actual_steps = min(local_steps, max(0, (budget.remaining // b) - 1))
    if actual_steps <= 0:
        return None

    for _ in range(actual_steps):
        opt.zero_grad()
        cur_genes = _logits_to_genes(logits, alpha_min, alpha_max)
        soft_img = render_batch(
            triangles=cur_genes,
            height=h,
            width=w,
            bg_color=bg_t,
            valid_mask=mask_t,
            ssaa=ssaa,
            soft=True,
            tau=tau,
        )
        errs = evaluator.compute_error(soft_img)
        errs.sum().backward()
        opt.step()
        budget.consume(b)

    if budget.remaining < b:
        return None

    with torch.no_grad():
        refined_genes = _logits_to_genes(logits, alpha_min, alpha_max)
        hard_img = render_batch(
            triangles=refined_genes,
            height=h,
            width=w,
            bg_color=bg_t,
            valid_mask=mask_t,
            ssaa=ssaa,
            soft=False,
        )
        hard_errs, hard_fits = evaluator.evaluate_rendered(hard_img, lengths=lengths_t)
        budget.consume(b)

        errs_np = hard_errs.cpu().numpy()
        fits_np = hard_fits.cpu().numpy()
        genes_np = refined_genes.cpu().numpy()

    best_learned: Individual | None = None
    for idx, ind in enumerate(individuals):
        n = ind.n_triangles
        new_fit = float(fits_np[idx])
        new_err = float(errs_np[idx])
        if not write_back:
            # Mark these exact unlearned genes as already evaluated via local search so
            # (mu+lambda) replacement never wastes budget re-running Adam on unchanged elites.
            ind.meta["baldwin_genes_bytes"] = ind.genes.tobytes()
        if ind.fitness is None or new_fit < float(ind.fitness):
            learned_copy = Individual(
                genes=genes_np[idx, :n, :].copy(),
                sigma_pos=ind.sigma_pos,
                sigma_color=ind.sigma_color,
                sigma_alpha=ind.sigma_alpha,
                err=new_err,
                fitness=new_fit,
                objectives=(new_err, n),
            )
            if best_learned is None or new_fit < float(best_learned.fitness):  # type: ignore[arg-type]
                best_learned = learned_copy

            if write_back:
                ind.genes = genes_np[idx, :n, :].copy()
                ind.err = new_err
                ind.fitness = new_fit
                ind.objectives = (new_err, n)
            else:
                # Baldwin effect: selection sees improved plastic fitness, genotype stays untouched!
                ind.fitness = new_fit

    return best_learned


def run_memetic_ga(
    target_img: np.ndarray,
    cfg: GAConfig,
    mode: str = "lamarck",  # "lamarck" or "baldwin"
    local_steps: int = 4,
    local_top_k: int = 4,
    local_lr: float = 0.035,
    metric: str = "l1",
    lambda_n: float = 0.0,
    device: torch.device | str = "cpu",
    bg_color: np.ndarray | None = None,
    checkpoint_evals: Sequence[int] | None = None,
    checkpoint_callback: CheckpointCallback | None = None,
) -> GAResult:
    """Run Lamarckian or Baldwinian Memetic GA under a unified evaluation budget."""
    m = mode.strip().lower()
    if m not in {"lamarck", "baldwin"}:
        raise ValueError(f"Memetic mode must be 'lamarck' or 'baldwin', got '{mode}'.")
    write_back = m == "lamarck"

    t0 = time.perf_counter()
    dev = torch.device(device)
    rng = np.random.default_rng(cfg.seed)

    bg_np = compute_mean_color(target_img) if bg_color is None else np.asarray(bg_color, dtype=np.float32)
    bg_t = torch.as_tensor(bg_np, dtype=torch.float32, device=dev)

    evaluator = FitnessEvaluator(
        target_img=torch.as_tensor(target_img, dtype=torch.float32, device=dev),
        metric=metric,
        lambda_n=lambda_n,
        device=dev,
    )
    budget = EvaluationBudget(cfg.max_evals)

    population = _init_population(cfg, rng=rng, target_np=target_img)
    evaluate_population_batch(
        population, evaluator=evaluator, bg_color_t=bg_t, budget=budget, ssaa=cfg.ssaa
    )
    population = [ind for ind in population if ind.fitness is not None]
    population.sort(key=lambda ind: float(ind.err))  # type: ignore[arg-type]
    # Track best raw (unlearned) genotype in Baldwin mode vs written-back genotype in Lamarck mode
    best_geno = population[0].copy()
    best_pheno = population[0].copy()

    history: list[dict[str, Any]] = [
        {
            "generation": 0,
            "evals": budget.used,
            "elapsed_sec": time.perf_counter() - t0,
            "best_fitness": float(best_geno.err),  # type: ignore[arg-type]
            "best_err": float(best_geno.err),  # type: ignore[arg-type]
            "best_plastic_err": float(best_pheno.err),  # type: ignore[arg-type]
            "mean_fitness": float(np.mean([float(ind.err) for ind in population])),  # type: ignore[arg-type]
            "best_n": best_geno.n_triangles,
            "mean_n": float(np.mean([ind.n_triangles for ind in population])),
        }
    ]

    thresholds = sorted({int(x) for x in (checkpoint_evals or []) if int(x) > 0})
    threshold_idx = 0

    def emit_checkpoints() -> None:
        nonlocal threshold_idx
        if checkpoint_callback is None:
            return
        while threshold_idx < len(thresholds) and budget.used >= thresholds[threshold_idx]:
            checkpoint_callback(budget.used, best_geno.copy())
            threshold_idx += 1

    emit_checkpoints()
    gen = 0
    elite_k = min(max(1, cfg.elite_count), len(population))

    while budget.can_spend():
        gen += 1
        progress = budget.used / float(max(1, cfg.max_evals))
        n_offspring = min(cfg.pop_size - elite_k, budget.remaining)
        if n_offspring <= 0:
            break

        elites = [population[i].copy() for i in range(elite_k)]
        offspring: list[Individual] = []
        for _ in range(n_offspring):
            pa = tournament_select(population, rng=rng, tournament_size=cfg.tournament_size)
            pb = tournament_select(population, rng=rng, tournament_size=cfg.tournament_size)
            child = apply_crossover(
                parent_a=pa,
                parent_b=pb,
                method=cfg.crossover,
                rng=rng,
                crossover_prob=cfg.crossover_prob,
                fixed_length=not cfg.variable_length,
                n_min=cfg.n_min,
                n_max=cfg.n_max,
                freeze_shapes=cfg.freeze_shapes,
            )
            mutate_individual(
                child,
                rng=rng,
                progress=progress,
                mut_rate=cfg.mut_rate,
                mut_mode=cfg.mut_mode,
                base_sigma=cfg.base_sigma,
                sigma_schedule=cfg.sigma_schedule,
                variable_length=cfg.variable_length,
                n_min=cfg.n_min,
                n_max=cfg.n_max,
                add_prob=cfg.add_prob,
                del_prob=cfg.del_prob,
                swap_prob=cfg.swap_prob,
                alpha_min=cfg.alpha_min,
                alpha_max=cfg.alpha_max,
                freeze_shapes=cfg.freeze_shapes,
            )
            offspring.append(child)

        evaluate_population_batch(
            offspring, evaluator=evaluator, bg_color_t=bg_t, budget=budget, ssaa=cfg.ssaa
        )
        valid_offspring = [ind for ind in offspring if ind.fitness is not None]
        candidates_pool = (population + valid_offspring) if cfg.replacement == "plus" else (elites + valid_offspring)
        candidates_pool.sort(key=lambda ind: float(ind.fitness))  # type: ignore[arg-type]

        # Apply local gradient refinement to top-k candidates.
        # In Baldwin mode, skip individuals whose exact genotype was already locally refined
        # so new candidates get plastic evaluation before (mu+lambda) survivor truncation.
        if write_back:
            refine_targets = candidates_pool[: min(local_top_k, len(candidates_pool))]
        else:
            unrefined = [
                ind for ind in candidates_pool if ind.meta.get("baldwin_genes_bytes") != ind.genes.tobytes()
            ]
            refine_targets = unrefined[: min(local_top_k, len(unrefined))]

        learned = _local_adam_refinement(
            refine_targets,
            evaluator=evaluator,
            bg_t=bg_t,
            budget=budget,
            local_steps=local_steps,
            lr=local_lr,
            alpha_min=cfg.alpha_min,
            alpha_max=cfg.alpha_max,
            ssaa=cfg.ssaa,
            write_back=write_back,
        )
        if learned is not None and float(learned.err) < float(best_pheno.err):  # type: ignore[arg-type]
            best_pheno = learned.copy()

        candidates_pool.sort(key=lambda ind: float(ind.fitness))  # type: ignore[arg-type]
        population = candidates_pool[: cfg.pop_size] if cfg.replacement == "plus" else candidates_pool
        # Track best true genotype error across population
        best_in_pop = min(population, key=lambda ind: float(ind.err))  # type: ignore[arg-type]
        if float(best_in_pop.err) < float(best_geno.err):  # type: ignore[arg-type]
            best_geno = best_in_pop.copy()
            best_geno.fitness = best_geno.err

        emit_checkpoints()
        if gen % cfg.log_interval_gens == 0 or not budget.can_spend():
            history.append(
                {
                    "generation": gen,
                    "evals": budget.used,
                    "elapsed_sec": time.perf_counter() - t0,
                    "best_fitness": float(best_geno.err),  # type: ignore[arg-type]
                    "best_err": float(best_geno.err),  # type: ignore[arg-type]
                    "best_plastic_err": float(min(float(best_geno.err), float(best_pheno.err))),  # type: ignore[arg-type]
                    "mean_fitness": float(np.mean([float(ind.err) for ind in population])),  # type: ignore[arg-type]
                    "best_n": best_geno.n_triangles,
                    "mean_n": float(np.mean([ind.n_triangles for ind in population])),
                }
            )

    if checkpoint_callback is not None and (not thresholds or thresholds[-1] != budget.used):
        checkpoint_callback(budget.used, best_geno.copy())
    best_plastic_ind = best_pheno if float(best_pheno.err) < float(best_geno.err) else best_geno  # type: ignore[arg-type]
    return GAResult(
        best_individual=best_geno,
        final_population=population,
        history=history,
        total_evals=budget.used,
        elapsed_sec=time.perf_counter() - t0,
        bg_color=bg_np.tolist(),
        extra={
            "mode": m,
            "best_geno_err": float(best_geno.err),  # type: ignore[arg-type]
            "best_plastic_err": float(best_plastic_ind.err),  # type: ignore[arg-type]
            "best_plastic_individual": best_plastic_ind.copy(),
        },
    )
