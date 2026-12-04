"""Evolutionary operators: selection, crossover (none/uniform/spatial), and mutation."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .representation import (
    ALPHA_MAX_DEFAULT,
    ALPHA_MIN_DEFAULT,
    GENE_DIM,
    Individual,
    clamp_genes_np,
    random_triangles_np,
)


def tournament_select(
    population: Sequence[Individual],
    rng: np.random.Generator,
    tournament_size: int = 3,
) -> Individual:
    """Select one parent via k-way tournament (minimizing individual.fitness)."""
    pop_n = len(population)
    k = min(max(1, tournament_size), pop_n)
    idxs = rng.choice(pop_n, size=k, replace=False)
    best_idx = int(idxs[0])
    best_fit = float(population[best_idx].fitness)  # type: ignore[arg-type]
    for idx in idxs[1:]:
        f = float(population[int(idx)].fitness)  # type: ignore[arg-type]
        if f < best_fit:
            best_fit = f
            best_idx = int(idx)
    return population[best_idx]


def crossover_none(parent_a: Individual) -> Individual:
    """No crossover: clone parent A."""
    return parent_a.copy(reset_eval=True)


def crossover_uniform(
    parent_a: Individual,
    parent_b: Individual,
    rng: np.random.Generator,
    fixed_length: bool = True,
    n_min: int = 1,
    n_max: int = 200,
    freeze_shapes: bool = False,
) -> Individual:
    """Index-based uniform crossover between Parent A and Parent B."""
    na = parent_a.n_triangles
    nb = parent_b.n_triangles

    if freeze_shapes:
        # Both parents share identical shape coordinates; mix (r, g, b, alpha) per triangle
        assert na == nb, "freeze_shapes requires equal triangle count"
        genes = parent_a.genes.copy()
        pick_b = rng.random(na) < 0.5
        genes[pick_b, 6:10] = parent_b.genes[pick_b, 6:10]
        return Individual(
            genes=genes,
            sigma_pos=0.5 * (parent_a.sigma_pos + parent_b.sigma_pos),
            sigma_color=0.5 * (parent_a.sigma_color + parent_b.sigma_color),
            sigma_alpha=0.5 * (parent_a.sigma_alpha + parent_b.sigma_alpha),
        )

    n_common = min(na, nb)
    selected: list[np.ndarray] = []
    if n_common > 0:
        pick_b = rng.random(n_common) < 0.5
        common_genes = np.where(pick_b[:, None], parent_b.genes[:n_common], parent_a.genes[:n_common])
        selected.append(common_genes)

    if fixed_length:
        target_n = na
        if target_n > n_common:
            longer = parent_a if na >= nb else parent_b
            selected.append(longer.genes[n_common:target_n].copy())
    else:
        longer = parent_a if na >= nb else parent_b
        n_extra = max(na, nb) - n_common
        if n_extra > 0:
            keep_mask = rng.random(n_extra) < 0.5
            if keep_mask.any():
                selected.append(longer.genes[n_common:][keep_mask].copy())

    if selected:
        out_genes = np.concatenate(selected, axis=0).astype(np.float32, copy=False)
    else:
        out_genes = np.zeros((0, GENE_DIM), dtype=np.float32)

    if not fixed_length:
        if out_genes.shape[0] < n_min and (na + nb) > 0:
            donor = parent_a if na >= nb else parent_b
            needed = min(n_min - out_genes.shape[0], donor.n_triangles)
            out_genes = np.concatenate([out_genes, donor.genes[:needed].copy()], axis=0)
        if out_genes.shape[0] > n_max:
            out_genes = out_genes[:n_max]

    return Individual(
        genes=out_genes.copy(),
        sigma_pos=0.5 * (parent_a.sigma_pos + parent_b.sigma_pos),
        sigma_color=0.5 * (parent_a.sigma_color + parent_b.sigma_color),
        sigma_alpha=0.5 * (parent_a.sigma_alpha + parent_b.sigma_alpha),
    )


def crossover_spatial(
    parent_a: Individual,
    parent_b: Individual,
    rng: np.random.Generator,
    fixed_length: bool = True,
    n_min: int = 1,
    n_max: int = 200,
    freeze_shapes: bool = False,
) -> Individual:
    """Spatial half-plane crossover preserving original relative drawing order.

    Splits [0, 1]^2 with a random line through p0 in [0.15, 0.85]^2 with normal n.
    Parent A contributes triangles with centroid on side >= 0; Parent B contributes
    triangles on side < 0. Selected triangles are merged sorted by normalized z-order rank.
    When fixed_length=True, seam-adjacent triangles (smallest |signed distance to split line|)
    are trimmed or filled so exact triangle count N is maintained without seam artifacts.
    """
    na = parent_a.n_triangles
    nb = parent_b.n_triangles

    p0 = rng.uniform(0.15, 0.85, size=(2,)).astype(np.float32)
    theta = float(rng.uniform(0.0, 2.0 * math.pi))
    normal = np.array([math.cos(theta), math.sin(theta)], dtype=np.float32)

    if freeze_shapes:
        assert na == nb, "freeze_shapes requires equal triangle count"
        genes = parent_a.genes.copy()
        if na > 0:
            ca = parent_a.centroids()
            proj = (ca - p0[None, :]) @ normal
            take_b = proj < 0.0
            genes[take_b, 6:10] = parent_b.genes[take_b, 6:10]
        return Individual(
            genes=genes,
            sigma_pos=0.5 * (parent_a.sigma_pos + parent_b.sigma_pos),
            sigma_color=0.5 * (parent_a.sigma_color + parent_b.sigma_color),
            sigma_alpha=0.5 * (parent_a.sigma_alpha + parent_b.sigma_alpha),
        )

    if na == 0 and nb == 0:
        return parent_a.copy(reset_eval=True)

    ca = parent_a.centroids()
    cb = parent_b.centroids()
    proj_a = (ca - p0[None, :]) @ normal if na > 0 else np.zeros((0,), dtype=np.float32)
    proj_b = (cb - p0[None, :]) @ normal if nb > 0 else np.zeros((0,), dtype=np.float32)

    ranks_a = (np.arange(na, dtype=np.float32) + 0.25) / float(max(na, 1))
    ranks_b = (np.arange(nb, dtype=np.float32) + 0.75) / float(max(nb, 1))

    keep_a = proj_a >= 0.0
    keep_b = proj_b < 0.0

    # Build pool of chosen items: (rank, abs_seam_dist, gene_row)
    chosen: list[tuple[float, float, np.ndarray]] = []
    unchosen: list[tuple[float, float, np.ndarray]] = []

    for i in range(na):
        entry = (float(ranks_a[i]), float(abs(proj_a[i])), parent_a.genes[i])
        if keep_a[i]:
            chosen.append(entry)
        else:
            unchosen.append(entry)

    for j in range(nb):
        entry = (float(ranks_b[j]), float(abs(proj_b[j])), parent_b.genes[j])
        if keep_b[j]:
            chosen.append(entry)
        else:
            unchosen.append(entry)

    if fixed_length:
        target_n = na
        if len(chosen) > target_n:
            # Drop excess triangles closest to the cut seam (smallest abs_seam_dist)
            chosen.sort(key=lambda item: item[1], reverse=True)
            chosen = chosen[:target_n]
        elif len(chosen) < target_n and unchosen:
            # Fill missing triangles from unchosen ones closest to the cut seam
            unchosen.sort(key=lambda item: item[1])
            need = min(target_n - len(chosen), len(unchosen))
            chosen.extend(unchosen[:need])
    else:
        if len(chosen) < n_min and unchosen:
            unchosen.sort(key=lambda item: item[1])
            need = min(n_min - len(chosen), len(unchosen))
            chosen.extend(unchosen[:need])
        elif len(chosen) > n_max:
            chosen.sort(key=lambda item: item[1], reverse=True)
            chosen = chosen[:n_max]

    # Restore original drawing order rank (back to front)
    chosen.sort(key=lambda item: item[0])
    if chosen:
        out_genes = np.stack([item[2].copy() for item in chosen], axis=0).astype(np.float32)
    else:
        out_genes = np.zeros((0, GENE_DIM), dtype=np.float32)

    return Individual(
        genes=out_genes,
        sigma_pos=0.5 * (parent_a.sigma_pos + parent_b.sigma_pos),
        sigma_color=0.5 * (parent_a.sigma_color + parent_b.sigma_color),
        sigma_alpha=0.5 * (parent_a.sigma_alpha + parent_b.sigma_alpha),
    )


def apply_crossover(
    parent_a: Individual,
    parent_b: Individual,
    method: str,
    rng: np.random.Generator,
    crossover_prob: float = 0.85,
    fixed_length: bool = True,
    n_min: int = 1,
    n_max: int = 200,
    freeze_shapes: bool = False,
) -> Individual:
    m = method.strip().lower()
    if m == "none" or rng.random() > crossover_prob:
        return crossover_none(parent_a)
    if m == "uniform":
        return crossover_uniform(
            parent_a=parent_a,
            parent_b=parent_b,
            rng=rng,
            fixed_length=fixed_length,
            n_min=n_min,
            n_max=n_max,
            freeze_shapes=freeze_shapes,
        )
    if m == "spatial":
        return crossover_spatial(
            parent_a=parent_a,
            parent_b=parent_b,
            rng=rng,
            fixed_length=fixed_length,
            n_min=n_min,
            n_max=n_max,
            freeze_shapes=freeze_shapes,
        )
    raise ValueError(f"Unknown crossover method '{method}'. Expected 'none', 'uniform', or 'spatial'.")


def mutate_individual(
    ind: Individual,
    rng: np.random.Generator,
    progress: float = 0.0,
    mut_rate: float = 0.15,
    base_sigma: float = 0.10,
    sigma_schedule: str = "cosine",
    variable_length: bool = False,
    n_min: int = 1,
    n_max: int = 200,
    add_prob: float = 0.12,
    del_prob: float = 0.12,
    swap_prob: float = 0.15,
    alpha_min: float = ALPHA_MIN_DEFAULT,
    alpha_max: float = ALPHA_MAX_DEFAULT,
    freeze_shapes: bool = False,
    mut_mode: str = "per_triangle",
) -> Individual:
    """Apply structural and parametric mutations in-place on a cloned/new Individual.

    ``per_triangle`` independently selects rows with ``mut_rate`` (and guarantees
    one); ``one_triangle`` selects exactly one parameter row. Drawing-order
    mutation remains an independent structural operation in both modes.
    """
    mode = mut_mode.strip().lower()
    if mode not in {"per_triangle", "one_triangle"}:
        raise ValueError(f"Unknown mut_mode '{mut_mode}'. Expected 'per_triangle' or 'one_triangle'.")
    sched = sigma_schedule.strip().lower()
    prog = float(np.clip(progress, 0.0, 1.0))

    if sched == "self_adaptive":
        tau = 1.0 / math.sqrt(max(2.0 * max(ind.n_triangles, 1), 4.0))
        ind.sigma_pos = float(np.clip(ind.sigma_pos * math.exp(tau * rng.normal()), 0.005, 0.35))
        ind.sigma_color = float(np.clip(ind.sigma_color * math.exp(tau * rng.normal()), 0.005, 0.35))
        ind.sigma_alpha = float(np.clip(ind.sigma_alpha * math.exp(tau * rng.normal()), 0.005, 0.30))
        sig_pos = ind.sigma_pos
        sig_col = ind.sigma_color
        sig_alp = ind.sigma_alpha
    elif sched in {"cosine", "decay"}:
        # Smooth cosine decay from 1.0 * base_sigma down to 0.12 * base_sigma
        factor = 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * prog))
        sig_pos = base_sigma * factor
        sig_col = base_sigma * factor
        sig_alp = base_sigma * 0.8 * factor
    elif sched == "constant":
        sig_pos = base_sigma
        sig_col = base_sigma
        sig_alp = base_sigma * 0.8
    else:
        raise ValueError(f"Unknown sigma_schedule '{sigma_schedule}'.")

    # 1. Structural mutations (only when shapes are not frozen)
    if not freeze_shapes:
        if variable_length:
            if ind.n_triangles > n_min and rng.random() < del_prob:
                del_idx = int(rng.integers(0, ind.n_triangles))
                ind.genes = np.delete(ind.genes, del_idx, axis=0)
            if ind.n_triangles < n_max and rng.random() < add_prob:
                new_tri = random_triangles_np(
                    1,
                    rng=rng,
                    alpha_min=alpha_min,
                    alpha_max=alpha_max,
                    init_mode="multiscale",
                )
                ins_idx = int(rng.integers(0, ind.n_triangles + 1))
                ind.genes = np.insert(ind.genes, ins_idx, new_tri[0], axis=0)

        # Drawing-order mutation (move a random triangle to another layer)
        if ind.n_triangles >= 2 and rng.random() < swap_prob:
            src = int(rng.integers(0, ind.n_triangles))
            dst = int(rng.integers(0, ind.n_triangles))
            if src != dst:
                row = ind.genes[src].copy()
                if abs(src - dst) == 1:
                    ind.genes[src] = ind.genes[dst]
                    ind.genes[dst] = row
                else:
                    rem = np.delete(ind.genes, src, axis=0)
                    ind.genes = np.insert(rem, dst, row, axis=0)

    n = ind.n_triangles
    if n == 0:
        ind.err = None
        ind.fitness = None
        ind.objectives = None
        return ind

    # 2. Parametric Gaussian perturbation
    if mode == "one_triangle":
        tri_mask = np.zeros(n, dtype=bool)
        tri_mask[int(rng.integers(0, n))] = True
    else:
        tri_mask = rng.random(n) < mut_rate
        if not tri_mask.any():
            # Ensure at least one triangle is perturbed so evaluation budget is never wasted
            tri_mask[int(rng.integers(0, n))] = True

    idxs = np.flatnonzero(tri_mask)
    m = len(idxs)
    # Occasional heavy-tailed jump (15% of mutated triangles use 2.5x sigma)
    scale_mult = np.where(rng.random(m) < 0.15, 2.5, 1.0).astype(np.float32)[:, None]

    if not freeze_shapes:
        # Either jitter individual vertices (80%) or translate whole triangle rigidly (20%)
        rigid = rng.random(m) < 0.20
        pos_delta = np.zeros((m, 6), dtype=np.float32)
        if (~rigid).any():
            n_free = int((~rigid).sum())
            gene_active = (rng.random((n_free, 6)) < 0.65).astype(np.float32)
            # Guarantee at least one coordinate changes
            zero_rows = gene_active.sum(axis=1) == 0
            if zero_rows.any():
                gene_active[zero_rows, rng.integers(0, 6, size=int(zero_rows.sum()))] = 1.0
            pos_delta[~rigid] = (
                rng.normal(0.0, sig_pos, size=(n_free, 6)).astype(np.float32)
                * gene_active
                * scale_mult[~rigid]
            )
        if rigid.any():
            n_rig = int(rigid.sum())
            shift_xy = (
                rng.normal(0.0, sig_pos * 0.7, size=(n_rig, 1, 2)).astype(np.float32)
                * scale_mult[rigid, :, None]
            )
            pos_delta[rigid] = np.repeat(shift_xy, 3, axis=1).reshape(n_rig, 6)
        ind.genes[idxs, :6] += pos_delta

    # Color and alpha perturbations
    col_prob = 0.85 if freeze_shapes else 0.55
    col_active = (rng.random((m, 3)) < col_prob).astype(np.float32)
    if freeze_shapes:
        zero_c = col_active.sum(axis=1) == 0
        if zero_c.any():
            col_active[zero_c, rng.integers(0, 3, size=int(zero_c.sum()))] = 1.0
    ind.genes[idxs, 6:9] += (
        rng.normal(0.0, sig_col, size=(m, 3)).astype(np.float32) * col_active * scale_mult
    )

    alp_prob = 0.65 if freeze_shapes else 0.45
    alp_active = (rng.random((m, 1)) < alp_prob).astype(np.float32)
    ind.genes[idxs, 9:10] += (
        rng.normal(0.0, sig_alp, size=(m, 1)).astype(np.float32) * alp_active * scale_mult
    )

    clamp_genes_np(ind.genes, alpha_min=alpha_min, alpha_max=alpha_max, inplace=True)
    ind.err = None
    ind.fitness = None
    ind.objectives = None
    return ind
