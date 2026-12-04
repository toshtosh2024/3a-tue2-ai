"""Chromosome representation and batch packing utilities for triangle approximation.

Each triangle has 10 continuous genes:
    (x1, y1, x2, y2, x3, y3, r, g, b, alpha)
where:
    x1..y3 in [0, 1]
    r, g, b in [0, 1]
    alpha in [alpha_min, alpha_max]

An Individual holds a variable-length (or fixed-length) array of shape (N, 10)
ordered from back to front (index 0 is drawn first onto the background canvas).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

GENE_DIM = 10
ALPHA_MIN_DEFAULT = 0.05
ALPHA_MAX_DEFAULT = 0.95


def clamp_genes_np(
    genes: np.ndarray,
    alpha_min: float = ALPHA_MIN_DEFAULT,
    alpha_max: float = ALPHA_MAX_DEFAULT,
    inplace: bool = False,
) -> np.ndarray:
    """Clamp triangle genes to valid domain [0,1]^9 x [alpha_min, alpha_max]."""
    out = genes if inplace else genes.copy()
    if out.size == 0:
        return out.reshape(0, GENE_DIM).astype(np.float32, copy=False)
    np.clip(out[..., :9], 0.0, 1.0, out=out[..., :9])
    np.clip(out[..., 9], alpha_min, alpha_max, out=out[..., 9])
    return out


def clamp_genes_torch(
    genes: torch.Tensor,
    alpha_min: float = ALPHA_MIN_DEFAULT,
    alpha_max: float = ALPHA_MAX_DEFAULT,
) -> torch.Tensor:
    """Clamp PyTorch tensor of triangle genes (..., 10) to valid bounds."""
    coords_rgb = genes[..., :9].clamp(0.0, 1.0)
    alpha = genes[..., 9:10].clamp(alpha_min, alpha_max)
    return torch.cat([coords_rgb, alpha], dim=-1)


def random_triangles_np(
    n_triangles: int,
    rng: np.random.Generator,
    alpha_min: float = ALPHA_MIN_DEFAULT,
    alpha_max: float = ALPHA_MAX_DEFAULT,
    init_mode: str = "multiscale",
    target_img: np.ndarray | None = None,
) -> np.ndarray:
    """Sample n_triangles random triangles as float32 array of shape (n_triangles, 10).

    Args:
        n_triangles: Number of triangles to generate.
        rng: NumPy Generator.
        alpha_min: Lower bound for alpha.
        alpha_max: Upper bound for alpha.
        init_mode:
            - "multiscale": Sample centroid in [0, 1]^2 and half-extent r ~ log-uniform/uniform
              in [0.04, 0.55] so both broad background strokes and fine detail triangles exist
              from generation 0. Earlier triangles bias slightly larger than later ones.
            - "uniform": Independent uniform vertices in [0, 1]^2.
        target_img: Optional (H, W, 3) float image in [0, 1]; if given in "color_hint" mode,
            initializes colors near target pixel at centroid with noise.
    """
    if n_triangles <= 0:
        return np.zeros((0, GENE_DIM), dtype=np.float32)

    genes = np.empty((n_triangles, GENE_DIM), dtype=np.float32)
    if init_mode == "uniform":
        genes[:, :6] = rng.uniform(0.0, 1.0, size=(n_triangles, 6)).astype(np.float32)
    else:
        # Multiscale initialization: earlier layers default slightly larger, later smaller,
        # mixed with random scale variation.
        centers = rng.uniform(0.0, 1.0, size=(n_triangles, 1, 2)).astype(np.float32)
        rank = np.linspace(0.0, 1.0, n_triangles, dtype=np.float32)
        max_scale = 0.60 - 0.35 * rank  # 0.60 at back -> 0.25 at front
        min_scale = np.full(n_triangles, 0.04, dtype=np.float32)
        radii = rng.uniform(min_scale, max_scale).astype(np.float32)[:, None, None]
        offsets = rng.uniform(-1.0, 1.0, size=(n_triangles, 3, 2)).astype(np.float32) * radii
        verts = np.clip(centers + offsets, 0.0, 1.0)
        genes[:, :6] = verts.reshape(n_triangles, 6)

    if init_mode == "color_hint" and target_img is not None:
        h, w, _ = target_img.shape
        cx = np.clip((genes[:, 0::2].mean(axis=1) * w).astype(int), 0, w - 1)
        cy = np.clip((genes[:, 1::2].mean(axis=1) * h).astype(int), 0, h - 1)
        base_rgb = target_img[cy, cx, :3]
        noise = rng.normal(0.0, 0.12, size=(n_triangles, 3)).astype(np.float32)
        genes[:, 6:9] = np.clip(base_rgb + noise, 0.0, 1.0)
    else:
        genes[:, 6:9] = rng.uniform(0.0, 1.0, size=(n_triangles, 3)).astype(np.float32)

    genes[:, 9] = rng.uniform(alpha_min, alpha_max, size=(n_triangles,)).astype(np.float32)
    return clamp_genes_np(genes, alpha_min=alpha_min, alpha_max=alpha_max, inplace=True)


@dataclass
class Individual:
    """An individual solution consisting of an ordered list of triangles."""

    genes: np.ndarray  # shape (N, 10), float32
    sigma_pos: float = 0.10
    sigma_color: float = 0.10
    sigma_alpha: float = 0.08
    err: float | None = None
    fitness: float | None = None
    objectives: tuple[float, float] | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        arr = np.asarray(self.genes, dtype=np.float32)
        if arr.ndim == 1:
            if arr.size == 0:
                arr = arr.reshape(0, GENE_DIM)
            else:
                arr = arr.reshape(-1, GENE_DIM)
        assert arr.ndim == 2 and arr.shape[1] == GENE_DIM, (
            f"Expected genes shape (N, {GENE_DIM}), got {arr.shape}"
        )
        self.genes = arr

    @property
    def n_triangles(self) -> int:
        return int(self.genes.shape[0])

    def copy(self, reset_eval: bool = False) -> "Individual":
        return Individual(
            genes=self.genes.copy(),
            sigma_pos=float(self.sigma_pos),
            sigma_color=float(self.sigma_color),
            sigma_alpha=float(self.sigma_alpha),
            err=None if reset_eval else self.err,
            fitness=None if reset_eval else self.fitness,
            objectives=None if reset_eval else self.objectives,
            meta=dict(self.meta),
        )

    def clamp_(
        self,
        alpha_min: float = ALPHA_MIN_DEFAULT,
        alpha_max: float = ALPHA_MAX_DEFAULT,
    ) -> "Individual":
        clamp_genes_np(self.genes, alpha_min=alpha_min, alpha_max=alpha_max, inplace=True)
        return self

    def centroids(self) -> np.ndarray:
        """Return (N, 2) array of triangle centroids (cx, cy)."""
        if self.n_triangles == 0:
            return np.zeros((0, 2), dtype=np.float32)
        cx = (self.genes[:, 0] + self.genes[:, 2] + self.genes[:, 4]) / 3.0
        cy = (self.genes[:, 1] + self.genes[:, 3] + self.genes[:, 5]) / 3.0
        return np.stack([cx, cy], axis=-1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_triangles": self.n_triangles,
            "genes": self.genes.tolist(),
            "sigma_pos": self.sigma_pos,
            "sigma_color": self.sigma_color,
            "sigma_alpha": self.sigma_alpha,
            "err": self.err,
            "fitness": self.fitness,
            "objectives": list(self.objectives) if self.objectives is not None else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Individual":
        objs = data.get("objectives")
        return cls(
            genes=np.asarray(data["genes"], dtype=np.float32).reshape(-1, GENE_DIM),
            sigma_pos=float(data.get("sigma_pos", 0.10)),
            sigma_color=float(data.get("sigma_color", 0.10)),
            sigma_alpha=float(data.get("sigma_alpha", 0.08)),
            err=data.get("err"),
            fitness=data.get("fitness"),
            objectives=tuple(objs) if objs is not None else None,
        )

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_json(cls, path: str | Path) -> "Individual":
        with Path(path).open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def random_individual(
    n_triangles: int,
    rng: np.random.Generator,
    alpha_min: float = ALPHA_MIN_DEFAULT,
    alpha_max: float = ALPHA_MAX_DEFAULT,
    init_mode: str = "multiscale",
    sigma_pos: float = 0.10,
    sigma_color: float = 0.10,
    sigma_alpha: float = 0.08,
    target_img: np.ndarray | None = None,
) -> Individual:
    genes = random_triangles_np(
        n_triangles=n_triangles,
        rng=rng,
        alpha_min=alpha_min,
        alpha_max=alpha_max,
        init_mode=init_mode,
        target_img=target_img,
    )
    return Individual(
        genes=genes,
        sigma_pos=sigma_pos,
        sigma_color=sigma_color,
        sigma_alpha=sigma_alpha,
    )


def pack_population(
    individuals: Sequence[Individual],
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack variable-length Individuals into padded PyTorch tensors.

    Returns:
        padded_genes: float32 tensor of shape (P, N_max, 10)
        valid_mask: bool tensor of shape (P, N_max)
        lengths: int64 tensor of shape (P,)
    """
    pop_size = len(individuals)
    lengths_np = np.array([ind.n_triangles for ind in individuals], dtype=np.int64)
    n_max = int(lengths_np.max()) if pop_size > 0 else 0

    padded_np = np.zeros((pop_size, n_max, GENE_DIM), dtype=np.float32)
    mask_np = np.zeros((pop_size, n_max), dtype=bool)
    for i, ind in enumerate(individuals):
        n = ind.n_triangles
        if n > 0:
            padded_np[i, :n, :] = ind.genes
            mask_np[i, :n] = True

    dev = torch.device(device)
    return (
        torch.from_numpy(padded_np).to(dev),
        torch.from_numpy(mask_np).to(dev),
        torch.from_numpy(lengths_np).to(dev),
    )
