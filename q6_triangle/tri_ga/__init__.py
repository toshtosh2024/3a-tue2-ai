"""GA-based Triangle Image Approximation package (Question 6)."""

from .representation import (
    ALPHA_MAX_DEFAULT,
    ALPHA_MIN_DEFAULT,
    GENE_DIM,
    Individual,
    clamp_genes_np,
    clamp_genes_torch,
    pack_population,
    random_individual,
    random_triangles_np,
)
from .rasterizer import resolve_device, render_batch, render_individual

__all__ = [
    "ALPHA_MIN_DEFAULT",
    "ALPHA_MAX_DEFAULT",
    "GENE_DIM",
    "Individual",
    "clamp_genes_np",
    "clamp_genes_torch",
    "pack_population",
    "random_individual",
    "random_triangles_np",
    "resolve_device",
    "render_batch",
    "render_individual",
]
