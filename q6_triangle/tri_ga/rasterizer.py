"""PyTorch batch triangle rasterizer with optional hard-render compilation.

The compiled hard-render kernel receives its pixel grid as a tensor argument.  Grid
creation remains in :func:`render_batch`, so Dynamo never traces the ``lru_cache``
used by the eager convenience path.
"""

from __future__ import annotations

from functools import lru_cache
import warnings

import torch

from .representation import Individual, pack_population


_COMPILED_HARD_KERNELS: dict[tuple[str, str, int, int, int, str], object] = {}
_COMPILE_WARNED: set[str] = set()


def resolve_device(device_str: str = "auto") -> torch.device:
    """Resolve a CLI device specification."""
    req = device_str.strip().lower()
    if req == "auto":
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    if req.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested device '{device_str}', but torch.cuda.is_available() is False.")
        return torch.device(req)
    if req == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("Requested device 'mps', but MPS is unavailable.")
        return torch.device("mps")
    return torch.device(req)


def resolve_compile_mode(mode: str | bool | None, device: torch.device | str) -> str:
    """Return ``on`` or ``off``; ``auto`` enables compilation only on CUDA."""
    if isinstance(mode, bool):
        return "on" if mode else "off"
    value = "auto" if mode is None else str(mode).lower()
    if value not in {"auto", "on", "off"}:
        raise ValueError("compile mode must be one of: auto, on, off")
    if value == "auto":
        return "on" if torch.device(device).type == "cuda" else "off"
    return value


@lru_cache(maxsize=32)
def _pixel_grid(height: int, width: int, device_str: str, dtype_str: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Cached normalized pixel-center coordinate grids (1, H, W)."""
    device = torch.device(device_str)
    dtype = getattr(torch, dtype_str)
    ys = (torch.arange(height, device=device, dtype=dtype) + 0.5) / float(height)
    xs = (torch.arange(width, device=device, dtype=dtype) + 0.5) / float(width)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    return grid_x.unsqueeze(0), grid_y.unsqueeze(0)


def _hard_render_kernel(
    triangles: torch.Tensor,
    valid_mask: torch.Tensor | None,
    canvas: torch.Tensor,
    grid_x: torch.Tensor,
    grid_y: torch.Tensor,
) -> torch.Tensor:
    """Hard compositing kernel.  It deliberately has no cache/helper calls."""
    bsz, n_max, _ = triangles.shape
    dtype = triangles.dtype
    for t in range(n_max):
        v_t = valid_mask[:, t] if valid_mask is not None else None
        tri = triangles[:, t, :]
        x1, y1 = tri[:, 0:1].unsqueeze(-1), tri[:, 1:2].unsqueeze(-1)
        x2, y2 = tri[:, 2:3].unsqueeze(-1), tri[:, 3:4].unsqueeze(-1)
        x3, y3 = tri[:, 4:5].unsqueeze(-1), tri[:, 5:6].unsqueeze(-1)
        dx12, dy12 = x2 - x1, y2 - y1
        dx23, dy23 = x3 - x2, y3 - y2
        dx31, dy31 = x1 - x3, y1 - y3
        area2 = dx12 * (y3 - y1) - dy12 * (x3 - x1)
        e12 = dx12 * grid_y - dy12 * grid_x + (x1 * y2 - x2 * y1)
        e23 = dx23 * grid_y - dy23 * grid_x + (x2 * y3 - x3 * y2)
        e31 = dx31 * grid_y - dy31 * grid_x + (x3 * y1 - x1 * y3)
        orient = torch.where(area2 >= 0.0, 1.0, -1.0)
        inside_bool = (
            ((orient * e12) >= 0.0)
            & ((orient * e23) >= 0.0)
            & ((orient * e31) >= 0.0)
            & (area2.abs() > 1e-10)
        )
        if v_t is not None:
            inside_bool = inside_bool & v_t.view(bsz, 1, 1)
        alpha = tri[:, 9].view(bsz, 1, 1, 1) * inside_bool.to(dtype=dtype).unsqueeze(-1)
        color = tri[:, 6:9].view(bsz, 1, 1, 3)
        canvas = canvas + alpha * (color - canvas)
    return canvas


def _soft_render_kernel(
    triangles: torch.Tensor,
    valid_mask: torch.Tensor | None,
    canvas: torch.Tensor,
    grid_x: torch.Tensor,
    grid_y: torch.Tensor,
    tau: float,
) -> torch.Tensor:
    """Differentiable eager-only compositing kernel."""
    bsz, n_max, _ = triangles.shape
    dtype = triangles.dtype
    inv_tau = 1.0 / max(float(tau), 1e-6)
    for t in range(n_max):
        v_t = valid_mask[:, t] if valid_mask is not None else None
        tri = triangles[:, t, :]
        x1, y1 = tri[:, 0:1].unsqueeze(-1), tri[:, 1:2].unsqueeze(-1)
        x2, y2 = tri[:, 2:3].unsqueeze(-1), tri[:, 3:4].unsqueeze(-1)
        x3, y3 = tri[:, 4:5].unsqueeze(-1), tri[:, 5:6].unsqueeze(-1)
        dx12, dy12 = x2 - x1, y2 - y1
        dx23, dy23 = x3 - x2, y3 - y2
        dx31, dy31 = x1 - x3, y1 - y3
        area2 = dx12 * (y3 - y1) - dy12 * (x3 - x1)
        e12 = dx12 * grid_y - dy12 * grid_x + (x1 * y2 - x2 * y1)
        e23 = dx23 * grid_y - dy23 * grid_x + (x2 * y3 - x3 * y2)
        e31 = dx31 * grid_y - dy31 * grid_x + (x3 * y1 - x1 * y3)
        orient = torch.where(area2.detach() >= 0.0, 1.0, -1.0)
        d12 = orient * e12 / torch.sqrt(dx12 * dx12 + dy12 * dy12 + 1e-8)
        d23 = orient * e23 / torch.sqrt(dx23 * dx23 + dy23 * dy23 + 1e-8)
        d31 = orient * e31 / torch.sqrt(dx31 * dx31 + dy31 * dy31 + 1e-8)
        inside = (
            torch.sigmoid((d12 * inv_tau).clamp(-40.0, 40.0))
            * torch.sigmoid((d23 * inv_tau).clamp(-40.0, 40.0))
            * torch.sigmoid((d31 * inv_tau).clamp(-40.0, 40.0))
        )
        if v_t is not None:
            inside = inside * v_t.to(dtype=dtype).view(bsz, 1, 1)
        alpha = tri[:, 9].view(bsz, 1, 1, 1) * inside.unsqueeze(-1)
        color = tri[:, 6:9].view(bsz, 1, 1, 3)
        canvas = canvas + alpha * (color - canvas)
    return canvas


def _compiled_hard_kernel(
    triangles: torch.Tensor, height: int, width: int, ssaa: int, mode: str
) -> object | None:
    if not hasattr(torch, "compile"):
        return None
    key = (str(triangles.device), str(triangles.dtype), height, width, ssaa, mode)
    if key not in _COMPILED_HARD_KERNELS:
        try:
            _COMPILED_HARD_KERNELS[key] = torch.compile(_hard_render_kernel, mode=mode)
        except Exception as exc:  # pragma: no cover - depends on local torch backend
            _warn_compile(f"torch.compile setup failed ({exc}); using eager hard rasterization")
            return None
    return _COMPILED_HARD_KERNELS[key]


def _warn_compile(message: str) -> None:
    if message not in _COMPILE_WARNED:
        _COMPILE_WARNED.add(message)
        warnings.warn(message, RuntimeWarning, stacklevel=3)


def _make_canvas(
    triangles: torch.Tensor, height: int, width: int, bg_color: torch.Tensor, ssaa: int, initial_canvas: torch.Tensor | None
) -> torch.Tensor:
    bsz = triangles.shape[0]
    if initial_canvas is not None:
        if ssaa > 1 and initial_canvas.shape[1:3] == (height, width):
            return (initial_canvas.permute(0, 3, 1, 2).repeat_interleave(ssaa, 2).repeat_interleave(ssaa, 3)
                    .permute(0, 2, 3, 1).contiguous())
        return initial_canvas.clone()
    bg = bg_color.to(device=triangles.device, dtype=triangles.dtype)
    if bg.ndim == 1:
        return bg.view(1, 1, 1, 3).expand(bsz, height * ssaa, width * ssaa, 3).clone()
    if bg.ndim == 2:
        return bg.view(bsz, 1, 1, 3).expand(bsz, height * ssaa, width * ssaa, 3).clone()
    raise ValueError(f"bg_color must have shape (3,) or (B, 3), got {bg.shape}")


def _render_chunk(
    triangles: torch.Tensor, valid_mask: torch.Tensor | None, height: int, width: int, bg_color: torch.Tensor,
    ssaa: int, soft: bool, tau: float | None, initial_canvas: torch.Tensor | None, compile_mode: str,
    compile_backend_mode: str,
) -> torch.Tensor:
    bsz, n_max, _ = triangles.shape
    canvas = _make_canvas(triangles, height, width, bg_color, ssaa, initial_canvas)
    if n_max and bsz:
        rh, rw = height * ssaa, width * ssaa
        dtype_name = str(triangles.dtype).replace("torch.", "")
        # This eager call is outside the compilation target.
        grid_x, grid_y = _pixel_grid(rh, rw, str(triangles.device), dtype_name)
        if soft:
            canvas = _soft_render_kernel(triangles, valid_mask, canvas, grid_x, grid_y, tau or 1.0 / max(height, width))
        else:
            kernel = _compiled_hard_kernel(triangles, height, width, ssaa, compile_backend_mode) if compile_mode == "on" else None
            if kernel is not None:
                try:
                    canvas = kernel(triangles, valid_mask, canvas, grid_x, grid_y)  # type: ignore[operator]
                except Exception as exc:  # pragma: no cover - backend dependent
                    _warn_compile(f"torch.compile execution failed ({exc}); falling back to eager hard rasterization")
                    canvas = _hard_render_kernel(triangles, valid_mask, canvas, grid_x, grid_y)
            else:
                canvas = _hard_render_kernel(triangles, valid_mask, canvas, grid_x, grid_y)
    if ssaa > 1:
        canvas = canvas.view(bsz, height, ssaa, width, ssaa, 3).mean(dim=(2, 4))
    return canvas


def render_batch(
    triangles: torch.Tensor,
    height: int,
    width: int,
    bg_color: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    ssaa: int = 1,
    soft: bool = False,
    tau: float | None = None,
    chunk_size: int = 256,
    initial_canvas: torch.Tensor | None = None,
    compile_mode: str | bool | None = "off",
    compile_backend_mode: str = "default",
) -> torch.Tensor:
    """Rasterize padded ``(P,N,10)`` triangles into ``(P,H,W,3)`` images.

    ``compile_mode=auto`` enables the hard kernel on CUDA only. Soft rendering is
    intentionally eager so its gradient behavior remains unchanged.
    """
    if triangles.ndim == 2:
        triangles = triangles.unsqueeze(0)
        if valid_mask is not None and valid_mask.ndim == 1:
            valid_mask = valid_mask.unsqueeze(0)
    assert triangles.ndim == 3 and triangles.shape[-1] == 10, f"Expected (P,N,10), got {triangles.shape}"
    assert ssaa >= 1, f"ssaa must be >= 1, got {ssaa}"
    mode = "off" if soft else resolve_compile_mode(compile_mode, triangles.device)
    pop_size = triangles.shape[0]
    if pop_size <= chunk_size:
        init = initial_canvas.expand(pop_size, -1, -1, -1) if initial_canvas is not None and initial_canvas.shape[0] == 1 and pop_size > 1 else initial_canvas
        return _render_chunk(triangles, valid_mask, height, width, bg_color, ssaa, soft, tau, init, mode, compile_backend_mode)
    outputs = []
    for start in range(0, pop_size, chunk_size):
        end = min(pop_size, start + chunk_size)
        sub_bg = bg_color[start:end] if bg_color.ndim == 2 and bg_color.shape[0] == pop_size else bg_color
        sub_init = None if initial_canvas is None else (initial_canvas.expand(end - start, -1, -1, -1) if initial_canvas.shape[0] == 1 else initial_canvas[start:end])
        outputs.append(_render_chunk(triangles[start:end], None if valid_mask is None else valid_mask[start:end], height, width, sub_bg, ssaa, soft, tau, sub_init, mode, compile_backend_mode))
    return torch.cat(outputs, dim=0)


def render_equivalence(
    triangles: torch.Tensor, height: int, width: int, bg_color: torch.Tensor, valid_mask: torch.Tensor | None = None,
    ssaa: int = 1, threshold: float = 1e-3,
) -> dict[str, float]:
    """Measure eager/compiled hard-render agreement without changing caller state."""
    eager = render_batch(triangles, height, width, bg_color, valid_mask, ssaa=ssaa, compile_mode="off")
    compiled = render_batch(triangles, height, width, bg_color, valid_mask, ssaa=ssaa, compile_mode="on")
    diff = (eager - compiled).abs()
    return {"mean_abs_diff": float(diff.mean().item()), "pixel_fraction_over_threshold": float((diff.amax(dim=-1) > threshold).float().mean().item())}


@torch.no_grad()
def render_individual(
    individual: Individual, height: int, width: int, bg_color: torch.Tensor | tuple[float, float, float],
    device: torch.device | str = "cpu", ssaa: int = 1, compile_mode: str | bool | None = "off",
) -> torch.Tensor:
    """Render one individual to an ``(H,W,3)`` image."""
    dev = torch.device(device)
    genes_t, mask_t, _ = pack_population([individual], device=dev)
    out = render_batch(genes_t, height, width, torch.as_tensor(bg_color, dtype=torch.float32, device=dev), mask_t,
                       ssaa=ssaa, soft=False, compile_mode=compile_mode)
    return out[0]
