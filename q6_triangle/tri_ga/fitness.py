"""Pluggable perceptual and pixel-wise fitness functions normalized per pixel-channel.

All metrics follow minimization convention:
    err(rendered, target) >= 0,  with err(target, target) == 0,
normalized by (H * W * C) so values lie on a consistent ~[0, 1] scale across image sizes.
For variable-length chromosomes:
    fitness = err + lambda_n * N
"""

from __future__ import annotations

import math
import warnings
from typing import Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


CORE_METRICS = (
    "l2",
    "l1",
    "lab",
    "edge_l1",
    "ssim",
    "ms_l1",
    "saliency_l1",
)

OPTIONAL_DEEP_METRICS = ("lpips", "clip")


def available_metrics(include_deep: bool = False) -> list[str]:
    """Return list of metric names usable in the current environment."""
    names = list(CORE_METRICS)
    if include_deep:
        try:
            import lpips  # noqa: F401

            names.append("lpips")
        except Exception:
            pass
        try:
            import open_clip  # noqa: F401

            names.append("clip")
        except Exception:
            pass
    return names


def srgb_to_cielab(rgb: torch.Tensor) -> torch.Tensor:
    """Convert sRGB tensor (..., 3) in [0, 1] to CIELAB (..., 3) under D65 illuminant.

    Fully differentiable and GPU-compatible.
    """
    rgb_c = rgb.clamp(0.0, 1.0)
    low = rgb_c / 12.92
    high = torch.pow(((rgb_c + 0.055) / 1.055).clamp(min=1e-8), 2.4)
    lin = torch.where(rgb_c <= 0.04045, low, high)

    r = lin[..., 0]
    g = lin[..., 1]
    b = lin[..., 2]

    # CIE 1931 2-deg D65 matrix
    x = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b

    # Normalize by D65 white point (0.95047, 1.00000, 1.08883)
    xr = x / 0.95047
    yr = y / 1.00000
    zr = z / 1.08883

    delta = 6.0 / 29.0
    delta3 = delta * delta * delta  # ~0.00885645
    inv_3delta2 = 1.0 / (3.0 * delta * delta)
    offset = 4.0 / 29.0

    def _f(t: torch.Tensor) -> torch.Tensor:
        return torch.where(
            t > delta3,
            torch.pow(t.clamp(min=delta3), 1.0 / 3.0),
            t * inv_3delta2 + offset,
        )

    fx = _f(xr)
    fy = _f(yr)
    fz = _f(zr)

    l_star = 116.0 * fy - 16.0
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)
    return torch.stack([l_star, a_star, b_star], dim=-1)


def _compute_sobel_weights(target_hwc: torch.Tensor, alpha_edge: float = 4.0) -> torch.Tensor:
    """Precompute unit-mean Sobel gradient magnitude weight map (1, H, W, 1) from target."""
    device = target_hwc.device
    dtype = target_hwc.dtype
    lum = (
        0.299 * target_hwc[..., 0]
        + 0.587 * target_hwc[..., 1]
        + 0.114 * target_hwc[..., 2]
    ).view(1, 1, target_hwc.shape[0], target_hwc.shape[1])

    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=device,
        dtype=dtype,
    ).view(1, 1, 3, 3)
    ky = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        device=device,
        dtype=dtype,
    ).view(1, 1, 3, 3)

    padded = F.pad(lum, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(padded, kx)
    gy = F.conv2d(padded, ky)
    mag = torch.sqrt(gx * gx + gy * gy + 1e-12)
    mag_max = mag.max()
    if float(mag_max) > 1e-8:
        mag_norm = mag / mag_max
    else:
        mag_norm = torch.zeros_like(mag)

    raw_w = 1.0 + alpha_edge * mag_norm
    unit_w = raw_w / raw_w.mean().clamp(min=1e-8)
    return unit_w.permute(0, 2, 3, 1).contiguous()  # (1, H, W, 1)


def _gaussian_kernel_2d(
    window_size: int,
    sigma: float,
    channels: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=torch.float64) - (window_size - 1) / 2.0
    g1 = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    g1 = g1 / g1.sum()
    g2 = torch.outer(g1, g1)
    g2 = (g2 / g2.sum()).to(dtype=dtype)
    return g2.view(1, 1, window_size, window_size).repeat(channels, 1, 1, 1)


def _compute_spectral_saliency_weights(
    target_hwc: torch.Tensor,
    alpha_sal: float = 4.0,
) -> torch.Tensor:
    """Precompute unit-mean spectral residual saliency weight map (1, H, W, 1) (Hou & Zhang 2007)."""
    device = target_hwc.device
    dtype = target_hwc.dtype
    h, w, _ = target_hwc.shape
    lum = (
        0.299 * target_hwc[..., 0]
        + 0.587 * target_hwc[..., 1]
        + 0.114 * target_hwc[..., 2]
    )
    fft = torch.fft.fft2(lum.to(torch.float32))
    amp = torch.abs(fft)
    log_amp = torch.log(amp + 1e-8)
    phase = torch.angle(fft)

    # 3x3 local average of log amplitude
    la_4d = log_amp.view(1, 1, h, w)
    avg_la = F.avg_pool2d(F.pad(la_4d, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)[0, 0]
    spectral_residual = log_amp - avg_la

    exp_sr = torch.exp(spectral_residual.clamp(-20.0, 20.0))
    reconstructed = torch.polar(exp_sr, phase)
    sal = torch.abs(torch.fft.ifft2(reconstructed)) ** 2

    # Smooth saliency map with Gaussian filter
    ksize = max(3, min(11, (min(h, w) // 8) | 1))
    sigma = max(1.0, ksize / 3.0)
    g_kernel = _gaussian_kernel_2d(ksize, sigma, 1, device=device, dtype=torch.float32)
    pad = ksize // 2
    sal_smooth = F.conv2d(F.pad(sal.view(1, 1, h, w), (pad, pad, pad, pad), mode="reflect"), g_kernel)

    s_min = sal_smooth.min()
    s_max = sal_smooth.max()
    if float(s_max - s_min) > 1e-8:
        sal_norm = (sal_smooth - s_min) / (s_max - s_min)
    else:
        sal_norm = torch.zeros_like(sal_smooth)

    raw_w = (1.0 + alpha_sal * sal_norm).to(dtype=dtype)
    unit_w = raw_w / raw_w.mean().clamp(min=1e-8)
    return unit_w.permute(0, 2, 3, 1).contiguous()  # (1, H, W, 1)


class FitnessEvaluator:
    """Stateful fitness evaluator caching target representations on the chosen device."""

    def __init__(
        self,
        target_img: torch.Tensor,
        metric: str = "l1",
        lambda_n: float = 0.0,
        device: torch.device | str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.metric = metric.strip().lower()
        self.lambda_n = float(lambda_n)

        t = torch.as_tensor(target_img, dtype=torch.float32, device=self.device)
        assert t.ndim == 3 and t.shape[2] == 3, f"Expected target (H, W, 3), got {t.shape}"
        self.target_hwc = t.clamp(0.0, 1.0)
        self.height, self.width, _ = self.target_hwc.shape
        self.target_bchw = self.target_hwc.permute(2, 0, 1).unsqueeze(0).contiguous()  # (1, 3, H, W)
        self.target_bhwc = self.target_hwc.unsqueeze(0).contiguous()  # (1, H, W, 3)

        # Lazy caches for target-specific auxiliary maps
        self._target_lab: torch.Tensor | None = None
        self._sobel_weights: torch.Tensor | None = None
        self._saliency_weights: torch.Tensor | None = None
        self._ssim_window: torch.Tensor | None = None
        self._ssim_pad: int = 0
        self._ssim_target_stats: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._ms_kernel: torch.Tensor | None = None
        self._ms_target_pyr: list[torch.Tensor] | None = None
        self._lpips_fn: nn.Module | None = None
        self._clip_bundle: tuple[nn.Module, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._compiled_error: Callable[[torch.Tensor], torch.Tensor] | None = None
        self._compile_mode = "off"
        self._compile_warning_emitted = False

        # Validate metric eagerly
        valid = set(CORE_METRICS) | set(OPTIONAL_DEEP_METRICS) | {"mse", "rmse"}
        if self.metric not in valid:
            raise ValueError(f"Unknown fitness metric '{metric}'. Supported: {sorted(valid)}")

    def _compute_error_eager(self, rendered_bhwc: torch.Tensor, metric: str | None = None) -> torch.Tensor:
        """Compute normalized error tensor of shape (P,) for rendered batch (P, H, W, 3)."""
        m = (metric or self.metric).strip().lower()
        if rendered_bhwc.ndim == 3:
            rendered_bhwc = rendered_bhwc.unsqueeze(0)

        x = rendered_bhwc.to(device=self.device, dtype=torch.float32)

        if m in {"l2", "mse"}:
            # Normalized by (H * W * C)
            diff = x - self.target_bhwc
            return (diff * diff).mean(dim=(1, 2, 3))

        if m == "rmse":
            diff = x - self.target_bhwc
            mse = (diff * diff).mean(dim=(1, 2, 3))
            eps = 1e-12
            return torch.sqrt(mse + eps) - math.sqrt(eps)

        if m == "l1":
            return (x - self.target_bhwc).abs().mean(dim=(1, 2, 3))

        if m in {"lab", "cielab"}:
            if self._target_lab is None:
                self._target_lab = srgb_to_cielab(self.target_bhwc)
            x_lab = srgb_to_cielab(x)
            dlab = x_lab - self._target_lab  # (P, H, W, 3)
            eps = 1e-10
            # CIE76 Delta E normalized by 100 (= 3 * DeltaE / 100 averaged over H*W*3)
            delta_e = torch.sqrt((dlab * dlab).sum(dim=-1) + eps) - math.sqrt(eps)
            return (delta_e / 100.0).mean(dim=(1, 2))

        if m == "edge_l1":
            if self._sobel_weights is None:
                self._sobel_weights = _compute_sobel_weights(self.target_hwc)
            return (self._sobel_weights * (x - self.target_bhwc).abs()).mean(dim=(1, 2, 3))

        if m == "saliency_l1":
            if self._saliency_weights is None:
                self._saliency_weights = _compute_spectral_saliency_weights(self.target_hwc)
            return (self._saliency_weights * (x - self.target_bhwc).abs()).mean(dim=(1, 2, 3))

        if m == "ssim":
            return self._compute_ssim_error(x)

        if m == "ms_l1":
            return self._compute_ms_l1_error(x)

        if m == "lpips":
            return self._compute_lpips_error(x)

        if m == "clip":
            return self._compute_clip_error(x)

        raise ValueError(f"Unsupported metric '{m}'.")

    def set_compile(self, mode: str | bool | None = "auto", backend_mode: str = "default") -> None:
        """Optionally compile this evaluator after initializing metric-specific caches.

        Compile failures are non-fatal. The eager implementation remains available
        on unsupported Torch/back-end combinations.
        """
        from .rasterizer import resolve_compile_mode

        resolved = resolve_compile_mode(mode, self.device)
        self._compile_mode = resolved
        self._compiled_error = None
        if resolved == "off":
            return
        if not hasattr(torch, "compile"):
            self._warn_compile("torch.compile is unavailable; using eager fitness evaluation")
            return
        try:
            # Do this before tracing, so cached target transforms are not created
            # inside a compiled graph.
            self._compute_error_eager(self.target_bhwc)
            self._compiled_error = torch.compile(self._compute_error_eager, mode=backend_mode)
        except Exception as exc:  # pragma: no cover - backend dependent
            self._warn_compile(f"torch.compile setup failed for fitness ({exc}); using eager evaluation")
            self._compiled_error = None

    def _warn_compile(self, message: str) -> None:
        if not self._compile_warning_emitted:
            self._compile_warning_emitted = True
            warnings.warn(message, RuntimeWarning, stacklevel=3)

    def compute_error(self, rendered_bhwc: torch.Tensor, metric: str | None = None) -> torch.Tensor:
        """Compute errors, dispatching to the optional compiled default metric."""
        if metric is None and self._compiled_error is not None:
            try:
                return self._compiled_error(rendered_bhwc)
            except Exception as exc:  # pragma: no cover - backend dependent
                self._warn_compile(f"torch.compile execution failed for fitness ({exc}); using eager evaluation")
                self._compiled_error = None
        return self._compute_error_eager(rendered_bhwc, metric=metric)

    def _compute_ssim_error(self, x_bhwc: torch.Tensor) -> torch.Tensor:
        """Compute DSSIM = (1 - mean_SSIM) / 2 in [0, 1], normalized over (H * W * 3).

        Uses the cancellation-free algebraic identity:
            1 - (B * D) / (A * C) = ((A - B) * C + B * (C - D)) / (A * C)
        where A - B = (mu_x - mu_y)^2 and C - D = Var_G(x - y), guaranteeing exact 0.0
        at x == y without float32 catastrophic cancellation.
        """
        if self._ssim_window is None:
            min_side = min(self.height, self.width)
            win = min(11, min_side if (min_side % 2 == 1) else max(3, min_side - 1))
            self._ssim_window = _gaussian_kernel_2d(
                window_size=win,
                sigma=1.5,
                channels=3,
                device=self.device,
                dtype=torch.float32,
            )
            self._ssim_pad = win // 2
            y = self.target_bchw
            y_pad = F.pad(y, (self._ssim_pad,) * 4, mode="reflect")
            mu_y = F.conv2d(y_pad, self._ssim_window, groups=3)
            yc = y_pad - 0.5
            mu_yc = F.conv2d(yc, self._ssim_window, groups=3)
            sigma_y2 = (F.conv2d(yc * yc, self._ssim_window, groups=3) - mu_yc * mu_yc).clamp(min=0.0)
            self._ssim_target_stats = (y_pad, mu_y, sigma_y2)

        assert self._ssim_window is not None and self._ssim_target_stats is not None
        y_pad, mu_y, sigma_y2 = self._ssim_target_stats

        x_bchw = x_bhwc.permute(0, 3, 1, 2).contiguous()
        x_pad = F.pad(x_bchw, (self._ssim_pad,) * 4, mode="reflect")
        mu_x = F.conv2d(x_pad, self._ssim_window, groups=3)

        xc = x_pad - 0.5
        mu_xc = F.conv2d(xc, self._ssim_window, groups=3)
        sigma_x2 = (F.conv2d(xc * xc, self._ssim_window, groups=3) - mu_xc * mu_xc).clamp(min=0.0)

        diff_pad = x_pad - y_pad
        mu_diff = F.conv2d(diff_pad, self._ssim_window, groups=3)
        var_diff = (F.conv2d(diff_pad * diff_pad, self._ssim_window, groups=3) - mu_diff * mu_diff).clamp(min=0.0)

        c1 = 0.01**2
        c2 = 0.03**2
        a_term = mu_x * mu_x + mu_y * mu_y + c1
        b_term = (2.0 * mu_x * mu_y + c1).clamp(min=0.0)
        c_term = sigma_x2 + sigma_y2 + c2

        one_minus_ssim = (mu_diff * mu_diff * c_term + b_term * var_diff) / (a_term * c_term)
        return (0.5 * one_minus_ssim).mean(dim=(1, 2, 3))

    def _build_gaussian_pyramid(self, img_bchw: torch.Tensor, max_levels: int = 4) -> list[torch.Tensor]:
        if self._ms_kernel is None:
            self._ms_kernel = _gaussian_kernel_2d(
                window_size=5,
                sigma=1.0,
                channels=3,
                device=self.device,
                dtype=torch.float32,
            )
        pyr = [img_bchw]
        cur = img_bchw
        for _ in range(max_levels - 1):
            if min(cur.shape[2], cur.shape[3]) < 8:
                break
            blurred = F.conv2d(F.pad(cur, (2, 2, 2, 2), mode="reflect"), self._ms_kernel, groups=3)
            cur = F.avg_pool2d(blurred, kernel_size=2, stride=2)
            pyr.append(cur)
        return pyr

    def _compute_ms_l1_error(self, x_bhwc: torch.Tensor) -> torch.Tensor:
        if self._ms_target_pyr is None:
            self._ms_target_pyr = self._build_gaussian_pyramid(self.target_bchw, max_levels=4)

        x_pyr = self._build_gaussian_pyramid(x_bhwc.permute(0, 3, 1, 2).contiguous(), max_levels=4)
        total = torch.zeros(x_bhwc.shape[0], device=self.device, dtype=torch.float32)
        n_levels = len(self._ms_target_pyr)
        for xs, ys in zip(x_pyr, self._ms_target_pyr):
            total = total + (xs - ys).abs().mean(dim=(1, 2, 3))
        return total / float(n_levels)

    def _compute_lpips_error(self, x_bhwc: torch.Tensor) -> torch.Tensor:
        if self._lpips_fn is None:
            try:
                import lpips
            except ImportError as exc:
                raise RuntimeError("Optional metric 'lpips' requires `pip install lpips`.") from exc
            self._lpips_fn = lpips.LPIPS(net="squeeze").to(self.device).eval()
            for p in self._lpips_fn.parameters():
                p.requires_grad_(False)
        x_in = x_bhwc.permute(0, 3, 1, 2) * 2.0 - 1.0
        y_in = self.target_bchw * 2.0 - 1.0
        d = self._lpips_fn(x_in, y_in).view(-1)
        return torch.where(d.abs() < 1e-6, torch.zeros_like(d), d.clamp(min=0.0))

    def _compute_clip_error(self, x_bhwc: torch.Tensor) -> torch.Tensor:
        if self._clip_bundle is None:
            try:
                import open_clip
            except ImportError as exc:
                raise RuntimeError("Optional metric 'clip' requires `pip install open_clip_torch`.") from exc
            model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
            model = model.to(self.device).eval()
            for p in model.parameters():
                p.requires_grad_(False)
            mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=self.device).view(1, 3, 1, 1)
            std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=self.device).view(1, 3, 1, 1)
            y_res = F.interpolate(self.target_bchw, size=(224, 224), mode="bilinear", align_corners=False)
            with torch.no_grad():
                t_feat = F.normalize(model.encode_image((y_res - mean) / std), dim=-1)
            self._clip_bundle = (model, t_feat, mean, std)
        model, t_feat, mean, std = self._clip_bundle
        x_res = F.interpolate(
            x_bhwc.permute(0, 3, 1, 2), size=(224, 224), mode="bilinear", align_corners=False
        )
        x_feat = F.normalize(model.encode_image((x_res - mean) / std), dim=-1)
        cos_sim = (x_feat * t_feat).sum(dim=-1)
        err = (1.0 - cos_sim) * 0.5
        return torch.where(err.abs() < 1e-6, torch.zeros_like(err), err.clamp(min=0.0))

    def evaluate_rendered(
        self,
        rendered_bhwc: torch.Tensor,
        lengths: torch.Tensor | Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (err, fitness) tensors of shape (P,), where fitness = err + lambda_n * N."""
        err = self.compute_error(rendered_bhwc)
        if lengths is None or self.lambda_n == 0.0:
            return err, err.clone()
        len_t = torch.as_tensor(lengths, dtype=torch.float32, device=self.device)
        fit = err + self.lambda_n * len_t
        return err, fit

    @torch.no_grad()
    def cross_evaluate_image(
        self,
        rendered_hwc: torch.Tensor,
        metrics: Sequence[str] = CORE_METRICS,
    ) -> dict[str, float]:
        """Evaluate a single rendered image (H, W, 3) across all specified metrics + PSNR."""
        r = torch.as_tensor(rendered_hwc, dtype=torch.float32, device=self.device)
        if r.ndim == 3:
            r = r.unsqueeze(0)
        out: dict[str, float] = {}
        for m in metrics:
            val = float(self.compute_error(r, metric=m)[0].item())
            out[m] = val
        mse = float(self.compute_error(r, metric="l2")[0].item())
        out["psnr"] = 99.0 if mse <= 1e-10 else float(-10.0 * math.log10(mse))
        return out
