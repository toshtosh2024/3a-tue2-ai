"""Unit tests for the PyTorch batch triangle rasterizer (hard, SSAA, soft, CPU/CUDA)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tri_ga.rasterizer import render_batch, render_individual, resolve_device
from tri_ga.representation import Individual, pack_population, random_individual


def test_known_triangle_area_and_pixels() -> None:
    """Known right triangle should paint interior pixels accurately and match analytic area."""
    h, w = 200, 200
    bg = torch.zeros(3, dtype=torch.float32)
    # Right triangle: (0.1, 0.1) -> (0.9, 0.1) -> (0.1, 0.7), analytic area = 0.5 * 0.8 * 0.6 = 0.24
    tri = torch.tensor(
        [[[0.1, 0.1, 0.9, 0.1, 0.1, 0.7, 1.0, 0.0, 0.0, 1.0]]],
        dtype=torch.float32,
    )
    out = render_batch(tri, height=h, width=w, bg_color=bg)[0]  # (H, W, 3)

    covered_fraction = float(out[:, :, 0].mean().item())
    assert abs(covered_fraction - 0.24) < 0.008

    # Point (x=0.25, y=0.25) is strictly inside -> red (1, 0, 0)
    assert torch.allclose(out[int(0.25 * h), int(0.25 * w)], torch.tensor([1.0, 0.0, 0.0]))
    # Point (x=0.80, y=0.60) is strictly outside -> black (0, 0, 0)
    assert torch.allclose(out[int(0.60 * h), int(0.80 * w)], torch.tensor([0.0, 0.0, 0.0]))


def test_winding_order_invariance_and_degenerate_triangle() -> None:
    """CW and CCW vertex orders must render identically; collinear triangles paint 0 pixels."""
    h, w = 96, 96
    bg = torch.tensor([0.2, 0.3, 0.4], dtype=torch.float32)
    ccw = torch.tensor([[[0.15, 0.20, 0.85, 0.25, 0.40, 0.85, 0.9, 0.8, 0.1, 0.7]]])
    cw = torch.tensor([[[0.15, 0.20, 0.40, 0.85, 0.85, 0.25, 0.9, 0.8, 0.1, 0.7]]])

    img_ccw = render_batch(ccw, height=h, width=w, bg_color=bg)
    img_cw = render_batch(cw, height=h, width=w, bg_color=bg)
    assert torch.allclose(img_ccw, img_cw, atol=1e-6)

    # Collinear triangle: (0.1, 0.1), (0.5, 0.5), (0.9, 0.9)
    degen = torch.tensor([[[0.1, 0.1, 0.5, 0.5, 0.9, 0.9, 1.0, 1.0, 1.0, 1.0]]])
    img_degen = render_batch(degen, height=h, width=w, bg_color=bg)[0]
    expected_bg = bg.view(1, 1, 3).expand(h, w, 3)
    assert torch.allclose(img_degen, expected_bg, atol=1e-6)


def test_alpha_compositing_and_drawing_order() -> None:
    """Alpha blending and back-to-front list order must match exact compositing equations."""
    h, w = 64, 64
    bg = torch.tensor([0.2, 0.4, 0.6], dtype=torch.float32)
    # Full-canvas covering triangles (covering center pixel (32, 32))
    c0 = torch.tensor([1.0, 0.0, 0.0])
    a0 = 0.5
    c1 = torch.tensor([0.0, 1.0, 0.0])
    a1 = 0.6

    t0 = [0.0, 0.0, 1.0, 0.0, 0.5, 1.0, float(c0[0]), float(c0[1]), float(c0[2]), a0]
    t1 = [0.0, 0.0, 1.0, 0.0, 0.5, 1.0, float(c1[0]), float(c1[1]), float(c1[2]), a1]

    # Order [t0, t1]
    genes_01 = torch.tensor([[t0, t1]], dtype=torch.float32)
    img_01 = render_batch(genes_01, height=h, width=w, bg_color=bg)[0, 16, 32]
    after_0 = (1.0 - a0) * bg + a0 * c0
    expected_01 = (1.0 - a1) * after_0 + a1 * c1
    assert torch.allclose(img_01, expected_01, atol=1e-6)

    # Reversed order [t1, t0] must differ and match reversed equation
    genes_10 = torch.tensor([[t1, t0]], dtype=torch.float32)
    img_10 = render_batch(genes_10, height=h, width=w, bg_color=bg)[0, 16, 32]
    after_1 = (1.0 - a1) * bg + a1 * c1
    expected_10 = (1.0 - a0) * after_1 + a0 * c0
    assert torch.allclose(img_10, expected_10, atol=1e-6)
    assert not torch.allclose(img_01, img_10, atol=1e-3)


def test_variable_length_padding_and_chunking() -> None:
    """Packed variable-length batch with valid_mask must match individual renders and chunking."""
    rng = np.random.default_rng(123)
    ind_a = random_individual(3, rng=rng)
    ind_b = random_individual(9, rng=rng)
    ind_c = random_individual(0, rng=rng)

    bg = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32)
    padded, mask, _ = pack_population([ind_a, ind_b, ind_c], device="cpu")
    # Contaminate inactive padded slots with opaque white triangles to verify mask blocks them
    padded[0, 3:, :] = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    padded[2, :, :] = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0])

    batch_out = render_batch(padded, height=48, width=48, bg_color=bg, valid_mask=mask, chunk_size=2)
    single_a = render_individual(ind_a, height=48, width=48, bg_color=bg)
    single_b = render_individual(ind_b, height=48, width=48, bg_color=bg)
    single_c = render_individual(ind_c, height=48, width=48, bg_color=bg)

    assert torch.allclose(batch_out[0], single_a, atol=1e-6)
    assert torch.allclose(batch_out[1], single_b, atol=1e-6)
    assert torch.allclose(batch_out[2], single_c, atol=1e-6)


def test_ssaa_and_soft_rasterizer_gradients() -> None:
    """2x2 SSAA produces anti-aliased edge pixels, and soft rasterizer approaches hard + has gradients."""
    h, w = 64, 64
    bg = torch.zeros(3, dtype=torch.float32)
    tri_base = torch.tensor([[[0.12, 0.15, 0.88, 0.22, 0.35, 0.85, 1.0, 0.5, 0.25, 0.9]]])

    hard_1x = render_batch(tri_base, height=h, width=w, bg_color=bg, ssaa=1)
    hard_2x = render_batch(tri_base, height=h, width=w, bg_color=bg, ssaa=2)
    assert abs(float(hard_1x.mean() - hard_2x.mean())) < 0.01
    # SSAA should introduce intermediate boundary values between 0 and 0.9
    r_chan = hard_2x[0, :, :, 0]
    has_subpixel = ((r_chan > 0.05) & (r_chan < 0.85)).any()
    assert bool(has_subpixel)

    # Soft rasterizer with tiny tau matches hard rasterizer closely
    soft_sharp = render_batch(tri_base, height=h, width=w, bg_color=bg, soft=True, tau=1e-4)
    assert float((soft_sharp - hard_1x).abs().mean().item()) < 0.01

    # Differentiability check across vertices, RGB, and alpha
    tri_param = tri_base.clone().requires_grad_(True)
    soft_out = render_batch(tri_param, height=h, width=w, bg_color=bg, soft=True, tau=0.02)
    loss = (soft_out - 0.5).pow(2).mean()
    loss.backward()
    assert tri_param.grad is not None
    assert torch.isfinite(tri_param.grad).all()
    assert float(tri_param.grad[..., :6].abs().sum().item()) > 0.0
    assert float(tri_param.grad[..., 6:9].abs().sum().item()) > 0.0
    assert float(tri_param.grad[..., 9].abs().sum().item()) > 0.0


def test_device_resolution() -> None:
    """Verify resolve_device behavior on CPU and CUDA availability."""
    assert resolve_device("cpu") == torch.device("cpu")
    auto_dev = resolve_device("auto")
    assert auto_dev.type in {"cpu", "cuda"}
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            resolve_device("cuda")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available on this machine")
def test_cpu_cuda_consistency() -> None:
    """Verify exact CPU vs CUDA rasterizer agreement when CUDA exists."""
    rng = np.random.default_rng(77)
    inds = [random_individual(15, rng=rng) for _ in range(8)]
    bg_cpu = torch.tensor([0.3, 0.4, 0.5], dtype=torch.float32)

    g_cpu, m_cpu, _ = pack_population(inds, device="cpu")
    g_gpu, m_gpu, _ = pack_population(inds, device="cuda")

    out_cpu = render_batch(g_cpu, height=64, width=64, bg_color=bg_cpu, valid_mask=m_cpu, ssaa=2)
    out_gpu = render_batch(g_gpu, height=64, width=64, bg_color=bg_cpu.cuda(), valid_mask=m_gpu, ssaa=2)
    assert torch.allclose(out_cpu, out_gpu.cpu(), atol=1e-5)
