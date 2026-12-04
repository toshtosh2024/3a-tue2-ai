"""Target image loaders, synthetic geometric benchmarks, noise corruptions, and A/B transfer pairs."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
from skimage import data as skdata
import torch


BUILTIN_IMAGES = (
    "astronaut",
    "astronaut_full",
    "chelsea",
    "coffee",
    "rocket",
    "geometric",
    "circles",
    "squares",
    "gradient",
)


def _center_square_crop(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    return img[y0 : y0 + side, x0 : x0 + side]


def _resize_rgb_float(img: np.ndarray, size: int | tuple[int, int]) -> np.ndarray:
    if isinstance(size, int):
        h, w = size, size
    else:
        h, w = size
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    elif img.shape[2] == 4:
        img = img[:, :, :3]

    if img.dtype == np.uint8:
        arr = img.astype(np.float32) / 255.0
    else:
        arr = img.astype(np.float32)
        if arr.max() > 1.0 + 1e-5:
            arr = arr / 255.0
    interp = cv2.INTER_AREA if (arr.shape[0] >= h and arr.shape[1] >= w) else cv2.INTER_LINEAR
    resized = cv2.resize(arr, (w, h), interpolation=interp)
    return np.clip(resized, 0.0, 1.0).astype(np.float32)


def make_synthetic_image(name: str, height: int = 128, width: int = 128) -> np.ndarray:
    """Generate clean synthetic geometric benchmark images in [0, 1] float32 (H, W, 3)."""
    ys = (np.arange(height, dtype=np.float32) + 0.5) / float(height)
    xs = (np.arange(width, dtype=np.float32) + 0.5) / float(width)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")

    key = name.lower()
    if key == "gradient":
        r = 0.15 + 0.75 * xx
        g = 0.20 + 0.65 * (1.0 - yy)
        b = 0.35 + 0.55 * (0.5 * xx + 0.5 * yy)
        img = np.stack([r, g, b], axis=-1)
        # Soft radial sun glow
        dist2 = (xx - 0.72) ** 2 + (yy - 0.28) ** 2
        glow = np.exp(-dist2 / (2.0 * 0.14**2))[..., None]
        img = img * (1.0 - 0.55 * glow) + np.array([1.0, 0.92, 0.65], dtype=np.float32) * (0.55 * glow)
        return np.clip(img, 0.0, 1.0).astype(np.float32)

    if key == "circles":
        img = np.zeros((height, width, 3), dtype=np.float32)
        img[..., 0] = 0.10 + 0.12 * yy
        img[..., 1] = 0.12 + 0.15 * xx
        img[..., 2] = 0.22 + 0.10 * (1.0 - yy)
        specs = [
            (0.35, 0.38, 0.26, (0.92, 0.30, 0.25), 0.92),
            (0.66, 0.44, 0.24, (0.20, 0.72, 0.88), 0.85),
            (0.48, 0.68, 0.22, (0.96, 0.82, 0.22), 0.85),
            (0.48, 0.48, 0.10, (0.98, 0.98, 0.98), 0.95),
        ]
        for cx, cy, rad, col, alpha in specs:
            mask = (((xx - cx) ** 2 + (yy - cy) ** 2) <= rad**2)[..., None].astype(np.float32)
            c = np.array(col, dtype=np.float32)
            img = img * (1.0 - alpha * mask) + c * (alpha * mask)
        return np.clip(img, 0.0, 1.0).astype(np.float32)

    if key == "squares":
        img = np.ones((height, width, 3), dtype=np.float32) * np.array([0.94, 0.93, 0.89], dtype=np.float32)
        rects = [
            (0.08, 0.10, 0.52, 0.50, (0.85, 0.18, 0.16)),
            (0.56, 0.10, 0.92, 0.42, (0.15, 0.36, 0.78)),
            (0.12, 0.56, 0.46, 0.90, (0.95, 0.78, 0.15)),
            (0.52, 0.48, 0.90, 0.88, (0.18, 0.65, 0.44)),
            (0.36, 0.34, 0.64, 0.62, (0.16, 0.16, 0.20)),
        ]
        for x0, y0, x1, y1, col in rects:
            mask = (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
            img[mask] = np.array(col, dtype=np.float32)
        return img

    if key == "geometric":
        # Composite scene combining smooth gradient background + circle + rotated square + sharp bars
        bg_r = 0.12 + 0.35 * yy
        bg_g = 0.16 + 0.30 * xx
        bg_b = 0.32 + 0.40 * (1.0 - 0.5 * xx - 0.5 * yy)
        img = np.stack([bg_r, bg_g, bg_b], axis=-1)

        # Axis-aligned warm rectangle
        rect_mask = (xx >= 0.10) & (xx <= 0.52) & (yy >= 0.14) & (yy <= 0.56)
        img[rect_mask] = np.array([0.90, 0.36, 0.22], dtype=np.float32)

        # Rotated diamond / square
        u = (xx - 0.66) * np.cos(0.6) + (yy - 0.64) * np.sin(0.6)
        v = -(xx - 0.66) * np.sin(0.6) + (yy - 0.64) * np.cos(0.6)
        rot_mask = (np.abs(u) <= 0.20) & (np.abs(v) <= 0.20)
        img[rot_mask] = np.array([0.18, 0.78, 0.66], dtype=np.float32)

        # Overlapping golden circle
        circ_mask = ((xx - 0.54) ** 2 + (yy - 0.34) ** 2) <= 0.19**2
        img[circ_mask] = 0.80 * np.array([0.98, 0.84, 0.24], dtype=np.float32) + 0.20 * img[circ_mask]

        # Small crisp white inner ring/dot + bottom accent bar
        dot_mask = ((xx - 0.28) ** 2 + (yy - 0.76) ** 2) <= 0.11**2
        img[dot_mask] = np.array([0.95, 0.95, 0.98], dtype=np.float32)
        return np.clip(img, 0.0, 1.0).astype(np.float32)

    raise ValueError(f"Unknown synthetic image '{name}'.")


def load_target_image(name_or_path: str, size: int | tuple[int, int] = 128) -> np.ndarray:
    """Load a target RGB image as float32 (H, W, 3) in [0, 1].

    Supports built-in names ('astronaut', 'chelsea', 'coffee', 'rocket', 'geometric',
    'circles', 'squares', 'gradient') or a filesystem path.
    """
    if isinstance(size, int):
        h, w = size, size
    else:
        h, w = size

    key = name_or_path.strip()
    low = key.lower()

    if low in {"geometric", "circles", "squares", "gradient"}:
        return make_synthetic_image(low, height=h, width=w)

    if low in {"astronaut", "astronaut_face"}:
        raw = skdata.astronaut()  # (512, 512, 3)
        face_crop = raw[15:255, 95:335]  # Centered on astronaut face
        return _resize_rgb_float(face_crop, (h, w))

    if low == "astronaut_full":
        return _resize_rgb_float(skdata.astronaut(), (h, w))

    if low in {"chelsea", "cat"}:
        return _resize_rgb_float(_center_square_crop(skdata.chelsea()), (h, w))

    if low == "coffee":
        return _resize_rgb_float(_center_square_crop(skdata.coffee()), (h, w))

    if low == "rocket":
        return _resize_rgb_float(_center_square_crop(skdata.rocket()), (h, w))

    path = Path(key)
    if path.exists():
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to decode image file: {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return _resize_rgb_float(rgb, (h, w))

    raise ValueError(
        f"Unknown image '{name_or_path}'. Built-in choices: {BUILTIN_IMAGES} or a valid file path."
    )


def compute_mean_color(img: np.ndarray | torch.Tensor) -> np.ndarray:
    """Return mean RGB color of shape (3,) float32 in [0, 1]."""
    if isinstance(img, torch.Tensor):
        return img.detach().mean(dim=(0, 1)).cpu().numpy().astype(np.float32)
    return np.asarray(img, dtype=np.float32).mean(axis=(0, 1)).astype(np.float32)


def add_noise(
    clean_img: np.ndarray,
    noise_type: str,
    rng: np.random.Generator,
    sigma: float = 0.1,
    amount: float = 0.10,
) -> np.ndarray:
    """Create a noisy training observation in [0, 1] for E5(a)."""
    nt = noise_type.lower()
    if nt == "clean" or nt == "none":
        return clean_img.copy()
    if nt in {"gaussian", "gauss"}:
        noisy = clean_img + rng.normal(0.0, sigma, size=clean_img.shape).astype(np.float32)
        return np.clip(noisy, 0.0, 1.0).astype(np.float32)
    if nt in {"salt_pepper", "salt_and_pepper", "sp"}:
        noisy = clean_img.copy()
        u = rng.uniform(0.0, 1.0, size=clean_img.shape[:2])
        salt = u < (amount * 0.5)
        pepper = (u >= (amount * 0.5)) & (u < amount)
        noisy[salt] = 1.0
        noisy[pepper] = 0.0
        return noisy
    raise ValueError(f"Unsupported noise_type '{noise_type}'.")


def make_similar_pair(
    base_name: str = "astronaut",
    variant: str = "recolor",
    size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate paired images (Image A, Image B) for E5(b) transfer experiments.

    Variants:
        - "recolor": Same underlying scene geometry, strong HSV hue rotation + warm contrast shift.
        - "shift_recolor": Small spatial shift (~4% translation) + color/lighting shift.
    """
    img_a = load_target_image(base_name, size=size)
    v = variant.lower()

    # Convert RGB [0, 1] -> uint8 -> HSV shift -> float32
    rgb_u8 = np.clip(np.round(img_a * 255.0), 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + 55.0) % 180.0  # ~110 degree hue shift
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.15, 0.0, 255.0)
    hsv[..., 2] = np.clip(hsv[..., 2] * 0.92 + 15.0, 0.0, 255.0)
    img_b = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0

    if v == "recolor":
        return img_a, np.clip(img_b, 0.0, 1.0).astype(np.float32)

    if v == "shift_recolor":
        h, w, _ = img_b.shape
        dx = max(1, int(round(0.04 * w)))
        dy = max(1, int(round(0.03 * h)))
        mat = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float32)
        shifted = cv2.warpAffine(img_b, mat, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        return img_a, np.clip(shifted, 0.0, 1.0).astype(np.float32)

    raise ValueError(f"Unknown pair variant '{variant}'. Expected 'recolor' or 'shift_recolor'.")


def save_image_png(img: np.ndarray | torch.Tensor, path: str | Path) -> Path:
    """Save float32 [0, 1] RGB image (H, W, 3) to PNG."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(img, torch.Tensor):
        arr = img.detach().cpu().numpy()
    else:
        arr = np.asarray(img)
    u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(u8, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(p), bgr)
    return p
