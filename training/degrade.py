"""Synthetic video damage for restoration training.

Clear eye crops get motion or focus blur, optional rescaling, noise, and compression,
so a restorer can learn to undo them. Settings come from configs/restore.yaml.
"""

import cv2
import numpy as np


def motion_kernel(length: int, angle_deg: float) -> np.ndarray:
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2, :] = 1.0
    center = ((length - 1) / 2, (length - 1) / 2)
    kernel = cv2.warpAffine(kernel, cv2.getRotationMatrix2D(center, angle_deg, 1.0), (length, length))
    return kernel / max(float(kernel.sum()), 1e-6)


def degrade(img: np.ndarray, cfg: dict, rng: np.random.Generator) -> np.ndarray:
    """Damage one BGR crop. The same rng state always gives the same result."""
    out = img.copy()
    motion = rng.random() < cfg["motion_p"]
    if motion:
        lo, hi = cfg["motion_length"]
        length = int(rng.integers(lo, hi + 1)) | 1
        out = cv2.filter2D(out, -1, motion_kernel(length, float(rng.uniform(0, 180))))
    if rng.random() < cfg["gaussian_p"] or not motion:
        out = cv2.GaussianBlur(out, (0, 0), float(rng.uniform(*cfg["gaussian_sigma"])))
    if rng.random() < cfg["rescale_p"]:
        h, w = out.shape[:2]
        s = float(rng.uniform(*cfg["rescale"]))
        small = cv2.resize(out, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < cfg["noise_p"]:
        noise = rng.normal(0, float(rng.uniform(*cfg["noise_sigma"])), out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < cfg["jpeg_p"]:
        quality = int(rng.integers(cfg["jpeg_quality"][0], cfg["jpeg_quality"][1] + 1))
        _, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, quality])
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return out


def sharpness(img: np.ndarray, size: int = 96) -> float:
    """Laplacian variance after resizing to `size`."""
    gray = cv2.cvtColor(cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def fit(img: np.ndarray, size: int) -> np.ndarray:
    interp = cv2.INTER_AREA if img.shape[1] > size else cv2.INTER_CUBIC
    return cv2.resize(img, (size, size), interpolation=interp)