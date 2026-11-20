"""Multi-frame eye fusion: lines up the same eye from neighboring video frames and combines them.

Noise changes from frame to frame while real edges stay in place, so combining aligned frames
lowers noise without inventing detail. Frames that do not line up well (blink, head turn, wrong
detection) are dropped, using the ECC alignment score. A mild unsharp mask can follow, which
only strengthens edges already present.
"""

import cv2
import numpy as np


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0


def align(reference: np.ndarray, image: np.ndarray, iterations: int = 100, eps: float = 1e-5):
    """Shift and rotate image onto reference. Returns the aligned image and the ECC score (1 = perfect)."""
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iterations, eps)
    try:
        score, warp = cv2.findTransformECC(_gray(reference), _gray(image), warp, cv2.MOTION_EUCLIDEAN,
                                           criteria, None, 3)
    except cv2.error:
        return None, 0.0
    h, w = reference.shape[:2]
    aligned = cv2.warpAffine(image, warp, (w, h), flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REFLECT)
    return aligned, float(score)


def fuse(center: np.ndarray, neighbors: list[np.ndarray], min_score: float = 0.9,
         method: str = "mean", top_n: int | None = None):
    """Combine the center crop with neighbors that align to it.

    method: "mean" or "median". top_n: keep only the best-aligned neighbors.
    Returns the fused image, frames used (center included), and every neighbor's score.
    """
    aligned = [align(center, image) for image in neighbors]
    scores = [s for _, s in aligned]
    good = sorted(((s, a) for a, s in aligned if a is not None and s >= min_score), key=lambda t: -t[0])
    if top_n is not None:
        good = good[:top_n]
    stack = np.stack([center.astype(np.float32)] + [a.astype(np.float32) for _, a in good])
    combined = np.median(stack, axis=0) if method == "median" else stack.mean(axis=0)
    return np.clip(combined + 0.5, 0, 255).astype(np.uint8), len(stack), scores


def unsharp(image: np.ndarray, amount: float = 0.8, sigma: float = 1.5) -> np.ndarray:
    """Mild unsharp mask: strengthens existing edges, adds no new detail."""
    blurred = cv2.GaussianBlur(image, (0, 0), sigma)
    return cv2.addWeighted(image, 1 + amount, blurred, -amount, 0)


def square_crop(frame: np.ndarray, cx: float, cy: float, side: int) -> np.ndarray:
    """Square window centered on (cx, cy); edges are padded by reflection when the window leaves the frame."""
    half = side // 2
    padded = cv2.copyMakeBorder(frame, side, side, side, side, cv2.BORDER_REFLECT)
    x, y = int(round(cx)) - half + side, int(round(cy)) - half + side
    return padded[y:y + side, x:x + side].copy()