"""Multi-frame eye fusion: lines up the same eye from neighboring video frames and averages them.

Noise changes from frame to frame while real edges stay in place, so averaging aligned frames
lowers noise without inventing detail. Frames that do not line up well (blink, head turn, wrong
detection) are dropped, using the ECC alignment score.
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


def fuse(center: np.ndarray, neighbors: list[np.ndarray], min_score: float = 0.9):
    """Average the center crop with every neighbor that aligns to it. Returns image, frames used, scores."""
    kept = [center.astype(np.float32)]
    scores = []
    for image in neighbors:
        aligned, score = align(center, image)
        scores.append(score)
        if aligned is not None and score >= min_score:
            kept.append(aligned.astype(np.float32))
    fused = np.clip(np.mean(kept, axis=0) + 0.5, 0, 255).astype(np.uint8)
    return fused, len(kept), scores


def square_crop(frame: np.ndarray, cx: float, cy: float, side: int) -> np.ndarray:
    """Square window centered on (cx, cy); edges are padded by reflection when the window leaves the frame."""
    half = side // 2
    padded = cv2.copyMakeBorder(frame, side, side, side, side, cv2.BORDER_REFLECT)
    x, y = int(round(cx)) - half + side, int(round(cy)) - half + side
    return padded[y:y + side, x:x + side].copy()