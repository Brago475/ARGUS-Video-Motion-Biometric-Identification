"""Rejects eyes whose iris cannot be scanned: too small in the video, too blurry,
not found, off center in the eye crop, or not round.

The iris is found by At-UNet. With landmark_fallback on, an eye the At-UNet misses uses the
Face Mesh iris instead: a disc from the iris landmarks, cut to the eyelid gap. It is off by
default, so research runs use At-UNet only; the app turns it on in app.yaml.
"""

import math

import numpy as np

AT_UNET = "at-unet"
FACE_MESH = "face mesh"


def landmark_mask(eye) -> np.ndarray | None:
    """Iris disc from the Face Mesh iris landmarks, in eye crop pixels, cut to the eyelid gap."""
    if eye.iris_center is None or eye.iris_diameter_px <= 0:
        return None
    h, w = eye.crop.shape[:2]
    cx, cy = eye.iris_center[0] - eye.bbox[0], eye.iris_center[1] - eye.bbox[1]
    r = eye.iris_diameter_px / 2
    yy, xx = np.ogrid[:h, :w]
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    gap = eye.openness * eye.eye_width_px
    if gap > 0:
        mask = mask & (np.abs(yy - cy) <= gap / 2)
    return mask


def diameter(mask: np.ndarray) -> float:
    """Equivalent circle diameter of a mask, in pixels."""
    return 2.0 * math.sqrt(int(np.count_nonzero(mask)) / math.pi)


class IrisCheck:
    def __init__(self, segmenter, cfg: dict):
        self.segmenter = segmenter
        self.min_source_px = cfg["min_source_px"]
        self.min_mask_px = cfg["min_mask_px"]
        self.min_sharpness = cfg.get("min_sharpness")
        self.center_margin = cfg.get("center_margin", 0.25)
        self.min_fill = cfg.get("min_fill", 0.45)
        self.max_aspect = cfg.get("max_aspect", 2.5)
        self.landmark_fallback = bool(cfg.get("landmark_fallback", False))

    def mask_for(self, eye) -> tuple[np.ndarray, str]:
        """The iris mask for an eye crop and where it came from."""
        mask = self.segmenter.masks([eye.crop])[0]
        if self.landmark_fallback and diameter(mask) < self.min_mask_px:
            alt = landmark_mask(eye)
            if alt is not None and diameter(alt) >= self.min_mask_px:
                return alt, FACE_MESH
        return mask, AT_UNET

    def __call__(self, eye, quality=None) -> tuple[bool, float, str]:
        """Returns (usable, iris diameter found in the crop, reason when rejected)."""
        if eye.iris_diameter_px < self.min_source_px:
            return False, 0.0, f"iris too small ({eye.iris_diameter_px:.1f} px)"
        if self.min_sharpness is not None and quality is not None:
            sharp = quality.measures.get("sharpness", 0.0)
            if sharp < self.min_sharpness:
                return False, 0.0, f"too blurry ({sharp:.1f})"

        mask, _ = self.mask_for(eye)
        area = int(np.count_nonzero(mask))
        iris_px = diameter(mask)
        if iris_px < self.min_mask_px:
            return False, iris_px, "iris not found by segmentation"

        ys, xs = np.nonzero(mask)
        h, w = mask.shape[:2]
        cx, cy = xs.mean() / w, ys.mean() / h
        lo, hi = self.center_margin, 1 - self.center_margin
        if not (lo <= cx <= hi and lo <= cy <= hi):
            return False, iris_px, "iris off center (eye crop misplaced)"

        bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        if area / (bw * bh) < self.min_fill or max(bw, bh) / min(bw, bh) > self.max_aspect:
            return False, iris_px, "iris shape not round"
        return True, iris_px, ""

    @classmethod
    def from_config(cls, segmenter, cfg: dict):
        return cls(segmenter, cfg)