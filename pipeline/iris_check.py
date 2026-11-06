"""Rejects eyes whose iris cannot be scanned: too small in the video, too blurry,
not found by At-UNet, off center in the eye crop, or not round."""

import math

import numpy as np


class IrisCheck:
    def __init__(self, segmenter, cfg: dict):
        self.segmenter = segmenter
        self.min_source_px = cfg["min_source_px"]
        self.min_mask_px = cfg["min_mask_px"]
        self.min_sharpness = cfg.get("min_sharpness")
        self.center_margin = cfg.get("center_margin", 0.25)
        self.min_fill = cfg.get("min_fill", 0.45)
        self.max_aspect = cfg.get("max_aspect", 2.5)

    def __call__(self, eye, quality=None) -> tuple[bool, float, str]:
        """Returns (usable, iris diameter found in the crop, reason when rejected)."""
        if eye.iris_diameter_px < self.min_source_px:
            return False, 0.0, f"iris too small ({eye.iris_diameter_px:.1f} px)"
        if self.min_sharpness is not None and quality is not None:
            sharp = quality.measures.get("sharpness", 0.0)
            if sharp < self.min_sharpness:
                return False, 0.0, f"too blurry ({sharp:.1f})"

        mask = self.segmenter.masks([eye.crop])[0]
        area = int(np.count_nonzero(mask))
        iris_px = 2.0 * math.sqrt(area / math.pi)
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