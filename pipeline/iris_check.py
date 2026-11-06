"""Rejects eyes whose iris cannot be scanned: too small in the video, or not found by At-UNet."""

import math

import numpy as np


class IrisCheck:
    def __init__(self, segmenter, min_source_px: float, min_mask_px: float):
        self.segmenter = segmenter
        self.min_source_px = min_source_px
        self.min_mask_px = min_mask_px

    def __call__(self, eye) -> tuple[bool, float, str]:
        """Returns (usable, iris diameter found in the crop, reason when rejected)."""
        if eye.iris_diameter_px < self.min_source_px:
            return False, 0.0, f"iris too small ({eye.iris_diameter_px:.1f} px)"
        mask = self.segmenter.masks([eye.crop])[0]
        iris_px = 2.0 * math.sqrt(float(np.count_nonzero(mask)) / math.pi)
        if iris_px < self.min_mask_px:
            return False, iris_px, "iris not found by segmentation"
        return True, iris_px, ""

    @classmethod
    def from_config(cls, segmenter, cfg: dict):
        return cls(segmenter, cfg["min_source_px"], cfg["min_mask_px"])