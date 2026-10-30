"""Decides whether an eye capture shows enough iris to be used for matching."""

import numpy as np


def mask_share(mask: np.ndarray) -> float:
    """Share of the eye crop marked as iris by the segmentation."""
    return float(mask.mean()) if mask is not None and mask.size else 0.0


def usable(share: float, grade: str, fallback: bool, cfg: dict) -> bool:
    if share < cfg["min_mask_share"]:
        return False
    if cfg.get("drop_low_grade", True) and grade == "low":
        return False
    if cfg.get("drop_fallback", False) and fallback:
        return False
    return True