"""Iris-only model inputs built from an eye crop and its At-UNet mask.

Shared by dataset building and live use, so training and use see the same input.
"""

import numpy as np

from pipeline.iris_map import unwrap


def masked_iris(crop: np.ndarray, mask: np.ndarray, fill: int) -> np.ndarray:
    """The eye crop with everything outside the iris mask set to one gray value."""
    out = crop.copy()
    out[~mask] = fill
    return out


def map_image(crop: np.ndarray, mask: np.ndarray, iris_diameter_px: float,
              mapping_cfg: dict, fill: int) -> tuple[np.ndarray, float]:
    """The unwrapped iris ring, gray where the iris is hidden; returns the strip and its coverage."""
    iris = unwrap(crop, mask, iris_diameter_px, mapping_cfg)
    strip = iris.strip.copy()
    strip[~iris.valid] = fill
    return strip, iris.coverage