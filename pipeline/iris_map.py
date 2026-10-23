"""Iris mapping: unwraps the segmented iris ring into a fixed-size strip (Daugman rubber sheet model)."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class IrisMap:
    strip: np.ndarray       # radial x angular x 3 (BGR), pupil edge in the top row
    valid: np.ndarray       # radial x angular, True where iris pixels are visible
    pupil_radius: float
    iris_radius: float

    @property
    def coverage(self) -> float:
        return float(self.valid.mean())


def pupil_radius(mask: np.ndarray, center, iris_radius: float, cfg: dict, rays: int = 72) -> float:
    """Inner edge of the iris mask along rays from the center; falls back to a fixed ratio."""
    lo, hi = cfg["pupil_ratio_range"]
    cx, cy = center
    h, w = mask.shape
    radii = np.arange(0, iris_radius, 0.5)
    edges = []
    for a in np.linspace(0, 2 * np.pi, rays, endpoint=False):
        xs = np.clip(np.round(cx + radii * np.cos(a)).astype(int), 0, w - 1)
        ys = np.clip(np.round(cy + radii * np.sin(a)).astype(int), 0, h - 1)
        hits = np.flatnonzero(mask[ys, xs])
        if hits.size:
            edges.append(radii[hits[0]])
    if len(edges) < rays // 4:
        return cfg["pupil_ratio"] * iris_radius
    return float(np.clip(np.median(edges), lo * iris_radius, hi * iris_radius))


def unwrap(crop: np.ndarray, mask: np.ndarray, iris_diameter_px: float, cfg: dict) -> IrisMap:
    """Sample the ring between the pupil and iris edges onto a radial x angular grid."""
    h, w = mask.shape
    center = ((w - 1) / 2, (h - 1) / 2)  # captures are centered on the iris
    r_iris = iris_diameter_px / 2
    r_pupil = pupil_radius(mask, center, r_iris, cfg)

    theta = np.linspace(0, 2 * np.pi, cfg["angular"], endpoint=False)
    rho = np.linspace(0, 1, cfg["radial"])
    radius = r_pupil + rho[:, None] * (r_iris - r_pupil)
    xs = (center[0] + radius * np.cos(theta)[None, :]).astype(np.float32)
    ys = (center[1] + radius * np.sin(theta)[None, :]).astype(np.float32)

    strip = cv2.remap(crop, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    valid = cv2.remap(mask.astype(np.uint8), xs, ys, cv2.INTER_NEAREST,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    return IrisMap(strip, valid, r_pupil, r_iris)