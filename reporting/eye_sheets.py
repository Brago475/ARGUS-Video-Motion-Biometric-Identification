"""Shared helpers for labeled eye-picture sheets in reports and archived experiments.

Sharpness here is the pipeline's own measure (pipeline.quality.sharpness at the configured
size), so numbers on every sheet match the thresholds the pipeline uses.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from pipeline.config import load_config
from pipeline.quality import sharpness as _sharpness

TILE = 150          # tile size for eye pictures on a sheet
SHOWN = 8           # eye pictures per sheet
GAP = 6             # white gap between rows
CAPTION_H = 44      # caption strip under a sheet (two lines)
LABEL_W = 270       # row label panel on the left
BLACK = (0, 0, 0)
SHARPNESS_SIZE = load_config("pipeline")["quality"]["sharpness_size_px"]


def sharpness(bgr: np.ndarray) -> float:
    """The pipeline's sharpness measure, so sheet numbers match capture thresholds."""
    return _sharpness(bgr, SHARPNESS_SIZE)


def letterbox(bgr: np.ndarray, size: int = TILE) -> np.ndarray:
    """Same enlargement for every tile, aspect kept, on a white square."""
    h, w = bgr.shape[:2]
    s = size / max(h, w)
    img = cv2.resize(bgr, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_CUBIC)
    out = np.full((size, size, 3), 255, np.uint8)
    y, x = (size - img.shape[0]) // 2, (size - img.shape[1]) // 2
    out[y:y + img.shape[0], x:x + img.shape[1]] = img
    return out


def put_lines(img: np.ndarray, lines: list[str], x: int, y_center: int, scale: float = 0.55):
    step = int(26 * scale / 0.55)
    y = y_center - step * (len(lines) - 1) // 2 + 6
    for line in lines:
        cv2.putText(img, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, 1, cv2.LINE_AA)
        y += step


def add_row_labels(sheet: np.ndarray, labels: list[list[str]], row_h: int) -> np.ndarray:
    """White panel on the left with one label per row."""
    panel = np.full((sheet.shape[0], LABEL_W, 3), 255, np.uint8)
    for i, lines in enumerate(labels):
        put_lines(panel, lines, 12, i * (row_h + GAP) + row_h // 2)
    return np.hstack([panel, sheet])


def run_captures(runs_root: Path) -> pd.DataFrame:
    """Every eye picture kept by connected runs, with run, person, and sharpness."""
    rows = []
    for p in sorted(runs_root.glob("*/captures/person_*/*.png")):
        img = cv2.imread(str(p))
        if img is not None:
            rows.append({"path": p, "run": p.parents[2].name, "person": p.parent.name, "sharpness": sharpness(img)})
    return pd.DataFrame(rows)