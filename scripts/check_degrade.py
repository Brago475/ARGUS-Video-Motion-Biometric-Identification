"""Compares synthetic damage with real blurry captures before restoration training.

Prints sharpness for real high, medium, and low train crops and for damaged high crops,
and saves a sheet: clear crops, the same crops damaged, then real low-grade crops.

Example: python -m scripts.check_degrade
"""

import cv2
import numpy as np
import pandas as pd

from pipeline.config import load_config, resolve_path
from training.data import load_captures
from training.degrade import degrade, fit, sharpness


def main():
    cfg = load_config("restore")
    data, check = cfg["data"], cfg["check"]
    rng = np.random.default_rng(check["seed"])
    size, sharp_px, n = data["size"], check["sharpness_size_px"], check["samples"]

    df = load_captures(resolve_path(load_config("datasets")["paths"]["captures"]), data["datasets"])
    df = df[df["split"] == "train"]

    rows, picks = [], {}
    for grade in ("high", "medium", "low"):
        sample = df[df["grade"] == grade].sample(min(n, (df["grade"] == grade).sum()), random_state=check["seed"])
        crops = [fit(cv2.imread(p), size) for p in sample["image_path"]]
        picks[grade] = crops
        rows.append({"set": f"real {grade}", "stored_sharpness": sample["sharpness"].median(),
                     "measured_sharpness": np.median([sharpness(c, sharp_px) for c in crops])})

    damaged = [degrade(c, cfg["degrade"], rng) for c in picks["high"]]
    rows.append({"set": "damaged high", "stored_sharpness": None,
                 "measured_sharpness": np.median([sharpness(c, sharp_px) for c in damaged])})
    table = pd.DataFrame(rows)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    spread = np.percentile([sharpness(c, sharp_px) for c in damaged], [10, 25, 50, 75, 90])
    print("damaged high sharpness percentiles 10/25/50/75/90:", np.round(spread, 1).tolist())

    cols = check["sheet_columns"]
    gap = np.full((6, size * cols, 3), 255, np.uint8)
    sheet = np.vstack([np.hstack(picks["high"][:cols]), gap, np.hstack(damaged[:cols]), gap,
                       np.hstack(picks["low"][:cols])])
    out = resolve_path("outputs/restore")
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "degrade_check.png"), sheet)
    print(f"Saved {out / 'degrade_check.png'}  (rows: clear, damaged, real low)")


if __name__ == "__main__":
    main()