"""Compares synthetic damage with real soft captures before restoration training.

"Real soft" crops are open eyes (openness at or above their dataset's median) whose
sharpness is in their dataset's lowest quarter, the case the restorer is meant for.
Prints sharpness for each set and saves a sheet: clear crops, the same crops damaged,
then real soft crops.

Example: python -m scripts.check_degrade
"""

import cv2
import numpy as np
import pandas as pd

from pipeline.config import load_config, resolve_path
from training.data import load_captures
from training.degrade import degrade, fit, sharpness


def real_soft(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for _, d in df.groupby("dataset"):
        open_eye = d["openness"] >= d["openness"].median()
        soft = d["sharpness"] <= d["sharpness"].quantile(0.25)
        parts.append(d[open_eye & soft])
    return pd.concat(parts)


def main():
    cfg = load_config("restore")
    data, check = cfg["data"], cfg["check"]
    rng = np.random.default_rng(check["seed"])
    size, sharp_px, n = data["size"], check["sharpness_size_px"], check["samples"]

    df = load_captures(resolve_path(load_config("datasets")["paths"]["captures"]), data["datasets"])
    df = df[df["split"] == "train"]
    sets = {"real high": df[df["grade"] == "high"], "real soft": real_soft(df)}

    rows, picks = [], {}
    for name, subset in sets.items():
        sample = subset.sample(min(n, len(subset)), random_state=check["seed"])
        crops = [fit(cv2.imread(p), size) for p in sample["image_path"]]
        picks[name] = crops
        rows.append({"set": name, "crops": len(subset), "stored_sharpness": sample["sharpness"].median(),
                     "measured_sharpness": np.median([sharpness(c, sharp_px) for c in crops])})
        if name == "real soft":
            print(sample[["dataset", "subject_id", "side", "openness", "sharpness"]].head(check["sheet_columns"])
                  .to_string(index=False))

    damaged = [degrade(c, cfg["degrade"], rng) for c in picks["real high"]]
    rows.append({"set": "damaged high", "crops": len(damaged), "stored_sharpness": None,
                 "measured_sharpness": np.median([sharpness(c, sharp_px) for c in damaged])})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    for name, crops in (("real soft", picks["real soft"]), ("damaged high", damaged)):
        spread = np.percentile([sharpness(c, sharp_px) for c in crops], [10, 25, 50, 75, 90])
        print(f"{name} sharpness percentiles 10/25/50/75/90:", np.round(spread, 1).tolist())

    cols = check["sheet_columns"]
    gap = np.full((6, size * cols, 3), 255, np.uint8)
    sheet = np.vstack([np.hstack(picks["real high"][:cols]), gap, np.hstack(damaged[:cols]), gap,
                       np.hstack(picks["real soft"][:cols])])
    out = resolve_path("outputs/restore")
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "degrade_check.png"), sheet)
    print(f"Saved {out / 'degrade_check.png'}  (rows: clear, damaged, real soft)")


if __name__ == "__main__":
    main()