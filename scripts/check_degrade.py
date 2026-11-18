"""Compares synthetic damage with real captures before restoration training.

--profile soft compares with open but soft RAVDESS and MEAD captures (open eye, sharpness
in the dataset's lowest quarter). --profile walking compares with real ChokePoint captures
whose iris is large enough to restore. Prints sizes and sharpness for each set and saves a
sheet: targets (clear crops with lighting changes), damaged inputs, then the real crops.

Example: python -m scripts.check_degrade --profile walking
"""

import argparse
import glob

import cv2
import numpy as np
import pandas as pd

from pipeline.config import load_config, resolve_path
from training.data import load_captures
from training.degrade import fit, make_pair, sharpness


def real_soft(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for _, d in df.groupby("dataset"):
        open_eye = d["openness"] >= d["openness"].median()
        soft = d["sharpness"] <= d["sharpness"].quantile(0.25)
        parts.append(d[open_eye & soft])
    return pd.concat(parts)


def chokepoint_captures() -> pd.DataFrame:
    root = resolve_path(load_config("tracking")["capture"]["output_dir"])
    frames = []
    for manifest in glob.glob(str(root / "*" / "manifest.csv")):
        df = pd.read_csv(manifest)
        df["image_path"] = [str(root / s / p) for s, p in zip(df["sequence"], df["path"])]
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def percentiles(values) -> list:
    return np.round(np.percentile(values, [10, 25, 50, 75, 90]), 1).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["soft", "walking"], default="walking")
    args = parser.parse_args()

    cfg = load_config("restore")
    data, check = cfg["data"], cfg["check"]
    rng = np.random.default_rng(check["seed"])
    size, sharp_px, n = data["size"], check["sharpness_size_px"], check["samples"]

    df = load_captures(resolve_path(load_config("datasets")["paths"]["captures"]), data["datasets"])
    df = df[df["split"] == "train"]
    clear = df[df["grade"].isin(data["target_grades"])].sample(n, random_state=check["seed"])

    if args.profile == "walking":
        cp = chokepoint_captures()
        print(f"ChokePoint captures: {len(cp)}")
        print("  iris px, all 10/25/50/75/90:", percentiles(cp["iris_diameter_px"]))
        print("  crop width px, all 10/25/50/75/90:", percentiles([cv2.imread(p).shape[1] for p in cp["image_path"]]))
        real = cp[cp["iris_diameter_px"] >= check["chokepoint_min_iris_px"]]
        print(f"  with iris >= {check['chokepoint_min_iris_px']} px: {len(real)} "
              f"({len(real) / len(cp):.0%}), crop width 10/25/50/75/90:",
              percentiles([cv2.imread(p).shape[1] for p in real["image_path"]]))
        label = "real chokepoint"
    else:
        real = real_soft(df)
        label = "real soft"

    real = real.sample(min(n, len(real)), random_state=check["seed"])
    pairs = [make_pair(fit(cv2.imread(p), size), cfg, args.profile, rng) for p in clear["image_path"]]
    damaged, targets = [p[0] for p in pairs], [p[1] for p in pairs]
    real_crops = [fit(cv2.imread(p), size) for p in real["image_path"]]

    print()
    for name, crops in (("target", targets), (f"damaged ({args.profile})", damaged), (label, real_crops)):
        print(f"{name:<22} sharpness at {sharp_px} px, 10/25/50/75/90:",
              percentiles([sharpness(c, sharp_px) for c in crops]))

    cols = check["sheet_columns"]
    gap = np.full((6, size * cols, 3), 255, np.uint8)
    sheet = np.vstack([np.hstack(targets[:cols]), gap, np.hstack(damaged[:cols]), gap,
                       np.hstack(real_crops[:cols])])
    out = resolve_path("outputs/restore")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"degrade_check_{args.profile}.png"
    cv2.imwrite(str(path), sheet)
    print(f"Saved {path}  (rows: target, damaged, {label})")


if __name__ == "__main__":
    main()