"""Checks the ARGUS At-UNet on video eye captures before it is used for training.

Captures are centered on the iris and the manifest holds the iris diameter from
MediaPipe, so each crop has an expected iris circle. The predicted mask is
compared with that circle; eyelids cover part of the iris, so a good mask
overlaps most of the circle without matching it exactly. Results are grouped by
absolute iris size and saved to <outputs>/checks/segmentation/.

Example: python -m scripts.check_segmentation --per-dataset 300
"""

import argparse

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from models.segmenter import IrisSegmenter
from pipeline.config import captures_dir, load_config, resolve_path
from reporting.data import load_splits, read_csv


def size_level(diameter: float, levels: dict) -> str:
    if diameter >= levels["usable"]:
        return "iris usable"
    return "borderline" if diameter >= levels["borderline"] else "tracking only"


def circle_mask(shape, diameter: float) -> np.ndarray:
    h, w = shape
    yy, xx = np.mgrid[:h, :w]
    return (xx - (w - 1) / 2) ** 2 + (yy - (h - 1) / 2) ** 2 <= (diameter / 2) ** 2


def overlay(crop, mask, diameter):
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).copy()
    rgb[mask] = (0.5 * rgb[mask] + 0.5 * np.array([46, 160, 67])).astype(np.uint8)
    h, w = mask.shape
    cv2.circle(rgb, (w // 2, h // 2), max(1, int(round(diameter / 2))), (220, 50, 47), 1)
    return rgb


def save_sheet(items, path, title):
    cols = 6
    rows = (len(items) + cols - 1) // cols
    fig, axes = plt.subplots(rows * 2, cols, figsize=(cols * 1.7, rows * 3.6), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for k, (crop, ov, caption) in enumerate(items):
        r, c = divmod(k, cols)
        axes[2 * r][c].imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        axes[2 * r][c].set_title(caption, fontsize=7)
        axes[2 * r + 1][c].imshow(ov)
    fig.suptitle(f"{title}: crop (top), predicted iris in green, expected circle in red (bottom)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-dataset", type=int, default=300)
    parser.add_argument("--sheet", type=int, default=18)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    data_cfg = load_config("datasets")
    levels = load_config("segmentation")["iris_levels"]
    root = captures_dir(data_cfg)
    out_dir = resolve_path(data_cfg["paths"]["outputs"]) / "checks" / "segmentation"
    out_dir.mkdir(parents=True, exist_ok=True)
    segmenter = IrisSegmenter.from_config()

    rows = []
    for name in load_splits(root):
        caps = read_csv(root / name / "manifest.csv")
        if caps.empty:
            continue
        sample = caps.sample(n=min(args.per_dataset, len(caps)), random_state=args.seed)
        crops = [cv2.imread(str(root / name / p)) for p in sample["path"]]
        masks = []
        for i in tqdm(range(0, len(crops), 64), desc=name):
            masks += segmenter.masks(crops[i:i + 64])

        sheet = []
        for (_, cap), crop, mask in zip(sample.iterrows(), crops, masks):
            d = float(cap["iris_diameter_px"])
            circle = circle_mask(mask.shape, d)
            inter = (mask & circle).sum()
            rows.append({
                "dataset": name,
                "level": size_level(d, levels),
                "iris_px": d,
                "empty": mask.sum() == 0,
                "circle_covered": inter / max(circle.sum(), 1),
                "mask_inside_circle": inter / max(mask.sum(), 1),
            })
            if len(sheet) < args.sheet:
                sheet.append((crop, overlay(crop, mask, d), f"{d:.0f} px, covers {inter / max(circle.sum(), 1):.0%}"))
        save_sheet(sheet, out_dir / f"{name}_masks.png", name)

    df = pd.DataFrame(rows)
    summary = (df.groupby(["dataset", "level"])
                 .agg(crops=("iris_px", "size"), median_iris_px=("iris_px", "median"),
                      empty_masks=("empty", "mean"), circle_covered=("circle_covered", "median"),
                      mask_inside_circle=("mask_inside_circle", "median"))
                 .reset_index())
    summary.to_csv(out_dir / "summary.csv", index=False)
    pd.set_option("display.width", 140)
    print(summary.round(3).to_string(index=False))
    print("\nempty_masks: share of crops where no iris was found")
    print("circle_covered: how much of the expected iris circle the mask fills (eyelids hide part of it)")
    print("mask_inside_circle: how much of the mask lies on the iris rather than elsewhere")
    print(f"\nSaved {out_dir}")


if __name__ == "__main__":
    main()