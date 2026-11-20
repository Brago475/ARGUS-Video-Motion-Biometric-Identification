"""Labeled restorer sheets for reports.

Adds row labels to the training validation sheets, and builds a sheet of real ChokePoint
eye crops from people walking toward the camera: original, GoPro NAFNet, fine-tuned restorer.
Both models get the same input size the restorer was trained on. Crops are the sharpest
kept capture per person by default, so the sheet shows best cases, not typical ones.

Example: python -m scripts.restore_sheets
         python -m scripts.restore_sheets --sort iris --count 8
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from experiments.data import experiments_config
from models.nafnet import Deblurrer
from pipeline.config import load_config, resolve_path
from training.degrade import fit

LABEL_W = 270
GAP = 6
CAPTION_H = 44
BLACK = (0, 0, 0)


def put_lines(img: np.ndarray, lines: list[str], x: int, y_center: int, scale: float = 0.55):
    step = int(26 * scale / 0.55)
    y = y_center - step * (len(lines) - 1) // 2 + 6
    for line in lines:
        cv2.putText(img, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, 1, cv2.LINE_AA)
        y += step


def add_row_labels(sheet: np.ndarray, labels: list[list[str]], row_h: int) -> np.ndarray:
    panel = np.full((sheet.shape[0], LABEL_W, 3), 255, np.uint8)
    for i, lines in enumerate(labels):
        put_lines(panel, lines, 12, i * (row_h + GAP) + row_h // 2)
    return np.hstack([panel, sheet])


def label_val_sheet(src: Path, dst: Path):
    sheet = cv2.imread(str(src))
    if sheet is None:
        print(f"Skipping {src}: not found")
        return
    row_h = (sheet.shape[0] - 2 * GAP) // 3
    labels = [["Damaged input", "(fake walking blur", "and compression)"],
              ["Restored"],
              ["Clear original", "(the right answer)"]]
    cv2.imwrite(str(dst), add_row_labels(sheet, labels, row_h))
    print(f"Saved {dst}")


def pick_walking_crops(root: Path, count: int, min_iris: float, sort: str) -> pd.DataFrame:
    """One kept crop per person from sequences where people walk toward the camera."""
    frames = []
    for seq in sorted(p for p in root.iterdir() if p.is_dir() and len(p.name) > 2 and p.name[2] == "E"):
        manifest = seq / "manifest.csv"
        if manifest.exists():
            df = pd.read_csv(manifest, dtype={"person": str})
            df["dir"] = str(seq)
            frames.append(df)
    if not frames:
        raise SystemExit(f"No walking-toward-camera captures under {root}")
    df = pd.concat(frames, ignore_index=True).dropna(subset=["person"])
    df = df[(df["fallback"].astype(str) != "True") & (df["grade"] == "high")
            & (df["iris_diameter_px"] >= min_iris)]
    key = "sharpness" if sort == "sharpness" else "iris_diameter_px"
    df = df.sort_values(key, ascending=False).drop_duplicates("person")
    return df.head(count).reset_index(drop=True)


def walking_sheet(picks: pd.DataFrame, size: int, gopro: Deblurrer, ours: Deblurrer, sort: str) -> np.ndarray:
    rows = [[], [], []]
    captions = []
    for r in picks.itertuples():
        crop = fit(cv2.imread(str(Path(r.dir) / r.path)), size)
        rows[0].append(crop)
        rows[1].append(gopro(crop))
        rows[2].append(ours(crop))
        captions.append((f"{r.person} {'R' if r.side == 'right' else 'L'} iris {r.iris_diameter_px:.0f}px",
                         f"sharp {r.sharpness:.1f}"))

    width = size * len(picks)
    gap = np.full((GAP, width, 3), 255, np.uint8)
    caption = np.full((CAPTION_H, width, 3), 255, np.uint8)
    for i, (line1, line2) in enumerate(captions):
        cv2.putText(caption, line1, (i * size + 4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.38, BLACK, 1, cv2.LINE_AA)
        cv2.putText(caption, line2, (i * size + 4, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.38, BLACK, 1, cv2.LINE_AA)

    grid = np.vstack([np.hstack(rows[0]), gap, np.hstack(rows[1]), gap, np.hstack(rows[2]), caption])
    first = ["Original video frame", "(real ChokePoint,", f"{'sharpest' if sort == 'sharpness' else 'largest'} crops)"]
    labels = [first, ["GoPro NAFNet", "(off the shelf)"], ["Our restorer", "(fine-tuned)"]]
    return add_row_labels(grid, labels, size)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--restorer", default="~/argus-models/restorer-2026-11-19/restore_run1")
    parser.add_argument("--out", default="outputs/experiments/restore")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--min-iris", type=float, default=8.0, help="smallest iris diameter in pixels")
    parser.add_argument("--sort", choices=["sharpness", "iris"], default="sharpness")
    args = parser.parse_args()

    run_dir = resolve_path(args.restorer)
    out = resolve_path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    label_val_sheet(run_dir / "val_sheet_best.png", out / "val_sheet_restorer_labeled.png")
    label_val_sheet(run_dir / "val_sheet_epoch0.png", out / "val_sheet_gopro_labeled.png")

    live = load_config("live")
    size = load_config("restore")["data"]["size"]
    gopro = Deblurrer(resolve_path(experiments_config()["enhancement"]["nafnet_weights"]), live["device"], live["threads"])
    ours = Deblurrer(run_dir / "restorer.pt", live["device"], live["threads"])

    root = resolve_path(load_config("tracking")["capture"]["output_dir"])
    picks = pick_walking_crops(root, args.count, args.min_iris, args.sort)
    name = f"chokepoint_walking_sheet_{args.sort}"
    cv2.imwrite(str(out / f"{name}.png"), walking_sheet(picks, size, gopro, ours, args.sort))
    picks[["sequence", "person", "side", "frame_index", "iris_diameter_px", "sharpness", "path"]].to_csv(
        out / f"{name}.csv", index=False)
    print(f"Saved {out / name}.png ({len(picks)} people)")


if __name__ == "__main__":
    main()