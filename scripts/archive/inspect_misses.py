"""Explains tracking misses on ChokePoint.

For every face frame where no track was on the person, runs YOLOX with a very low
score limit and checks whether any box held both eyes, and how confident it was.
Writes misses.csv and misses.png (eye-area crops with ground-truth eyes and boxes).

Example: python -m scripts.inspect_misses --sequence P1E_S1_C1
"""

import argparse

import cv2
import numpy as np
import pandas as pd

from models.person_detector import PersonDetector
from pipeline.chokepoint_gt import read_groundtruth
from pipeline.config import drive_root, load_config, resolve_path

PROBE_SCORE = 0.01
CROP = 200
SHEET_COLUMNS = 4


def _holds_eyes(box, row) -> bool:
    x1, y1, x2, y2 = box[:4]
    return all(x1 <= x <= x2 and y1 <= y <= y2
               for x, y in ((row.left_x, row.left_y), (row.right_x, row.right_y)))


def _reason(best: float, tr: dict) -> str:
    if best <= 0:
        return "no box around the eyes"
    if best < tr["low_score"]:
        return "box too weak to use"
    if best < tr["high_score"]:
        return "weak box, can only extend a track"
    return "strong box, tracker did not keep it"


def _crop(image, row, dets):
    view = image.copy()
    for d in dets:
        color = (0, 200, 0) if _holds_eyes(d, row) else (0, 0, 220)
        cv2.rectangle(view, (int(d[0]), int(d[1])), (int(d[2]), int(d[3])), color, 2)
        cv2.putText(view, f"{d[4]:.2f}", (int(d[0]), max(12, int(d[1]) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    for x, y in ((row.left_x, row.left_y), (row.right_x, row.right_y)):
        cv2.circle(view, (int(x), int(y)), 3, (0, 255, 255), -1)
    cx, cy = int((row.left_x + row.right_x) / 2), int((row.left_y + row.right_y) / 2)
    h, w = view.shape[:2]
    x0 = min(max(0, cx - CROP // 2), w - CROP)
    y0 = min(max(0, cy - CROP // 2), h - CROP)
    tile = view[y0:y0 + CROP, x0:x0 + CROP].copy()
    cv2.putText(tile, f"{row.person} f{row.frame}", (4, CROP - 6), cv2.FONT_HERSHEY_SIMPLEX,
                0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", default="P1E_S1_C1")
    parser.add_argument("--sheet", type=int, default=16, help="crops in misses.png")
    args = parser.parse_args()

    cfg = load_config("tracking")
    data_cfg = load_config("datasets")
    det_cfg, tr, cp = cfg["detector"], cfg["tracker"], cfg["chokepoint"]
    run_dir = resolve_path(cfg["output_dir"]) / args.sequence
    frames_dir = resolve_path(data_cfg["paths"]["work_dir"]) / "chokepoint" / args.sequence

    matches = pd.read_csv(run_dir / "matches.csv", dtype={"person": str})
    gt = read_groundtruth(drive_root(data_cfg) / cp["root"] / cp["groundtruth"], args.sequence)
    misses = matches[matches["track_id"].isna()].merge(gt, on=["frame", "person"])
    if misses.empty:
        raise SystemExit("No missed face frames.")

    detector = PersonDetector(resolve_path(det_cfg["weights"]), det_cfg["input_size"],
                              PROBE_SCORE, det_cfg["nms_iou"], det_cfg["threads"])
    rows, tiles, cache = [], [], {}
    for row in misses.sort_values(["person", "frame"]).itertuples():
        if row.frame not in cache:
            image = cv2.imread(str(frames_dir / f"{row.frame:08d}.jpg"))
            if image is None:
                raise SystemExit(f"Frame {row.frame} not found in {frames_dir}")
            cache[row.frame] = (image, detector.detect(image))
        image, dets = cache[row.frame]
        holding = [d for d in dets if _holds_eyes(d, row)]
        best = max((float(d[4]) for d in holding), default=0.0)
        rows.append({
            "person": row.person, "frame": row.frame, "reason": _reason(best, tr),
            "best_score": round(best, 3), "boxes_in_frame": len(dets),
            "eye_y": round((row.left_y + row.right_y) / 2, 1),
            "box_top_cut": any(d[1] <= 2 for d in holding),
            "box_bottom_cut": any(d[3] >= image.shape[0] - 2 for d in holding),
        })
        if len(tiles) < args.sheet:
            tiles.append(_crop(image, row, dets))

    table = pd.DataFrame(rows)
    table.to_csv(run_dir / "misses.csv", index=False)
    while len(tiles) % SHEET_COLUMNS:
        tiles.append(np.zeros_like(tiles[0]))
    grid = [np.hstack(tiles[i:i + SHEET_COLUMNS]) for i in range(0, len(tiles), SHEET_COLUMNS)]
    cv2.imwrite(str(run_dir / "misses.png"), np.vstack(grid))

    print(f"{args.sequence}: {len(table)} missed face frames")
    print(table["reason"].value_counts().to_string())
    print("\nPer person:")
    print(table.groupby("person").agg(missed=("frame", "size"), best_score=("best_score", "max"),
                                      bottom_cut=("box_bottom_cut", "mean")).round(2).to_string())
    print(f"\nSaved {run_dir / 'misses.csv'} and misses.png")


if __name__ == "__main__":
    main()