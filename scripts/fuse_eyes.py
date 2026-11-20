"""Multi-frame fusion on eye pictures kept by a connected run, compared with the picture as taken.

For each chosen eye picture (blurry half, one per person), reads the raw frames around it,
finds the same eye with the pipeline's eye finder, cuts the same-size window, enlarges it,
lines the frames up with the center frame, and averages the ones that align.

Example: python -m scripts.fuse_eyes --run b10_entry --frames-dir <extracted P1E_S1_C1 folder>
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from pipeline.config import load_config, resolve_path
from pipeline.frames import _frame_files
from pipeline.fusion import fuse, square_crop
from pipeline.person_eyes import PersonEyes
from reporting.deblur_section import CAPTION_H, TILE, letterbox, run_captures, sharpness
from scripts.restore_sheets import GAP, add_row_labels

BLACK = (0, 0, 0)


def box_at(boxes: pd.DataFrame, frame: int):
    """Person box at any frame, filled in linearly between the frames where the person was detected."""
    b = boxes.sort_values("frame")
    if frame < b["frame"].iloc[0] or frame > b["frame"].iloc[-1]:
        return None
    return tuple(float(np.interp(frame, b["frame"], b[c])) for c in ("x1", "y1", "x2", "y2"))


def eye_window(eye_finder: PersonEyes, image, box, side: str):
    for eye in eye_finder.detect(0, image, box):
        if eye.side == side:
            x1, y1, x2, y2 = eye.bbox
            return (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1)
    return None


def fuse_capture(row, frames: dict, boxes: pd.DataFrame, capture_cfg: dict, radius: int, scale: int, min_score: float):
    frame, side = row.frame, row.side
    numbers = [n for n in range(frame - radius, frame + radius + 1) if n in frames]
    finder = PersonEyes(capture_cfg)
    windows = {}
    try:
        for n in numbers:
            box = box_at(boxes, n)
            if box is None:
                continue
            image = cv2.imread(str(frames[n]))
            found = eye_window(finder, image, box, side)
            if found:
                windows[n] = (image, found)
    finally:
        finder.close()
    if frame not in windows:
        return None

    side_px = int(windows[frame][1][2])
    def crop(n):
        image, (cx, cy, _) = windows[n]
        c = square_crop(image, cx, cy, side_px)
        return cv2.resize(c, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    center = crop(frame)
    fused, used, scores = fuse(center, [crop(n) for n in windows if n != frame], min_score)
    return center, fused, used, len(numbers), scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="b10_entry")
    parser.add_argument("--frames-dir", required=True, help="extracted frames of the run's source sequence")
    parser.add_argument("--radius", type=int, default=4, help="frames before and after the kept picture")
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--min-score", type=float, default=0.9, help="ECC alignment score a frame needs to be used")
    parser.add_argument("--count", type=int, default=8)
    args = parser.parse_args()

    run_dir = resolve_path("outputs/runs") / args.run
    summary = json.loads((run_dir / "summary.json").read_text())
    frames = {int(p.stem): p for p in _frame_files(Path(args.frames_dir).expanduser()) if p.stem.isdigit()}
    boxes = pd.read_csv(run_dir / "boxes.csv")
    capture_cfg = load_config("tracking")["capture"]
    print(f"{args.run}: source {summary['source']}, {len(frames)} frames found")

    caps = run_captures(resolve_path("outputs/runs"))
    caps = caps[caps["run"] == args.run].copy()
    caps["frame"] = caps["path"].map(lambda p: int(p.stem.split("_")[0]))
    caps["side"] = caps["path"].map(lambda p: p.stem.split("_")[1])
    caps["pid"] = caps["person"].map(lambda s: int(s.split("_")[1]))
    picks = caps[caps["sharpness"] < caps["sharpness"].median()].sort_values("sharpness")
    picks = picks.drop_duplicates("person").head(args.count)

    before, after, captions, rows = [], [], [], []
    for r in picks.itertuples():
        result = fuse_capture(r, frames, boxes[boxes["person"] == r.pid], capture_cfg,
                              args.radius, args.scale, args.min_score)
        if result is None:
            print(f"{r.person} frame {r.frame}: eye not found again, skipped")
            continue
        center, fused, used, total, scores = result
        before.append(letterbox(center))
        after.append(letterbox(fused))
        captions.append((f"{r.person.replace('person_', 'p')} {r.side[0].upper()} f{r.frame}", f"{used} of {total} frames"))
        rows.append({"person": r.person, "side": r.side, "frame": r.frame, "frames_used": used, "frames_read": total,
                     "median_align_score": round(float(np.median(scores)), 3) if scores else None,
                     "sharpness_taken": round(sharpness(center), 1), "sharpness_fused": round(sharpness(fused), 1)})
    if not rows:
        raise SystemExit("No eye pictures could be fused.")

    width = TILE * len(before)
    caption = np.full((CAPTION_H, width, 3), 255, np.uint8)
    for i, (a, b) in enumerate(captions):
        cv2.putText(caption, a, (i * TILE + 4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, BLACK, 1, cv2.LINE_AA)
        cv2.putText(caption, b, (i * TILE + 4, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.38, BLACK, 1, cv2.LINE_AA)
    grid = np.vstack([np.hstack(before), np.full((GAP, width, 3), 255, np.uint8), np.hstack(after), caption])
    sheet = add_row_labels(grid, [["Eye picture as taken", f"(one frame, {args.scale}x)"],
                                  ["Fused from", "neighboring frames"]], TILE)
    out_dir = resolve_path("outputs/experiments/restore")
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / f"fusion_{args.run}.png"), sheet)
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / f"fusion_{args.run}.csv", index=False)
    print(table.to_string(index=False))
    print(f"Saved {out_dir / f'fusion_{args.run}.png'}")


if __name__ == "__main__":
    main()