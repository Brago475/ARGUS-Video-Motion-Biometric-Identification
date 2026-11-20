"""Replays YOLOX and the tracker on a scored ChokePoint run and explains each missed face frame.

For every face frame with no track on the person, finds the strongest detection holding
both eyes and records what the tracker did with it: started a new track, extended a
track that was not confirmed yet, or did not use it.

Example: python -m scripts.debug_tracking --sequence P1E_S1_C1
"""

import argparse

import numpy as np
import pandas as pd
from tqdm import tqdm

from models.person_detector import PersonDetector
from pipeline.chokepoint_gt import read_groundtruth
from pipeline.config import drive_root, load_config, resolve_path
from pipeline.frames import VideoSource, sample_frames
from pipeline.tracker import PersonTracker, iou_matrix


def _holds_eyes(box, row) -> bool:
    x1, y1, x2, y2 = box[:4]
    return all(x1 <= x <= x2 and y1 <= y <= y2
               for x, y in ((row.left_x, row.left_y), (row.right_x, row.right_y)))


def _outcome(owner, min_hits: int) -> str:
    if owner is None:
        return "detection not used"
    if owner.hits == 1:
        return "started a new track"
    if owner.hits < min_hits:
        return "track not confirmed yet"
    return "confirmed track"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", default="P1E_S1_C1")
    args = parser.parse_args()

    cfg = load_config("tracking")
    data_cfg = load_config("datasets")
    det_cfg, tr, cp = cfg["detector"], cfg["tracker"], cfg["chokepoint"]
    run_dir = resolve_path(cfg["output_dir"]) / args.sequence
    frames_dir = resolve_path(data_cfg["paths"]["work_dir"]) / "chokepoint" / args.sequence

    matches = pd.read_csv(run_dir / "matches.csv", dtype={"person": str})
    gt = read_groundtruth(drive_root(data_cfg) / cp["root"] / cp["groundtruth"], args.sequence)
    misses = matches[matches["track_id"].isna()].merge(gt, on=["frame", "person"])
    by_frame = {f: g for f, g in misses.groupby("frame")}
    last = int(misses["frame"].max())

    detector = PersonDetector(resolve_path(det_cfg["weights"]), det_cfg["input_size"],
                              tr["low_score"], det_cfg["nms_iou"], det_cfg["threads"])
    tracker = PersonTracker(tr)
    rows = []
    for frame in tqdm(sample_frames(VideoSource(frames_dir, cp["fps"]), cfg["sample_fps"]),
                      desc="replay", unit="frame"):
        if frame.index > last:
            break
        dets = detector.detect(frame.image)
        before = np.array([t.predicted() for t in tracker.tracks]).reshape(-1, 4)
        tracker.update(dets)
        if frame.index not in by_frame:
            continue
        for row in by_frame[frame.index].itertuples():
            holding = [d for d in dets if _holds_eyes(d, row)]
            if not holding:
                rows.append({"frame": row.frame, "person": row.person, "outcome": "no detection"})
                continue
            det = max(holding, key=lambda d: d[4])
            ious = iou_matrix(det[None, :4], before)[0] if len(before) else np.zeros(0)
            owner = next((t for t in tracker.tracks if np.allclose(t.box, det[:4])), None)
            rows.append({
                "frame": row.frame, "person": row.person, "outcome": _outcome(owner, tr["min_hits"]),
                "score": round(float(det[4]), 3),
                "box_w": round(float(det[2] - det[0]), 1), "box_h": round(float(det[3] - det[1]), 1),
                "best_iou_before": round(float(ious.max()), 3) if ious.size else 0.0,
                "track": owner.track_id if owner else None,
                "track_hits": owner.hits if owner else 0,
            })

    table = pd.DataFrame(rows)
    table.to_csv(run_dir / "debug_tracking.csv", index=False)
    print(f"{args.sequence}: {len(table)} missed face frames replayed")
    print(table["outcome"].value_counts().to_string())
    print("\nBest overlap with an existing track before the update:")
    print(table["best_iou_before"].describe(percentiles=[0.1, 0.5, 0.9]).round(3).to_string())
    for person in ("0013", "0015"):
        sub = table[table["person"] == person]
        if len(sub):
            print(f"\nPerson {person}:")
            print(sub[["frame", "outcome", "best_iou_before", "track", "track_hits", "box_w", "box_h"]]
                  .to_string(index=False))
    print(f"\nSaved {run_dir / 'debug_tracking.csv'}")


if __name__ == "__main__":
    main()