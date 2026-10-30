"""Captures eye pictures for each tracked person in a ChokePoint run.

Uses the saved tracks from track_chokepoint, finds the eyes in each person's head area,
calibrates quality thresholds from the eyes measured in this sequence (ChokePoint is
never used for training), then runs the capture loop per track. Each track is labeled
with its ground-truth person from score_tracking when available.

Output: outputs/chokepoint_captures/<sequence>/<track>/<frame>_<side>_<rank>.png,
manifest.csv (one row per capture), and tracks.csv (one row per track).

Example: python -m scripts.capture_chokepoint --sequence P1E_S1_C1
"""

import argparse
from collections import defaultdict
from datetime import date

import cv2
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from pipeline.capture import SIDES, CaptureSession
from pipeline.config import load_config, pipeline_config, profile_path, resolve_path
from pipeline.person_eyes import PersonEyes
from pipeline.quality import sharpness


def calibrate(eyes: list, cfg: dict) -> dict:
    """Quality thresholds from this sequence's eyes, using the same rules as scripts.calibrate."""
    cal, q = cfg["calibration"], cfg["quality"]
    df = pd.DataFrame([{
        "iris_diameter_px": e.iris_diameter_px, "openness": e.openness, "visibility": e.visibility,
        "gaze_offset": e.gaze_offset, "sharpness": sharpness(e.crop, q["sharpness_size_px"]),
        "clipped": e.clipped,
    } for e in eyes])
    if df.empty:
        raise SystemExit("No eyes were found in any tracked person.")
    usable = df[
        (df["openness"] >= q["openness"]["medium"])
        & (df["visibility"] >= q["visibility"]["medium"])
        & (df["gaze_offset"] <= q["gaze_offset"]["medium"])
        & (~df["clipped"])
    ]
    if len(usable) < cal["min_observations"]:
        raise SystemExit(f"Only {len(usable)} usable eye observations, "
                         f"{cal['min_observations']} needed to calibrate.")
    thresholds = {
        m: {"high": round(float(np.percentile(usable[m], cal["high_percentile"])), 3),
            "medium": round(float(np.percentile(usable[m], cal["medium_percentile"])), 3)}
        for m in cal["measures"]
    }
    return {"quality": thresholds,
            "calibrated": {"date": date.today().isoformat(), "eye_observations": len(df),
                           "usable_observations": len(usable),
                           "median_iris_px": round(float(usable["iris_diameter_px"].median()), 2)}}


def track_people(run_dir) -> dict[int, str]:
    """Ground-truth person for each track (majority over matched frames)."""
    path = run_dir / "matches.csv"
    if not path.exists():
        return {}
    m = pd.read_csv(path, dtype={"person": str}).dropna(subset=["track_id"])
    return {int(t): g["person"].value_counts().index[0] for t, g in m.groupby("track_id")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", default="P1E_S1_C1")
    args = parser.parse_args()

    track_cfg = load_config("tracking")
    data_cfg = load_config("datasets")
    cap_cfg = track_cfg["capture"]
    run_dir = resolve_path(track_cfg["output_dir"]) / args.sequence
    frames_dir = resolve_path(data_cfg["paths"]["work_dir"]) / "chokepoint" / args.sequence
    out_dir = resolve_path(cap_cfg["output_dir"]) / args.sequence
    out_dir.mkdir(parents=True, exist_ok=True)

    tracks = pd.read_csv(run_dir / "tracks.csv")
    if tracks.empty:
        raise SystemExit(f"No tracks saved for {args.sequence}.")
    people = track_people(run_dir)

    finder = PersonEyes(cap_cfg)
    seen = defaultdict(list)
    for frame, rows in tqdm(tracks.groupby("frame"), desc="finding eyes", unit="frame"):
        image = cv2.imread(str(frames_dir / f"{int(frame):08d}.jpg"))
        if image is None:
            raise SystemExit(f"Frame {frame} not found in {frames_dir}")
        for r in rows.itertuples():
            eyes = finder.detect(int(r.id), image, (r.x1, r.y1, r.x2, r.y2))
            seen[int(r.id)].append((float(r.t), int(frame), eyes))
    finder.close()

    profile = calibrate([e for obs in seen.values() for _, _, eyes in obs for e in eyes], pipeline_config())
    profile["calibrated"]["sequence"] = args.sequence
    path = profile_path(data_cfg, f"chokepoint_{args.sequence}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(profile, f, sort_keys=False)
    cfg = pipeline_config(path)

    capture_rows, track_rows = [], []
    for track_id, observations in sorted(seen.items()):
        session = CaptureSession(cfg)
        for t, frame, eyes in observations:
            session.observe(eyes, t, frame)
        fallback = session.finalize()
        person = people.get(track_id, "")
        track_dir = out_dir / f"track_{track_id:03d}"
        kept = 0
        for side in SIDES:
            for rank, cap in enumerate(session.captures[side]):
                track_dir.mkdir(parents=True, exist_ok=True)
                name = f"{cap.frame_index:08d}_{side}_{rank}.png"
                cv2.imwrite(str(track_dir / name), cap.crop)
                m = cap.quality.measures
                capture_rows.append({
                    "sequence": args.sequence, "track": track_id, "person": person, "side": side,
                    "rank": rank, "grade": cap.quality.grade, "fallback": fallback[side],
                    "score": round(cap.quality.score, 4), "timestamp": round(cap.timestamp, 3),
                    "frame_index": cap.frame_index, "iris_diameter_px": round(m["iris_diameter_px"], 2),
                    "sharpness": round(m["sharpness"], 2), "path": f"{track_dir.name}/{name}",
                })
                kept += 1
        track_rows.append({
            "sequence": args.sequence, "track": track_id, "person": person,
            "frames": len(observations), "face_frames": sum(bool(e) for _, _, e in observations),
            "right": len(session.captures["right"]), "left": len(session.captures["left"]),
            "high": sum(c.quality.grade == "high" for s in SIDES for c in session.captures[s]),
            "fallback_eyes": sum(fallback.values()), "captures": kept,
        })

    captures = pd.DataFrame(capture_rows)
    track_table = pd.DataFrame(track_rows)
    captures.to_csv(out_dir / "manifest.csv", index=False)
    track_table.to_csv(out_dir / "tracks.csv", index=False)

    labeled = track_table[track_table["person"] != ""]
    print(f"{args.sequence}: {len(track_table)} tracks, {len(labeled)} matched to a real person")
    print(f"  tracks with a face found: {(track_table['face_frames'] > 0).sum()}")
    print(f"  tracks with captures: {(track_table['captures'] > 0).sum()}")
    print(f"  real people with captures: {labeled[labeled['captures'] > 0]['person'].nunique()} "
          f"of {labeled['person'].nunique()}")
    if len(captures):
        print(f"  grades: {captures['grade'].value_counts().to_dict()}")
        print(f"  iris size in captures: median {captures['iris_diameter_px'].median():.1f} px")
    print(f"  thresholds calibrated on {profile['calibrated']['usable_observations']} usable eyes "
          f"(median iris {profile['calibrated']['median_iris_px']} px)")
    print(track_table.to_string(index=False))
    print(f"Saved {out_dir}")


if __name__ == "__main__":
    main()