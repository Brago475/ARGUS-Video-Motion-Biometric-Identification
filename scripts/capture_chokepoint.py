"""Captures eye pictures for each tracked person in a ChokePoint run.

Uses the saved tracks from track_chokepoint, finds the eyes in each person's head area,
calibrates quality thresholds from the eyes measured in this sequence (ChokePoint is
never used for training), then runs the capture loop per track. Eyes must pass the quality
grade and the iris check; eyes that never do are not kept. Each track is labeled with its
ground-truth person from score_tracking when available.

Output: outputs/chokepoint_captures/<sequence>/<track>/<frame>_<side>_<rank>.png,
<track>/rejected/ sample rejected eyes, manifest.csv (one row per capture), tracks.csv
(one row per track), decisions.csv (every eye decision), rejected.csv, summary.json (timing).

Example: python -m scripts.capture_chokepoint --sequence P1E_S1_C1
"""

import argparse
import json
import time
from collections import Counter, defaultdict
from datetime import date

import cv2
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from models.segmenter import IrisSegmenter
from pipeline.capture import SIDES, CaptureSession
from pipeline.config import load_config, pipeline_config, profile_path, resolve_path
from pipeline.iris_check import IrisCheck
from pipeline.person_eyes import PersonEyes
from pipeline.quality import sharpness

KEPT_NOTES = ("captured", "a clearer capture", "not better than kept")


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


def short_reason(note: str) -> str:
    return note.split("(")[0].strip()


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
    start = time.perf_counter()
    for frame, rows in tqdm(tracks.groupby("frame"), desc="finding eyes", unit="frame"):
        image = cv2.imread(str(frames_dir / f"{int(frame):08d}.jpg"))
        if image is None:
            raise SystemExit(f"Frame {frame} not found in {frames_dir}")
        for r in rows.itertuples():
            eyes = finder.detect(int(r.id), image, (r.x1, r.y1, r.x2, r.y2))
            seen[int(r.id)].append((float(r.t), int(frame), eyes))
    finder.close()
    find_s = time.perf_counter() - start

    profile = calibrate([e for obs in seen.values() for _, _, eyes in obs for e in eyes], pipeline_config())
    profile["calibrated"]["sequence"] = args.sequence
    path = profile_path(data_cfg, f"chokepoint_{args.sequence}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(profile, f, sort_keys=False)
    cfg = pipeline_config(path)

    iris_check = IrisCheck.from_config(IrisSegmenter.from_config(), cap_cfg["iris_check"])
    samples = cap_cfg["rejected_samples"]
    capture_rows, track_rows, decision_rows, rejected_rows = [], [], [], []
    start = time.perf_counter()
    for track_id, observations in tqdm(sorted(seen.items()), desc="capturing", unit="track"):
        session = CaptureSession(cfg, iris_check=iris_check, fallback=cap_cfg["fallback"])
        person = people.get(track_id, "")
        track_dir = out_dir / f"track_{track_id:03d}"
        reasons_saved = set()
        for t, frame, eyes in observations:
            decisions = session.observe(eyes, t, frame)
            for k, d in enumerate(decisions):
                decision_rows.append({
                    "track": track_id, "person": person, "t": round(t, 3), "frame": frame, "side": d.side,
                    "accepted": d.accepted, "grade": d.grade, "note": d.note,
                    "iris_diameter_px": round(d.measures.get("iris_diameter_px", 0.0), 2),
                })
                if not eyes or d.accepted or d.note.startswith(KEPT_NOTES):
                    continue
                reason = short_reason(d.note)
                if reason in reasons_saved or len(reasons_saved) >= samples:
                    continue
                reasons_saved.add(reason)
                (track_dir / "rejected").mkdir(parents=True, exist_ok=True)
                name = f"{frame:08d}_{d.side}.png"
                cv2.imwrite(str(track_dir / "rejected" / name), eyes[k].crop)
                rejected_rows.append({"track": track_id, "person": person, "frame": frame, "t": round(t, 3),
                                      "side": d.side, "reason": d.note,
                                      "path": f"{track_dir.name}/rejected/{name}"})
        session.finalize()

        kept = 0
        for side in SIDES:
            for rank, cap in enumerate(session.captures[side]):
                track_dir.mkdir(parents=True, exist_ok=True)
                name = f"{cap.frame_index:08d}_{side}_{rank}.png"
                cv2.imwrite(str(track_dir / name), cap.crop)
                m = cap.quality.measures
                capture_rows.append({
                    "sequence": args.sequence, "track": track_id, "person": person, "side": side,
                    "rank": rank, "grade": cap.quality.grade, "fallback": False,
                    "score": round(cap.quality.score, 4), "timestamp": round(cap.timestamp, 3),
                    "frame_index": cap.frame_index, "iris_diameter_px": round(m["iris_diameter_px"], 2),
                    "iris_found_px": round(cap.iris_px, 2), "sharpness": round(m["sharpness"], 2),
                    "path": f"{track_dir.name}/{name}",
                })
                kept += 1
        eye_decisions = [d for d in session.decisions if d.side in SIDES]
        track_rows.append({
            "sequence": args.sequence, "track": track_id, "person": person,
            "frames": len(observations), "face_frames": sum(bool(e) for _, _, e in observations),
            "eyes_seen": len(eye_decisions), "eyes_rejected": sum(not d.accepted for d in eye_decisions),
            "right": len(session.captures["right"]), "left": len(session.captures["left"]),
            "high": sum(c.quality.grade == "high" for s in SIDES for c in session.captures[s]),
            "fallback_eyes": 0, "captures": kept, "usable": kept > 0,
        })
    capture_s = time.perf_counter() - start

    captures = pd.DataFrame(capture_rows)
    track_table = pd.DataFrame(track_rows)
    decisions = pd.DataFrame(decision_rows)
    captures.to_csv(out_dir / "manifest.csv", index=False)
    track_table.to_csv(out_dir / "tracks.csv", index=False)
    decisions.to_csv(out_dir / "decisions.csv", index=False)
    pd.DataFrame(rejected_rows).to_csv(out_dir / "rejected.csv", index=False)

    eye_rows = decisions[decisions["side"].isin(SIDES)]
    reasons = Counter(short_reason(n).split(":")[0] for n in eye_rows[~eye_rows["accepted"]]["note"])
    person_frames = int(sum(len(o) for o in seen.values()))
    summary = {
        "sequence": args.sequence, "tracks": len(track_table),
        "tracks_usable": int(track_table["usable"].sum()), "captures": len(captures),
        "eyes_seen": len(eye_rows), "eyes_rejected": int((~eye_rows["accepted"]).sum()),
        "rejected_by_reason": dict(reasons.most_common()),
        "person_frames": person_frames,
        "find_eyes_ms_per_person_frame": round(1000 * find_s / max(person_frames, 1), 1),
        "capture_ms_per_person_frame": round(1000 * capture_s / max(person_frames, 1), 1),
        "iris_check": cap_cfg["iris_check"], "fallback": cap_cfg["fallback"],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    labeled = track_table[track_table["person"] != ""]
    print(f"{args.sequence}: {len(track_table)} tracks, {len(labeled)} matched to a real person")
    print(f"  tracks with a usable eye: {summary['tracks_usable']} of {len(track_table)}")
    print(f"  real people with a usable eye: {labeled[labeled['usable']]['person'].nunique()} "
          f"of {labeled['person'].nunique()}")
    print(f"  eyes seen {summary['eyes_seen']}, rejected {summary['eyes_rejected']}: "
          f"{summary['rejected_by_reason']}")
    if len(captures):
        print(f"  grades: {captures['grade'].value_counts().to_dict()}")
        print(f"  iris size in captures: median {captures['iris_diameter_px'].median():.1f} px in the video, "
              f"{captures['iris_found_px'].median():.1f} px found by segmentation")
    print(f"  speed per person per frame: find eyes {summary['find_eyes_ms_per_person_frame']} ms, "
          f"grade and iris check {summary['capture_ms_per_person_frame']} ms")
    print(track_table.to_string(index=False))
    print(f"Saved {out_dir}")


if __name__ == "__main__":
    main()