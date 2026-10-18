"""Runs the capture loop over every video of one dataset and saves the eye captures.

Output: <captures>/<dataset>/<subject_id>/<video_id>_<side>_<rank>.png plus
manifest.csv (one row per capture) and videos.csv (one row per video).
Videos already in videos.csv are skipped, so a stopped run can be resumed.
"""

import argparse
import csv
import time
from collections import Counter

import cv2
import numpy as np
import yaml
from tqdm import tqdm

from loaders.registry import get_loader
from pipeline.capture import SIDES, CaptureSession
from pipeline.config import (captures_dir, drive_root, load_config, load_splits,
                             pipeline_config, profile_path, resolve_path)
from pipeline.eye_detect import EyeDetector
from pipeline.frames import sample_frames, video_info

CAPTURE_FIELDS = [
    "dataset", "subject_id", "video_id", "session", "side", "rank", "grade", "fallback",
    "score", "timestamp", "frame_index", "iris_diameter_px", "openness", "visibility",
    "sharpness", "gaze_offset", "path",
]
VIDEO_FIELDS = [
    "dataset", "subject_id", "video_id", "session", "duration", "read_until",
    "stopped_early", "frames", "face_frames", "right", "left", "high",
    "fallback_eyes", "seconds",
]


def read_rows(path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def append_rows(path, fields, rows):
    is_new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if is_new:
            writer.writeheader()
        writer.writerows(rows)


def summarize(dataset, manifest_path, videos_path, split):
    captures, videos = read_rows(manifest_path), read_rows(videos_path)
    print(f"\n{dataset}: {len(videos)} videos, {len(captures)} captures")
    print(f"  grades: {dict(Counter(c['grade'] for c in captures))}")
    print(f"  fallback captures: {sum(c['fallback'] == 'True' for c in captures)}")
    for name in ("train", "val", "test"):
        members = {s for s, sp in split.items() if sp == name}
        n_videos = sum(v["subject_id"] in members for v in videos)
        n_caps = sum(c["subject_id"] in members for c in captures)
        n_subjects_with = len({c["subject_id"] for c in captures if c["subject_id"] in members})
        print(f"  {name}: {len(members)} subjects ({n_subjects_with} with captures), "
              f"{n_videos} videos, {n_caps} captures")
    if videos:
        empty = [v for v in videos if v["right"] == "0" and v["left"] == "0"]
        no_face = sum(v["face_frames"] == "0" for v in videos)
        print(f"  videos with no capture: {len(empty)}  (no face found in any frame: {no_face})")
        print(f"  stopped early: {sum(v['stopped_early'] == 'True' for v in videos)}")
        print(f"  processing time per video: median {np.median([float(v['seconds']) for v in videos]):.2f} s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()

    data_cfg = load_config("datasets")
    profile = profile_path(data_cfg, args.dataset)
    if not profile.exists():
        raise SystemExit(f"No quality profile for {args.dataset}. "
                         f"Run: python -m scripts.calibrate --dataset {args.dataset}")
    cfg = pipeline_config(profile)
    split = load_splits(data_cfg)["datasets"].get(args.dataset)
    if split is None:
        raise SystemExit(f"{args.dataset} has no split yet. Run: python -m scripts.make_splits")

    loader = get_loader(args.dataset)
    ds_cfg = data_cfg["datasets"][args.dataset]
    root = drive_root(data_cfg)
    work_dir = resolve_path(data_cfg["paths"]["work_dir"])
    out_dir = captures_dir(data_cfg) / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "pipeline_used.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    manifest_path, videos_path = out_dir / "manifest.csv", out_dir / "videos.csv"
    done = {row["video_id"] for row in read_rows(videos_path)}
    print(f"{args.dataset}: {len(done)} videos already done")

    def want(record):
        return record.video_id not in done

    for rec, source in tqdm(loader.iter_videos(ds_cfg, root, work_dir, want),
                            desc=args.dataset, unit="video"):
        start = time.perf_counter()
        session = CaptureSession(cfg)
        read_until, stopped_early, frames, face_frames = 0.0, False, 0, 0
        duration = video_info(source)["duration"]

        with EyeDetector() as detector:
            for frame in sample_frames(source, cfg["sampling"]["fps"]):
                frames += 1
                read_until = frame.timestamp
                eyes = detector.detect(frame.image)
                face_frames += bool(eyes)
                session.observe(eyes, frame.timestamp, frame.index)
                if session.complete:
                    stopped_early = True
                    break
        fallback = session.finalize()
        seconds = time.perf_counter() - start

        subject_dir = out_dir / rec.subject_id
        subject_dir.mkdir(parents=True, exist_ok=True)
        capture_rows = []
        for side in SIDES:
            for rank, cap in enumerate(session.captures[side]):
                name = f"{rec.video_id}_{side}_{rank}.png"
                cv2.imwrite(str(subject_dir / name), cap.crop)
                m = cap.quality.measures
                capture_rows.append({
                    "dataset": rec.dataset, "subject_id": rec.subject_id,
                    "video_id": rec.video_id, "session": rec.session, "side": side,
                    "rank": rank, "grade": cap.quality.grade, "fallback": fallback[side],
                    "score": round(cap.quality.score, 4),
                    "timestamp": round(cap.timestamp, 3), "frame_index": cap.frame_index,
                    "iris_diameter_px": round(m["iris_diameter_px"], 2),
                    "openness": round(m["openness"], 4), "visibility": round(m["visibility"], 4),
                    "sharpness": round(m["sharpness"], 2), "gaze_offset": round(m["gaze_offset"], 4),
                    "path": f"{rec.subject_id}/{name}",
                })

        # Captures are written before the video row so a stop never marks a video done without its crops
        append_rows(manifest_path, CAPTURE_FIELDS, capture_rows)
        append_rows(videos_path, VIDEO_FIELDS, [{
            "dataset": rec.dataset, "subject_id": rec.subject_id, "video_id": rec.video_id,
            "session": rec.session, "duration": round(duration, 3),
            "read_until": round(read_until, 3), "stopped_early": stopped_early,
            "frames": frames, "face_frames": face_frames,
            "right": len(session.captures["right"]), "left": len(session.captures["left"]),
            "high": sum(r["grade"] == "high" for r in capture_rows),
            "fallback_eyes": sum(fallback.values()),
            "seconds": round(seconds, 3),
        }])

    summarize(args.dataset, manifest_path, videos_path, split)
    print(f"Saved {out_dir}")


if __name__ == "__main__":
    main()