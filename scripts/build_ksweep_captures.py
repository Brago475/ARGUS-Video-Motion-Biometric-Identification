"""K sweep captures: one pass over each test video feeding one capture session per K.

Eye detection runs once per frame and every session sees the same eyes, so each K gets
the captures and finish time the live pipeline would produce with that setting. A crop
kept by several sessions is saved once, named by its frame.

Output: outputs/experiments/ksweep/captures/<dataset>/ with manifest.csv (one row per K
and capture) and videos.csv (one row per K and video). Finished videos are skipped on rerun.

Example: python -m scripts.build_ksweep_captures --dataset ravdess
"""

import argparse
import copy
import time

import cv2
import pandas as pd
from tqdm import tqdm

from experiments.data import experiments_config, output_dir
from loaders.registry import get_loader
from pipeline.capture import SIDES, CaptureSession
from pipeline.config import drive_root, load_config, load_splits, pipeline_config, profile_path, resolve_path
from pipeline.eye_detect import EyeDetector
from pipeline.frames import sample_frames, video_info
from scripts.build_captures import append_rows, read_rows

CAPTURE_FIELDS = [
    "dataset", "subject_id", "video_id", "session", "k", "side", "rank", "grade",
    "fallback", "score", "timestamp", "frame_index", "path",
]
VIDEO_FIELDS = [
    "dataset", "subject_id", "video_id", "session", "k", "complete", "ready_s",
    "duration", "right", "left", "fallback_eyes", "seconds",
]


def sessions_for(cfg: dict, k_values: list[int]) -> dict[int, CaptureSession]:
    sessions = {}
    for k in k_values:
        cfg_k = copy.deepcopy(cfg)
        cfg_k["capture"]["captures_per_eye"] = k
        sessions[k] = CaptureSession(cfg_k)
    return sessions


def summarize(videos_path):
    if not videos_path.exists():
        return
    df = pd.read_csv(videos_path)
    df["per_eye"] = (df["right"] + df["left"]) / 2
    table = df.groupby("k").agg(videos=("video_id", "count"), complete=("complete", "mean"),
                                ready_median_s=("ready_s", "median"), per_eye=("per_eye", "mean"))
    print(table.to_string(float_format=lambda v: f"{v:.3f}"))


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

    exp_cfg = experiments_config()
    k_values = sorted(exp_cfg["ksweep"]["k_values"])
    subjects = {s for s, name in split.items() if name == exp_cfg["split"]}

    out_dir = output_dir("ksweep") / "captures" / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path, videos_path = out_dir / "manifest.csv", out_dir / "videos.csv"
    done = {row["video_id"] for row in read_rows(videos_path)}
    print(f"{args.dataset}: {len(subjects)} {exp_cfg['split']} subjects, {len(done)} videos already done")

    def want(record):
        return record.subject_id in subjects and record.video_id not in done

    loader = get_loader(args.dataset)
    ds_cfg = data_cfg["datasets"][args.dataset]
    root = drive_root(data_cfg)
    work_dir = resolve_path(data_cfg["paths"]["work_dir"])

    for rec, source in tqdm(loader.iter_videos(ds_cfg, root, work_dir, want),
                            desc=args.dataset, unit="video"):
        start = time.perf_counter()
        sessions = sessions_for(cfg, k_values)
        ready: dict[int, float] = {}
        read_until = 0.0
        duration = video_info(source)["duration"]

        with EyeDetector() as detector:
            for frame in sample_frames(source, cfg["sampling"]["fps"]):
                read_until = frame.timestamp
                eyes = detector.detect(frame.image)
                for k, session in sessions.items():
                    if k in ready:
                        continue
                    session.observe(eyes, frame.timestamp, frame.index)
                    if session.complete:
                        ready[k] = frame.timestamp
                if len(ready) == len(sessions):
                    break
        seconds = time.perf_counter() - start

        subject_dir = out_dir / rec.subject_id
        subject_dir.mkdir(parents=True, exist_ok=True)
        written: set[str] = set()
        capture_rows, video_rows = [], []
        for k, session in sessions.items():
            fallback = session.finalize()
            for side in SIDES:
                for rank, cap in enumerate(session.captures[side]):
                    name = f"{rec.video_id}_{side}_f{cap.frame_index}.png"
                    if name not in written:
                        cv2.imwrite(str(subject_dir / name), cap.crop)
                        written.add(name)
                    capture_rows.append({
                        "dataset": rec.dataset, "subject_id": rec.subject_id,
                        "video_id": rec.video_id, "session": rec.session, "k": k,
                        "side": side, "rank": rank, "grade": cap.quality.grade,
                        "fallback": fallback[side], "score": round(cap.quality.score, 4),
                        "timestamp": round(cap.timestamp, 3), "frame_index": cap.frame_index,
                        "path": f"{rec.subject_id}/{name}",
                    })
            video_rows.append({
                "dataset": rec.dataset, "subject_id": rec.subject_id, "video_id": rec.video_id,
                "session": rec.session, "k": k, "complete": k in ready,
                "ready_s": round(ready.get(k, read_until), 3), "duration": round(duration, 3),
                "right": len(session.captures["right"]), "left": len(session.captures["left"]),
                "fallback_eyes": sum(fallback.values()), "seconds": round(seconds, 3),
            })

        # Captures are written before the video rows so a stop never marks a video done without its crops
        append_rows(manifest_path, CAPTURE_FIELDS, capture_rows)
        append_rows(videos_path, VIDEO_FIELDS, video_rows)

    summarize(videos_path)
    print(f"Saved {out_dir}")


if __name__ == "__main__":
    main()