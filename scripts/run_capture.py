"""Runs the capture loop on RAVDESS videos.

Prints a frame-by-frame timeline for the first video, then a summary for all.
Saves every decision to outputs/captures/ravdess_decisions.csv, each capture
as an image, and a contact sheet of all captures.
"""

import argparse
import random
from collections import Counter

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm

from loaders import ravdess
from loaders.base import extract_member
from pipeline.capture import SIDES, CaptureSession
from pipeline.config import drive_root, load_config, resolve_path
from pipeline.eye_detect import EyeDetector
from pipeline.frames import sample_frames, video_info


def pick_videos(records, split: str, per_subject: int, seed: int):
    rng = random.Random(seed)
    by_subject = {}
    for r in records:
        if r.split == split:
            by_subject.setdefault(r.subject_id, []).append(r)
    chosen = []
    for sid in sorted(by_subject):
        chosen += rng.sample(by_subject[sid], min(per_subject, len(by_subject[sid])))
    return chosen


def save_contact_sheet(rows, path, per_eye: int):
    cols = per_eye * 2
    fig, axes = plt.subplots(len(rows), cols, figsize=(cols * 1.8, len(rows) * 2.0), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for r, (video_id, session) in enumerate(rows):
        for s, side in enumerate(SIDES):
            for k, cap in enumerate(session.captures[side]):
                ax = axes[r][s * per_eye + k]
                ax.imshow(cv2.cvtColor(cap.crop, cv2.COLOR_BGR2RGB))
                ax.set_title(f"{video_id[-5:]} {side}\n{cap.quality.grade} t={cap.timestamp:.1f}s", fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train")
    parser.add_argument("--per-subject", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    data_cfg = load_config("datasets")
    cfg = load_config("pipeline")
    work_dir = resolve_path(data_cfg["paths"]["work_dir"])
    out_dir = resolve_path(data_cfg["paths"]["outputs"]) / "captures"
    img_dir = out_dir / "ravdess"
    img_dir.mkdir(parents=True, exist_ok=True)

    videos = pick_videos(ravdess.list_videos(data_cfg, drive_root(data_cfg)), args.split, args.per_subject, args.seed)
    per_eye = cfg["capture"]["captures_per_eye"]
    log_rows, sheet_rows, results = [], [], []

    for n, rec in enumerate(tqdm(videos, desc="videos")):
        session = CaptureSession(cfg)
        with extract_member(rec, work_dir) as path, EyeDetector() as detector:
            duration = video_info(path)["duration"]
            stopped_at = None
            for frame in sample_frames(path, cfg["sampling"]["fps"]):
                decisions = session.observe(detector.detect(frame.image), frame.timestamp, frame.index)
                if n == 0:
                    for d in decisions:
                        status = "CAPTURED" if d.accepted else "skip"
                        tqdm.write(f"  t={d.timestamp:4.1f}s {d.side:<5} {d.grade:<6} {status:<8} {d.note}")
                if session.complete:
                    stopped_at = frame.timestamp
                    break

        for d in session.decisions:
            log_rows.append({"video_id": rec.video_id, "subject_id": rec.subject_id, "timestamp": d.timestamp,
                             "side": d.side, "accepted": d.accepted, "grade": d.grade,
                             "score": round(d.score, 3), "note": d.note, **d.measures})
        for side in SIDES:
            for k, cap in enumerate(session.captures[side]):
                cv2.imwrite(str(img_dir / f"{rec.video_id}_{side}_{k}_{cap.quality.grade}.png"), cap.crop)

        results.append({
            "video_id": rec.video_id,
            "duration": duration,
            "stopped_at": stopped_at,
            "right": len(session.captures["right"]),
            "left": len(session.captures["left"]),
            "high": sum(c.quality.grade == "high" for side in SIDES for c in session.captures[side]),
        })
        sheet_rows.append((rec.video_id, session))

    log = pd.DataFrame(log_rows)
    log.to_csv(out_dir / "ravdess_decisions.csv", index=False)
    save_contact_sheet(sheet_rows, out_dir / "ravdess_captures.png", per_eye)
    res = pd.DataFrame(results)

    eyes_full = ((res["right"] >= per_eye).sum() + (res["left"] >= per_eye).sum())
    early = res["stopped_at"].notna()
    print(f"\nVideos: {len(res)}")
    print(f"Eyes with {per_eye} captures: {eyes_full} of {len(res) * 2}")
    print(f"Captures graded high: {res['high'].sum()} of {res['right'].sum() + res['left'].sum()}")
    print(f"Stopped early: {early.sum()} videos, "
          f"read {(res.loc[early, 'stopped_at'] / res.loc[early, 'duration']).mean():.0%} of the video on average"
          if early.any() else "Stopped early: 0 videos")

    rejected = log[~log["accepted"]]
    print("\nWhy crops were skipped:")
    for note, count in Counter(rejected["note"]).most_common(8):
        print(f"  {count:4d}  {note}")

    print("\nMeasures on all graded crops:")
    cols = ["iris_diameter_px", "openness", "visibility", "sharpness", "gaze_offset"]
    print(log[cols].describe(percentiles=[0.1, 0.5, 0.9]).round(3).to_string())
    print(f"\nSaved {out_dir / 'ravdess_decisions.csv'}")
    print(f"Saved {out_dir / 'ravdess_captures.png'}")


if __name__ == "__main__":
    main()