"""Measures eyes on a sample of RAVDESS training videos.

Saves one row per detected eye to outputs/checks/ravdess_eye_stats.csv and a
contact sheet of the largest iris crop from each video. Only the train split
is used so thresholds are never tuned on test subjects.
"""

import argparse
import random

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm

from loaders import ravdess
from loaders.base import extract_member
from pipeline.config import drive_root, load_config, resolve_path
from pipeline.eye_detect import EyeDetector
from pipeline.frames import sample_frames
from pipeline.quality import sharpness

STAT_COLUMNS = ["iris_diameter_px", "eye_width_px", "openness", "visibility", "sharpness"]


def pick_videos(records, per_subject: int, seed: int):
    rng = random.Random(seed)
    by_subject = {}
    for r in records:
        if r.split == "train":
            by_subject.setdefault(r.subject_id, []).append(r)
    chosen = []
    for sid in sorted(by_subject):
        chosen += rng.sample(by_subject[sid], min(per_subject, len(by_subject[sid])))
    return chosen


def save_contact_sheet(crops, path, cols: int = 8):
    rows = (len(crops) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2.2))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (diameter, crop, label) in zip(axes.flat, crops):
        ax.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{label}\n{diameter:.0f} px", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-subject", type=int, default=3)
    parser.add_argument("--sample-fps", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config()
    work_dir = resolve_path(cfg["paths"]["work_dir"])
    out_dir = resolve_path(cfg["paths"]["outputs"]) / "checks"
    out_dir.mkdir(parents=True, exist_ok=True)

    videos = pick_videos(ravdess.list_videos(cfg, drive_root(cfg)), args.per_subject, args.seed)
    rows, best_crops = [], []
    frames_total = frames_with_face = 0

    for rec in tqdm(videos, desc="videos"):
        best = None
        with extract_member(rec, work_dir) as path, EyeDetector() as detector:
            for frame in sample_frames(path, args.sample_fps):
                frames_total += 1
                eyes = detector.detect(frame.image)
                if eyes:
                    frames_with_face += 1
                for eye in eyes:
                    rows.append({
                        "subject_id": rec.subject_id,
                        "video_id": rec.video_id,
                        "frame_index": frame.index,
                        "timestamp": round(frame.timestamp, 3),
                        "side": eye.side,
                        "iris_diameter_px": eye.iris_diameter_px,
                        "eye_width_px": eye.eye_width_px,
                        "openness": eye.openness,
                        "visibility": eye.visibility,
                        "sharpness": sharpness(eye.crop),
                        "clipped": eye.clipped,
                        "crop_size_px": eye.crop.shape[1],
                    })
                    if best is None or eye.iris_diameter_px > best[0]:
                        best = (eye.iris_diameter_px, eye.crop, f"{rec.subject_id} {eye.side}")
        if best:
            best_crops.append(best)

    df = pd.DataFrame(rows)
    csv_path = out_dir / "ravdess_eye_stats.csv"
    df.to_csv(csv_path, index=False)
    sheet_path = out_dir / "ravdess_eye_samples.png"
    save_contact_sheet(best_crops, sheet_path)

    print(f"\nVideos: {len(videos)}  Frames: {frames_total}  "
          f"Face found: {frames_with_face / max(frames_total, 1):.1%}  Eye rows: {len(df)}")
    print(f"Clipped crops: {df['clipped'].mean():.1%}")
    print(df[STAT_COLUMNS].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).round(3).to_string())
    print(f"\nSaved {csv_path}")
    print(f"Saved {sheet_path}")


if __name__ == "__main__":
    main()