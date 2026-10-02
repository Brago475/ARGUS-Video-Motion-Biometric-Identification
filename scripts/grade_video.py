"""
Grade every sampled frame of a video: frame capture, eye detection, quality.

Usage (from the repository root):
    python scripts/grade_video.py path/to/video.mp4
    python scripts/grade_video.py path/to/video.mp4 --fps 5 --top-k 5 --relaxed-size

Outputs (in outputs/<video name>/):
    results.csv   one row per eye per sampled frame, with scores and grade
    summary.png   quality over time and the top-K best eye crops
    crops/        every eye crop, sorted into high / medium / low folders
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.eye_detect import EyeDetector          # noqa: E402
from pipeline.frames import extract_frames, video_info  # noqa: E402
from pipeline.quality import assess                    # noqa: E402

GRADE_COLORS = {"high": "#0ca30c", "medium": "#fab219", "low": "#d03b3b"}


def main():
    parser = argparse.ArgumentParser(description="ARGUS-Video: grade frame quality in a video")
    parser.add_argument("video", help="path to the input video")
    parser.add_argument("--fps", type=float, default=5.0, help="frames sampled per second (default 5)")
    parser.add_argument("--top-k", type=int, default=5, help="number of best crops to show (default 5)")
    parser.add_argument("--relaxed-size", action="store_true",
                        help="relaxed iris size thresholds for phone or webcam video")
    parser.add_argument("--out", default="outputs", help="output folder (default outputs)")
    args = parser.parse_args()

    video_path = Path(args.video)
    out_dir = Path(args.out) / video_path.stem
    for grade in GRADE_COLORS:
        (out_dir / "crops" / grade).mkdir(parents=True, exist_ok=True)

    info = video_info(str(video_path))
    print(f"Video: {video_path.name}  {info['width']}x{info['height']}  "
          f"{info['fps']:.1f} FPS  {info['duration']:.1f} s")

    # 1. Frame capture
    t0 = time.perf_counter()
    frames = extract_frames(str(video_path), sample_fps=args.fps)
    t_frames = time.perf_counter() - t0
    print(f"Sampled {len(frames)} frames at {args.fps} per second")

    # 2. Eye detection and 3. quality grading
    detector = EyeDetector()
    rows, crops_by_key = [], {}
    t_detect = t_quality = 0.0
    frames_with_eyes = 0

    for frame in frames:
        t0 = time.perf_counter()
        eyes = detector.detect(frame.image)
        t_detect += time.perf_counter() - t0
        if eyes:
            frames_with_eyes += 1

        for eye in eyes:
            t0 = time.perf_counter()
            q = assess(eye.crop, eye.iris_radius_px, eye.openness, eye.visibility,
                       relaxed_size=args.relaxed_size)
            t_quality += time.perf_counter() - t0

            name = f"t{frame.timestamp:06.2f}_{eye.side}.png"
            cv2.imwrite(str(out_dir / "crops" / q.grade / name), eye.crop_resized)
            crops_by_key[(frame.index, eye.side)] = eye.crop_resized

            rows.append({
                "frame": frame.index,
                "time_s": round(frame.timestamp, 2),
                "eye": eye.side,
                "grade": q.grade,
                "score": round(q.score, 3),
                "sharpness": round(q.sharpness, 1),
                "iris_radius_px": round(q.iris_radius_px, 1),
                "openness": round(q.openness, 3),
                "visibility": round(q.visibility, 3),
                "limiting_factor": q.limiting_factor,
            })
    detector.close()

    if not rows:
        print("No eyes were detected. Check that the face is visible in the video.")
        return

    df = pd.DataFrame(rows)

    # Summary in the terminal
    n = len(frames)
    print(f"\nEyes found in {frames_with_eyes} of {n} frames ({100 * frames_with_eyes / n:.0f}%)")
    print("Grades:", ", ".join(f"{g} {int((df.grade == g).sum())}" for g in GRADE_COLORS))
    print("Most common limiting factor:", df.limiting_factor.mode()[0])
    print(f"Median iris radius: {df.iris_radius_px.median():.1f} px "
          f"(NIST recommends at least 60 px)")
    print("\nTime per sampled frame:")
    print(f"  frame capture   {1000 * t_frames / n:7.1f} ms")
    print(f"  eye detection   {1000 * t_detect / n:7.1f} ms")
    print(f"  quality grading {1000 * t_quality / n:7.1f} ms")
    print(f"  total           {1000 * (t_frames + t_detect + t_quality) / n:7.1f} ms")

    # Rank by grade first, then by score, so a low-grade frame never
    # outranks a medium or high one
    df["grade_rank"] = df.grade.map({"high": 2, "medium": 1, "low": 0})
    top = df.sort_values(["grade_rank", "score"], ascending=False).head(args.top_k)
    df.drop(columns="grade_rank").to_csv(out_dir / "results.csv", index=False)
    print(f"\nTop {len(top)} frames:")
    print(top[["time_s", "eye", "grade", "score", "sharpness", "iris_radius_px"]].to_string(index=False))

    save_summary(df, top, crops_by_key, out_dir / "summary.png", video_path.name)
    print(f"\nSaved results to {out_dir}/")


def save_summary(df, top, crops_by_key, path, title):
    """Quality score over time, plus the best eye crops."""
    best = df.loc[df.groupby("frame").score.idxmax()].sort_values("time_s")

    fig = plt.figure(figsize=(12, 6.5))
    grid = fig.add_gridspec(2, max(len(top), 1), height_ratios=[2, 1.3], hspace=0.45)

    ax = fig.add_subplot(grid[0, :])
    ax.plot(best.time_s, best.score, color="#8a8a86", linewidth=2, zorder=1)
    for grade, color in GRADE_COLORS.items():
        part = best[best.grade == grade]
        ax.scatter(part.time_s, part.score, s=60, color=color, edgecolor="white",
                   linewidth=2, zorder=2, label=f"{grade} ({len(part)})")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Time in video (s)")
    ax.set_ylabel("Quality score (best eye)")
    ax.set_title(f"ARGUS-Video frame quality: {title}", loc="left", fontsize=12)
    ax.grid(axis="y", color="#e6e6e3")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(title="Grade", frameon=False, loc="lower right")

    for i, (_, row) in enumerate(top.iterrows()):
        sub = fig.add_subplot(grid[1, i])
        crop = crops_by_key[(row.frame, row.eye)]
        sub.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        sub.set_title(f"{row.time_s:.1f}s {row.eye}\n{row.grade}, score {row.score:.2f}", fontsize=9)
        sub.axis("off")

    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
