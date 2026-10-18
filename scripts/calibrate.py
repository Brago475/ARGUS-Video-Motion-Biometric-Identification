"""Sets a dataset's iris size and sharpness thresholds from its own training videos.

Measures eyes on train subjects (all of them unless calibration.subjects is set),
keeps observations that pass the fixed checks (eye open, head not turned, looking
ahead, not cut off), and uses the configured percentiles as the medium and high
thresholds. The profile is written to <profiles>/<dataset>.yaml.
"""

import argparse
import random
from collections import Counter
from datetime import date

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from loaders.registry import get_loader
from pipeline.config import (drive_root, load_config, load_splits, pipeline_config,
                             profile_path, resolve_path)
from pipeline.eye_detect import EyeDetector
from pipeline.frames import sample_frames
from pipeline.quality import sharpness


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()

    data_cfg = load_config("datasets")
    cfg = pipeline_config()
    cal, q = cfg["calibration"], cfg["quality"]
    loader = get_loader(args.dataset)
    ds_cfg = data_cfg["datasets"][args.dataset]
    root = drive_root(data_cfg)
    work_dir = resolve_path(data_cfg["paths"]["work_dir"])

    split = load_splits(data_cfg)["datasets"].get(args.dataset)
    if split is None:
        raise SystemExit(f"{args.dataset} has no split yet. Run: python -m scripts.make_splits")
    train = sorted(s for s, name in split.items() if name == "train")
    n_subjects = min(cal["subjects"] or len(train), len(train))
    chosen = set(random.Random(cal["seed"]).sample(train, n_subjects))
    per_subject = cal["videos_per_subject"]
    counts = Counter()

    def want(record):
        if record.subject_id not in chosen or counts[record.subject_id] >= per_subject:
            return False
        counts[record.subject_id] += 1
        return True

    rows = []
    progress = tqdm(total=len(chosen) * per_subject, desc=f"calibrate {args.dataset}", unit="video")
    for record, source in loader.iter_videos(ds_cfg, root, work_dir, want):
        with EyeDetector() as detector:
            for frame in sample_frames(source, cfg["sampling"]["fps"]):
                for eye in detector.detect(frame.image):
                    rows.append({
                        "subject_id": record.subject_id,
                        "iris_diameter_px": eye.iris_diameter_px,
                        "openness": eye.openness,
                        "visibility": eye.visibility,
                        "gaze_offset": eye.gaze_offset,
                        "sharpness": sharpness(eye.crop, q["sharpness_size_px"]),
                        "clipped": eye.clipped,
                    })
        progress.update(1)
        if all(counts[s] >= per_subject for s in chosen):
            break
    progress.close()

    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("No eyes were found in the sampled videos.")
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
        m: {
            "high": round(float(np.percentile(usable[m], cal["high_percentile"])), 3),
            "medium": round(float(np.percentile(usable[m], cal["medium_percentile"])), 3),
        }
        for m in cal["measures"]
    }
    profile = {
        "quality": thresholds,
        "calibrated": {
            "dataset": args.dataset,
            "date": date.today().isoformat(),
            "subjects": len(chosen),
            "subjects_seen": int(df["subject_id"].nunique()),
            "videos": int(sum(counts.values())),
            "eye_observations": len(df),
            "usable_observations": len(usable),
            "percentiles": {"medium": cal["medium_percentile"], "high": cal["high_percentile"]},
        },
    }
    path = profile_path(data_cfg, args.dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(profile, f, sort_keys=False)

    print(f"\n{args.dataset}: {df['subject_id'].nunique()} subjects, "
          f"{len(df)} eye observations, {len(usable)} usable")
    print(usable[["iris_diameter_px", "sharpness", "openness", "gaze_offset"]]
          .describe(percentiles=[0.05, 0.5, 0.95]).round(2).to_string())
    for m, t in thresholds.items():
        print(f"  {m}: medium {t['medium']}  high {t['high']}")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()