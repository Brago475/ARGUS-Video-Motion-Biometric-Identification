"""Checks the RAVDESS reader: counts videos per split and opens one sample video."""

from collections import Counter

import cv2

from loaders import ravdess
from loaders.base import extract_member
from pipeline.config import drive_root, load_config, resolve_path


def main():
    cfg = load_config()
    records = ravdess.list_videos(cfg, drive_root(cfg))

    subjects = {r.subject_id for r in records}
    print(f"RAVDESS: {len(records)} videos, {len(subjects)} subjects")

    split_subjects = {}
    for split, count in sorted(Counter(r.split for r in records).items()):
        ids = {r.subject_id for r in records if r.split == split}
        split_subjects[split] = ids
        print(f"  {split}: {count} videos, {len(ids)} subjects")

    names = list(split_subjects)
    overlap = [
        (a, b) for i, a in enumerate(names) for b in names[i + 1:]
        if split_subjects[a] & split_subjects[b]
    ]
    print("  subject overlap between splits:", overlap if overlap else "none")

    sample = records[0]
    with extract_member(sample, resolve_path(cfg["paths"]["work_dir"])) as path:
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

    print(f"\nSample: {sample.video_id} ({sample.subject_id}, {sample.split})")
    print(f"  {width}x{height}, {fps:.1f} fps, {frames} frames, {frames / fps:.1f} s")
    print(f"  meta: {sample.meta}")


if __name__ == "__main__":
    main()