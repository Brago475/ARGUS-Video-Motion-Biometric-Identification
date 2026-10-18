"""Shared types and helpers for dataset loaders.

Every loader module provides:
  NAME
  subjects(ds_cfg, drive_root) -> list[Subject]
  iter_videos(ds_cfg, drive_root, work_dir, want) -> iterator of (VideoRecord, VideoSource)

iter_videos reads archives in order and extracts one video at a time. want(record)
decides whether a video is extracted. A yielded source is deleted when the loop
moves to the next video.
"""

import random
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Subject:
    subject_id: str     # unique across datasets, e.g. "ravdess_07"
    group: str = ""     # used to balance splits, e.g. "male" or "female"


@dataclass
class VideoRecord:
    dataset: str
    subject_id: str
    video_id: str       # unique within the dataset
    session: int = 1    # recording session, used for cross-session matching
    meta: dict = field(default_factory=dict)


@contextmanager
def temp_dir(work_dir: Path):
    work_dir.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(dir=work_dir))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


@contextmanager
def local_copy(path: Path, work_dir: Path):
    """Copy an archive to local disk in one read; avoids per-file network delay on archives of many small files."""
    with temp_dir(work_dir) as tmp:
        target = tmp / path.name
        shutil.copyfile(path, target)
        yield target


def make_splits(subjects: list[Subject], ratios: dict, seed: int) -> dict[str, str]:
    """Assign subjects to train, val, or test, keeping each group balanced across splits."""
    groups: dict[str, list[str]] = {}
    for s in subjects:
        groups.setdefault(s.group, []).append(s.subject_id)

    rng = random.Random(seed)
    assignment = {}
    for group in sorted(groups):
        ids = sorted(groups[group])
        rng.shuffle(ids)
        n_test = round(len(ids) * ratios["test"])
        n_val = round(len(ids) * ratios["val"])
        for i, sid in enumerate(ids):
            if i < n_test:
                assignment[sid] = "test"
            elif i < n_test + n_val:
                assignment[sid] = "val"
            else:
                assignment[sid] = "train"
    return assignment