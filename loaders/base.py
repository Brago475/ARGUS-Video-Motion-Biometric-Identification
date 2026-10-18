"""Shared types and helpers for dataset loaders."""

import shutil
import tempfile
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class VideoRecord:
    dataset: str        # dataset name, e.g. "ravdess"
    subject_id: str     # unique across datasets, e.g. "ravdess_07"
    video_id: str       # unique within the dataset
    archive: Path       # archive on the Drive mount that holds the video
    member: str         # path of the video inside the archive
    split: str          # "train", "val", "test", or "unused"
    meta: dict = field(default_factory=dict)


def split_for(subject: int, splits: dict) -> str:
    for name, subjects in splits.items():
        if subject in subjects:
            return name
    return "unused"


@contextmanager
def extract_member(record: VideoRecord, work_dir: Path):
    """Copy one video out of its zip archive, yield its local path, then delete it."""
    work_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=work_dir))
    try:
        target = tmp / Path(record.member).name
        with zipfile.ZipFile(record.archive) as z:
            with z.open(record.member) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
        yield target
    finally:
        shutil.rmtree(tmp, ignore_errors=True)