"""MEAD reader.

Each subject folder holds video.tar with video/<view>/<emotion>/<level>/<clip>.mp4.
A subject tar is about 19 GB, so it is read as a stream from Drive and reading stops
once every selected view has been passed. Only selected views, levels, and the first
clips of each emotion and level are extracted.
"""

import shutil
import tarfile
from pathlib import Path

from loaders.base import Subject, VideoRecord, temp_dir
from pipeline.frames import VideoSource

NAME = "mead"


def _subject_dirs(ds_cfg: dict, drive_root: Path) -> list[Path]:
    root = drive_root / ds_cfg["root"]
    return sorted(p for p in root.iterdir() if (p / ds_cfg["archive"]).exists())


def _subject_id(code: str) -> str:
    return f"{NAME}_{code}"


def _group(code: str) -> str:
    return {"M": "male", "W": "female"}.get(code[:1], "")


def subjects(ds_cfg: dict, drive_root: Path) -> list[Subject]:
    return [Subject(_subject_id(d.name), _group(d.name)) for d in _subject_dirs(ds_cfg, drive_root)]


def parse_member(name: str) -> dict | None:
    """Return the fields of a MEAD video path, or None if it is not a video file."""
    parts = Path(name).parts
    if len(parts) != 5 or parts[0] != "video" or not name.lower().endswith(".mp4"):
        return None
    _, view, emotion, level, clip = parts
    stem = Path(clip).stem
    if not stem.isdigit():
        return None
    return {"view": view, "emotion": emotion, "level": level, "clip": int(stem)}


def _selected(info: dict, ds_cfg: dict) -> bool:
    return (info["view"] in ds_cfg["views"]
            and info["level"] in ds_cfg["levels"]
            and info["clip"] <= ds_cfg["clips_per_folder"])


def _video_id(code: str, info: dict) -> str:
    return f"{code}_{info['view']}_{info['emotion']}_{info['level']}_{info['clip']:03d}"


def iter_videos(ds_cfg: dict, drive_root: Path, work_dir: Path, want):
    views = set(ds_cfg["views"])
    for folder in _subject_dirs(ds_cfg, drive_root):
        code = folder.name
        passed, current = set(), None
        with tarfile.open(folder / ds_cfg["archive"], mode="r|") as tar:
            for member in tar:
                info = parse_member(member.name) if member.isfile() else None
                if info is None:
                    continue
                if info["view"] != current:
                    if current in views:
                        passed.add(current)
                    if passed == views:
                        break
                    current = info["view"]
                if not _selected(info, ds_cfg):
                    continue
                record = VideoRecord(NAME, _subject_id(code), _video_id(code, info), 1, info)
                if not want(record):
                    continue
                src = tar.extractfile(member)
                with temp_dir(work_dir) as tmp:
                    target = tmp / f"{record.video_id}.mp4"
                    with open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    yield record, VideoSource(target)