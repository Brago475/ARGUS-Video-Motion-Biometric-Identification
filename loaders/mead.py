"""MEAD reader.

Each subject's video is stored as video.tar, as video_1.tar and video_2.tar, or as
video/1.tar and video/2.tar. Inside, paths end in <view>/<emotion>/<level>/<clip>.mp4.
A subject is about 19 GB, so tars are read as a stream from Drive, in order, and
reading stops once every selected view has been passed. Only selected views, levels,
and the first clips of each emotion and level are extracted.
"""

import shutil
import tarfile
from pathlib import Path

from loaders.base import Subject, VideoRecord, temp_dir
from pipeline.frames import VideoSource

NAME = "mead"


def _archives(folder: Path, ds_cfg: dict) -> list[Path]:
    for pattern in ds_cfg["archive_patterns"]:
        found = sorted(folder.glob(pattern))
        if found:
            return found
    return []


def _subject_dirs(ds_cfg: dict, drive_root: Path) -> list[Path]:
    root = drive_root / ds_cfg["root"]
    return sorted(p for p in root.iterdir() if p.is_dir() and _archives(p, ds_cfg))


def _subject_id(code: str) -> str:
    return f"{NAME}_{code}"


def _group(code: str) -> str:
    return {"M": "male", "W": "female"}.get(code[:1], "")


def subjects(ds_cfg: dict, drive_root: Path) -> list[Subject]:
    return [Subject(_subject_id(d.name), _group(d.name)) for d in _subject_dirs(ds_cfg, drive_root)]


def parse_member(name: str) -> dict | None:
    """Return the fields of a MEAD video path, or None if it is not a video file."""
    parts = Path(name).parts
    if len(parts) < 4 or not name.lower().endswith(".mp4"):
        return None
    view, emotion, level, clip = parts[-4:]
    stem = Path(clip).stem
    if not stem.isdigit() or not level.startswith("level_"):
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
        passed = set()
        for archive in _archives(folder, ds_cfg):
            if passed == views:
                break
            current = None
            with tarfile.open(archive, mode="r|") as tar:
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
            if current in views:
                passed.add(current)