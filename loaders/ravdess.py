"""RAVDESS reader.

Filenames follow Modality-VocalChannel-Emotion-Intensity-Statement-Repetition-Actor,
for example 02-01-06-01-02-01-12.mp4. Odd actor numbers are male, even are female.
"""

import shutil
import zipfile
from pathlib import Path

from loaders.base import Subject, VideoRecord, temp_dir
from pipeline.frames import VideoSource

NAME = "ravdess"
EMOTIONS = {
    "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
    "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised",
}


def parse_name(name: str) -> dict | None:
    """Return the fields in a RAVDESS filename, or None if it is not a video file."""
    if not name.lower().endswith(".mp4"):
        return None
    parts = Path(name).stem.split("-")
    if len(parts) != 7 or not all(p.isdigit() for p in parts):
        return None
    modality, _channel, emotion, intensity, statement, repetition, actor = parts
    actor_num = int(actor)
    return {
        "modality": modality,
        "emotion": EMOTIONS.get(emotion, emotion),
        "intensity": "strong" if intensity == "02" else "normal",
        "statement": int(statement),
        "repetition": int(repetition),
        "actor": actor_num,
        "sex": "male" if actor_num % 2 else "female",
    }


def _archives(ds_cfg: dict, drive_root: Path) -> list[Path]:
    return sorted((drive_root / ds_cfg["root"]).glob("Video_Speech_Actor_*.zip"))


def _subject_id(actor: int) -> str:
    return f"{NAME}_{actor:02d}"


def subjects(ds_cfg: dict, drive_root: Path) -> list[Subject]:
    out = []
    for archive in _archives(ds_cfg, drive_root):
        actor = int(archive.stem.rsplit("_", 1)[1])
        out.append(Subject(_subject_id(actor), "male" if actor % 2 else "female"))
    return out


def iter_videos(ds_cfg: dict, drive_root: Path, work_dir: Path, want):
    for archive in _archives(ds_cfg, drive_root):
        with zipfile.ZipFile(archive) as z:
            for member in sorted(z.namelist()):
                info = parse_name(member)
                if info is None or info["modality"] != ds_cfg["modality"]:
                    continue
                record = VideoRecord(NAME, _subject_id(info["actor"]), Path(member).stem, 1, info)
                if not want(record):
                    continue
                with temp_dir(work_dir) as tmp:
                    target = tmp / Path(member).name
                    with z.open(member) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    yield record, VideoSource(target)