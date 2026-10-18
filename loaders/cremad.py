"""CREMA-D reader.

Videos are .flv files inside one uncompressed tar, named
ActorID_Sentence_Emotion_Level, for example 1001_DFA_ANG_XX.flv. The tar is read
as a stream, so the archive is passed through once from start to end.
"""

import csv
import re
import shutil
import tarfile
from pathlib import Path

from loaders.base import Subject, VideoRecord, temp_dir
from pipeline.frames import VideoSource

NAME = "cremad"
PATTERN = re.compile(r"^(\d{4})_([A-Z]{3})_([A-Z]{3})_([A-Z]{2})\.flv$")
EMOTIONS = {"ANG": "angry", "DIS": "disgust", "FEA": "fearful",
            "HAP": "happy", "NEU": "neutral", "SAD": "sad"}
LEVELS = {"LO": "low", "MD": "medium", "HI": "high", "XX": "unspecified"}


def _subject_id(actor: str) -> str:
    return f"{NAME}_{actor}"


def subjects(ds_cfg: dict, drive_root: Path) -> list[Subject]:
    path = drive_root / ds_cfg["root"] / ds_cfg["demographics"]
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return [Subject(_subject_id(r["ActorID"].strip()), r.get("Sex", "").strip().lower()) for r in rows]


def iter_videos(ds_cfg: dict, drive_root: Path, work_dir: Path, want):
    archive = drive_root / ds_cfg["root"] / ds_cfg["archive"]
    with tarfile.open(archive, mode="r|") as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = Path(member.name).name
            match = PATTERN.match(name)
            if not match:
                continue
            actor, sentence, emotion, level = match.groups()
            record = VideoRecord(NAME, _subject_id(actor), Path(name).stem, 1, {
                "sentence": sentence,
                "emotion": EMOTIONS.get(emotion, emotion),
                "level": LEVELS.get(level, level),
            })
            if not want(record):
                continue
            src = tar.extractfile(member)
            if src is None:
                continue
            with temp_dir(work_dir) as tmp:
                target = tmp / name
                with open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                yield record, VideoSource(target)