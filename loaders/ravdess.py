"""RAVDESS reader.

Filenames follow Modality-VocalChannel-Emotion-Intensity-Statement-Repetition-Actor,
for example 02-01-06-01-02-01-12.mp4. Odd actor numbers are male, even are female.
"""

import zipfile
from pathlib import Path

from loaders.base import VideoRecord, split_for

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


def list_videos(cfg: dict, drive_root: Path) -> list[VideoRecord]:
    """List every RAVDESS video of the configured modality, with its split."""
    ds = cfg["datasets"]["ravdess"]
    archive_dir = drive_root / ds["archives"]
    records = []

    for archive in sorted(archive_dir.glob("Video_Speech_Actor_*.zip")):
        with zipfile.ZipFile(archive) as z:
            for member in z.namelist():
                info = parse_name(member)
                if info is None or info["modality"] != ds["modality"]:
                    continue
                records.append(VideoRecord(
                    dataset="ravdess",
                    subject_id=f"ravdess_{info['actor']:02d}",
                    video_id=Path(member).stem,
                    archive=archive,
                    member=member,
                    split=split_for(info["actor"], ds["splits"]),
                    meta=info,
                ))
    return records