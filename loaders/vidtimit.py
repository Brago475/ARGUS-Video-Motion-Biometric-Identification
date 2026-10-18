"""VidTIMIT reader.

Each subject zip holds <subject>/video/<sequence>/<frame> image files. Sequences
are ten spoken sentences and three head rotations. One sequence is one video.
Each zip is copied locally first, since reading its many small frame files
over the network is slow.
"""

import shutil
import zipfile
from pathlib import Path

from loaders.base import Subject, VideoRecord, local_copy, temp_dir
from pipeline.frames import VideoSource

NAME = "vidtimit"


def _archives(ds_cfg: dict, drive_root: Path) -> list[Path]:
    return sorted((drive_root / ds_cfg["root"]).glob("*.zip"))


def _subject_id(code: str) -> str:
    return f"{NAME}_{code}"


def _group(code: str) -> str:
    return {"f": "female", "m": "male"}.get(code[:1], "")


def subjects(ds_cfg: dict, drive_root: Path) -> list[Subject]:
    return [Subject(_subject_id(a.stem), _group(a.stem)) for a in _archives(ds_cfg, drive_root)]


def _sessions(sequences: list[str], ds_cfg: dict) -> dict[str, int]:
    """Session number per sequence, following the dataset's documented rules."""
    heads = ds_cfg["head_sessions"]
    sessions = {seq: heads[seq] for seq in sequences if seq in heads}
    bounds, total = [], 0
    for size in ds_cfg["session_sizes"]:
        total += size
        bounds.append(total)
    sentences = sorted(seq for seq in sequences if seq not in heads)
    for i, seq in enumerate(sentences):
        sessions[seq] = next((n + 1 for n, b in enumerate(bounds) if i < b), len(bounds))
    return sessions


def _frames_by_sequence(z: zipfile.ZipFile) -> dict[str, list[str]]:
    sequences: dict[str, list[str]] = {}
    for name in z.namelist():
        if name.endswith("/"):
            continue
        parts = name.split("/")
        if len(parts) >= 4 and parts[-3] == "video":
            sequences.setdefault(parts[-2], []).append(name)
    return sequences


def _records(code: str, sequences: dict, ds_cfg: dict) -> list[VideoRecord]:
    sessions = _sessions(list(sequences), ds_cfg)
    return [
        VideoRecord(NAME, _subject_id(code), f"{code}_{seq}", sessions[seq],
                    {"sequence": seq, "kind": "head" if seq in ds_cfg["head_sessions"] else "sentence"})
        for seq in sorted(sequences)
    ]


def iter_videos(ds_cfg: dict, drive_root: Path, work_dir: Path, want):
    for archive in _archives(ds_cfg, drive_root):
        code = archive.stem
        with zipfile.ZipFile(archive) as z:
            sequences = _frames_by_sequence(z)
        wanted = [r for r in _records(code, sequences, ds_cfg) if want(r)]
        if not wanted:
            continue

        with local_copy(archive, work_dir) as local, zipfile.ZipFile(local) as z:
            for record in wanted:
                seq = record.meta["sequence"]
                with temp_dir(work_dir) as tmp:
                    for name in sequences[seq]:
                        with z.open(name) as src, open(tmp / Path(name).name, "wb") as dst:
                            shutil.copyfileobj(src, dst)
                    yield record, VideoSource(tmp, fps=ds_cfg["fps"])