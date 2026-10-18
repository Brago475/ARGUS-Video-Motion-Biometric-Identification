"""Reads frames at a fixed sample rate from a video file or a folder of frame images."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass
class Frame:
    index: int          # frame number in the source
    timestamp: float    # seconds from the start
    image: np.ndarray   # BGR image


@dataclass
class VideoSource:
    path: Path                  # video file, or folder of frame images
    fps: float | None = None    # required for a folder; overrides the file's rate if set


def _as_source(source) -> VideoSource:
    return source if isinstance(source, VideoSource) else VideoSource(Path(source))


def _frame_files(folder: Path) -> list[Path]:
    """Frame images sorted by number when names are numeric, else by name."""
    def key(p: Path):
        return (0, int(p.stem), "") if p.stem.isdigit() else (1, 0, p.name)
    return sorted((p for p in folder.iterdir() if p.is_file()), key=key)


def video_info(source) -> dict:
    src = _as_source(source)
    if src.path.is_dir():
        if not src.fps:
            raise ValueError(f"fps is required for a folder of frames: {src.path}")
        files = _frame_files(src.path)
        first = cv2.imread(str(files[0])) if files else None
        if first is None:
            raise FileNotFoundError(f"No readable frames in {src.path}")
        info = {"fps": float(src.fps), "frame_count": len(files),
                "width": first.shape[1], "height": first.shape[0]}
    else:
        cap = cv2.VideoCapture(str(src.path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video: {src.path}")
        info = {
            "fps": float(src.fps or cap.get(cv2.CAP_PROP_FPS) or 30.0),
            "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
        cap.release()
    info["duration"] = info["frame_count"] / info["fps"] if info["fps"] else 0.0
    return info


def sample_frames(source, sample_fps: float) -> Iterator[Frame]:
    """Yield about sample_fps frames per second."""
    src = _as_source(source)
    if src.path.is_dir():
        yield from _sample_folder(src, sample_fps)
    else:
        yield from _sample_video(src, sample_fps)


def _sample_folder(src: VideoSource, sample_fps: float) -> Iterator[Frame]:
    if not src.fps:
        raise ValueError(f"fps is required for a folder of frames: {src.path}")
    step = max(1, round(src.fps / sample_fps))
    files = _frame_files(src.path)
    for index in range(0, len(files), step):
        image = cv2.imread(str(files[index]))
        if image is not None:
            yield Frame(index=index, timestamp=index / src.fps, image=image)


def _sample_video(src: VideoSource, sample_fps: float) -> Iterator[Frame]:
    cap = cv2.VideoCapture(str(src.path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {src.path}")
    fps = src.fps or cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(fps / sample_fps))
    index = 0
    try:
        while True:
            if index % step == 0:
                ok, image = cap.read()
                if not ok:
                    break
                yield Frame(index=index, timestamp=index / fps, image=image)
            elif not cap.grab():
                break
            index += 1
    finally:
        cap.release()