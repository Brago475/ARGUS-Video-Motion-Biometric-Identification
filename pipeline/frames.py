"""Reads frames at a fixed sample rate from a video file, a folder of frame images, or a camera."""

import time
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


def _frame_number(path: Path, position: int) -> int:
    """Frame number from a numeric file name; position in the folder otherwise."""
    return int(path.stem) if path.stem.isdigit() else position


def video_info(source) -> dict:
    src = _as_source(source)
    if src.path.is_dir():
        if not src.fps:
            raise ValueError(f"fps is required for a folder of frames: {src.path}")
        files = _frame_files(src.path)
        first = cv2.imread(str(files[0])) if files else None
        if first is None:
            raise FileNotFoundError(f"No readable frames in {src.path}")
        numbers = [int(p.stem) for p in files if p.stem.isdigit()]
        span = max(numbers) + 1 if numbers else len(files)
        return {"fps": float(src.fps), "frame_count": len(files),
                "width": first.shape[1], "height": first.shape[0], "duration": span / src.fps}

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
    """Yield about sample_fps frames per second from a file or folder."""
    src = _as_source(source)
    if src.path.is_dir():
        yield from _sample_folder(src, sample_fps)
    else:
        yield from _sample_video(src, sample_fps)


def camera_frames(index: int, sample_fps: float, max_seconds: float | None = None) -> Iterator[Frame]:
    """Yield about sample_fps frames per second from a live camera, timed by the wall clock."""
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {index}")
    start, next_time, i = time.monotonic(), 0.0, 0
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            t = time.monotonic() - start
            if max_seconds and t > max_seconds:
                break
            if t >= next_time:
                yield Frame(index=i, timestamp=t, image=image)
                next_time = t + 1.0 / sample_fps
            i += 1
    finally:
        cap.release()


def _sample_folder(src: VideoSource, sample_fps: float) -> Iterator[Frame]:
    """Sample by frame number, so recordings with removed frames keep their real timing."""
    if not src.fps:
        raise ValueError(f"fps is required for a folder of frames: {src.path}")
    step = max(1, round(src.fps / sample_fps))
    next_number = None
    for position, path in enumerate(_frame_files(src.path)):
        number = _frame_number(path, position)
        if next_number is not None and number < next_number:
            continue
        image = cv2.imread(str(path))
        if image is None:
            continue
        next_number = number + step
        yield Frame(index=number, timestamp=number / src.fps, image=image)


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