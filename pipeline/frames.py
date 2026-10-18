"""Samples still frames from a video at a fixed rate."""

from dataclasses import dataclass
from typing import Iterator

import cv2
import numpy as np


@dataclass
class Frame:
    index: int          # frame number in the source video
    timestamp: float    # seconds from the start
    image: np.ndarray   # BGR image


def video_info(path) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    info = {
        "fps": fps,
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    info["duration"] = info["frame_count"] / fps
    cap.release()
    return info


def sample_frames(path, sample_fps: float = 5.0) -> Iterator[Frame]:
    """Yield about sample_fps frames per second. Skipped frames are grabbed without decoding."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(video_fps / sample_fps))
    index = 0
    try:
        while True:
            if index % step == 0:
                ok, image = cap.read()
                if not ok:
                    break
                yield Frame(index=index, timestamp=index / video_fps, image=image)
            elif not cap.grab():
                break
            index += 1
    finally:
        cap.release()