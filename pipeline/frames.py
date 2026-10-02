"""
Frame capture: turns a video into a list of still frames.

Frames are sampled at a fixed rate (for example 5 per second) instead of
using every frame, which keeps processing fast while still capturing the
subject at successive points in the motion.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Frame:
    index: int          # frame number in the original video
    timestamp: float    # seconds from the start of the video
    image: np.ndarray   # BGR image


def video_info(video_path: str) -> dict:
    """Return basic information about a video file."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS) or 30.0,
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    info["duration"] = info["frame_count"] / info["fps"] if info["fps"] else 0.0
    cap.release()
    return info


def extract_frames(video_path: str, sample_fps: float = 5.0) -> list[Frame]:
    """
    Read a video and keep `sample_fps` frames per second.

    Example: a 30 FPS video with sample_fps=5 keeps every 6th frame.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(video_fps / sample_fps))

    frames = []
    index = 0
    while True:
        if index % step == 0:
            ok, image = cap.read()
            if not ok:
                break
            frames.append(Frame(index=index, timestamp=index / video_fps, image=image))
        else:
            # grab() skips a frame without fully decoding it, which is much
            # faster for high-resolution video
            if not cap.grab():
                break
        index += 1

    cap.release()
    return frames
