"""Prepares videos for embedding in the report."""

from pathlib import Path

import cv2
import imageio.v2 as imageio


def compact_video(src: Path, dst: Path, max_width: int) -> Path:
    """Re-encode src at no more than max_width pixels wide, keeping its frame rate."""
    reader = imageio.get_reader(src)
    fps = reader.get_meta_data().get("fps", 10)
    with imageio.get_writer(dst, fps=fps, codec="libx264", quality=6,
                            macro_block_size=1, pixelformat="yuv420p") as writer:
        for frame in reader:
            h, w = frame.shape[:2]
            if w > max_width:
                new_h = int(round(h * max_width / w))
                frame = cv2.resize(frame, (max_width, new_h - new_h % 2), interpolation=cv2.INTER_AREA)
            writer.append_data(frame)
    reader.close()
    return dst