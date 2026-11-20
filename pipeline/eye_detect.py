"""Finds both eyes with MediaPipe Face Mesh, measures them, and crops them.

"right" and "left" are from the subject's point of view.
"""

import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

# Face Mesh landmark indices (refine_landmarks=True adds the iris points)
EYES = {
    "right": {"corners": (33, 133), "lids": (159, 145), "iris_center": 468, "iris_ring": (469, 470, 471, 472)},
    "left": {"corners": (362, 263), "lids": (386, 374), "iris_center": 473, "iris_ring": (474, 475, 476, 477)},
}

CROP_SCALE = 1.6  # crop side relative to eye width (corner to corner)


@contextmanager
def _quiet_native_logs():
    """Silence MediaPipe's native startup messages, which bypass Python logging."""
    sys.stderr.flush()
    fd = sys.stderr.fileno()
    saved = os.dup(fd)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, fd)
        yield
    finally:
        os.dup2(saved, fd)
        os.close(devnull)
        os.close(saved)


@dataclass(eq=False)
class EyeObservation:
    side: str
    crop: np.ndarray                 # square region at source resolution (BGR)
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2 in the frame
    iris_diameter_px: float
    eye_width_px: float
    openness: float                  # eyelid gap divided by eye width
    visibility: float                # this eye's width divided by the wider eye's width
    gaze_offset: float               # 0 when the iris is centered between the corners, 1 at a corner
    clipped: bool                    # crop was cut off by the frame edge
    face_box: tuple[int, int, int, int] | None = None  # face found by Face Mesh, x1, y1, x2, y2
    iris_center: tuple[float, float] | None = None      # iris center, x, y


class EyeDetector:
    """Use one instance per video so tracking carries between its frames."""

    def __init__(self, tracking: bool = True, min_confidence: float = 0.5):
        with _quiet_native_logs():
            self._mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=not tracking,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=min_confidence,
                min_tracking_confidence=min_confidence,
            )
        self._started = False
        self.last_face_box: tuple[int, int, int, int] | None = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _process(self, rgb: np.ndarray):
        if self._started:
            return self._mesh.process(rgb)
        with _quiet_native_logs():
            result = self._mesh.process(rgb)
        self._started = True
        return result

    def detect(self, image: np.ndarray) -> list[EyeObservation]:
        """Return one observation per visible eye, or an empty list if no face is found."""
        h, w = image.shape[:2]
        result = self._process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if not result.multi_face_landmarks:
            self.last_face_box = None
            return []

        lm = result.multi_face_landmarks[0].landmark
        pts = np.array([(p.x * w, p.y * h) for p in lm])
        self.last_face_box = (int(max(0, pts[:, 0].min())), int(max(0, pts[:, 1].min())),
                              int(min(w, pts[:, 0].max())), int(min(h, pts[:, 1].max())))

        widths = {
            side: float(np.linalg.norm(pts[idx["corners"][1]] - pts[idx["corners"][0]]))
            for side, idx in EYES.items()
        }
        widest = max(widths.values())

        observations = []
        for side, idx in EYES.items():
            eye_width = widths[side]
            if eye_width < 2:
                continue

            corner_a, corner_b = pts[idx["corners"][0]], pts[idx["corners"][1]]
            center = pts[idx["iris_center"]]
            ring = pts[list(idx["iris_ring"])]

            iris_diameter = 2 * float(np.mean(np.linalg.norm(ring - center, axis=1)))
            lid_gap = float(np.linalg.norm(pts[idx["lids"][0]] - pts[idx["lids"][1]]))

            axis = corner_b - corner_a
            position = float(np.dot(center - corner_a, axis) / np.dot(axis, axis))
            gaze_offset = min(1.0, abs(position - 0.5) * 2)

            half = eye_width * CROP_SCALE / 2
            raw = (center[0] - half, center[1] - half, center[0] + half, center[1] + half)
            x1, y1 = max(0, int(round(raw[0]))), max(0, int(round(raw[1])))
            x2, y2 = min(w, int(round(raw[2]))), min(h, int(round(raw[3])))
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            observations.append(EyeObservation(
                side=side,
                crop=crop.copy(),
                bbox=(x1, y1, x2, y2),
                iris_diameter_px=iris_diameter,
                eye_width_px=eye_width,
                openness=lid_gap / eye_width,
                visibility=eye_width / widest if widest > 0 else 0.0,
                gaze_offset=gaze_offset,
                clipped=raw[0] < 0 or raw[1] < 0 or raw[2] > w or raw[3] > h,
                face_box=self.last_face_box,
                iris_center=(float(center[0]), float(center[1])),
            ))
        return observations

    def close(self):
        self._mesh.close()