"""
Eye detection: finds both eyes in a frame and crops them.

Uses MediaPipe Face Mesh with iris refinement, which returns 478 face
landmarks including 5 points per iris. From those landmarks we measure:
  - iris radius in pixels (how large the iris appears in the video)
  - eye openness (how open the eyelids are; low values mean a blink)
  - eye visibility (how wide this eye looks compared with the other one;
    low values mean the head is turned and the eye is partly hidden)
and crop a square region around each eye for the next steps.
"""

from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

# Landmark indices from the MediaPipe Face Mesh model (refine_landmarks=True).
# "right" and "left" are from the subject's point of view.
EYES = {
    "right": {"corners": (33, 133), "lids": (159, 145), "iris_center": 468, "iris_ring": (469, 470, 471, 472)},
    "left":  {"corners": (362, 263), "lids": (386, 374), "iris_center": 473, "iris_ring": (474, 475, 476, 477)},
}

CROP_SCALE = 1.6      # crop width relative to eye width (corner to corner)
CROP_OUTPUT = 224     # crops are also resized to this size for the model


@dataclass
class EyeCrop:
    side: str                 # "right" or "left" (subject's point of view)
    crop: np.ndarray          # eye region at original video resolution (BGR)
    crop_resized: np.ndarray  # same region resized to CROP_OUTPUT x CROP_OUTPUT
    bbox: tuple               # (x1, y1, x2, y2) in the frame
    iris_radius_px: float     # iris radius in original video pixels
    openness: float           # eyelid gap divided by eye width
    visibility: float         # this eye's width divided by the wider eye's width


class EyeDetector:
    def __init__(self):
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,      # sampled frames are not consecutive
            max_num_faces=1,
            refine_landmarks=True,       # adds the iris landmarks
            min_detection_confidence=0.5,
        )

    def detect(self, image: np.ndarray) -> list[EyeCrop]:
        """Return a crop for each eye found in the image (empty list if no face)."""
        h, w = image.shape[:2]
        result = self.face_mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if not result.multi_face_landmarks:
            return []

        lm = result.multi_face_landmarks[0].landmark
        pts = np.array([(p.x * w, p.y * h) for p in lm])

        # Width of each eye, corner to corner. When the head turns, the far
        # eye looks narrower, so comparing the two widths shows how visible
        # each eye is.
        widths = {
            side: float(np.linalg.norm(pts[idx["corners"][1]] - pts[idx["corners"][0]]))
            for side, idx in EYES.items()
        }
        widest = max(widths.values())

        crops = []
        for side, idx in EYES.items():
            top, bottom = pts[idx["lids"][0]], pts[idx["lids"][1]]
            center = pts[idx["iris_center"]]
            ring = pts[list(idx["iris_ring"])]

            eye_width = widths[side]
            if eye_width < 2:
                continue
            iris_radius = float(np.mean(np.linalg.norm(ring - center, axis=1)))
            openness = float(np.linalg.norm(top - bottom)) / eye_width

            half = eye_width * CROP_SCALE / 2
            x1, y1 = int(max(0, center[0] - half)), int(max(0, center[1] - half))
            x2, y2 = int(min(w, center[0] + half)), int(min(h, center[1] + half))
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            crops.append(EyeCrop(
                side=side,
                crop=crop,
                crop_resized=cv2.resize(crop, (CROP_OUTPUT, CROP_OUTPUT), interpolation=cv2.INTER_CUBIC),
                bbox=(x1, y1, x2, y2),
                iris_radius_px=iris_radius,
                openness=openness,
                visibility=eye_width / widest if widest > 0 else 0.0,
            ))
        return crops

    def close(self):
        self.face_mesh.close()
