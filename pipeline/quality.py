"""
Quality grading: scores each eye crop and grades it high, medium, or low.

Four factors, following the quality factors identified by NIST IQCE
(Tabassi et al., NISTIR 7820):
  - sharpness:  variance of the Laplacian on the original-resolution crop
                (low values mean blur)
  - iris size:  iris radius in pixels (NIST recommends at least 60 px)
  - openness:   eyelid gap relative to eye width (low values mean a blink)
  - visibility: eye width relative to the other eye (low values mean the
                head is turned; NIST lists gaze angle as a quality factor)

The final grade is the weakest of the four, because one bad factor is
enough to make a frame unusable. All thresholds are starting values and
will be tuned on the datasets.
"""

from dataclasses import dataclass

import cv2
import numpy as np

# Thresholds: (high, medium). Values below medium are graded low.
THRESHOLDS = {
    "sharpness": (150.0, 90.0),
    "iris_radius": (80.0, 60.0),   # NIST-based, for NIR iris cameras
    "openness": (0.22, 0.15),
    "visibility": (0.85, 0.70),
}

# Relaxed iris size for phone or webcam test videos, where the iris is
# much smaller than on a dedicated iris camera. Used only for demos.
RELAXED_IRIS_RADIUS = (25.0, 15.0)

GRADE_ORDER = {"low": 0, "medium": 1, "high": 2}


@dataclass
class QualityResult:
    sharpness: float
    iris_radius_px: float
    openness: float
    visibility: float
    score: float          # 0 to 1, used to rank frames
    grade: str            # "high", "medium", or "low"
    limiting_factor: str  # which factor set the grade


def sharpness(image: np.ndarray) -> float:
    """Variance of the Laplacian on a grayscale image. Higher means sharper."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _grade(value: float, high: float, medium: float) -> str:
    if value >= high:
        return "high"
    if value >= medium:
        return "medium"
    return "low"


def assess(crop: np.ndarray, iris_radius_px: float, openness: float,
           visibility: float, relaxed_size: bool = False) -> QualityResult:
    """
    Grade one eye crop. Use the crop at original video resolution, not the
    resized one, since upscaling a small crop would make it look blurrier.
    """
    sharp = sharpness(crop)
    size_thresholds = RELAXED_IRIS_RADIUS if relaxed_size else THRESHOLDS["iris_radius"]

    grades = {
        "sharpness": _grade(sharp, *THRESHOLDS["sharpness"]),
        "iris_radius": _grade(iris_radius_px, *size_thresholds),
        "openness": _grade(openness, *THRESHOLDS["openness"]),
        "visibility": _grade(visibility, *THRESHOLDS["visibility"]),
    }
    limiting = min(grades, key=lambda k: GRADE_ORDER[grades[k]])

    score = float(np.mean([
        min(1.0, sharp / (2 * THRESHOLDS["sharpness"][0])),
        min(1.0, iris_radius_px / size_thresholds[0]),
        min(1.0, openness / THRESHOLDS["openness"][0]),
        min(1.0, visibility / THRESHOLDS["visibility"][0]),
    ]))

    return QualityResult(
        sharpness=sharp,
        iris_radius_px=iris_radius_px,
        openness=openness,
        visibility=visibility,
        score=score,
        grade=grades[limiting],
        limiting_factor=limiting,
    )
