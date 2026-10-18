"""Grades eye crops and explains why a crop is not clear enough.

The grade is the weakest of the five factors, since one bad factor is enough
to make a crop unusable. Thresholds come from configs/pipeline.yaml.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from pipeline.eye_detect import EyeObservation

GRADES = ["low", "medium", "high"]
LOWER_IS_BETTER = {"gaze_offset"}
REASONS = {
    "iris_diameter_px": "iris too small",
    "openness": "eye closed or blinking",
    "visibility": "head turned",
    "sharpness": "blurry",
    "gaze_offset": "looking away",
}


@dataclass
class QualityResult:
    grade: str                                        # "high", "medium", or "low"
    score: float                                      # 0 to 1, used to rank crops
    measures: dict
    factors: dict                                     # grade of each factor
    clipped: bool = False                             # crop cut off by the frame edge
    reasons: list[str] = field(default_factory=list)  # factors graded low
    weak: list[str] = field(default_factory=list)     # factors graded medium

    def at_least(self, grade: str) -> bool:
        return GRADES.index(self.grade) >= GRADES.index(grade)


def sharpness(image: np.ndarray, size: int | None = None) -> float:
    """Variance of the Laplacian. With size set, the crop is resized first so values compare across datasets."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if size:
        interp = cv2.INTER_AREA if gray.shape[1] > size else cv2.INTER_CUBIC
        gray = cv2.resize(gray, (size, size), interpolation=interp)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _grade(name: str, value: float, t: dict) -> str:
    if name in LOWER_IS_BETTER:
        if value <= t["high"]:
            return "high"
        return "medium" if value <= t["medium"] else "low"
    if value >= t["high"]:
        return "high"
    return "medium" if value >= t["medium"] else "low"


def _goodness(value: float, t: dict) -> float:
    """0 at the medium threshold, 1 at the high threshold. Works in both directions."""
    return float(np.clip((value - t["medium"]) / (t["high"] - t["medium"]), 0.0, 1.0))


def assess(obs: EyeObservation, cfg: dict) -> QualityResult:
    q = cfg["quality"]
    measures = {
        "iris_diameter_px": obs.iris_diameter_px,
        "openness": obs.openness,
        "visibility": obs.visibility,
        "sharpness": sharpness(obs.crop, q["sharpness_size_px"]),
        "gaze_offset": obs.gaze_offset,
    }
    factors = {name: _grade(name, value, q[name]) for name, value in measures.items()}
    grade = min(factors.values(), key=GRADES.index)
    reasons = [REASONS[n] for n, g in factors.items() if g == "low"]
    weak = [REASONS[n] for n, g in factors.items() if g == "medium"]

    if obs.clipped:
        grade = "low"
        reasons.append("cut off by frame edge")

    score = float(np.mean([_goodness(v, q[n]) for n, v in measures.items()]))
    return QualityResult(grade=grade, score=score, measures=measures, factors=factors,
                         clipped=obs.clipped, reasons=reasons, weak=weak)