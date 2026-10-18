"""Capture loop: watches one tracked person frame by frame and keeps clear eye crops.

Each eye crop is graded as it arrives. Crops below the minimum grade are
rejected with the reason. Accepted crops are kept per eye, best first, at
least min_gap_s apart so captures are not near-duplicates. The session is
complete once every eye has enough high-grade captures, so the rest of the
video does not need to be read.
"""

from dataclasses import dataclass

import numpy as np

from pipeline.eye_detect import EyeObservation
from pipeline.quality import QualityResult, assess

SIDES = ("right", "left")


@dataclass(eq=False)
class Capture:
    side: str
    timestamp: float
    frame_index: int
    crop: np.ndarray
    quality: QualityResult


@dataclass
class Decision:
    timestamp: float
    frame_index: int
    side: str
    accepted: bool
    grade: str
    score: float
    note: str
    measures: dict


def _rank(c: Capture) -> tuple:
    return (c.quality.score, c.quality.measures["sharpness"])


class CaptureSession:
    def __init__(self, cfg: dict):
        settings = cfg["capture"]
        self.cfg = cfg
        self.per_eye = settings["captures_per_eye"]
        self.min_grade = settings["min_grade"]
        self.min_gap = settings["min_gap_s"]
        self.captures: dict[str, list[Capture]] = {side: [] for side in SIDES}
        self.decisions: list[Decision] = []

    def observe(self, eyes: list[EyeObservation], timestamp: float, frame_index: int) -> list[Decision]:
        """Grade the eyes found in one frame and return a decision for each."""
        if not eyes:
            decision = Decision(timestamp, frame_index, "-", False, "-", 0.0, "no face found", {})
            self.decisions.append(decision)
            return [decision]

        new = []
        for eye in eyes:
            q = assess(eye, self.cfg)
            if not q.at_least(self.min_grade):
                accepted, note = False, "not clear enough: " + ", ".join(q.reasons or q.weak)
            else:
                accepted, note = self._keep(Capture(eye.side, timestamp, frame_index, eye.crop, q))
            decision = Decision(timestamp, frame_index, eye.side, accepted, q.grade, q.score, note, q.measures)
            self.decisions.append(decision)
            new.append(decision)
        return new

    def _keep(self, cap: Capture) -> tuple[bool, str]:
        kept = self.captures[cap.side]
        close = [c for c in kept if abs(c.timestamp - cap.timestamp) < self.min_gap]
        if any(_rank(c) >= _rank(cap) for c in close):
            return False, "a clearer capture was taken moments before"
        for c in close:
            kept.remove(c)

        kept.append(cap)
        kept.sort(key=_rank, reverse=True)
        del kept[self.per_eye:]
        if any(c is cap for c in kept):
            return True, "captured"
        return False, "not better than kept captures"

    @property
    def complete(self) -> bool:
        """True once every eye has enough high-grade captures."""
        return all(
            len(self.captures[side]) >= self.per_eye
            and all(c.quality.grade == "high" for c in self.captures[side])
            for side in SIDES
        )

    def summary(self) -> dict:
        return {
            side: {
                "count": len(caps),
                "grades": [c.quality.grade for c in caps],
                "times": [round(c.timestamp, 2) for c in caps],
            }
            for side, caps in self.captures.items()
        }