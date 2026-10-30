"""Keeps one ID per person across frames (ByteTrack-style two-pass matching on box overlap)."""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match(tracks_boxes, det_boxes, min_iou):
    """Optimal one-to-one matching; returns pairs and unmatched indices on both sides."""
    iou = iou_matrix(tracks_boxes, det_boxes)
    pairs = []
    if iou.size:
        rows, cols = linear_sum_assignment(-iou)
        pairs = [(r, c) for r, c in zip(rows, cols) if iou[r, c] >= min_iou]
    used_t = {r for r, _ in pairs}
    used_d = {c for _, c in pairs}
    return (pairs, [i for i in range(len(tracks_boxes)) if i not in used_t],
            [j for j in range(len(det_boxes)) if j not in used_d])


@dataclass(eq=False)
class Track:
    track_id: int
    box: np.ndarray
    score: float
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4, np.float32))
    hits: int = 1
    misses: int = 0

    def predicted(self) -> np.ndarray:
        return self.box + self.velocity

    def update(self, box: np.ndarray, score: float):
        self.velocity = 0.5 * self.velocity + 0.5 * (box - self.box)
        self.box, self.score = box, score
        self.hits += 1
        self.misses = 0


class PersonTracker:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.tracks: list[Track] = []
        self.next_id = 1

    def reset(self):
        """Ends all tracks; new tracks continue the ID count so no ID is reused."""
        self.tracks = []

    def update(self, detections: np.ndarray) -> list[Track]:
        """Feed one frame of detections; returns confirmed tracks seen in this frame."""
        c = self.cfg
        high = detections[detections[:, 4] >= c["high_score"]]
        low = detections[(detections[:, 4] >= c["low_score"]) & (detections[:, 4] < c["high_score"])]
        predicted = np.array([t.predicted() for t in self.tracks]).reshape(-1, 4)

        pairs, open_tracks, open_high = match(predicted, high[:, :4], c["match_iou"])
        for ti, di in pairs:
            self.tracks[ti].update(high[di, :4], float(high[di, 4]))

        pairs_low, still_open, _ = match(predicted[open_tracks], low[:, :4], c["low_match_iou"])
        for k, di in pairs_low:
            self.tracks[open_tracks[k]].update(low[di, :4], float(low[di, 4]))
        for k in still_open:
            t = self.tracks[open_tracks[k]]
            t.box = t.predicted()
            t.misses += 1

        for di in open_high:
            self.tracks.append(Track(self.next_id, high[di, :4], float(high[di, 4])))
            self.next_id += 1
        self.tracks = [t for t in self.tracks if t.misses <= c["max_misses"]]
        return [t for t in self.tracks if t.misses == 0 and t.hits >= c["min_hits"]]