"""Finds eyes inside tracked person boxes.

Crops the head area from the top of each box, enlarges small heads mildly so Face Mesh
can find them, and reports eye measures, eye boxes, the iris center, and the face box in
source-frame pixels. One Face Mesh tracker is kept per person track.
"""

import cv2

from pipeline.eye_detect import EyeDetector, EyeObservation


def head_region(box, frame_shape, cfg: dict) -> tuple[int, int, int, int] | None:
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if w < 2 or h < 2:
        return None
    pad = cfg["pad"] * w
    top = min(h, cfg["head_height_ratio"] * w)
    fh, fw = frame_shape[:2]
    rx1, ry1 = max(0, int(x1 - pad)), max(0, int(y1 - pad))
    rx2, ry2 = min(fw, int(x2 + pad)), min(fh, int(y1 + top + pad))
    return (rx1, ry1, rx2, ry2) if rx2 > rx1 and ry2 > ry1 else None


def to_frame(box, x0: int, y0: int, scale: float) -> tuple[int, int, int, int]:
    bx1, by1, bx2, by2 = box
    return (int(x0 + bx1 / scale), int(y0 + by1 / scale), int(x0 + bx2 / scale), int(y0 + by2 / scale))


class PersonEyes:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.detectors: dict[int, EyeDetector] = {}

    def detect(self, track_id: int, image, box) -> list[EyeObservation]:
        region = head_region(box, image.shape, self.cfg)
        if region is None:
            return []
        x1, y1, x2, y2 = region
        head = image[y1:y2, x1:x2]
        scale = min(self.cfg["max_scale"], max(1.0, self.cfg["min_head_px"] / head.shape[1]))
        if scale > 1:
            head = cv2.resize(head, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        if track_id not in self.detectors:
            self.detectors[track_id] = EyeDetector()
        eyes = self.detectors[track_id].detect(head)
        for eye in eyes:
            eye.iris_diameter_px /= scale
            eye.eye_width_px /= scale
            eye.bbox = to_frame(eye.bbox, x1, y1, scale)
            if eye.face_box is not None:
                eye.face_box = to_frame(eye.face_box, x1, y1, scale)
            if eye.iris_center is not None:
                cx, cy = eye.iris_center
                eye.iris_center = (x1 + cx / scale, y1 + cy / scale)
        return eyes

    def close(self):
        for detector in self.detectors.values():
            detector.close()
        self.detectors = {}