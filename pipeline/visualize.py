"""
Visualization helpers: draw what the pipeline sees on top of a frame.

Used by the ARGUS Live Testing notebook to show the eye mapping:
iris circle, iris center, eye corners, eyelid points, and the crop box.
Each eye is labeled with its grade, or marked NOT USABLE with the reason.
"""

import cv2
import mediapipe as mp
import numpy as np

from pipeline.eye_detect import EYES, CROP_SCALE

GRADE_BGR = {"high": (12, 163, 12), "medium": (25, 178, 250), "low": (59, 59, 208)}
NO_GRADE_BGR = (255, 200, 0)

# Plain-language reason for each quality factor, shown when an eye fails it
REASONS = {
    "sharpness": "too blurry",
    "iris_radius": "too far away",
    "openness": "eye closed",
    "visibility": "turned away or hidden",
}


def is_usable(grade: str) -> bool:
    """High and medium eyes can be used for identification. Low cannot."""
    return grade in ("high", "medium")


def reason_text(limiting_factor: str) -> str:
    return REASONS.get(limiting_factor, limiting_factor)


def face_landmarks(image: np.ndarray):
    """Return the 478 face landmarks in pixel coordinates, or None if no face."""
    h, w = image.shape[:2]
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                         refine_landmarks=True) as mesh:
        result = mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    if not result.multi_face_landmarks:
        return None
    lm = result.multi_face_landmarks[0].landmark
    return np.array([(p.x * w, p.y * h) for p in lm])


def _label(side: str, info: dict | None, radius_px: float) -> tuple[str, tuple]:
    """Build the text and color for one eye."""
    if info is None:
        return f"{side}  r={radius_px:.0f}px", NO_GRADE_BGR
    grade = info["grade"]
    color = GRADE_BGR.get(grade, NO_GRADE_BGR)
    if is_usable(grade):
        return f"{side}: {grade}  r={radius_px:.0f}px", color
    return f"{side}: NOT USABLE ({reason_text(info['limiting_factor'])})", color


def _draw(out: np.ndarray, pts: np.ndarray, results: dict | None,
          font_scale: float, zoom: float = 1.0):
    """
    Draw the eye map for both eyes. Marker sizes follow the eye size.
    `zoom` is how much the picture was enlarged, so the label shows the real radius.
    """
    for side, idx in EYES.items():
        c1, c2 = pts[idx["corners"][0]], pts[idx["corners"][1]]
        top, bottom = pts[idx["lids"][0]], pts[idx["lids"][1]]
        center = pts[idx["iris_center"]]
        ring = pts[list(idx["iris_ring"])]
        radius = float(np.mean(np.linalg.norm(ring - center, axis=1)))
        eye_width = float(np.linalg.norm(c2 - c1))

        line = max(1, round(eye_width / 60))
        dot = max(2, round(eye_width / 40))

        if results is not None and side not in results:
            info = {"grade": "low", "limiting_factor": "not found"}
        else:
            info = (results or {}).get(side)
        label, color = _label(side, info, radius / zoom)

        # crop box (the area cut out for the eye picture)
        half = eye_width * CROP_SCALE / 2
        p1 = (int(center[0] - half), int(center[1] - half))
        p2 = (int(center[0] + half), int(center[1] + half))
        cv2.rectangle(out, p1, p2, color, line)

        # iris edge (yellow) and iris center (red)
        cx, cy = int(center[0]), int(center[1])
        cv2.circle(out, (cx, cy), int(radius), (0, 255, 255), line, cv2.LINE_AA)
        cv2.circle(out, (cx, cy), dot, (0, 0, 255), -1, cv2.LINE_AA)

        # eye corners (blue) and eyelid points (pink)
        for p in (c1, c2):
            cv2.circle(out, (int(p[0]), int(p[1])), dot, (255, 80, 0), -1, cv2.LINE_AA)
        for p in (top, bottom):
            cv2.circle(out, (int(p[0]), int(p[1])), dot, (255, 0, 255), -1, cv2.LINE_AA)

        # an X across eyes that cannot be used
        if info is not None and not is_usable(info["grade"]):
            cv2.line(out, p1, p2, color, line, cv2.LINE_AA)
            cv2.line(out, (p1[0], p2[1]), (p2[0], p1[1]), color, line, cv2.LINE_AA)

        thick = max(1, round(font_scale * 2))
        (_, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
        ty = p1[1] - 8 if side == "right" else p2[1] + th + 8
        cv2.putText(out, label, (p1[0], max(th + 2, ty)),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thick, cv2.LINE_AA)


def no_face_banner(image: np.ndarray) -> np.ndarray:
    """Return a copy of the picture with a 'No face found' banner across the top."""
    out = image.copy()
    h, w = out.shape[:2]
    scale = max(1.0, w / 1000)
    band = int(60 * scale)
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, band), (0, 0, 0), -1)
    out = cv2.addWeighted(overlay, 0.6, out, 0.4, 0)
    cv2.putText(out, "No face found: no iris to measure", (int(15 * scale), int(42 * scale)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0 * scale, (59, 59, 208), max(2, int(2 * scale)), cv2.LINE_AA)
    return out


def draw_eye_map(image: np.ndarray, results: dict | None = None, pts=None) -> np.ndarray:
    """
    Draw the eye mapping on a copy of the full frame.

    `results` is optional, one entry per eye with its grade and the factor
    that set it, for example:
        {"right": {"grade": "medium", "limiting_factor": "sharpness"},
         "left":  {"grade": "low",    "limiting_factor": "visibility"}}
    If no face is found, the picture comes back with a 'No face found' banner.
    """
    pts = face_landmarks(image) if pts is None else pts
    if pts is None:
        return no_face_banner(image)
    out = image.copy()
    _draw(out, pts, results, font_scale=0.6 * max(1, image.shape[1] / 1000))
    return out


def eye_zoom(image: np.ndarray, results: dict | None = None, pts=None,
             out_width: int = 1200) -> np.ndarray | None:
    """
    Cut out the area around both eyes, enlarge it, and draw the eye map on it.
    Drawing after enlarging keeps the markers thin and readable.
    Returns None if no face is found.
    """
    pts = face_landmarks(image) if pts is None else pts
    if pts is None:
        return None
    h, w = image.shape[:2]
    eye_pts = pts[[33, 133, 362, 263, 159, 145, 386, 374]]
    x1, y1 = eye_pts.min(axis=0)
    x2, y2 = eye_pts.max(axis=0)
    span = x2 - x1
    x1, x2 = max(0, x1 - 0.35 * span), min(w, x2 + 0.35 * span)
    y1, y2 = max(0, y1 - 0.45 * span), min(h, y2 + 0.45 * span)

    crop = image[int(y1):int(y2), int(x1):int(x2)]
    if crop.size == 0:
        return None
    s = out_width / crop.shape[1]
    zoom = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    _draw(zoom, (pts - [x1, y1]) * s, results, font_scale=0.9, zoom=s)
    return zoom