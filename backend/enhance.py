"""Takes a picture of one person at one moment, or of a box drawn on the frame, and checks the eye
the way processing does.

take: reads the frame, finds the person's box at that time, finds the eyes in the head area with Face
Mesh, grades them, runs the iris check, and saves the frame, person, face, eye and iris map pictures
to the video's manual/ folder. When no eye is found, the head area is saved enlarged instead and
marked as not readable.

zoom_box: crops a box drawn on the frame at full resolution and saves it enlarged, with the same eye
check added when an eye is found inside it. The tracked person the box covers most is returned, so
the app can select them. Nothing is added to any person's eye data.
"""

import cv2
import numpy as np

from backend.jobs import FACE_JPEG, IRIS_TILE, Engine, Job, face_crop
from pipeline.draw import tile
from pipeline.person_eyes import PersonEyes, head_region
from pipeline.quality import assess

JPEG = [cv2.IMWRITE_JPEG_QUALITY, 92]
FRAME_MAX_W = 1280
EYE_PX = 320
ZOOM_PX = 640
MIN_BOX_PX = 8
MAX_GAP_S = 1.0
BOX_BGR = (191, 212, 45)
MANUAL_TRACK = -1


def read_frame(job: Job, t: float) -> np.ndarray:
    cap = cv2.VideoCapture(str(job.video))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, image = cap.read()
    cap.release()
    if not ok:
        raise LookupError(f"Can't read {job.code} at {t:.1f} s")
    return image


def person_box(job: Job, person: int, t: float) -> tuple[float, float, float, float]:
    """The person's tracked box in the processed frame closest to time t."""
    seen = [(abs(e["t"] - t), b["box"]) for e in job.events if e.get("type") == "frame"
            for b in e.get("people", []) if b["id"] == person]
    if not seen:
        raise LookupError(f"P{person:02d} was never tracked in {job.code}")
    gap, box = min(seen, key=lambda s: s[0])
    if gap > MAX_GAP_S:
        raise LookupError(f"P{person:02d} is not in view in {job.code} at {t:.1f} s")
    return tuple(float(v) for v in box)


def person_at(job: Job, t: float, area) -> int:
    """The tracked person whose box covers most of the area at time t; 0 when no one does."""
    frames = [e for e in job.events if e.get("type") == "frame"]
    if not frames:
        return 0
    near = min(frames, key=lambda e: abs(e["t"] - t))
    if abs(near["t"] - t) > MAX_GAP_S:
        return 0
    x1, y1, x2, y2 = area
    best, most = 0, 0.0
    for b in near.get("people", []):
        bx1, by1, bx2, by2 = b["box"]
        w, h = min(x2, bx2) - max(x1, bx1), min(y2, by2) - max(y1, by1)
        if w > 0 and h > 0 and w * h > most:
            best, most = int(b["id"]), w * h
    return best


def inside(image: np.ndarray, box) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    return image[y1:y2, x1:x2]


def enlarge(crop: np.ndarray, size: int = ZOOM_PX) -> np.ndarray:
    """Scales a crop so its longer side is size pixels."""
    h, w = crop.shape[:2]
    scale = size / max(h, w)
    method = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    return cv2.resize(crop, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=method)


def find_eyes(engine: Engine, track: int, image: np.ndarray, box, side: str) -> list:
    finder = PersonEyes(engine.track_cfg["capture"])
    try:
        eyes = finder.detect(track, image, box)
    finally:
        finder.close()
    if side in ("right", "left"):
        eyes = [e for e in eyes if e.side == side]
    return eyes


def manual_folder(engine: Engine, job: Job):
    folder = engine.store.jobs / job.id / "manual"
    folder.mkdir(exist_ok=True)
    return folder


def save_frame(image: np.ndarray, box, path) -> None:
    frame = image.copy()
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_BGR, max(2, frame.shape[1] // 400))
    if frame.shape[1] > FRAME_MAX_W:
        frame = cv2.resize(frame, (FRAME_MAX_W, round(frame.shape[0] * FRAME_MAX_W / frame.shape[1])),
                           interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), frame, JPEG)


def check_eye(engine: Engine, image: np.ndarray, eyes: list, folder, stem: str, media: str, urls: dict) -> dict:
    """Grades the eyes, keeps the best one, runs the iris check, and saves its face, eye and iris map pictures."""
    graded = [(e, assess(e, engine.argus.cfg)) for e in eyes]
    eye, quality = max(graded, key=lambda g: g[1].score)
    usable, iris_px, reason = engine.argus.iris_check(eye, quality)
    mask, source = engine.argus.iris_check.mask_for(eye)
    if eye.face_box is not None:
        cv2.imwrite(str(folder / f"{stem}_face.jpg"), face_crop(image, eye.face_box), FACE_JPEG)
        urls["face"] = f"{media}_face.jpg"
    cv2.imwrite(str(folder / f"{stem}_eye.png"), cv2.resize(eye.crop, (EYE_PX, EYE_PX), interpolation=cv2.INTER_CUBIC))
    urls["eye"] = f"{media}_eye.png"
    tile(eye.crop, IRIS_TILE, mask).save(folder / f"{stem}_iris.png")
    urls["iris"] = f"{media}_iris.png"
    iris_px = round(float(iris_px), 1)
    found = bool(np.any(mask))
    return {"side": eye.side, "iris_px": iris_px, "sharpness": round(float(quality.measures.get("sharpness", 0.0)), 1),
            "grade": quality.grade, "iris_found": found, "iris_source": source if found else None,
            "usable": bool(usable), "reason": reason, "big_enough": iris_px >= engine.decide_px,
            "needed_px": engine.decide_px, "problems": quality.reasons, "eye_found": True}


def no_eye(engine: Engine, reason: str) -> dict:
    return {"side": "none", "iris_px": 0.0, "sharpness": None, "grade": "none", "iris_found": False,
            "iris_source": None, "usable": False, "reason": reason, "big_enough": False,
            "needed_px": engine.decide_px, "problems": [], "eye_found": False}


def take(engine: Engine, job: Job, person: int, t: float, side: str = "") -> dict:
    """Finds the person's eye at time t, checks it, and saves the Enhance pictures; returns their URLs and the checks."""
    image = read_frame(job, t)
    box = person_box(job, person, t)
    eyes = find_eyes(engine, person, image, box, side)

    folder = manual_folder(engine, job)
    stem = f"{person:03d}_{int(t * 1000):07d}_{side or 'best'}"
    media = f"/media/{job.id}/manual/{stem}"
    urls = {}

    save_frame(image, box, folder / f"{stem}_frame.jpg")
    urls["frame"] = f"{media}_frame.jpg"
    body = inside(image, box)
    if body.size:
        cv2.imwrite(str(folder / f"{stem}_person.jpg"), body, JPEG)
        urls["person"] = f"{media}_person.jpg"

    if eyes:
        facts = check_eye(engine, image, eyes, folder, stem, media, urls)
    else:
        region = head_region(box, image.shape, engine.track_cfg["capture"])
        head = inside(image, region) if region else body
        if head.size:
            cv2.imwrite(str(folder / f"{stem}_face.jpg"), enlarge(head), JPEG)
            urls["face"] = f"{media}_face.jpg"
        facts = no_eye(engine, f"no {side + ' ' if side else ''}eye found; showing the head area enlarged")
    return {"t": round(t, 2), "images": urls, **facts}


def zoom_box(engine: Engine, job: Job, t: float, box, side: str = "") -> dict:
    """Crops a box drawn on the frame at full resolution, saves it enlarged, and checks any eye found inside it."""
    image = read_frame(job, t)
    h, w = image.shape[:2]
    x1, x2 = sorted((float(box[0]), float(box[2])))
    y1, y2 = sorted((float(box[1]), float(box[3])))
    x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)
    if x2 - x1 < MIN_BOX_PX or y2 - y1 < MIN_BOX_PX:
        raise ValueError(f"Draw a box at least {MIN_BOX_PX} px wide and tall inside the frame")
    area = (x1, y1, x2, y2)
    eyes = find_eyes(engine, MANUAL_TRACK, image, area, side)

    folder = manual_folder(engine, job)
    stem = f"box_{int(t * 1000):07d}_{int(x1)}_{int(y1)}_{int(x2 - x1)}x{int(y2 - y1)}"
    media = f"/media/{job.id}/manual/{stem}"
    urls = {}

    save_frame(image, area, folder / f"{stem}_frame.jpg")
    urls["frame"] = f"{media}_frame.jpg"
    cv2.imwrite(str(folder / f"{stem}_zoom.png"), enlarge(inside(image, area)))
    urls["zoom"] = f"{media}_zoom.png"

    if eyes:
        facts = check_eye(engine, image, eyes, folder, stem, media, urls)
    else:
        facts = no_eye(engine, "no eye found in the box; draw it around the whole face for the eye check")
    return {"t": round(t, 2), "box": [round(v, 1) for v in area], "person": person_at(job, t, area),
            "images": urls, **facts}