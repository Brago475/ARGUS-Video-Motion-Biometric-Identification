"""Takes a picture of one person at one moment and checks their eye the way processing does.

Reads the frame, finds the person's box at that time, finds the eyes in the head area with Face
Mesh, grades them, runs the iris check, and saves the frame, person, face, eye and iris map
pictures to the video's manual/ folder for the Enhance card. Nothing is added to the person's eye
data.
"""

import cv2
import numpy as np

from backend.jobs import FACE_JPEG, IRIS_TILE, Engine, Job, face_crop
from pipeline.draw import tile
from pipeline.person_eyes import PersonEyes
from pipeline.quality import assess

JPEG = [cv2.IMWRITE_JPEG_QUALITY, 92]
FRAME_MAX_W = 1280
EYE_PX = 320
MAX_GAP_S = 1.0
BOX_BGR = (191, 212, 45)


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


def inside(image: np.ndarray, box) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    return image[y1:y2, x1:x2]


def take(engine: Engine, job: Job, person: int, t: float, side: str = "") -> dict:
    """Finds the person's eye at time t, checks it, and saves the Enhance pictures; returns their URLs and the checks."""
    image = read_frame(job, t)
    box = person_box(job, person, t)
    finder = PersonEyes(engine.track_cfg["capture"])
    try:
        eyes = finder.detect(person, image, box)
    finally:
        finder.close()
    if side in ("right", "left"):
        eyes = [e for e in eyes if e.side == side]
    if not eyes:
        raise LookupError(f"No {side + ' ' if side else ''}eye found for P{person:02d} in {job.code} at {t:.1f} s")

    graded = [(e, assess(e, engine.argus.cfg)) for e in eyes]
    eye, quality = max(graded, key=lambda g: g[1].score)
    usable, iris_px, reason = engine.argus.iris_check(eye, quality)
    mask = engine.segmenter.masks([eye.crop])[0]

    folder = engine.store.jobs / job.id / "manual"
    folder.mkdir(exist_ok=True)
    stem = f"{person:03d}_{int(t * 1000):07d}_{eye.side}"
    media = f"/media/{job.id}/manual/{stem}"
    urls = {}

    frame = image.copy()
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_BGR, max(2, frame.shape[1] // 400))
    if frame.shape[1] > FRAME_MAX_W:
        frame = cv2.resize(frame, (FRAME_MAX_W, round(frame.shape[0] * FRAME_MAX_W / frame.shape[1])),
                           interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(folder / f"{stem}_frame.jpg"), frame, JPEG)
    urls["frame"] = f"{media}_frame.jpg"

    body = inside(image, box)
    if body.size:
        cv2.imwrite(str(folder / f"{stem}_person.jpg"), body, JPEG)
        urls["person"] = f"{media}_person.jpg"
    if eye.face_box is not None:
        cv2.imwrite(str(folder / f"{stem}_face.jpg"), face_crop(image, eye.face_box), FACE_JPEG)
        urls["face"] = f"{media}_face.jpg"
    cv2.imwrite(str(folder / f"{stem}_eye.png"), cv2.resize(eye.crop, (EYE_PX, EYE_PX), interpolation=cv2.INTER_CUBIC))
    urls["eye"] = f"{media}_eye.png"
    tile(eye.crop, IRIS_TILE, mask).save(folder / f"{stem}_iris.png")
    urls["iris"] = f"{media}_iris.png"

    iris_px = round(float(iris_px), 1)
    return {"side": eye.side, "t": round(t, 2), "images": urls, "iris_px": iris_px,
            "sharpness": round(float(quality.measures.get("sharpness", 0.0)), 1), "grade": quality.grade,
            "iris_found": bool(np.any(mask)), "usable": bool(usable), "reason": reason,
            "big_enough": iris_px >= engine.decide_px, "needed_px": engine.decide_px,
            "problems": quality.reasons}