"""Runs ARGUS on uploaded videos one at a time and records every step as events for the app.

Events, in order: start (video length, size, frame rate); frame (people boxes, each frame); eye
(right or left, kept or rejected, with the reason, the eye and head boxes, and the iris center and
size; kept pictures have an image); done, failed or cancelled. Events are saved with the job so a
finished upload can be replayed.

When processing ends, Auto ID matches everyone found and saves anyone new under an ID like
ARG-7K2M-4QX9TB. Each person's eye templates and per-picture embeddings are saved with the job;
matching, saving, searching every upload and comparing also run on request. A waiting upload can
be cancelled; a running one stops at the next frame and keeps what it found so far. Every video has
a short ID (V001), a display name and a location, kept in meta.json. Each person with a kept
eye also gets a face picture, faces/<person>.jpg, taken at the frame of their best eye picture.

A same or different call is made when both irises are at least decide_iris_px wide in the video, or
when the score reaches sure_score even with smaller irises. Otherwise the score is reported but no
verdict is given, and Auto ID saves a new person.

With iris_landmark_fallback in app.yaml, the iris check uses the Face Mesh iris when At-UNet finds
none. Only the app's copy of the tracking settings changes; research runs keep At-UNet only.
"""

import queue
import secrets
import threading
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

from backend.store import DemoStore
from models.encoder import Encoder
from models.segmenter import IrisSegmenter
from pipeline import __version__
from pipeline.argus import ArgusRun
from pipeline.capture import SIDES
from pipeline.config import load_config, pipeline_config, resolve_path
from pipeline.draw import tile
from pipeline.frames import sample_frames
from pipeline.gallery import Gallery
from pipeline.iris_check import AT_UNET, FACE_MESH

IRIS_TILE = 160
FACE_PX = 256
FACE_PAD = 0.25
FACE_JPEG = [cv2.IMWRITE_JPEG_QUALITY, 90]
DECIDE_IRIS_PX = 10.0
SURE_SCORE = 0.95
FINISHED = ("done", "failed", "cancelled")
MAX_TITLE = 120
MAX_LOCATION = 80
ID_CHARS = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"


def new_subject_id(taken) -> str:
    """Random person ID like ARG-7K2M-4QX9TB; 0, O, 1 and I are left out so it reads clearly."""
    while True:
        pick = "".join(secrets.choice(ID_CHARS) for _ in range(10))
        subject = f"ARG-{pick[:4]}-{pick[4:]}"
        if subject not in taken:
            return subject


@dataclass
class Job:
    id: str
    video: Path
    filename: str
    created: str
    status: str = "queued"
    events: list = field(default_factory=list)
    result: dict | None = None
    error: str = ""
    cancel: bool = False
    code: str = ""
    title: str = ""
    location: str = ""
    auto: bool = False

    def emit(self, kind: str, **data):
        self.events.append({"n": len(self.events), "type": kind, **data})

    def meta(self) -> dict:
        return {"code": self.code, "title": self.title, "location": self.location, "auto": self.auto}

    def info(self) -> dict:
        return {"id": self.id, "code": self.code, "title": self.title or self.filename, "filename": self.filename,
                "location": self.location, "auto": self.auto, "status": self.status, "created": self.created,
                "events": len(self.events), "error": self.error, "video": f"/api/jobs/{self.id}/video"}


def video_info(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    size = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)]
    cap.release()
    return {"video_s": round(count / fps, 2) if fps else 0.0, "fps": round(fps, 2), "size": size,
            "total_frames": int(count)}


def as_list(box) -> list[int]:
    return [int(v) for v in box]


def face_crop(image: np.ndarray, box) -> np.ndarray:
    """Square face picture around a head box, kept inside the frame."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    side = max(2, int(min(max(x2 - x1, y2 - y1) * (1 + 2 * FACE_PAD), w, h)))
    sx = int(min(max(0.0, (x1 + x2) / 2 - side / 2), w - side))
    sy = int(min(max(0.0, (y1 + y2) / 2 - side / 2), h - side))
    crop = image[sy:sy + side, sx:sx + side]
    shrink = side > FACE_PX
    return cv2.resize(crop, (FACE_PX, FACE_PX), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC)


def centered_disc(crop: np.ndarray, diameter: float) -> np.ndarray:
    """Iris disc at the center of an eye crop; eye crops are cut around the Face Mesh iris center."""
    h, w = crop.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    return (xx - w / 2) ** 2 + (yy - h / 2) ** 2 <= (diameter / 2) ** 2


def eye_px(person: dict) -> float:
    """Largest iris, in video pixels, among a person's kept eye pictures; 0 when none."""
    return max((c.get("iris_px") or 0.0 for c in person.get("captures", [])), default=0.0)


def unit(rows: np.ndarray) -> np.ndarray:
    return rows / (np.linalg.norm(rows, axis=1, keepdims=True) + 1e-12)


def until_cancelled(frames, job: Job):
    for frame in frames:
        if job.cancel:
            return
        yield frame


class Engine:
    def __init__(self, cfg: dict, store: DemoStore):
        self.cfg, self.store = cfg, store
        live = load_config("live")
        torch.set_num_threads(live["threads"])
        self.device = cfg.get("device") or live["device"]
        self.model = resolve_path(cfg["model_dir"])
        self.encoder = Encoder.from_checkpoint(self.model / "embedder.pt", self.device)
        self.match_line = cfg["match_line"] if cfg.get("match_line") is not None else self.encoder.threshold
        self.decide_px = float(cfg.get("decide_iris_px", DECIDE_IRIS_PX))
        self.sure_score = float(cfg.get("sure_score", SURE_SCORE))
        self.track_cfg = load_config("tracking")
        if cfg.get("iris_landmark_fallback") is not None:
            cap = self.track_cfg["capture"]
            check = {**cap["iris_check"], "landmark_fallback": bool(cfg["iris_landmark_fallback"])}
            self.track_cfg = {**self.track_cfg, "capture": {**cap, "iris_check": check}}
        pipe_cfg = pipeline_config(resolve_path(cfg["profile"]) if cfg.get("profile") else None)
        if cfg.get("keep_watching") is not None:
            pipe_cfg = {**pipe_cfg, "capture": {**pipe_cfg["capture"], "keep_watching": cfg["keep_watching"]}}
        self.argus = ArgusRun(pipe_cfg, self.track_cfg, self.encoder, Gallery(), self.match_line)
        self.segmenter = IrisSegmenter.from_config()
        self.lock = threading.Lock()
        self.jobs: dict[str, Job] = {}
        self.queue: queue.Queue = queue.Queue()
        self._load_past()
        threading.Thread(target=self._worker, daemon=True).start()

    def _load_past(self):
        for job_id in self.store.job_ids():
            r = self.store.read_result(job_id)
            if r:
                video = next((self.store.jobs / job_id).glob("video.*"), None)
                meta = self.store.read_meta(job_id)
                job = Job(job_id, video, r["filename"], r["created"], status="done", result=r,
                          code=meta.get("code", ""), title=meta.get("title", ""),
                          location=meta.get("location", ""), auto=bool(meta.get("auto", False)))
                job.events = self.store.read_events(job_id)
                self.jobs[job_id] = job
        for job in sorted((j for j in self.jobs.values() if not j.code), key=lambda j: j.created):
            job.code = self._next_code()
            self.store.write_meta(job.id, job.meta())

    def _next_code(self) -> str:
        numbers = [int(j.code[1:]) for j in self.jobs.values() if j.code[1:].isdigit()]
        return f"V{max(numbers, default=0) + 1:03d}"

    def info(self, job: Job) -> dict:
        """Job summary plus how many uploads are ahead of it in line."""
        ahead = 0
        if job.status == "queued":
            ahead = sum(1 for j in self.jobs.values()
                        if j.status == "running" or (j.status == "queued" and j.created < job.created))
        return {**job.info(), "ahead": ahead}

    def submit(self, job_id: str, video: Path, filename: str, location: str = "", title: str = "") -> Job:
        title = title.strip()
        with self.lock:
            job = Job(job_id, video, filename, datetime.now().isoformat(timespec="seconds"),
                      code=self._next_code(), title="" if title == filename else title[:MAX_TITLE],
                      location=location.strip()[:MAX_LOCATION], auto=True)
            self.jobs[job_id] = job
        self.store.write_meta(job.id, job.meta())
        self.queue.put(job)
        return job

    def update_video(self, job_id: str, title: str | None = None, location: str | None = None) -> dict:
        """Renames a video or sets its location; its ID never changes."""
        job = self.jobs.get(job_id)
        if job is None:
            raise LookupError(f"No upload {job_id}")
        if title is not None:
            job.title = "" if title.strip() == job.filename else title.strip()[:MAX_TITLE]
        if location is not None:
            job.location = location.strip()[:MAX_LOCATION]
        self.store.write_meta(job.id, job.meta())
        return self.info(job)

    def cancel(self, job_id: str) -> dict:
        job = self.jobs.get(job_id)
        if job is None:
            raise LookupError(f"No upload {job_id}")
        if job.status in FINISHED:
            raise ValueError(f"Upload is already {job.status}")
        job.cancel = True
        if job.status == "queued":
            job.status = "cancelled"
            job.emit("cancelled")
        return self.info(job)

    def delete(self, job_id: str) -> str:
        """Removes a finished video from the app; its folder is moved to deleted/, saved IDs stay."""
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                raise LookupError(f"No upload {job_id}")
            if job.status not in FINISHED:
                raise ValueError("Wait for this video to finish before deleting it")
            del self.jobs[job_id]
            return str(self.store.trash_job(job_id))

    def _worker(self):
        while True:
            job = self.queue.get()
            if job.cancel:
                continue
            try:
                self._run(job)
            except Exception as err:
                job.status, job.error = "failed", f"{type(err).__name__}: {err}"
                job.emit("failed", error=job.error)
                traceback.print_exc()

    def _run(self, job: Job):
        job.status = "running"
        folder = self.store.job_dir(job.id)
        (folder / "eyes").mkdir(exist_ok=True)
        (folder / "captures").mkdir(exist_ok=True)
        media = f"/media/{job.id}"
        faces: dict[int, dict[int, bytes]] = {}

        capture_fps = self.cfg["capture_fps"]
        detect_every = max(1, round(capture_fps / self.track_cfg["sample_fps"]))
        info = video_info(job.video)
        job.emit("start", **info, match_line=round(self.match_line, 4), version=__version__)

        def on_frame(frame, tracks):
            h, w = frame.image.shape[:2]
            job.emit("frame", t=round(frame.timestamp, 2), index=frame.index, size=[w, h],
                     people=[{"id": int(tr.track_id), "box": [round(float(v), 1) for v in tr.box]} for tr in tracks])

        def on_eyes(frame, pid, box, eyes, made):
            by_side = {e.side: e for e in eyes}
            face = next((e.face_box for e in eyes if e.face_box is not None), None)
            if face is not None and any(d.accepted for d in made):
                ok, buf = cv2.imencode(".jpg", face_crop(frame.image, face), FACE_JPEG)
                if ok:
                    faces.setdefault(pid, {})[frame.index] = buf.tobytes()
            for d in made:
                event = {"person": pid, "t": round(frame.timestamp, 2), "side": d.side,
                         "accepted": bool(d.accepted), "grade": d.grade, "note": d.note}
                eye = by_side.get(d.side)
                if eye is not None:
                    event["box"] = as_list(eye.bbox)
                    if face is not None:
                        event["face"] = as_list(face)
                    if eye.iris_center is not None:
                        event["iris"] = [round(eye.iris_center[0], 1), round(eye.iris_center[1], 1),
                                         round(eye.iris_diameter_px, 1)]
                    if d.accepted:
                        name = f"{pid:03d}_{frame.index:06d}_{d.side}.jpg"
                        cv2.imwrite(str(folder / "eyes" / name), eye.crop)
                        event["image"] = f"{media}/eyes/{name}"
                job.emit("eye", **event)

        frames = until_cancelled(sample_frames(str(job.video), capture_fps), job)
        out = self.argus.run(frames, job.id, None, on_frame=on_frame, detect_every=detect_every,
                             on_eyes=on_eyes, match=False)

        fallback = self.argus.iris_check.landmark_fallback
        people, arrays = [], {}
        for p in sorted(out["people"].values(), key=lambda p: p.pid):
            caps, crops = [], []
            for side in SIDES:
                for rank, c in enumerate(p.session.captures[side]):
                    stem = f"{p.pid:03d}_{side}_{rank}"
                    cv2.imwrite(str(folder / "captures" / f"{stem}.png"), c.crop)
                    crops.append(c.crop)
                    h, w = c.crop.shape[:2]
                    caps.append({"side": side, "rank": rank, "frame": c.frame_index, "t": round(c.timestamp, 2),
                                 "grade": c.quality.grade, "score": round(float(c.quality.score), 3),
                                 "sharpness": round(float(c.quality.measures.get("sharpness", 0.0)), 1),
                                 "iris_px": round(float(c.iris_px), 1), "crop": [w, h],
                                 "image": f"{media}/captures/{stem}.png", "iris": f"{media}/captures/{stem}_iris.png"})
            for cap, crop, mask in zip(caps, crops, self.segmenter.masks(crops) if crops else []):
                cap["iris_source"] = AT_UNET
                if fallback and not mask.any() and cap["iris_px"] > 0:
                    mask = centered_disc(crop, cap["iris_px"])
                    cap["iris_source"] = FACE_MESH
                tile(crop, IRIS_TILE, mask).save(folder / "captures" / Path(cap["iris"]).name)
            face_url = None
            shots = faces.get(p.pid)
            if shots:
                want = caps[0]["frame"] if caps else min(shots)
                (folder / "faces").mkdir(exist_ok=True)
                (folder / "faces" / f"{p.pid:03d}.jpg").write_bytes(shots[min(shots, key=lambda i: abs(i - want))])
                face_url = f"{media}/faces/{p.pid:03d}.jpg"
            for side, vec in p.templates.items():
                arrays[f"{p.pid}_{side}_t"] = vec
            for side, emb in p.embeddings.items():
                arrays[f"{p.pid}_{side}_e"] = emb
            people.append({"person": p.pid, "subject": "", "name": "", "status": p.status, "face": face_url,
                           "first_s": round(p.first, 2), "last_s": round(p.last, 2),
                           "ready_s": None if p.session.ready_at is None else round(p.session.ready_at, 2),
                           "captures": caps, "match": None})
        self.store.write_templates(job.id, arrays)

        job.result = {"id": job.id, "filename": job.filename, "created": job.created,
                      "version": __version__, "model": self.model.name, "device": self.device,
                      "match_line": round(self.match_line, 4), "video_s": round(out["video_s"], 2),
                      "full_video_s": info["video_s"], "size": info["size"], "fps": info["fps"],
                      "stopped_early": job.cancel, "frames": out["frames"], "processing_s": round(out["total_s"], 2),
                      "seconds": {k: round(v, 3) for k, v in out["seconds"].items()}, "people": people,
                      "iris_landmark_fallback": fallback}
        self.store.write_result(job.id, job.result)
        if job.auto:
            self._auto_id(job)
        job.emit("done", people=len(people), processing_s=job.result["processing_s"], stopped_early=job.cancel)
        self.store.write_events(job.id, job.events)
        job.status = "done"

    def _auto_id(self, job: Job):
        """Matches everyone found; anyone not recognized is saved as a new person."""
        for p in job.result["people"]:
            if not p["captures"]:
                continue
            try:
                person = self.match(job.id, p["person"])
                if not person["match"]["matched"]:
                    self.save(job.id, p["person"])
            except (LookupError, ValueError):
                traceback.print_exc()

    # On-request tools

    def _source_px(self, source: str) -> float:
        """Iris size of the person a gallery entry was saved from; 0 when that video is gone."""
        job_id, _, pid = source.partition(":person_")
        job = self.jobs.get(job_id)
        if job is None or job.result is None or not pid.isdigit():
            return 0.0
        return next((eye_px(p) for p in job.result["people"] if p["person"] == int(pid)), 0.0)

    def decidable(self, a_px: float, b_px: float, score: float | None = None) -> bool:
        """A same or different call needs eyes big enough on both sides, or a score so high that small eyes
        still agree almost perfectly."""
        return min(a_px, b_px) >= self.decide_px or (score is not None and score >= self.sure_score)

    def _person(self, job_id: str, pid: int) -> tuple[Job, dict]:
        job = self.jobs.get(job_id)
        if job is None or job.result is None:
            raise LookupError(f"No finished upload {job_id}")
        person = next((p for p in job.result["people"] if p["person"] == pid), None)
        if person is None:
            raise LookupError(f"No person {pid} in this upload")
        return job, person

    def _eye_data(self, job_id: str, pid: int) -> tuple[dict, dict]:
        data = self.store.read_templates(job_id)
        if not data:
            raise ValueError("This video was processed before eye data was saved, so it can't be compared")
        templates = {s: data[f"{pid}_{s}_t"] for s in SIDES if f"{pid}_{s}_t" in data}
        embeddings = {s: data[f"{pid}_{s}_e"] for s in SIDES if f"{pid}_{s}_e" in data}
        if not templates:
            raise ValueError("No usable eye for this person")
        return templates, embeddings

    def match(self, job_id: str, pid: int) -> dict:
        """Ranks this person against everyone saved, leaving out their own saved entry."""
        with self.lock:
            job, person = self._person(job_id, pid)
            templates, _ = self._eye_data(job_id, pid)
            probe = Gallery()
            probe.entries = [e for e in self.store.load_gallery().entries if e["source"] != f"{job_id}:person_{pid}"]
            ranked = probe.match(templates, top_k=None)
            names = self.store.names()
            own_px = eye_px(person)
            subject_px: dict[str, float] = {}
            for e in probe.entries:
                subject_px[e["name"]] = max(subject_px.get(e["name"], 0.0), self._source_px(e["source"]))
            ok = {m.name: self.decidable(own_px, subject_px.get(m.name, 0.0), m.score) for m in ranked[:5]}
            best = ranked[0] if ranked else None
            matched = best is not None and best.score >= self.match_line and ok.get(best.name, False)
            person["match"] = {
                "at": datetime.now().isoformat(timespec="seconds"), "saved": len(probe.names),
                "matched": matched, "best": best.name if matched else "", "best_name": names.get(best.name, "") if matched else "",
                "score": None if best is None else round(best.score, 4), "match_line": round(self.match_line, 4),
                "iris_px": round(own_px, 1), "decide_px": self.decide_px,
                "decidable": ok.get(best.name, False) if best else False,
                "top": [{"subject": m.name, "name": names.get(m.name, ""), "score": round(m.score, 4),
                         "sides": {k: round(v, 4) for k, v in m.sides.items()}, "decidable": ok[m.name],
                         "iris_px": round(subject_px.get(m.name, 0.0), 1)} for m in ranked[:5]],
            }
            self.store.write_result(job_id, job.result)
            return person

    def search_all(self, job_id: str, pid: int, limit: int = 30) -> dict:
        """Ranks this person against every person in every upload with eye data, saved or not."""
        _, me = self._person(job_id, pid)
        templates, _ = self._eye_data(job_id, pid)
        names = self.store.names()
        own_px = eye_px(me)
        hits = []
        for job in list(self.jobs.values()):
            if job.result is None:
                continue
            data = self.store.read_templates(job.id)
            if not data:
                continue
            for p in job.result["people"]:
                if job.id == job_id and p["person"] == pid:
                    continue
                sides = {s: round(float(np.dot(templates[s], data[f"{p['person']}_{s}_t"])), 4)
                         for s in SIDES if s in templates and f"{p['person']}_{s}_t" in data}
                if not sides:
                    continue
                score = round(float(np.mean(list(sides.values()))), 4)
                hits.append({"job": job.id, "person": p["person"], **self._video_card(job), "created": job.created,
                             "subject": p.get("subject", ""), "name": names.get(p.get("subject", ""), ""),
                             "eye": p["captures"][0]["image"] if p["captures"] else None,
                             "first_s": p["first_s"], "last_s": p["last_s"],
                             "score": score, "sides": sides,
                             "iris_px": round(eye_px(p), 1), "decidable": self.decidable(own_px, eye_px(p), score)})
        hits.sort(key=lambda h: h["score"], reverse=True)
        return {"match_line": round(self.match_line, 4), "decide_px": self.decide_px, "iris_px": round(own_px, 1),
                "checked": len(hits), "hits": hits[:max(1, limit)]}

    def save(self, job_id: str, pid: int, subject: str | None = None) -> dict:
        """Saves this person as a new subject, or as another enrollment of an existing one."""
        with self.lock:
            job, person = self._person(job_id, pid)
            if person["subject"]:
                raise ValueError(f"Already saved as {person['subject']}")
            templates, _ = self._eye_data(job_id, pid)
            gallery = self.store.load_gallery()
            if subject:
                if subject not in gallery.names:
                    raise LookupError(f"No saved person {subject}")
            else:
                subject = new_subject_id(set(gallery.names))
            gallery.enroll(subject, templates, source=f"{job_id}:person_{pid}")
            self.store.save_gallery(gallery)
            person["subject"], person["name"] = subject, self.store.names().get(subject, "")
            self.store.write_result(job_id, job.result)
            return person

    def _video_card(self, job: Job) -> dict:
        return {"code": job.code, "title": job.title or job.filename, "location": job.location}

    def with_names(self, result: dict | None) -> dict | None:
        """Result with every saved and matched name read fresh, so renames show everywhere."""
        if not result:
            return result
        names = self.store.names()
        people = []
        for p in result["people"]:
            p = {**p, "name": names.get(p["subject"], "") if p["subject"] else ""}
            if p.get("match"):
                p["match"] = {**p["match"], "best_name": names.get(p["match"]["best"], "") if p["match"]["best"] else "",
                              "top": [{**t, "name": names.get(t["subject"], "")} for t in p["match"]["top"]]}
            people.append(p)
        return {**result, "people": people}

    def compare(self, a: tuple[str, int], b: tuple[str, int]) -> dict:
        """Scores two people eye by eye, and every kept picture of one against every picture of the other."""
        sides, card = {}, {}
        names = self.store.names()
        for key, (job_id, pid) in (("a", a), ("b", b)):
            job, person = self._person(job_id, pid)
            card[key] = {"job": job_id, "filename": job.result["filename"], "created": job.result["created"],
                         **self._video_card(job),
                         **{k: person[k] for k in ("person", "subject", "first_s", "last_s", "captures")},
                         "name": names.get(person["subject"], "") if person["subject"] else ""}
        ta, ea = self._eye_data(*a)
        tb, eb = self._eye_data(*b)
        for side in SIDES:
            if side in ta and side in tb:
                grid = unit(ea[side]) @ unit(eb[side]).T if side in ea and side in eb else np.zeros((0, 0))
                sides[side] = {"score": round(float(np.dot(ta[side], tb[side])), 4),
                               "grid": np.round(grid, 4).tolist()}
        score = round(float(np.mean([s["score"] for s in sides.values()])), 4) if sides else None
        a_px, b_px = eye_px(card["a"]), eye_px(card["b"])
        ok = self.decidable(a_px, b_px, score)
        return {"a": card["a"], "b": card["b"], "sides": sides, "score": score,
                "match_line": round(self.match_line, 4), "decide_px": self.decide_px, "sure_score": self.sure_score,
                "iris_px": {"a": round(a_px, 1), "b": round(b_px, 1)}, "decidable": ok,
                "matched": ok and score is not None and score >= self.match_line}

    def seen(self, subject: str) -> list[dict]:
        """Every upload where this subject was saved or matched."""
        out = []
        for job in self.jobs.values():
            for p in (job.result or {}).get("people", []):
                m = p.get("match") or {}
                if p.get("subject") == subject or m.get("best") == subject:
                    out.append({"job": job.id, "person": p["person"], "filename": job.result["filename"],
                                "created": job.result["created"], **self._video_card(job),
                                "saved": p.get("subject") == subject,
                                "score": m.get("score") if m.get("best") == subject else None})
        return sorted(out, key=lambda s: s["created"])