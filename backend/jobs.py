"""Runs ARGUS on uploaded videos one at a time and records every step as events for the app.

Events, in order: start; frame (people boxes, each frame); eye (right or left, kept or rejected, with
the reason, the eye and head boxes, and the iris center and size; kept pictures have an image);
match (one per person with eyes); done or failed. Events are saved with the job so a finished
upload can be replayed.
"""

import queue
import threading
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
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

IRIS_TILE = 160


@dataclass
class Job:
    id: str
    video: Path
    filename: str
    save_new: bool
    created: str
    status: str = "queued"
    events: list = field(default_factory=list)
    result: dict | None = None
    error: str = ""

    def emit(self, kind: str, **data):
        self.events.append({"n": len(self.events), "type": kind, **data})

    def info(self) -> dict:
        return {"id": self.id, "filename": self.filename, "status": self.status, "created": self.created,
                "save_new": self.save_new, "events": len(self.events), "error": self.error,
                "video": f"/api/jobs/{self.id}/video"}


def video_seconds(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    fps, count = cap.get(cv2.CAP_PROP_FPS) or 0.0, cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    cap.release()
    return round(count / fps, 2) if fps else 0.0


def as_list(box) -> list[int]:
    return [int(v) for v in box]


class Engine:
    def __init__(self, cfg: dict, store: DemoStore):
        self.cfg, self.store = cfg, store
        live = load_config("live")
        torch.set_num_threads(live["threads"])
        self.device = cfg.get("device") or live["device"]
        self.model = resolve_path(cfg["model_dir"])
        self.encoder = Encoder.from_checkpoint(self.model / "embedder.pt", self.device)
        self.match_line = cfg["match_line"] if cfg.get("match_line") is not None else self.encoder.threshold
        self.track_cfg = load_config("tracking")
        pipe_cfg = pipeline_config(resolve_path(cfg["profile"]) if cfg.get("profile") else None)
        self.argus = ArgusRun(pipe_cfg, self.track_cfg, self.encoder, Gallery(), self.match_line)
        self.segmenter = IrisSegmenter.from_config()
        self.jobs: dict[str, Job] = {}
        self.queue: queue.Queue = queue.Queue()
        self._load_past()
        threading.Thread(target=self._worker, daemon=True).start()

    def _load_past(self):
        for job_id in self.store.job_ids():
            r = self.store.read_result(job_id)
            if r:
                video = next((self.store.jobs / job_id).glob("video.*"), None)
                job = Job(job_id, video, r["filename"], r.get("save_new", True), r["created"], status="done", result=r)
                job.events = self.store.read_events(job_id)
                self.jobs[job_id] = job

    def submit(self, job_id: str, video: Path, filename: str, save_new: bool) -> Job:
        job = Job(job_id, video, filename, save_new, datetime.now().isoformat(timespec="seconds"))
        self.jobs[job_id] = job
        self.queue.put(job)
        return job

    def _worker(self):
        while True:
            job = self.queue.get()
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

        gallery = self.store.load_gallery()
        if job.save_new:
            self.argus.gallery = gallery
        else:
            self.argus.gallery = Gallery()
            self.argus.gallery.entries = list(gallery.entries)
        capture_fps = self.cfg["capture_fps"]
        detect_every = max(1, round(capture_fps / self.track_cfg["sample_fps"]))
        job.emit("start", video_s=video_seconds(job.video), match_line=round(self.match_line, 4), version=__version__)

        def on_frame(frame, tracks):
            h, w = frame.image.shape[:2]
            job.emit("frame", t=round(frame.timestamp, 2), index=frame.index, size=[w, h],
                     people=[{"id": int(tr.track_id), "box": [round(float(v), 1) for v in tr.box]} for tr in tracks])

        def on_eyes(frame, pid, box, eyes, made):
            by_side = {e.side: e for e in eyes}
            face = next((e.face_box for e in eyes if e.face_box is not None), None)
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

        out = self.argus.run(sample_frames(str(job.video), capture_fps), job.id, None,
                             on_frame=on_frame, detect_every=detect_every, on_eyes=on_eyes)

        names = self.store.names()
        people, saved_new = [], False
        for p in sorted(out["people"].values(), key=lambda p: p.pid):
            caps, crops = [], []
            for side in SIDES:
                for rank, c in enumerate(p.session.captures[side]):
                    stem = f"{p.pid:03d}_{side}_{rank}"
                    cv2.imwrite(str(folder / "captures" / f"{stem}.png"), c.crop)
                    crops.append(c.crop)
                    caps.append({"side": side, "frame": c.frame_index, "t": round(c.timestamp, 2),
                                 "grade": c.quality.grade, "image": f"{media}/captures/{stem}.png",
                                 "iris": f"{media}/captures/{stem}_iris.png"})
            for cap, crop, mask in zip(caps, crops, self.segmenter.masks(crops) if crops else []):
                tile(crop, IRIS_TILE, mask).save(folder / "captures" / Path(cap["iris"]).name)

            status, subject = p.status, p.subject
            if status == "new subject":
                if job.save_new:
                    saved_new = True
                else:
                    status, subject = "not saved", ""
            sides = {m.name: m.sides for m in gallery.match(p.templates, top_k=None)
                     if m.name != p.subject or status == "matched"} if p.templates else {}
            person = {"person": p.pid, "subject": subject, "name": names.get(subject, ""), "status": status,
                      "score": None if p.score is None else round(p.score, 4),
                      "best_match": p.best, "best_name": names.get(p.best, ""),
                      "top": [{"subject": s, "name": names.get(s, ""), "score": sc,
                               "sides": {k: round(v, 4) for k, v in sides.get(s, {}).items()}} for s, sc in p.top],
                      "first_s": round(p.first, 2), "last_s": round(p.last, 2),
                      "ready_s": None if p.session.ready_at is None else round(p.session.ready_at, 2),
                      "captures": caps}
            people.append(person)
            if caps:
                job.emit("match", **{k: person[k] for k in ("person", "subject", "name", "status", "score",
                                                            "best_match", "best_name", "top")})
        if saved_new:
            self.store.save_gallery(gallery)

        job.result = {"id": job.id, "filename": job.filename, "created": job.created, "save_new": job.save_new,
                      "version": __version__, "model": self.model.name, "device": self.device,
                      "match_line": round(self.match_line, 4), "video_s": round(out["video_s"], 2),
                      "frames": out["frames"], "processing_s": round(out["total_s"], 2),
                      "seconds": {k: round(v, 3) for k, v in out["seconds"].items()}, "people": people}
        self.store.write_result(job.id, job.result)
        job.emit("done", people=len(people), processing_s=job.result["processing_s"])
        self.store.write_events(job.id, job.events)
        job.status = "done"