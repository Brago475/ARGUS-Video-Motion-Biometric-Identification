"""ARGUS connected run: video in, subjects out.

Tracks every person with YOLOX, finds their eyes, grades each eye, rejects eyes whose iris
cannot be scanned, keeps the best captures per eye, embeds them, and matches each person
against the subjects found at earlier locations. Matched people keep their subject ID;
everyone else becomes a new subject. Every stage is timed.

People are detected every `detect_every` frames; eyes can be checked on every frame in
between using the last known boxes, so a short sharp moment is not skipped. A person whose
captures are complete is not checked again unless capture.keep_watching is set, in which
case better pictures keep replacing worse ones until the person leaves. Optional hooks
receive each frame and each person's eyes and decisions, for demos and the app.

With match=False, people are embedded but neither matched nor enrolled; the app matches and
saves on request instead.
"""

import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field

from models.person_detector import PersonDetector
from models.segmenter import IrisSegmenter
from pipeline.capture import SIDES, CaptureSession
from pipeline.config import resolve_path
from pipeline.gallery import Gallery
from pipeline.identify import make_templates
from pipeline.iris_check import IrisCheck
from pipeline.person_eyes import PersonEyes
from pipeline.tracker import PersonTracker

KEPT_NOTES = ("captured", "a clearer capture", "not better than kept")


class Timer:
    def __init__(self):
        self.seconds = defaultdict(float)

    @contextmanager
    def __call__(self, stage: str):
        start = time.perf_counter()
        yield
        self.seconds[stage] += time.perf_counter() - start


@dataclass(eq=False)
class Person:
    pid: int
    first: float
    session: CaptureSession
    last: float = 0.0
    boxes: list = field(default_factory=list)
    rejected: list = field(default_factory=list)
    reasons: set = field(default_factory=set)
    embeddings: dict = field(default_factory=dict)   # side -> one embedding per capture, in capture order
    templates: dict = field(default_factory=dict)
    top: list = field(default_factory=list)
    subject: str = ""
    status: str = ""
    score: float | None = None
    best: str = ""

    @property
    def captures(self) -> list:
        return [c for side in SIDES for c in self.session.captures[side]]


def next_subject_number(gallery: Gallery) -> int:
    numbers = [int(n[1:]) for n in gallery.names if n[:1] == "S" and n[1:].isdigit()]
    return max(numbers, default=0) + 1


class ArgusRun:
    def __init__(self, cfg: dict, track_cfg: dict, encoder, gallery: Gallery, match_line: float | None):
        det = track_cfg["detector"]
        self.detector = PersonDetector(resolve_path(det["weights"]), det["input_size"],
                                       track_cfg["tracker"]["low_score"], det["nms_iou"], det["threads"])
        self.tracker_cfg = track_cfg["tracker"]
        self.capture_cfg = track_cfg["capture"]
        self.cfg = cfg
        self.encoder = encoder
        self.gallery = gallery
        self.match_line = match_line
        self.iris_check = IrisCheck.from_config(IrisSegmenter.from_config(), self.capture_cfg["iris_check"])
        self.samples = self.capture_cfg["rejected_samples"]

    def _new_person(self, pid: int, t: float) -> Person:
        session = CaptureSession(self.cfg, iris_check=self.iris_check, fallback=self.capture_cfg["fallback"])
        return Person(pid, t, session)

    def run(self, frames, location: str, max_seconds: float | None = None, on_frame=None,
            detect_every: int = 1, on_eyes=None, match: bool = True) -> dict:
        tracker = PersonTracker(self.tracker_cfg)
        finder = PersonEyes(self.capture_cfg)
        timer = Timer()
        people: dict[int, Person] = {}
        decisions = []
        count, previous, video_s, since, tracks = 0, None, 0.0, 0, []
        skipped = 0
        start = time.perf_counter()
        source = iter(frames)

        while True:
            with timer("read"):
                frame = next(source, None)
            if frame is None or (max_seconds and frame.timestamp > max_seconds):
                break
            t = frame.timestamp
            if previous is not None and t - previous > self.tracker_cfg["reset_gap_seconds"]:
                tracker.reset()
                tracks, since = [], 0
            previous, video_s = t, t
            count += 1

            if since % detect_every == 0:
                with timer("track"):
                    tracks = tracker.update(self.detector.detect(frame.image))
            since += 1

            for tr in tracks:
                pid = int(tr.track_id)
                person = people.get(pid) or people.setdefault(pid, self._new_person(pid, t))
                person.last = t
                box = tuple(float(v) for v in tr.box)
                person.boxes.append((t, frame.index, *box))
                if not person.session.watching:
                    skipped += 1
                    continue
                with timer("eyes"):
                    eyes = finder.detect(pid, frame.image, box)
                with timer("check"):
                    made = person.session.observe(eyes, t, frame.index)
                if on_eyes:
                    on_eyes(frame, pid, box, eyes, made)
                for k, d in enumerate(made):
                    decisions.append({"person": pid, "t": round(t, 3), "frame": frame.index, "side": d.side,
                                      "accepted": d.accepted, "grade": d.grade, "note": d.note})
                    if not eyes or d.accepted or d.note.startswith(KEPT_NOTES):
                        continue
                    reason = d.note.split("(")[0].split(":")[0].strip()
                    if reason not in person.reasons and len(person.reasons) < self.samples:
                        person.reasons.add(reason)
                        person.rejected.append({"t": t, "frame": frame.index, "side": d.side,
                                                "reason": d.note, "crop": eyes[k].crop})
            if on_frame:
                on_frame(frame, tracks)
        finder.close()

        known = Gallery()
        known.entries = list(self.gallery.entries)
        number = next_subject_number(self.gallery)
        for person in sorted(people.values(), key=lambda p: p.pid):
            person.session.finalize()
            if not person.captures:
                person.status = "no usable eye"
                continue
            with timer("embed"):
                person.embeddings = {side: self.encoder.embed([c.crop for c in person.session.captures[side]])
                                     for side in SIDES if person.session.captures[side]}
                person.templates = make_templates(person.embeddings)
            if not match:
                person.status = "ready"
                continue
            with timer("match"):
                ranked = known.match(person.templates, top_k=None)
            person.top = [(m.name, round(m.score, 4)) for m in ranked[:5]]
            if ranked:
                person.best, person.score = ranked[0].name, ranked[0].score
            if ranked and self.match_line is not None and person.score >= self.match_line:
                person.subject, person.status = person.best, "matched"
            else:
                person.subject, person.status = f"S{number:03d}", "new subject"
                number += 1
                self.gallery.enroll(person.subject, person.templates, source=f"{location}:person_{person.pid}")

        return {"people": people, "decisions": decisions, "frames": count, "video_s": video_s,
                "seconds": dict(timer.seconds), "total_s": time.perf_counter() - start,
                "skipped_complete": skipped}