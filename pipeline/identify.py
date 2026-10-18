"""Live identification pipeline: frames in, identity out.

A LiveSession takes frames one at a time (from a file or a camera), tracks the
face, grades each eye crop, and keeps clear captures. When enough clear captures
exist, or the source ends, finish() embeds the captures, builds one template per
eye (the mean embedding), and matches them against the gallery. The decision
threshold is the one saved with the model, chosen on validation data.
"""

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from models.encoder import Encoder
from pipeline.capture import SIDES, CaptureSession
from pipeline.config import load_config, pipeline_config, resolve_path
from pipeline.eye_detect import EyeDetector
from pipeline.frames import sample_frames
from pipeline.gallery import Gallery, Match


@dataclass
class Event:
    timestamp: float
    side: str
    accepted: bool
    grade: str
    note: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Result:
    templates: dict                 # side -> template vector
    captures: dict                  # side -> list of {grade, timestamp, fallback}
    matches: list[Match]            # best first
    identity: str | None            # best match if it passes the threshold
    score: float | None
    threshold: float | None
    stopped_early: bool
    timings: dict
    crops: dict = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict:
        return {
            "identity": self.identity,
            "score": None if self.score is None else round(self.score, 4),
            "threshold": self.threshold,
            "matches": [{"name": m.name, "score": round(m.score, 4),
                         "sides": {s: round(v, 4) for s, v in m.sides.items()}} for m in self.matches],
            "captures": self.captures,
            "stopped_early": self.stopped_early,
            "timings": self.timings,
        }


def make_templates(embeddings: dict) -> dict:
    templates = {}
    for side, emb in embeddings.items():
        if len(emb):
            v = emb.mean(axis=0)
            templates[side] = v / (np.linalg.norm(v) + 1e-12)
    return templates


class LiveSession:
    def __init__(self, pipeline: "ArgusPipeline"):
        self.pipeline = pipeline
        self.capture = CaptureSession(pipeline.cfg)
        self.detector = EyeDetector()
        self.frames = self.face_frames = 0
        self.detect_s = 0.0
        self.started = time.perf_counter()
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if not self.closed:
            self.detector.close()
            self.closed = True

    def feed(self, image: np.ndarray, timestamp: float) -> list[Event]:
        """Process one frame and return a decision for each eye found."""
        t = time.perf_counter()
        eyes = self.detector.detect(image)
        decisions = self.capture.observe(eyes, timestamp, self.frames)
        self.detect_s += time.perf_counter() - t
        self.frames += 1
        self.face_frames += bool(eyes)
        return [Event(d.timestamp, d.side, d.accepted, d.grade, d.note) for d in decisions]

    @property
    def complete(self) -> bool:
        return self.capture.complete

    def finish(self, stopped_early: bool = False) -> Result:
        self.close()
        fallback = self.capture.finalize()
        crops = {side: [c.crop for c in self.capture.captures[side]] for side in SIDES}

        t0 = time.perf_counter()
        embeddings = {side: self.pipeline.encoder.embed(crops[side]) for side in SIDES if crops[side]}
        templates = make_templates(embeddings)
        t1 = time.perf_counter()
        matches = self.pipeline.gallery.match(templates, self.pipeline.top_k) if templates else []
        t2 = time.perf_counter()

        threshold = self.pipeline.encoder.threshold
        best = matches[0] if matches else None
        accepted = best is not None and threshold is not None and best.score >= threshold
        captures = {
            side: [{"grade": c.quality.grade, "timestamp": round(c.timestamp, 2), "fallback": fallback[side]}
                   for c in self.capture.captures[side]]
            for side in SIDES
        }
        timings = {
            "frames": self.frames,
            "face_frames": self.face_frames,
            "detect_ms_per_frame": round(1000 * self.detect_s / max(self.frames, 1), 1),
            "embed_ms": round(1000 * (t1 - t0), 1),
            "match_ms": round(1000 * (t2 - t1), 2),
            "total_s": round(time.perf_counter() - self.started, 3),
        }
        return Result(templates, captures, matches, best.name if accepted else None,
                      best.score if best else None, threshold, stopped_early, timings, crops)


class ArgusPipeline:
    def __init__(self, cfg: dict, encoder: Encoder, gallery: Gallery | None = None,
                 top_k: int = 5, max_seconds: float | None = None, gallery_path: Path | None = None):
        self.cfg = cfg
        self.encoder = encoder
        self.gallery = gallery or Gallery()
        self.top_k = top_k
        self.max_seconds = max_seconds
        self.gallery_path = gallery_path

    def session(self) -> LiveSession:
        return LiveSession(self)

    def run(self, frames, on_event=None) -> Result:
        """Run a full session over an iterable of Frame objects."""
        stopped = False
        with self.session() as live:
            for frame in frames:
                if self.max_seconds and frame.timestamp > self.max_seconds:
                    break
                events = live.feed(frame.image, frame.timestamp)
                if on_event:
                    for event in events:
                        on_event(event)
                if live.complete:
                    stopped = True
                    break
            return live.finish(stopped_early=stopped)

    def run_video(self, source, on_event=None) -> Result:
        return self.run(sample_frames(source, self.cfg["sampling"]["fps"]), on_event)


def load_pipeline(model_dir=None, gallery_path=None, profile=None, device=None) -> ArgusPipeline:
    """Build the pipeline from configs/live.yaml, with optional overrides."""
    live = load_config("live")
    checkpoint = resolve_path(model_dir or live["model_dir"]) / "embedder.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"No model at {checkpoint}. Run: python -m scripts.fetch_model")
    torch.set_num_threads(live["threads"])
    encoder = Encoder.from_checkpoint(checkpoint, device or live["device"])

    profile = profile or live.get("profile")
    cfg = pipeline_config(resolve_path(profile) if profile else None)
    path = resolve_path(gallery_path or live["gallery"])
    return ArgusPipeline(cfg, encoder, Gallery.load(path), live["top_k"], live["max_seconds"], path)