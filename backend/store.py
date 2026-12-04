"""Demo data: uploaded videos, job results, and the demo gallery, kept apart from research data.

Layout under data_dir:
  jobs/<job id>/video.<ext>, result.json, events.json, templates.npz, meta.json, eyes/, captures/
  gallery.npz, names.json, notes.md
  backups/gallery-<time>.npz   copy taken before every gallery write
  deleted/<job id>-<time>/     videos removed from the app, kept until removed by hand

templates.npz holds each person's eye data: "<person>_<side>_t" (template) and
"<person>_<side>_e" (one embedding per kept picture, in capture order).
meta.json holds the video's short ID (V001), its display name, its location and whether Auto ID was on.
"""

import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np

from pipeline.config import resolve_path
from pipeline.gallery import Gallery


def parse_source(source: str) -> tuple[str, int | None]:
    """Job id and person number of a gallery entry's source ("<job id>:person_<n>")."""
    job_id, _, person = source.partition(":person_")
    return job_id, int(person) if person.isdigit() else None


class DemoStore:
    def __init__(self, cfg: dict):
        self.root = resolve_path(cfg["data_dir"])
        self.jobs = self.root / "jobs"
        self.backups = self.root / "backups"
        self.deleted = self.root / "deleted"
        self.gallery_path = self.root / "gallery.npz"
        self.names_path = self.root / "names.json"
        self.notes_path = self.root / "notes.md"
        for folder in (self.jobs, self.backups):
            folder.mkdir(parents=True, exist_ok=True)

    def job_dir(self, job_id: str) -> Path:
        folder = self.jobs / job_id
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def has_templates(self, job_id: str) -> bool:
        return (self.jobs / job_id / "templates.npz").exists()

    def trash_job(self, job_id: str) -> Path:
        """Moves a video's folder out of the app into deleted/; nothing is erased."""
        self.deleted.mkdir(exist_ok=True)
        dest = self.deleted / f"{job_id}-{datetime.now():%Y%m%d-%H%M%S}"
        shutil.move(str(self.jobs / job_id), dest)
        return dest

    def job_ids(self) -> list[str]:
        return sorted(p.name for p in self.jobs.iterdir() if p.is_dir())

    def load_gallery(self) -> Gallery:
        return Gallery.load(self.gallery_path)

    def save_gallery(self, gallery: Gallery):
        if self.gallery_path.exists():
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            shutil.copy2(self.gallery_path, self.backups / f"gallery-{stamp}.npz")
        gallery.save(self.gallery_path)

    def names(self) -> dict:
        return json.loads(self.names_path.read_text()) if self.names_path.exists() else {}

    def set_name(self, subject: str, name: str):
        names = self.names()
        names[subject] = name.strip()
        self.names_path.write_text(json.dumps(names, indent=2))

    def read_notes(self) -> str:
        return self.notes_path.read_text() if self.notes_path.exists() else ""

    def write_notes(self, text: str):
        self.notes_path.write_text(text)

    def write_result(self, job_id: str, result: dict):
        (self.job_dir(job_id) / "result.json").write_text(json.dumps(result, indent=2))

    def read_result(self, job_id: str) -> dict | None:
        path = self.jobs / job_id / "result.json"
        return json.loads(path.read_text()) if path.exists() else None

    def write_meta(self, job_id: str, meta: dict):
        (self.job_dir(job_id) / "meta.json").write_text(json.dumps(meta, indent=2))

    def read_meta(self, job_id: str) -> dict:
        path = self.jobs / job_id / "meta.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def write_events(self, job_id: str, events: list):
        (self.job_dir(job_id) / "events.json").write_text(json.dumps(events))

    def read_events(self, job_id: str) -> list:
        path = self.jobs / job_id / "events.json"
        return json.loads(path.read_text()) if path.exists() else []

    def write_templates(self, job_id: str, arrays: dict):
        np.savez(self.job_dir(job_id) / "templates.npz", **{k: np.asarray(v, dtype=np.float32) for k, v in arrays.items()})

    def read_templates(self, job_id: str) -> dict:
        path = self.jobs / job_id / "templates.npz"
        if not path.exists():
            return {}
        with np.load(path, allow_pickle=False) as data:
            return {k: data[k] for k in data.files}

    def first_eye(self, source: str) -> str | None:
        """Image URL of the first kept eye of the person a gallery entry came from."""
        job_id, person = parse_source(source)
        result = self.read_result(job_id) if person is not None else None
        for p in (result or {}).get("people", []):
            if p["person"] == person and p["captures"]:
                return p["captures"][0]["iris"]
        return None