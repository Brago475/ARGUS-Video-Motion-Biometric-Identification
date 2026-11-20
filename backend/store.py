"""Demo data: uploaded videos, job results, and the demo gallery, kept apart from research data.

Layout under data_dir:
  jobs/<job id>/video.<ext>, result.json, events.json, eyes/, captures/
  gallery.npz, names.json
  backups/gallery-<time>.npz   copy taken before every gallery write
"""

import json
import shutil
from datetime import datetime
from pathlib import Path

from pipeline.config import resolve_path
from pipeline.gallery import Gallery


class DemoStore:
    def __init__(self, cfg: dict):
        self.root = resolve_path(cfg["data_dir"])
        self.jobs = self.root / "jobs"
        self.backups = self.root / "backups"
        self.gallery_path = self.root / "gallery.npz"
        self.names_path = self.root / "names.json"
        for folder in (self.jobs, self.backups):
            folder.mkdir(parents=True, exist_ok=True)

    def job_dir(self, job_id: str) -> Path:
        folder = self.jobs / job_id
        folder.mkdir(parents=True, exist_ok=True)
        return folder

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

    def write_result(self, job_id: str, result: dict):
        (self.job_dir(job_id) / "result.json").write_text(json.dumps(result, indent=2))

    def read_result(self, job_id: str) -> dict | None:
        path = self.jobs / job_id / "result.json"
        return json.loads(path.read_text()) if path.exists() else None

    def write_events(self, job_id: str, events: list):
        (self.job_dir(job_id) / "events.json").write_text(json.dumps(events))

    def read_events(self, job_id: str) -> list:
        path = self.jobs / job_id / "events.json"
        return json.loads(path.read_text()) if path.exists() else []

    def first_eye(self, source: str) -> str | None:
        """Image URL of the first kept eye of the person a gallery entry came from ("<job id>:person_<n>")."""
        job_id, _, person = source.partition(":person_")
        result = self.read_result(job_id) if person.isdigit() else None
        for p in (result or {}).get("people", []):
            if p["person"] == int(person) and p["captures"]:
                return p["captures"][0]["iris"]
        return None