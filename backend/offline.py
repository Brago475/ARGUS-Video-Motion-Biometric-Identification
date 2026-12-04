"""Loads every finished upload for command-line fixes, without loading models or starting the upload worker.

OfflineEngine reuses the app's own match, decide and lookup code, so a script decides exactly as the
app does. ReadOnlyStore turns every result write into nothing, for dry runs.
"""

import os
import threading

from backend.jobs import DECIDE_IRIS_PX, SURE_SCORE, Engine, Job
from backend.store import DemoStore
from pipeline.config import load_config


class ReadOnlyStore(DemoStore):
    def write_result(self, job_id: str, result: dict):
        pass


def app_store(read_only: bool) -> tuple[dict, DemoStore]:
    """The app's config and its data folder; read-only for a dry run."""
    cfg = load_config("app")
    if os.environ.get("ARGUS_DATA_DIR"):
        cfg["data_dir"] = os.environ["ARGUS_DATA_DIR"]
    return cfg, (ReadOnlyStore if read_only else DemoStore)(cfg)


class OfflineEngine(Engine):
    def __init__(self, cfg: dict, store: DemoStore):
        self.cfg, self.store = cfg, store
        self.lock = threading.Lock()
        self.jobs: dict[str, Job] = {}
        for job_id in store.job_ids():
            result = store.read_result(job_id)
            if result:
                meta = store.read_meta(job_id)
                self.jobs[job_id] = Job(job_id, None, result["filename"], result["created"], status="done",
                                        result=result, code=meta.get("code", ""), title=meta.get("title", ""),
                                        location=meta.get("location", ""))
        lines = [j.result["match_line"] for j in self.jobs.values() if j.result.get("match_line") is not None]
        if cfg.get("match_line") is not None:
            self.match_line = float(cfg["match_line"])
        elif lines:
            self.match_line = float(lines[0])
        else:
            raise SystemExit("No processed uploads to read the match line from.")
        self.decide_px = float(cfg.get("decide_iris_px", DECIDE_IRIS_PX))
        self.sure_score = float(cfg.get("sure_score", SURE_SCORE))