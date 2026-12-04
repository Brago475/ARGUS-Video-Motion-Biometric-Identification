"""Gives old saved people (S001 style) new IDs like ARG-7K2M-4QX9TB, everywhere they appear.

Stop the app server first. Shows the plan by default; add --apply to make the change.
Before changing anything it copies gallery.npz, names.json and every result.json it touches
into backups/rename-<time>/.

Run: python -m backend.rename_ids [--apply]
"""

import json
import os
import re
import shutil
import sys
from datetime import datetime

from backend.jobs import new_subject_id
from backend.store import DemoStore
from pipeline.config import load_config

OLD_ID = re.compile(r"^S\d{3}$")


def main(apply: bool):
    cfg = load_config("app")
    if os.environ.get("ARGUS_DATA_DIR"):
        cfg["data_dir"] = os.environ["ARGUS_DATA_DIR"]
    store = DemoStore(cfg)
    gallery = store.load_gallery()
    taken = set(gallery.names)
    plan = {}
    for name in gallery.names:
        if OLD_ID.match(name):
            plan[name] = new_subject_id(taken)
            taken.add(plan[name])
    if not plan:
        print("No S001 style IDs to rename.")
        return
    for old, new in plan.items():
        print(f"{old} -> {new}")

    changed = {}
    for job_id in store.job_ids():
        result = store.read_result(job_id)
        if not result:
            continue
        touched = False
        for p in result["people"]:
            if p.get("subject") in plan:
                p["subject"], touched = plan[p["subject"]], True
            m = p.get("match")
            if m:
                if m.get("best") in plan:
                    m["best"], touched = plan[m["best"]], True
                for t in m.get("top", []):
                    if t.get("subject") in plan:
                        t["subject"], touched = plan[t["subject"]], True
        if touched:
            changed[job_id] = result
    print(f"{len(changed)} uploads mention these people.")
    if not apply:
        print("Nothing changed. Run again with --apply to rename.")
        return

    backup = store.backups / f"rename-{datetime.now():%Y%m%d-%H%M%S}"
    backup.mkdir(parents=True)
    for path in (store.gallery_path, store.names_path):
        if path.exists():
            shutil.copy2(path, backup / path.name)
    for job_id in changed:
        shutil.copy2(store.jobs / job_id / "result.json", backup / f"{job_id}.result.json")

    for entry in gallery.entries:
        entry["name"] = plan.get(entry["name"], entry["name"])
    store.save_gallery(gallery)
    names = store.names()
    store.names_path.write_text(json.dumps({plan.get(k, k): v for k, v in names.items()}, indent=2))
    for job_id, result in changed.items():
        store.write_result(job_id, result)
    print(f"Renamed {len(plan)} people. Backup in {backup}")


if __name__ == "__main__":
    main("--apply" in sys.argv[1:])