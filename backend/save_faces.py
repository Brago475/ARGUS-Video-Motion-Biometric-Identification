"""Adds a face picture to each person in videos processed before faces were saved.

For every person with kept eyes and no face yet, takes the head box closest to their best eye
picture, cuts the face from the video and saves it as faces/<person>.jpg in that video's folder,
then adds "face" to its result.json. Nothing else changes. Each result.json it changes is copied
to backups/faces-<time>/ first.

Shows the plan by default; add --apply to make the change. Restart the app server afterward so it
reads the new results.

Run: python -m backend.save_faces [--apply]
"""

import os
import shutil
import sys
from datetime import datetime

import cv2

from backend.jobs import FACE_JPEG, face_crop
from backend.store import DemoStore
from pipeline.config import load_config


def main(apply: bool):
    cfg = load_config("app")
    if os.environ.get("ARGUS_DATA_DIR"):
        cfg["data_dir"] = os.environ["ARGUS_DATA_DIR"]
    store = DemoStore(cfg)
    backup = store.backups / f"faces-{datetime.now():%Y%m%d-%H%M%S}"
    total = 0

    for job_id in store.job_ids():
        result = store.read_result(job_id)
        video = next((store.jobs / job_id).glob("video.*"), None)
        if not result or video is None:
            continue
        todo = [p for p in result["people"] if p["captures"] and not p.get("face")]
        if not todo:
            continue
        heads = [e for e in store.read_events(job_id) if e.get("type") == "eye" and e.get("face")]
        cap = cv2.VideoCapture(str(video))
        added = 0
        for p in todo:
            mine = [e for e in heads if e["person"] == p["person"]]
            if not mine:
                continue
            best_t = p["captures"][0]["t"]
            head = min(mine, key=lambda e: abs(e["t"] - best_t))
            if apply:
                cap.set(cv2.CAP_PROP_POS_MSEC, head["t"] * 1000)
                ok, image = cap.read()
                if not ok:
                    continue
                folder = store.jobs / job_id / "faces"
                folder.mkdir(exist_ok=True)
                name = f"{p['person']:03d}.jpg"
                cv2.imwrite(str(folder / name), face_crop(image, head["face"]), FACE_JPEG)
                p["face"] = f"/media/{job_id}/faces/{name}"
            added += 1
        cap.release()
        if not added:
            continue
        total += added
        print(f"{job_id}: {added} of {len(todo)} people {'given a face' if apply else 'can get a face'}")
        if apply:
            backup.mkdir(parents=True, exist_ok=True)
            shutil.copy2(store.jobs / job_id / "result.json", backup / f"{job_id}.json")
            store.write_result(job_id, result)

    if not total:
        print("Every person with kept eyes already has a face picture.")
    elif apply:
        print(f"Done: {total} faces saved. Backups in {backup}. Restart the app server.")
    else:
        print(f"{total} faces can be saved. Run again with --apply to save them.")


if __name__ == "__main__":
    main("--apply" in sys.argv[1:])