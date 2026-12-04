"""Finds people saved more than once and merges each group into one saved ID.

Two saved IDs are counted as the same person when their closest pair of saved videos scores at or
above the match line and the app can decide for that pair (irises big enough, or a score at or above
sure_score). Each group keeps its oldest ID; the other IDs' saved videos, names and mentions in
results move to it.

Stop the app server first. Shows the groups by default; add --apply to merge them. Before changing
anything it copies gallery.npz, names.json and every result.json it touches into
backups/merge-<time>/. Afterward run python -m backend.rematch_all so match results use the merged IDs.

Run: python -m backend.merge_ids [--apply]
"""

import json
import shutil
import sys
from collections import defaultdict
from datetime import datetime

import numpy as np

from backend.offline import OfflineEngine, app_store
from backend.store import parse_source


def pair_score(a: list[dict], b: list[dict]) -> float | None:
    """Best score over every saved video of one ID against every saved video of the other."""
    best = None
    for ea in a:
        for eb in b:
            sides = [float(np.dot(v, eb["templates"][s])) for s, v in ea["templates"].items() if s in eb["templates"]]
            if sides:
                score = float(np.mean(sides))
                best = score if best is None else max(best, score)
    return best


def main(apply: bool):
    cfg, store = app_store(read_only=not apply)
    engine = OfflineEngine(cfg, store)
    gallery = store.load_gallery()
    by_id: dict[str, list[dict]] = defaultdict(list)
    for entry in gallery.entries:
        by_id[entry["name"]].append(entry)

    def where(entry: dict) -> str:
        job_id, person = parse_source(entry["source"])
        job = engine.jobs.get(job_id)
        return f"{job.code} P{person:02d}" if job and person is not None else "deleted video"

    def born(sid: str) -> str:
        dates = [engine.jobs[j].created for j, _ in (parse_source(e["source"]) for e in by_id[sid]) if j in engine.jobs]
        return min(dates, default="9999")

    px = {sid: max((engine._source_px(e["source"]) for e in entries), default=0.0) for sid, entries in by_id.items()}
    ids = sorted(by_id)
    parent = {sid: sid for sid in ids}

    def root(sid: str) -> str:
        while parent[sid] != sid:
            parent[sid] = parent[parent[sid]]
            sid = parent[sid]
        return sid

    scores = {}
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            score = pair_score(by_id[a], by_id[b])
            if score is not None and score >= engine.match_line and engine.decidable(px[a], px[b], score):
                scores[(a, b)] = score
                parent[root(b)] = root(a)

    groups: dict[str, list[str]] = defaultdict(list)
    for sid in ids:
        groups[root(sid)].append(sid)
    groups = {k: v for k, v in groups.items() if len(v) > 1}
    if not groups:
        print(f"No duplicates among {len(ids)} saved IDs.")
        return

    plan = {}
    for members in groups.values():
        keep = min(members, key=lambda s: (born(s), s))
        print(f"\nKeep {keep} (saved from {', '.join(where(e) for e in by_id[keep])})")
        for sid in sorted(m for m in members if m != keep):
            plan[sid] = keep
            pair = (min(sid, keep), max(sid, keep))
            score = f"score {scores[pair]:.4f}" if pair in scores else "same group"
            print(f"  merge {sid} (saved from {', '.join(where(e) for e in by_id[sid])}), {score}")
    print(f"\nIDs to merge: {len(plan)}. Groups: {len(groups)}. Saved IDs left after merging: {len(ids) - len(plan)}.")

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
                top = {}
                for t in m.get("top", []):
                    if t.get("subject") in plan:
                        t["subject"], touched = plan[t["subject"]], True
                    if t["subject"] not in top or t["score"] > top[t["subject"]]["score"]:
                        top[t["subject"]] = t
                m["top"] = sorted(top.values(), key=lambda t: t["score"], reverse=True)
        if touched:
            changed[job_id] = result
    print(f"{len(changed)} uploads mention the merged IDs.")
    if not apply:
        print("Nothing changed. Run again with --apply to merge.")
        return

    backup = store.backups / f"merge-{datetime.now():%Y%m%d-%H%M%S}"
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
    for old, keep in plan.items():
        if names.get(old) and not names.get(keep):
            names[keep] = names[old]
        names.pop(old, None)
    store.names_path.write_text(json.dumps(names, indent=2))
    for job_id, result in changed.items():
        store.write_result(job_id, result)
    print(f"Merged. Backup in {backup}. Now run python -m backend.rematch_all --apply.")


if __name__ == "__main__":
    main("--apply" in sys.argv[1:])