"""Runs Match again for every person who was matched before, with the current rules.

Old match results keep the verdict they got when they were matched, so after the decide rule or the
saved people change, they can disagree with what Match says now. Only match results change; saved
IDs, names and the gallery stay as they are.

Stop the app server first. Shows what would change by default; add --apply to write it. Every
result.json it rewrites is copied to backups/rematch-<time>/ first.

Run: python -m backend.rematch_all [--apply]
"""

import shutil
import sys
from datetime import datetime

from backend.offline import OfflineEngine, app_store


def verdict(m: dict | None) -> str:
    if not m:
        return "not matched"
    if m.get("matched"):
        return f"match {m['best']}"
    if m.get("decidable") is False:
        return "too small to decide"
    return "no match"


def main(apply: bool):
    cfg, store = app_store(read_only=not apply)
    engine = OfflineEngine(cfg, store)
    jobs = sorted(engine.jobs.values(), key=lambda j: j.created)
    todo = [(j, p) for j in jobs for p in j.result["people"] if p.get("match") and p["captures"]]
    if not todo:
        print("Nobody has been matched yet.")
        return

    backup = store.backups / f"rematch-{datetime.now():%Y%m%d-%H%M%S}"
    if apply:
        backup.mkdir(parents=True)
        for job_id in {j.id for j, _ in todo}:
            shutil.copy2(store.jobs / job_id / "result.json", backup / f"{job_id}.result.json")

    changed = 0
    for job, p in todo:
        before = verdict(p["match"])
        try:
            after = verdict(engine.match(job.id, p["person"])["match"])
        except (LookupError, ValueError) as err:
            print(f"{job.code} P{p['person']:02d}: skipped, {err}")
            continue
        if after != before:
            changed += 1
            print(f"{job.code} P{p['person']:02d}: {before} -> {after}")

    print(f"\n{len(todo)} people checked, {changed} verdicts {'changed' if apply else 'would change'}.")
    if apply:
        print(f"Backups in {backup}. Start the app server again.")
    else:
        print("Nothing changed. Run again with --apply to write the new results.")


if __name__ == "__main__":
    main("--apply" in sys.argv[1:])