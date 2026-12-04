"""Numbers for the Reports page, and the eye picture export."""

import io
import zipfile
from statistics import median
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from backend.jobs import Engine
    from backend.store import DemoStore


def _video_row(job, store: "DemoStore") -> dict:
    r = job.result
    people = r["people"]
    length = r.get("full_video_s") or r["video_s"]
    return {
        "id": job.id, "code": job.code, "title": job.title or job.filename, "location": job.location,
        "created": job.created, "video_s": length, "processing_s": r["processing_s"],
        "speed": round(length / r["processing_s"], 2) if r["processing_s"] else None,
        "tracked": len(people), "with_eyes": sum(1 for p in people if p["captures"]),
        "pictures": sum(len(p["captures"]) for p in people),
        "saved": sum(1 for p in people if p["subject"]),
        "recognized": sum(1 for p in people if not p["subject"] and (p.get("match") or {}).get("matched")),
        "eye_data": store.has_templates(job.id),
    }


def build(engine: "Engine", store: "DemoStore") -> dict:
    """Totals, one row per video, one row per saved ID, and every best match score."""
    jobs = sorted((j for j in engine.jobs.values() if j.result is not None), key=lambda j: j.created)
    videos = [_video_row(j, store) for j in jobs]

    scores = []
    for job in jobs:
        for p in job.result["people"]:
            m = p.get("match") or {}
            if m.get("score") is not None:
                scores.append({"code": job.code, "person": p["person"], "score": m["score"], "matched": bool(m.get("matched"))})

    people = []
    gallery = store.load_gallery()
    for subject in gallery.names:
        seen = engine.seen(subject)
        matched = [s["score"] for s in seen if s["score"] is not None]
        people.append({
            "subject": subject, "enrollments": sum(1 for e in gallery.entries if e["name"] == subject),
            "seen": len(seen), "first": seen[0]["created"] if seen else None, "last": seen[-1]["created"] if seen else None,
            "videos": [s["code"] for s in seen], "locations": sorted({s["location"] for s in seen if s["location"]}),
            "best_score": max(matched) if matched else None,
        })
    people.sort(key=lambda p: p["last"] or "", reverse=True)

    total_video = sum(v["video_s"] for v in videos)
    total_proc = sum(v["processing_s"] for v in videos)
    return {
        "match_line": round(engine.match_line, 4),
        "totals": {
            "videos": len(videos), "tracked": sum(v["tracked"] for v in videos),
            "with_eyes": sum(v["with_eyes"] for v in videos), "pictures": sum(v["pictures"] for v in videos),
            "saved_ids": len(people), "recognized": sum(v["recognized"] for v in videos),
            "matched": sum(1 for s in scores if s["matched"]), "checked": len(scores),
            "speed": round(total_video / total_proc, 2) if total_proc else None,
            "median_score": round(median(s["score"] for s in scores), 4) if scores else None,
        },
        "videos": videos, "people": people, "scores": scores,
    }


def eyes_zip(engine: "Engine", store: "DemoStore") -> bytes:
    """Every kept eye picture and iris map, in one folder per video and person."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for job in sorted(engine.jobs.values(), key=lambda j: j.created):
            for p in (job.result or {}).get("people", []):
                folder = f"{job.code}/P{p['person']:02d}{'_' + p['subject'] if p['subject'] else ''}"
                for c in p["captures"]:
                    for url in (c["image"], c["iris"]):
                        path = store.jobs / job.id / "captures" / url.rsplit("/", 1)[-1]
                        if path.exists():
                            z.write(path, f"{folder}/{path.name}")
    return buf.getvalue()