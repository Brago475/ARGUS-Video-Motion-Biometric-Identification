"""Matches people seen at one ChokePoint location to people seen at another.

Builds one template per eye for every tracked person at location 1 from their eye
captures, then searches them for every tracked person at location 2. Scores are also
adjusted for how similar each location-1 person is to everyone else at location 1, so a
generic-looking template cannot become the top match for everyone. The adjustment uses
location 1 only.

Each person at location 1 gets an ARGUS subject ID. A person at location 2 takes the
subject ID of their best adjusted match when the raw score passes the model's threshold,
and a new subject ID otherwise. Ground-truth person IDs are used only to score the result.

Output: outputs/matching/<location1>__<location2>/matches.csv, subjects.csv, summary.json

Example: python -m scripts.match_locations --location1 P1E_S1_C1 --location2 P1L_S1_C1
"""

import argparse
import json

import cv2
import numpy as np
import pandas as pd
import torch

from models.encoder import Encoder
from pipeline.capture import SIDES
from pipeline.config import load_config, resolve_path
from pipeline.gallery import Gallery
from pipeline.identify import make_templates


def load_location(sequence: str, captures_root, tracking_root, encoder) -> dict:
    """Templates, ground-truth person, and time in view for each track with captures."""
    folder = captures_root / sequence
    manifest = pd.read_csv(folder / "manifest.csv", dtype={"person": str})
    manifest["person"] = manifest["person"].fillna("")
    times = pd.read_csv(tracking_root / sequence / "tracks.csv").groupby("id")["t"].agg(["min", "max"])

    tracks = {}
    for track, rows in manifest.groupby("track"):
        crops = {side: [cv2.imread(str(folder / p)) for p in rows[rows["side"] == side]["path"]]
                 for side in SIDES}
        templates = make_templates({side: encoder.embed(c) for side, c in crops.items() if c})
        if not templates:
            continue
        tracks[int(track)] = {
            "person": rows["person"].iloc[0], "templates": templates, "captures": len(rows),
            "first": float(times.loc[track, "min"]), "last": float(times.loc[track, "max"]),
        }
    return tracks


def gallery_norms(gallery: Gallery) -> dict[str, tuple[float, float]]:
    """Mean and spread of each entry's scores against the other entries in the same gallery."""
    norms = {}
    for entry in gallery.entries:
        others = [m.score for m in gallery.match(entry["templates"], top_k=None) if m.name != entry["name"]]
        norms[entry["name"]] = (float(np.mean(others)), float(np.std(others)) + 1e-6)
    return norms


def rank_of(ranked: list, people: dict, true: str) -> int | None:
    if not true:
        return None
    return next((k + 1 for k, (name, _) in enumerate(ranked) if people[name] == true), None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--location1", default="P1E_S1_C1")
    parser.add_argument("--location2", default="P1L_S1_C1")
    parser.add_argument("--model", help="model folder (default: live.yaml model_dir)")
    args = parser.parse_args()

    live = load_config("live")
    track_cfg = load_config("tracking")
    torch.set_num_threads(live["threads"])
    model_dir = resolve_path(args.model or live["model_dir"])
    encoder = Encoder.from_checkpoint(model_dir / "embedder.pt", live["device"])
    threshold = encoder.threshold

    captures_root = resolve_path(track_cfg["capture"]["output_dir"])
    tracking_root = resolve_path(track_cfg["output_dir"])
    loc1 = load_location(args.location1, captures_root, tracking_root, encoder)
    loc2 = load_location(args.location2, captures_root, tracking_root, encoder)

    gallery, subject = Gallery(), {}
    for i, (track, info) in enumerate(sorted(loc1.items()), start=1):
        subject[f"S{i:03d}"] = track
        gallery.enroll(f"S{i:03d}", info["templates"], source=f"{args.location1}:track_{track}")
    people = {sid: loc1[track]["person"] for sid, track in subject.items()}
    norms = gallery_norms(gallery)
    next_id = len(loc1) + 1
    known_people = {p for p in people.values() if p}

    rows = []
    for track, info in sorted(loc2.items()):
        raw = [(m.name, m.score) for m in gallery.match(info["templates"], top_k=None)]
        adjusted = sorted(((name, (s - norms[name][0]) / norms[name][1]) for name, s in raw),
                          key=lambda x: x[1], reverse=True)
        raw_score = dict(raw)
        best, best_adj = adjusted[0]
        accepted = threshold is not None and raw_score[best] >= threshold
        if accepted:
            sid = best
        else:
            sid = f"S{next_id:03d}"
            next_id += 1
        match_track = subject[best]
        true = info["person"]
        rows.append({
            "subject_id": sid,
            "location2_track": track, "location2_seen_s": f"{info['first']:.1f}-{info['last']:.1f}",
            "best_location1_subject": best, "location1_track": match_track,
            "location1_seen_s": f"{loc1[match_track]['first']:.1f}-{loc1[match_track]['last']:.1f}",
            "score": round(raw_score[best], 4), "adjusted": round(best_adj, 3),
            "margin": round(best_adj - adjusted[1][1], 3) if len(adjusted) > 1 else None,
            "decision": "same person" if accepted else "new person",
            "true_person_location2": true, "true_person_location1": people[best],
            "evaluated": bool(true) and true in known_people,
            "best_is_correct": bool(true) and people[best] == true,
            "true_rank": rank_of(adjusted, people, true),
            "true_rank_raw": rank_of(raw, people, true),
        })
    matches = pd.DataFrame(rows)

    ev = matches[matches["evaluated"]]
    acc = ev[ev["decision"] == "same person"]
    summary = {
        "location1": args.location1, "location2": args.location2, "model": str(model_dir),
        "threshold": threshold, "threshold_note": "from the model's validation data, not tuned for this camera",
        "people_location1": len(loc1), "people_location2": len(loc2), "evaluated_pairs": len(ev),
        "rank1_raw": round(float((ev["true_rank_raw"] == 1).mean()), 4) if len(ev) else None,
        "rank5_raw": round(float((ev["true_rank_raw"] <= 5).mean()), 4) if len(ev) else None,
        "rank1": round(float((ev["true_rank"] == 1).mean()), 4) if len(ev) else None,
        "rank5": round(float((ev["true_rank"] <= 5).mean()), 4) if len(ev) else None,
        "median_true_rank": float(ev["true_rank"].median()) if len(ev) else None,
        "times_top_match_max": int(matches["best_location1_subject"].value_counts().max()),
        "accepted": len(acc),
        "accepted_correct": int(acc["best_is_correct"].sum()),
        "accepted_wrong": int((~acc["best_is_correct"]).sum()),
        "missed_same_person": int((ev["decision"] == "new person").sum()),
    }
    summary.pop("most_chosen_raw")
    summary["times_top_match_max"] = int(matches["best_location1_subject"].value_counts().max())

    subjects = []
    for sid, track in subject.items():
        later = matches[matches["subject_id"] == sid]
        subjects.append({
            "subject_id": sid,
            "location1": f"{args.location1} track {track} ({loc1[track]['first']:.1f}-{loc1[track]['last']:.1f} s)",
            "location2": "; ".join(f"{args.location2} track {r.location2_track} ({r.location2_seen_s} s)"
                                   for r in later.itertuples()) or "not seen",
        })
    for r in matches[matches["decision"] == "new person"].itertuples():
        subjects.append({"subject_id": r.subject_id, "location1": "not seen",
                         "location2": f"{args.location2} track {r.location2_track} ({r.location2_seen_s} s)"})

    out_dir = resolve_path("outputs/matching") / f"{args.location1}__{args.location2}"
    out_dir.mkdir(parents=True, exist_ok=True)
    matches.to_csv(out_dir / "matches.csv", index=False)
    pd.DataFrame(subjects).to_csv(out_dir / "subjects.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    show = matches[["subject_id", "location1_track", "location2_track", "score", "adjusted", "decision",
                    "true_person_location1", "true_person_location2", "best_is_correct",
                    "true_rank", "true_rank_raw"]]
    print(f"Location 1: {args.location1} ({len(loc1)} people)   Location 2: {args.location2} ({len(loc2)} people)")
    print(f"Threshold: {threshold} ({summary['threshold_note']})")
    print(show.to_string(index=False))
    print(f"\n                 raw     adjusted")
    print(f"Rank-1:          {summary['rank1_raw']:<8} {summary['rank1']}")
    print(f"Rank-5:          {summary['rank5_raw']:<8} {summary['rank5']}")
    print(f"Most times one person was the top match: {summary['times_top_match_max']}")
    print(f"Accepted as same person: {summary['accepted']} "
          f"({summary['accepted_correct']} right, {summary['accepted_wrong']} wrong); "
          f"same person missed: {summary['missed_same_person']}")
    print(f"Saved {out_dir}")


if __name__ == "__main__":
    main()