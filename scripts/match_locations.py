"""Matches people seen at one ChokePoint location to people seen at another.

Builds one template per eye for every tracked person at location 1 from their eye
captures, then searches them for every tracked person at location 2. Each person at
location 1 gets an ARGUS subject ID. A person at location 2 takes the subject ID of
their best match when the score passes the model's threshold, and a new subject ID
otherwise. Ground-truth person IDs are used only to score the result.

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
    next_id = len(loc1) + 1
    known_people = {info["person"] for info in loc1.values() if info["person"]}

    rows = []
    for track, info in sorted(loc2.items()):
        ranked = gallery.match(info["templates"], top_k=None)
        best = ranked[0]
        accepted = threshold is not None and best.score >= threshold
        if accepted:
            sid = best.name
        else:
            sid = f"S{next_id:03d}"
            next_id += 1
        match_track = subject[best.name]
        true = info["person"]
        true_rank = next((k + 1 for k, m in enumerate(ranked) if loc1[subject[m.name]]["person"] == true),
                         None) if true else None
        rows.append({
            "subject_id": sid,
            "location2_track": track, "location2_seen_s": f"{info['first']:.1f}-{info['last']:.1f}",
            "best_location1_subject": best.name, "location1_track": match_track,
            "location1_seen_s": f"{loc1[match_track]['first']:.1f}-{loc1[match_track]['last']:.1f}",
            "score": round(best.score, 4),
            "margin": round(best.score - ranked[1].score, 4) if len(ranked) > 1 else None,
            "decision": "same person" if accepted else "new person",
            "true_person_location2": true,
            "true_person_location1": loc1[match_track]["person"],
            "evaluated": bool(true) and true in known_people,
            "best_is_correct": bool(true) and loc1[match_track]["person"] == true,
            "true_rank": true_rank,
        })
    matches = pd.DataFrame(rows)

    ev = matches[matches["evaluated"]]
    acc = ev[ev["decision"] == "same person"]
    summary = {
        "location1": args.location1, "location2": args.location2, "model": str(model_dir),
        "threshold": threshold,
        "people_location1": len(loc1), "people_location2": len(loc2),
        "evaluated_pairs": len(ev),
        "rank1": round(float(ev["best_is_correct"].mean()), 4) if len(ev) else None,
        "rank5": round(float((ev["true_rank"] <= 5).mean()), 4) if len(ev) else None,
        "accepted": len(acc),
        "accepted_correct": int(acc["best_is_correct"].sum()),
        "accepted_wrong": int((~acc["best_is_correct"]).sum()),
        "missed_same_person": int((ev["decision"] == "new person").sum()),
        "median_true_rank": float(ev["true_rank"].median()) if len(ev) else None,
    }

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

    show = matches[["subject_id", "location1_track", "location2_track", "score", "margin", "decision",
                    "true_person_location1", "true_person_location2", "best_is_correct", "true_rank"]]
    print(f"Location 1: {args.location1} ({len(loc1)} people)   Location 2: {args.location2} ({len(loc2)} people)")
    print(f"Threshold from the model: {threshold}")
    print(show.to_string(index=False))
    print(f"\nRank-1 (best match is the right person): {summary['rank1']}")
    print(f"Rank-5: {summary['rank5']}   median rank of the right person: {summary['median_true_rank']}")
    print(f"Accepted as same person: {summary['accepted']} "
          f"({summary['accepted_correct']} right, {summary['accepted_wrong']} wrong); "
          f"same person missed: {summary['missed_same_person']}")
    print(f"Saved {out_dir}")


if __name__ == "__main__":
    main()