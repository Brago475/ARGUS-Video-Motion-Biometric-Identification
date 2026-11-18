"""Matches people seen at one ChokePoint location to people seen at another.

Builds one template per eye for every tracked person at location 1 from their eye
captures, then searches them for every tracked person at location 2. People with no
usable eye at a location are not matched and are counted as rejected. The raw score
decides; an adjusted score (each location-1 person's score against how similar they are
to everyone else at location 1) is saved for reference.

The match line is the model's validation threshold, or with --calibrate, the score that
lets through only a set share of wrong-person scores on other location pairs. The
calibration pairs must not include the pair being tested.

Each person at location 1 gets an ARGUS subject ID. A person at location 2 takes the
subject ID of their best match when its score passes the match line, and a new subject ID
otherwise. Ground-truth person IDs are used only to score the result.

--captures-dir reads crops from another captures folder (for example a deblurred copy);
--matching-dir keeps those results and their calibration apart from the originals.

Output: <matching-dir>/<location1>__<location2>/matches.csv, scores.csv, subjects.csv, summary.json

Example: python -m scripts.match_locations --location1 P1E_S1_C1 --location2 P1L_S1_C1 \
             --calibrate P1E_S2_C2__P1L_S2_C2
"""

import argparse
import json
from pathlib import Path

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


def location_counts(sequence: str, captures_root) -> dict:
    """Tracks and real people at a location, and how many had a usable eye."""
    t = pd.read_csv(captures_root / sequence / "tracks.csv", dtype={"person": str})
    t["person"] = t["person"].fillna("")
    usable = t["usable"] if "usable" in t else t["captures"] > 0
    real = t[t["person"] != ""]
    return {"tracks": len(t), "tracks_usable": int(usable.sum()),
            "people": int(real["person"].nunique()),
            "people_usable": int(real[usable[real.index]]["person"].nunique())}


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


def calibrated_line(pairs: list[str], far: float, matching_root: Path) -> tuple[float, str]:
    """Score that lets through `far` of the wrong-person scores saved for the given pairs."""
    frames = []
    for pair in pairs:
        path = matching_root / pair / "scores.csv"
        if not path.exists():
            raise SystemExit(f"No scores for {pair} in {matching_root}. Run match_locations on that pair first.")
        frames.append(pd.read_csv(path))
    scores = pd.concat(frames)
    wrong = scores[scores["labeled"] & ~scores["genuine"]]["score"]
    if wrong.empty:
        raise SystemExit("No labeled wrong-person scores in the calibration pairs.")
    line = float(np.quantile(wrong, 1 - far))
    return line, f"set on {', '.join(pairs)} so {far:.1%} of {len(wrong)} wrong-person scores pass"


def share(n: int, d: int):
    return round(n / d, 4) if d else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--location1", default="P1E_S1_C1")
    parser.add_argument("--location2", default="P1L_S1_C1")
    parser.add_argument("--model", help="model folder (default: live.yaml model_dir)")
    parser.add_argument("--calibrate", nargs="+", help="location pairs (loc1__loc2) that set the match line")
    parser.add_argument("--far", type=float, default=0.01, help="share of wrong-person scores allowed through")
    parser.add_argument("--captures-dir", help="captures folder (default: tracking.yaml capture output_dir)")
    parser.add_argument("--matching-dir", default="outputs/matching", help="where results are saved and read")
    args = parser.parse_args()
    pair = f"{args.location1}__{args.location2}"
    if args.calibrate and pair in args.calibrate:
        raise SystemExit("The tested pair cannot be used to set its own match line.")

    live = load_config("live")
    track_cfg = load_config("tracking")
    torch.set_num_threads(live["threads"])
    model_dir = resolve_path(args.model or live["model_dir"])
    matching_root = resolve_path(args.matching_dir)
    encoder = Encoder.from_checkpoint(model_dir / "embedder.pt", live["device"])
    if args.calibrate:
        threshold, note = calibrated_line(args.calibrate, args.far, matching_root)
    else:
        threshold, note = encoder.threshold, "from the model's validation data, not tuned for this camera"

    captures_root = resolve_path(args.captures_dir or track_cfg["capture"]["output_dir"])
    tracking_root = resolve_path(track_cfg["output_dir"])
    loc1 = load_location(args.location1, captures_root, tracking_root, encoder)
    loc2 = load_location(args.location2, captures_root, tracking_root, encoder)
    counts1 = location_counts(args.location1, captures_root)
    counts2 = location_counts(args.location2, captures_root)

    gallery, subject = Gallery(), {}
    for i, (track, info) in enumerate(sorted(loc1.items()), start=1):
        subject[f"S{i:03d}"] = track
        gallery.enroll(f"S{i:03d}", info["templates"], source=f"{args.location1}:track_{track}")
    people = {sid: loc1[track]["person"] for sid, track in subject.items()}
    norms = gallery_norms(gallery)
    next_id = len(loc1) + 1
    known_people = {p for p in people.values() if p}

    rows, score_rows = [], []
    for track, info in sorted(loc2.items()):
        raw = sorted(((m.name, m.score) for m in gallery.match(info["templates"], top_k=None)),
                     key=lambda x: x[1], reverse=True)
        adjusted = sorted(((name, (s - norms[name][0]) / norms[name][1]) for name, s in raw),
                          key=lambda x: x[1], reverse=True)
        adj_score = dict(adjusted)
        true = info["person"]
        for name, s in raw:
            labeled = bool(true) and bool(people[name])
            score_rows.append({"location2_track": track, "subject": name, "score": round(s, 5),
                               "labeled": labeled, "genuine": labeled and people[name] == true})

        best, best_score = raw[0]
        accepted = threshold is not None and best_score >= threshold
        if accepted:
            sid = best
        else:
            sid = f"S{next_id:03d}"
            next_id += 1
        match_track = subject[best]
        rows.append({
            "subject_id": sid,
            "location2_track": track, "location2_seen_s": f"{info['first']:.1f}-{info['last']:.1f}",
            "best_location1_subject": best, "location1_track": match_track,
            "location1_seen_s": f"{loc1[match_track]['first']:.1f}-{loc1[match_track]['last']:.1f}",
            "score": round(best_score, 4), "adjusted": round(adj_score[best], 3),
            "margin": round(best_score - raw[1][1], 4) if len(raw) > 1 else None,
            "decision": "same person" if accepted else "new person",
            "true_person_location2": true, "true_person_location1": people[best],
            "evaluated": bool(true) and true in known_people,
            "best_is_correct": bool(true) and people[best] == true,
            "true_rank": rank_of(raw, people, true),
            "true_rank_adjusted": rank_of(adjusted, people, true),
        })
    matches = pd.DataFrame(rows)

    ev = matches[matches["evaluated"]]
    acc = matches[matches["decision"] == "same person"]
    acc_right = int((acc["best_is_correct"]).sum())
    absent = matches[(matches["true_person_location2"] != "") & ~matches["evaluated"]]
    summary = {
        "location1": args.location1, "location2": args.location2, "model": str(model_dir),
        "captures_dir": str(captures_root),
        "threshold": round(float(threshold), 4) if threshold is not None else None,
        "threshold_note": note, "far_target": args.far if args.calibrate else None,
        "tracks_location1": counts1["tracks"], "tracks_location2": counts2["tracks"],
        "people_location1": len(loc1), "people_location2": len(loc2),
        "no_usable_eye_location1": counts1["tracks"] - counts1["tracks_usable"],
        "no_usable_eye_location2": counts2["tracks"] - counts2["tracks_usable"],
        "evaluated_pairs": len(ev),
        "rank1_raw": share(int((ev["true_rank"] == 1).sum()), len(ev)),
        "rank5_raw": share(int((ev["true_rank"] <= 5).sum()), len(ev)),
        "rank1": share(int((ev["true_rank"] == 1).sum()), len(ev)),
        "rank5": share(int((ev["true_rank"] <= 5).sum()), len(ev)),
        "rank1_adjusted": share(int((ev["true_rank_adjusted"] == 1).sum()), len(ev)),
        "median_true_rank": float(ev["true_rank"].median()) if len(ev) else None,
        "times_top_match_max": int(matches["best_location1_subject"].value_counts().max()) if len(matches) else 0,
        "accepted": len(acc), "accepted_correct": acc_right, "accepted_wrong": len(acc) - acc_right,
        "precision": share(acc_right, len(acc)),
        "true_accept_rate": share(acc_right, len(ev)),
        "missed_same_person": int((ev["decision"] == "new person").sum()),
        "not_at_location1": len(absent),
        "correct_new_person": int((absent["decision"] == "new person").sum()),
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

    out_dir = matching_root / pair
    out_dir.mkdir(parents=True, exist_ok=True)
    matches.to_csv(out_dir / "matches.csv", index=False)
    pd.DataFrame(score_rows).to_csv(out_dir / "scores.csv", index=False)
    pd.DataFrame(subjects).to_csv(out_dir / "subjects.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    s = summary
    print(f"{args.location1} ({len(loc1)} people with a usable eye of {counts1['tracks']} tracks)  to  "
          f"{args.location2} ({len(loc2)} of {counts2['tracks']})")
    print(f"Match line: {s['threshold']} ({note})")
    print(f"Rank-1 {s['rank1']}  Rank-5 {s['rank5']}  (adjusted Rank-1 {s['rank1_adjusted']}), "
          f"{s['evaluated_pairs']} people seen at both")
    print(f"Accepted as same person: {s['accepted']} ({s['accepted_correct']} right, {s['accepted_wrong']} wrong), "
          f"precision {s['precision']}, true accept rate {s['true_accept_rate']}")
    print(f"Missed: {s['missed_same_person']}   Not at location 1: {s['not_at_location1']} "
          f"({s['correct_new_person']} correctly called new)")
    print(f"Saved {out_dir}")


if __name__ == "__main__":
    main()