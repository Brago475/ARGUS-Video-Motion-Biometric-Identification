"""Scores a saved tracking run against ChokePoint ground truth.

Reads outputs/tracking/<sequence>/tracks.csv and summary.json from track_chokepoint,
and writes score.json, people.csv, and matches.csv next to them.

Example: python -m scripts.score_tracking --sequence P1E_S1_C1
"""

import argparse
import json

import pandas as pd

from pipeline.chokepoint_gt import read_groundtruth
from pipeline.config import drive_root, load_config, resolve_path
from pipeline.track_score import score_sequence

LABELS = {
    "people_in_ground_truth": "People with a visible face",
    "people_found": "People found by a track",
    "coverage": "Face frames with a track on the person",
    "id_switches": "ID switches",
    "people_with_one_id": "People who kept one ID",
    "tracks_total": "Tracks made",
    "tracks_matched": "Tracks matched to a person",
    "tracks_on_two_people": "Tracks that jumped between people",
    "track_purity": "Track frames on the right person",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", default="P1E_S1_C1")
    args = parser.parse_args()

    cfg = load_config("tracking")
    data_cfg = load_config("datasets")
    cp = cfg["chokepoint"]
    run_dir = resolve_path(cfg["output_dir"]) / args.sequence
    if not (run_dir / "tracks.csv").exists():
        raise SystemExit(f"No tracking run for {args.sequence}. "
                         f"Run: python -m scripts.track_chokepoint --sequence {args.sequence}")

    run = json.loads((run_dir / "summary.json").read_text())
    tracks = pd.read_csv(run_dir / "tracks.csv")
    step = max(1, round(cp["fps"] / cfg["sample_fps"]))
    analyzed = set(range(0, run["frames_analyzed"] * step, step))

    gt = read_groundtruth(drive_root(data_cfg) / cp["root"] / cp["groundtruth"], args.sequence)
    summary, people, matches = score_sequence(gt, tracks, analyzed)
    summary = {"sequence": args.sequence, "frames_analyzed": run["frames_analyzed"],
               "seconds_analyzed": run["seconds_analyzed"], **summary}

    (run_dir / "score.json").write_text(json.dumps(summary, indent=2))
    people.to_csv(run_dir / "people.csv", index=False)
    matches.to_csv(run_dir / "matches.csv", index=False)

    print(f"{args.sequence}: {run['frames_analyzed']} frames, {run['seconds_analyzed']:.1f} s")
    for key, label in LABELS.items():
        value = summary[key]
        shown = f"{100 * value:.1f}%" if key in ("coverage", "track_purity") else value
        print(f"  {label}: {shown}")
    print(people.to_string(index=False))
    print(f"Saved {run_dir / 'score.json'}")


if __name__ == "__main__":
    main()