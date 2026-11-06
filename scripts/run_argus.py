"""Runs ARGUS on one video as one location: track, capture, check the iris, identify, match.

People matched to a subject found at an earlier location keep that subject ID; everyone
else becomes a new subject and is added to the subject gallery for the next location.
On a ChokePoint sequence, tracks are labeled with ground truth from score_tracking and
the run is scored.

Output: outputs/runs/<location>/people.csv, decisions.csv, boxes.csv, captures/, rejected/,
summary.json

Examples:
  python -m scripts.run_argus --sequence P1E_S1_C1 --location portal1_entry --reset
  python -m scripts.run_argus --sequence P1L_S1_C1 --location portal1_leave --match-line 0.5888
  python -m scripts.run_argus --video clip.mp4 --location building_a --profile outputs/profiles/ravdess.yaml
"""

import argparse
import json
from pathlib import Path

import cv2
import pandas as pd
import torch

from models.encoder import Encoder
from pipeline.argus import ArgusRun
from pipeline.capture import SIDES
from pipeline.config import load_config, pipeline_config, profile_path, resolve_path
from pipeline.frames import VideoSource, sample_frames
from pipeline.gallery import Gallery
from scripts.capture_chokepoint import track_people


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", help="video file")
    source.add_argument("--sequence", help="ChokePoint sequence, e.g. P1E_S1_C1")
    parser.add_argument("--location", required=True, help="name of this location")
    parser.add_argument("--gallery", default="~/argus-gallery/subjects.npz", help="subjects across locations")
    parser.add_argument("--reset", action="store_true", help="start a new subject gallery")
    parser.add_argument("--match-line", type=float, help="default: the model's validation threshold")
    parser.add_argument("--profile", help="quality profile (default: the sequence's ChokePoint profile)")
    parser.add_argument("--max-seconds", type=float, help="default: the whole video")
    parser.add_argument("--model", help="model folder (default: live.yaml model_dir)")
    args = parser.parse_args()

    live, track_cfg, data_cfg = load_config("live"), load_config("tracking"), load_config("datasets")
    torch.set_num_threads(live["threads"])
    encoder = Encoder.from_checkpoint(resolve_path(args.model or live["model_dir"]) / "embedder.pt", live["device"])
    match_line = args.match_line if args.match_line is not None else encoder.threshold

    profile = Path(args.profile) if args.profile else None
    labels_truth = {}
    if args.sequence:
        folder = resolve_path(data_cfg["paths"]["work_dir"]) / "chokepoint" / args.sequence
        if not folder.exists():
            raise SystemExit(f"No frames at {folder}. Run track_chokepoint on {args.sequence} first.")
        frames = sample_frames(VideoSource(folder, track_cfg["chokepoint"]["fps"]), track_cfg["sample_fps"])
        if profile is None and profile_path(data_cfg, f"chokepoint_{args.sequence}").exists():
            profile = profile_path(data_cfg, f"chokepoint_{args.sequence}")
        labels_truth = track_people(resolve_path(track_cfg["output_dir"]) / args.sequence)
    else:
        frames = sample_frames(args.video, track_cfg["sample_fps"])
    cfg = pipeline_config(resolve_path(profile) if profile else None)

    gallery_path = resolve_path(args.gallery)
    labels_path = gallery_path.with_suffix(".labels.json")
    if args.reset:
        gallery_path.unlink(missing_ok=True)
        labels_path.unlink(missing_ok=True)
    gallery = Gallery.load(gallery_path)
    subject_truth = json.loads(labels_path.read_text()) if labels_path.exists() else {}
    known_before = set(gallery.names)

    argus = ArgusRun(cfg, track_cfg, encoder, gallery, match_line)
    result = argus.run(frames, args.location, args.max_seconds)
    people = result["people"]

    out = resolve_path("outputs/runs") / args.location
    out.mkdir(parents=True, exist_ok=True)
    rejected_count = pd.DataFrame(result["decisions"])
    if len(rejected_count):
        eye_rows = rejected_count[rejected_count["side"].isin(SIDES) & ~rejected_count["accepted"]]
        rejected_count = eye_rows.groupby("person").size().to_dict()
    else:
        rejected_count = {}

    rows, boxes = [], []
    for p in sorted(people.values(), key=lambda p: p.pid):
        truth = labels_truth.get(p.pid, "")
        for side in SIDES:
            for rank, c in enumerate(p.session.captures[side]):
                folder = out / "captures" / f"person_{p.pid:03d}"
                folder.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(folder / f"{c.frame_index:08d}_{side}_{rank}.png"), c.crop)
        for r in p.rejected:
            folder = out / "rejected" / f"person_{p.pid:03d}"
            folder.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(folder / f"{r['frame']:08d}_{r['side']}.png"), r["crop"])
        boxes += [{"person": p.pid, "t": round(b[0], 3), "frame": b[1], "x1": b[2], "y1": b[3],
                   "x2": b[4], "y2": b[5]} for b in p.boxes]
        if p.status == "new subject" and truth:
            subject_truth[p.subject] = truth
        best_truth = subject_truth.get(p.best, "") if p.best in known_before else ""
        correct = None
        if truth and p.status == "matched":
            correct = best_truth == truth
        elif truth and p.status == "new subject":
            correct = truth not in {subject_truth.get(s) for s in known_before}
        rows.append({
            "person": p.pid, "subject": p.subject, "status": p.status,
            "score": None if p.score is None else round(p.score, 4), "best_match": p.best,
            "first_s": round(p.first, 2), "last_s": round(p.last, 2), "captures": len(p.captures),
            "eyes_rejected": int(rejected_count.get(p.pid, 0)),
            "top5": "; ".join(f"{n} {s}" for n, s in p.top),
            "ground_truth": truth, "best_match_truth": best_truth, "correct": correct,
        })
    table = pd.DataFrame(rows)
    table.to_csv(out / "people.csv", index=False)
    pd.DataFrame(result["decisions"]).to_csv(out / "decisions.csv", index=False)
    pd.DataFrame(boxes).to_csv(out / "boxes.csv", index=False)
    gallery.save(gallery_path)
    labels_path.write_text(json.dumps(subject_truth, indent=2))

    n, sec = max(result["frames"], 1), result["seconds"]
    per_frame = {k: round(1000 * sec.get(k, 0.0) / n, 1) for k in ("read", "track", "eyes", "check")}
    scored = table[table["correct"].notna()] if len(table) else table
    matched = table[table["status"] == "matched"] if len(table) else table
    summary = {
        "location": args.location, "source": args.video or args.sequence, "match_line": round(match_line, 4),
        "frames": result["frames"], "video_s": round(result["video_s"], 1),
        "processing_s": round(result["total_s"], 1),
        "real_time_factor": round(result["video_s"] / max(result["total_s"], 1e-6), 2),
        "ms_per_frame": per_frame,
        "embed_ms_total": round(1000 * sec.get("embed", 0.0), 1),
        "match_ms_total": round(1000 * sec.get("match", 0.0), 2),
        "people_tracked": len(table),
        "no_usable_eye": int((table["status"] == "no usable eye").sum()) if len(table) else 0,
        "matched": len(matched),
        "new_subjects": int((table["status"] == "new subject").sum()) if len(table) else 0,
        "subjects_known_before": len(known_before),
        "scored_people": len(scored),
        "correct": int(scored["correct"].astype(bool).sum()) if len(scored) else 0,
        "matched_correct": int(matched["correct"].fillna(False).astype(bool).sum()) if len(matched) else 0,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    show = ["person", "subject", "status", "score", "best_match", "captures", "eyes_rejected",
            "ground_truth", "best_match_truth", "correct"]
    print(table[show].to_string(index=False) if len(table) else "No people tracked")
    print(f"\n{args.location}: {summary['people_tracked']} people tracked, {summary['no_usable_eye']} with no usable eye, "
          f"{summary['matched']} matched ({summary['matched_correct']} right), "
          f"{summary['new_subjects']} new subjects; match line {summary['match_line']}")
    if summary["scored_people"]:
        print(f"Ground truth: {summary['correct']} of {summary['scored_people']} decisions right")
    print(f"Speed: {summary['frames']} frames, {summary['video_s']} s of video in {summary['processing_s']} s "
          f"({summary['real_time_factor']}x real time); ms per frame {per_frame}")
    print(f"Saved {out}; gallery has {len(gallery.names)} subjects")


if __name__ == "__main__":
    main()