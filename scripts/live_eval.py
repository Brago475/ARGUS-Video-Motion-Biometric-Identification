"""Runs the live pipeline on dataset videos to check accuracy and speed end to end.

Each subject in the chosen split is enrolled from its earliest sampled video
(lowest session, then name), and its other sampled videos are identified
against everyone enrolled. The real gallery file is not touched. Results are
saved to <outputs>/reports/live_eval_<dataset>_<split>.json.

Example: python -m scripts.live_eval --dataset vidtimit --split test --videos 13
"""

import argparse
import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime

from tqdm import tqdm

from loaders.registry import get_loader
from pipeline.config import drive_root, load_config, load_splits, profile_path, resolve_path
from pipeline.gallery import Gallery
from pipeline.identify import load_pipeline


def ratio(n, d):
    return n / d if d else None


def pct(v):
    return f"{100 * v:.2f}%" if v is not None else "-"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--videos", type=int, default=4, help="videos sampled per subject")
    parser.add_argument("--model-dir")
    args = parser.parse_args()

    data_cfg = load_config("datasets")
    live_cfg = load_config("live")
    split = load_splits(data_cfg)["datasets"][args.dataset]
    members = {s for s, name in split.items() if name == args.split}
    profile = profile_path(data_cfg, args.dataset)
    pipe = load_pipeline(args.model_dir, profile=profile if profile.exists() else None)
    pipe.gallery = Gallery()
    threshold = pipe.encoder.threshold
    model_dir = resolve_path(args.model_dir or live_cfg["model_dir"]).resolve()

    counts = Counter()

    def want(record):
        if record.subject_id not in members or counts[record.subject_id] >= args.videos:
            return False
        counts[record.subject_id] += 1
        return True

    loader = get_loader(args.dataset)
    ds_cfg = data_cfg["datasets"][args.dataset]
    work_dir = resolve_path(data_cfg["paths"]["work_dir"])
    results = []
    progress = tqdm(total=len(members) * args.videos, desc=f"{args.dataset} {args.split}", unit="video")
    for record, source in loader.iter_videos(ds_cfg, drive_root(data_cfg), work_dir, want):
        results.append((record, pipe.run_video(source)))
        progress.update(1)
        if all(counts[s] >= args.videos for s in members):
            break
    progress.close()

    by_subject = defaultdict(list)
    for record, result in results:
        by_subject[record.subject_id].append((record, result))
    probes = []
    for sid, items in by_subject.items():
        items.sort(key=lambda x: (x[0].session, x[0].video_id))
        enroll_session = None
        for record, result in items:
            if enroll_session is None and result.templates:
                pipe.gallery.enroll(sid, result.templates, record.video_id)
                enroll_session = record.session
            elif enroll_session is not None:
                probes.append((record, result, enroll_session))

    rows = []
    for record, result, enroll_session in probes:
        row = {"subject_id": record.subject_id, "video_id": record.video_id,
               "session": record.session, "enroll_session": enroll_session,
               "captured": bool(result.templates), "rank": None, "true_score": None,
               "top_name": None, "top_score": None,
               "total_s": result.timings["total_s"], "stopped_early": result.stopped_early}
        if result.templates:
            ranked = pipe.gallery.match(result.templates, top_k=None)
            names = [m.name for m in ranked]
            if record.subject_id in names:
                row["rank"] = names.index(record.subject_id) + 1
                row["true_score"] = ranked[row["rank"] - 1].score
            row["top_name"], row["top_score"] = ranked[0].name, ranked[0].score
        rows.append(row)

    scored = [r for r in rows if r["captured"]]
    cross = [r for r in scored if r["session"] != r["enroll_session"]]
    timings = [res.timings for _, res in results]
    summary = {
        "dataset": args.dataset,
        "split": args.split,
        "model": model_dir.name,
        "threshold": threshold,
        "date": datetime.now().isoformat(timespec="seconds"),
        "enrolled": len(pipe.gallery.names),
        "videos_processed": len(results),
        "probes": len(rows),
        "probes_without_capture": len(rows) - len(scored),
        "rank1": ratio(sum(r["rank"] == 1 for r in scored), len(scored)),
        "rank5": ratio(sum(r["rank"] is not None and r["rank"] <= 5 for r in scored), len(scored)),
        "accepted_correct": ratio(sum(r["rank"] == 1 and threshold is not None
                                      and r["top_score"] >= threshold for r in scored), len(scored)),
        "cross_session_probes": len(cross),
        "cross_session_rank1": ratio(sum(r["rank"] == 1 for r in cross), len(cross)),
        "median_total_s": statistics.median(t["total_s"] for t in timings),
        "median_detect_ms_per_frame": statistics.median(t["detect_ms_per_frame"] for t in timings),
        "median_embed_ms": statistics.median(t["embed_ms"] for t in timings),
        "median_frames": statistics.median(t["frames"] for t in timings),
        "stopped_early": ratio(sum(res.stopped_early for _, res in results), len(results)),
    }

    out_dir = resolve_path(data_cfg["paths"]["outputs"]) / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"live_eval_{args.dataset}_{args.split}.json"
    with open(out_path, "w") as f:
        json.dump({"summary": summary, "probes": rows}, f, indent=2)

    s = summary
    print(f"\n{s['dataset']} {s['split']} with model {s['model']}: {s['enrolled']} enrolled, "
          f"{s['probes']} probe videos ({s['probes_without_capture']} with no capture)")
    print(f"  rank-1 {pct(s['rank1'])}   rank-5 {pct(s['rank5'])}   "
          f"correct and above threshold {pct(s['accepted_correct'])}")
    if s["cross_session_probes"]:
        print(f"  cross-session rank-1 {pct(s['cross_session_rank1'])} ({s['cross_session_probes']} probes)")
    print(f"  per video: median total {s['median_total_s']:.2f} s over {s['median_frames']:.0f} frames, "
          f"detect {s['median_detect_ms_per_frame']:.1f} ms/frame, embed {s['median_embed_ms']:.0f} ms, "
          f"stopped early {pct(s['stopped_early'])}")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()