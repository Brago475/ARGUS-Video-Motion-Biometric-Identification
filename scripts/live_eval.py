"""Runs the live pipeline on dataset videos to check accuracy and speed end to end.

Each subject in the chosen split is enrolled from its earliest sampled video
(lowest session, then name), and its other sampled videos are identified
against everyone enrolled. The real gallery file is not touched.

Example: python -m scripts.live_eval --dataset vidtimit --split test --videos 5
"""

import argparse
import statistics
from collections import Counter, defaultdict

from tqdm import tqdm

from loaders.registry import get_loader
from pipeline.config import drive_root, load_config, load_splits, profile_path, resolve_path
from pipeline.gallery import Gallery
from pipeline.identify import load_pipeline


def pct(n, d):
    return f"{100 * n / d:.2f}%" if d else "-"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--videos", type=int, default=4, help="videos sampled per subject")
    parser.add_argument("--model-dir")
    args = parser.parse_args()

    data_cfg = load_config("datasets")
    split = load_splits(data_cfg)["datasets"][args.dataset]
    members = {s for s, name in split.items() if name == args.split}
    profile = profile_path(data_cfg, args.dataset)
    pipe = load_pipeline(args.model_dir, profile=profile if profile.exists() else None)
    pipe.gallery = Gallery()
    threshold = pipe.encoder.threshold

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

    rank1 = rank5 = accepted = no_capture = 0
    cross_total = cross_hits = 0
    for record, result, enroll_session in probes:
        if not result.templates:
            no_capture += 1
            continue
        names = [m.name for m in pipe.gallery.match(result.templates, top_k=None)]
        rank = names.index(record.subject_id) + 1 if record.subject_id in names else None
        rank1 += rank == 1
        rank5 += rank is not None and rank <= 5
        top = pipe.gallery.match(result.templates, top_k=1)[0]
        accepted += rank == 1 and threshold is not None and top.score >= threshold
        if record.session != enroll_session:
            cross_total += 1
            cross_hits += rank == 1

    scored = len(probes) - no_capture
    timings = [r.timings for _, r in results]
    print(f"\n{args.dataset} {args.split}: {len(pipe.gallery.names)} enrolled, {len(probes)} probe videos "
          f"({no_capture} with no capture)")
    print(f"  rank-1 {pct(rank1, scored)}   rank-5 {pct(rank5, scored)}   "
          f"correct and above threshold {pct(accepted, scored)}")
    if cross_total:
        print(f"  cross-session rank-1 {pct(cross_hits, cross_total)} ({cross_total} probes)")
    print(f"  per video: median total {statistics.median(t['total_s'] for t in timings):.2f} s, "
          f"detect {statistics.median(t['detect_ms_per_frame'] for t in timings):.1f} ms/frame, "
          f"embed {statistics.median(t['embed_ms'] for t in timings):.0f} ms, "
          f"stopped early {pct(sum(r.stopped_early for _, r in results), len(results))}")


if __name__ == "__main__":
    main()