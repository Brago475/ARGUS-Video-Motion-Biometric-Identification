"""Renders the "What ARGUS sees" demo video for one test person.

Every test person of the dataset is enrolled from their first video through the
live pipeline. A later video of the chosen person is then rendered frame by
frame: face tracking, eye judging with reasons, captures, live iris
segmentation, then the iris maps and the identification result. All numbers
are also written to result.json for the app and the report.

Example: python -m scripts.render_demo --dataset ravdess
"""

import argparse
import json
import shutil
import time
from collections import Counter

import cv2
import imageio.v2 as imageio
from tqdm import tqdm

from loaders.registry import get_loader
from models.segmenter import IrisSegmenter
from pipeline.capture import SIDES, CaptureSession
from pipeline.config import drive_root, load_config, load_splits, profile_path, resolve_path
from pipeline.eye_detect import EyeDetector
from pipeline.frames import VideoSource, sample_frames, video_info
from pipeline.gallery import Gallery
from pipeline.identify import load_pipeline, make_templates
from pipeline.iris_map import unwrap
from pipeline.render import Renderer, iris_level


def keep_copy(source: VideoSource, dest_dir) -> VideoSource:
    """Copy the probe video out of the loader's temporary folder so it can be rendered later."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    if source.path.is_dir():
        target = dest_dir / "probe_frames"
        shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(source.path, target)
    else:
        target = dest_dir / f"probe{source.path.suffix}"
        shutil.copy2(source.path, target)
    return VideoSource(target, source.fps)


def test_error_rates(model_dir):
    """EER and Rank-1 on unseen test people, in percent, from the model's metrics.json."""
    path = model_dir / "metrics.json"
    if not path.exists():
        return None
    test = json.loads(path.read_text()).get("test", {})
    scope = test.get("all", test) if isinstance(test, dict) else {}
    eer, rank1 = scope.get("eer"), scope.get("rank1")
    if eer is None:
        return None
    scale = 100 if rank1 is None or rank1 <= 1 else 1
    return {"eer": eer * scale, "rank1": None if rank1 is None else rank1 * scale}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="ravdess")
    parser.add_argument("--split", default="test")
    parser.add_argument("--subject", help="subject id to show (default: first in the split)")
    parser.add_argument("--probe-index", type=int, default=12,
                        help="which video of the subject to render; video 0 is used for enrollment")
    args = parser.parse_args()
    if args.probe_index < 1:
        parser.error("--probe-index must be 1 or more; video 0 is the enrollment video")

    data_cfg, demo_cfg = load_config("datasets"), load_config("demo")
    seg_cfg = load_config("segmentation")
    split = load_splits(data_cfg)["datasets"][args.dataset]
    members = sorted(s for s, sp in split.items() if sp == args.split)
    subject = args.subject or members[0]
    if subject not in members:
        raise SystemExit(f"{subject} is not in the {args.split} split of {args.dataset}")

    profile = profile_path(data_cfg, args.dataset)
    pipe = load_pipeline(profile=profile if profile.exists() else None)
    pipe.gallery = Gallery()
    segmenter = IrisSegmenter.from_config()
    rates = test_error_rates(resolve_path(load_config("live")["model_dir"]))
    out_dir = resolve_path(demo_cfg["output_dir"]) / f"{args.dataset}_{subject}"
    out_dir.mkdir(parents=True, exist_ok=True)

    def needed(sid):
        return args.probe_index + 1 if sid == subject else 1

    seen = Counter()

    def want(record):
        if record.subject_id not in members or seen[record.subject_id] >= needed(record.subject_id):
            return False
        seen[record.subject_id] += 1
        return True

    probe, enrolled_from = None, None
    loader = get_loader(args.dataset)
    work_dir = resolve_path(data_cfg["paths"]["work_dir"])
    for record, source in tqdm(loader.iter_videos(data_cfg["datasets"][args.dataset], drive_root(data_cfg),
                                                  work_dir, want), desc="enroll and find probe", unit="video"):
        index = seen[record.subject_id] - 1
        if index == 0:
            result = pipe.run_video(source)
            if result.templates:
                pipe.gallery.enroll(record.subject_id, result.templates, record.video_id)
                if record.subject_id == subject:
                    enrolled_from = record.video_id
        if record.subject_id == subject and index == args.probe_index:
            probe = (record, keep_copy(source, out_dir))
        if all(seen[s] >= needed(s) for s in members):
            break
    if probe is None:
        raise SystemExit(f"{subject} has fewer than {args.probe_index + 1} videos")

    record, source = probe
    cfg = pipe.cfg
    renderer = Renderer(demo_cfg, seg_cfg["iris_levels"])
    session = CaptureSession(cfg)
    frames, log, processing_s, read_until, stopped = [], [], 0.0, 0.0, False
    duration = video_info(source)["duration"]

    with EyeDetector() as detector:
        for frame in sample_frames(source, cfg["sampling"]["fps"]):
            start = time.perf_counter()
            eyes = detector.detect(frame.image)
            decisions = {d.side: d for d in session.observe(eyes, frame.timestamp, frame.index) if d.side in SIDES}
            processing_s += time.perf_counter() - start
            masks = dict(zip([e.side for e in eyes], segmenter.masks([e.crop for e in eyes]))) if eyes else {}
            frames.append(renderer.frame(frame.image, detector.last_face_box, eyes, decisions, masks,
                                         session.captures, frame.timestamp, session.complete))
            log.append({
                "t": round(frame.timestamp, 3),
                "face": detector.last_face_box is not None,
                "eyes": {
                    e.side: {
                        "iris_px": round(e.iris_diameter_px, 2),
                        "level": iris_level(e.iris_diameter_px, seg_cfg["iris_levels"])[0],
                        "mask_px": int(masks[e.side].sum()) if e.side in masks else 0,
                        "accepted": bool(decisions[e.side].accepted) if e.side in decisions else None,
                        "grade": decisions[e.side].grade if e.side in decisions else None,
                        "note": decisions[e.side].note if e.side in decisions else None,
                    } for e in eyes
                },
            })
            read_until = frame.timestamp
            if session.complete:
                stopped = True
                break
    if not frames:
        raise SystemExit("No frames could be read from the probe video")

    fallback = session.finalize()
    captures = {side: session.captures[side] for side in SIDES}
    start = time.perf_counter()
    embeddings = {side: pipe.encoder.embed([c.crop for c in caps]) for side, caps in captures.items() if caps}
    templates = make_templates(embeddings)
    matches = pipe.gallery.match(templates, top_k=None) if templates else []
    processing_s += time.perf_counter() - start

    cap_masks = {side: segmenter.masks([c.crop for c in caps]) for side, caps in captures.items() if caps}
    maps = {side: [unwrap(c.crop, m, c.quality.measures["iris_diameter_px"], seg_cfg["mapping"])
                   for c, m in zip(captures[side], cap_masks[side])]
            for side in cap_masks}

    threshold = pipe.encoder.threshold
    best = matches[0] if matches else None
    runner_up = matches[1] if len(matches) > 1 else None
    accepted = best is not None and threshold is not None and best.score >= threshold
    correct = accepted and best.name == subject
    if accepted:
        headline = f"Person in video = enrolled {best.name}"
    elif best is not None:
        headline = f"No match above the line (closest: {best.name})"
    else:
        headline = "No usable eye captures"

    coverage = {side: sum(m.coverage for m in ms) / len(ms) for side, ms in maps.items() if ms}
    lines = []
    if best is not None and threshold is not None:
        lines.append(f"Score {best.score:.3f}, margin above the match line {best.score - threshold:+.3f}")
    if best is not None and runner_up is not None:
        lines.append(f"Lead over the next closest ({runner_up.name}): {best.score - runner_up.score:+.3f}")
    if rates is not None:
        lines.append(f"System error rate (EER) on unseen test people: {rates['eer']:.2f}%")
    lines += [
        f"True identity: {subject} ({'correct' if correct else 'not correct'})",
        f"Enrolled from video {enrolled_from}, tested on video {record.video_id}",
        f"Read {read_until:.1f} s of a {duration:.1f} s video{' (stopped early)' if stopped else ''}, "
        f"processing {processing_s:.2f} s on CPU",
        "Iris visible in the map: " + ", ".join(f"{s} {c:.0%}" for s, c in coverage.items())
        + (" (fallback captures used)" if any(fallback.values()) else ""),
    ]
    result_card = renderer.result(frames[0].shape[1], captures, cap_masks, maps, headline, correct,
                                  matches, threshold, lines)

    video_path = out_dir / "what_argus_sees.mp4"
    fps = demo_cfg["video_fps"]
    with imageio.get_writer(video_path, fps=fps, codec="libx264", quality=8,
                            macro_block_size=1, pixelformat="yuv420p") as writer:
        for f in frames:
            writer.append_data(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        for _ in range(int(demo_cfg["result_hold_s"] * fps)):
            writer.append_data(cv2.cvtColor(result_card, cv2.COLOR_BGR2RGB))

    cv2.imwrite(str(out_dir / "result.png"), result_card)
    for i, f in enumerate(frames):
        cv2.imwrite(str(out_dir / f"frame_{i:02d}.png"), f)

    summary = {
        "dataset": args.dataset,
        "split": args.split,
        "subject": subject,
        "enrolled_from": enrolled_from,
        "probe_video": record.video_id,
        "gallery_size": len(pipe.gallery.names),
        "threshold": threshold,
        "matches": [{"name": m.name, "score": round(float(m.score), 4)} for m in matches],
        "identified": best.name if accepted else None,
        "correct": correct,
        "margin_above_line": None if best is None or threshold is None else round(float(best.score - threshold), 4),
        "lead_over_next": None if runner_up is None else round(float(best.score - runner_up.score), 4),
        "test_error_rates_pct": rates,
        "captures": {
            side: [{"iris_px": round(c.quality.measures["iris_diameter_px"], 2),
                    "level": iris_level(c.quality.measures["iris_diameter_px"], seg_cfg["iris_levels"])[0],
                    "grade": c.quality.grade,
                    "map_coverage": round(m.coverage, 4)}
                   for c, m in zip(captures[side], maps.get(side, []))]
            for side in SIDES
        },
        "fallback_used": {side: bool(v) for side, v in fallback.items()},
        "timing": {"read_s": read_until, "video_s": duration, "processing_s": round(processing_s, 4),
                   "frames": len(frames), "stopped_early": stopped},
        "frames": log,
    }
    (out_dir / "result.json").write_text(json.dumps(summary, indent=2))

    print(f"\nProbe video {record.video_id} ({subject})")
    print(f"  {headline}")
    for line in lines:
        print(f"  {line}")
    print(f"Saved {video_path}")
    print(f"Saved result.png, result.json, and {len(frames)} frame images in {out_dir}")


if __name__ == "__main__":
    main()