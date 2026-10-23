"""Renders the "What ARGUS sees" demo video for one test person.

Every test person of the dataset is enrolled from their first video through the
live pipeline. A later video of the chosen person is then rendered frame by
frame: face tracking, eye judging with reasons, captures, live iris
segmentation, then the iris maps and the identification result.

Example: python -m scripts.render_demo --dataset ravdess
"""

import argparse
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
from pipeline.render import Renderer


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
    map_cfg = load_config("segmentation")["mapping"]
    split = load_splits(data_cfg)["datasets"][args.dataset]
    members = sorted(s for s, sp in split.items() if sp == args.split)
    subject = args.subject or members[0]
    if subject not in members:
        raise SystemExit(f"{subject} is not in the {args.split} split of {args.dataset}")

    profile = profile_path(data_cfg, args.dataset)
    pipe = load_pipeline(profile=profile if profile.exists() else None)
    pipe.gallery = Gallery()
    segmenter = IrisSegmenter.from_config()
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
    renderer = Renderer(demo_cfg)
    session = CaptureSession(cfg)
    frames, processing_s, read_until, stopped = [], 0.0, 0.0, False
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
    matches = pipe.gallery.match(templates, top_k=3) if templates else []
    processing_s += time.perf_counter() - start

    cap_masks = {side: segmenter.masks([c.crop for c in caps]) for side, caps in captures.items() if caps}
    maps = {side: [unwrap(c.crop, m, c.quality.measures["iris_diameter_px"], map_cfg)
                   for c, m in zip(captures[side], cap_masks[side])]
            for side in cap_masks}

    threshold = pipe.encoder.threshold
    best = matches[0] if matches else None
    accepted = best is not None and threshold is not None and best.score >= threshold
    correct = accepted and best.name == subject
    if accepted:
        headline = f"Identified: {best.name}"
    elif best is not None:
        headline = f"No match above the line (closest: {best.name})"
    else:
        headline = "No usable eye captures"

    coverage = ", ".join(f"{side} {sum(m.coverage for m in ms) / len(ms):.0%}" for side, ms in maps.items() if ms)
    lines = []
    if best is not None:
        lines.append(f"Score {best.score:.3f} (match line {threshold:.3f})")
    lines += [
        f"True identity: {subject} ({'correct' if correct else 'not correct'})",
        f"Compared against {len(pipe.gallery.names)} enrolled people",
        f"Enrolled from video {enrolled_from}, tested on a different video {record.video_id}",
        f"Read {read_until:.1f} s of a {duration:.1f} s video{' (stopped early)' if stopped else ''}",
        f"Processing time {processing_s:.2f} s on CPU",
        f"Iris visible in the map: {coverage}" + (" (fallback captures used)" if any(fallback.values()) else ""),
    ]
    result_card = renderer.result(frames[0].shape[1], captures, cap_masks, maps, headline, correct, lines)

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

    print(f"\nProbe video {record.video_id} ({subject})")
    print(f"  {headline}")
    for line in lines:
        print(f"  {line}")
    print(f"Saved {video_path}")
    print(f"Saved {out_dir / 'result.png'} and {len(frames)} frame images")


if __name__ == "__main__":
    main()