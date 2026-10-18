"""Identifies the person in a video, a folder of frames, or a live camera.

Examples:
  python -m scripts.identify --video clip.mp4
  python -m scripts.identify --camera 0 --max-seconds 20
  python -m scripts.identify --video clip.mp4 --json
"""

import argparse
import json
from pathlib import Path

import cv2

from pipeline.frames import VideoSource, camera_frames, sample_frames
from pipeline.identify import load_pipeline


def print_event(e):
    status = "CAPTURED" if e.accepted else "skip"
    print(f"  t={e.timestamp:5.2f}s {e.side:<5} {e.grade:<6} {status:<8} {e.note}")


def print_result(r):
    print()
    threshold = f"{r.threshold:.3f}" if r.threshold is not None else "not set"
    if r.identity:
        print(f"Identified: {r.identity}  (score {r.score:.3f}, threshold {threshold})")
    elif r.matches:
        print(f"No match above threshold. Closest: {r.matches[0].name} "
              f"(score {r.matches[0].score:.3f}, threshold {threshold})")
    elif not r.templates:
        print("No usable eye captures")
    else:
        print("Gallery is empty, nothing to match against")

    for m in r.matches:
        sides = "  ".join(f"{s} {v:.3f}" for s, v in m.sides.items())
        print(f"  {m.name:<24} {m.score:.3f}   {sides}")
    for side, caps in r.captures.items():
        grades = ", ".join(f"{c['grade']}@{c['timestamp']}s" for c in caps) or "none"
        fallback = " (fallback)" if caps and caps[0]["fallback"] else ""
        print(f"  {side} eye: {grades}{fallback}")
    t = r.timings
    print(f"  frames {t['frames']} (face in {t['face_frames']}), detect {t['detect_ms_per_frame']} ms/frame, "
          f"embed {t['embed_ms']} ms, match {t['match_ms']} ms, total {t['total_s']} s"
          f"{', stopped early' if r.stopped_early else ''}")


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video")
    source.add_argument("--frames", help="folder of frame images")
    source.add_argument("--camera", type=int, help="camera index")
    parser.add_argument("--fps", type=float, help="frame rate of a frames folder")
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--model-dir")
    parser.add_argument("--gallery")
    parser.add_argument("--profile")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--save-crops", help="folder to save the captures in")
    args = parser.parse_args()

    pipe = load_pipeline(args.model_dir, args.gallery, args.profile)
    if args.max_seconds:
        pipe.max_seconds = args.max_seconds
    fps = pipe.cfg["sampling"]["fps"]
    if args.camera is not None:
        frames = camera_frames(args.camera, fps, args.max_seconds)
    elif args.frames:
        frames = sample_frames(VideoSource(Path(args.frames), args.fps), fps)
    else:
        frames = sample_frames(args.video, fps)

    result = pipe.run(frames, None if (args.quiet or args.json) else print_event)

    if args.save_crops:
        out = Path(args.save_crops)
        out.mkdir(parents=True, exist_ok=True)
        for side, crops in result.crops.items():
            for i, crop in enumerate(crops):
                cv2.imwrite(str(out / f"{side}_{i}.png"), crop)

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print_result(result)


if __name__ == "__main__":
    main()