"""Adds people to the gallery from their videos, lists them, or removes them.

Examples:
  python -m scripts.enroll --name "Evan" --video a.mp4 --video b.mp4
  python -m scripts.enroll --list
  python -m scripts.enroll --remove "Evan"
"""

import argparse
from collections import Counter

from pipeline.identify import load_pipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name")
    parser.add_argument("--video", action="append", default=[])
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--remove")
    parser.add_argument("--model-dir")
    parser.add_argument("--gallery")
    parser.add_argument("--profile")
    args = parser.parse_args()

    pipe = load_pipeline(args.model_dir, args.gallery, args.profile)

    if args.list:
        counts = Counter(e["name"] for e in pipe.gallery.entries)
        print(f"{len(counts)} people in {pipe.gallery_path}")
        for name, n in sorted(counts.items()):
            print(f"  {name:<24} {n} enrollment(s)")
        return

    if args.remove:
        removed = pipe.gallery.remove(args.remove)
        pipe.gallery.save(pipe.gallery_path)
        print(f"Removed {removed} enrollment(s) of {args.remove}")
        return

    if not args.name or not args.video:
        parser.error("--name and at least one --video are required to enroll")

    added = 0
    for video in args.video:
        result = pipe.run_video(video)
        if not result.templates:
            print(f"  {video}: no usable eye captures, skipped")
            continue
        pipe.gallery.enroll(args.name, result.templates, source=video)
        added += 1
        caps = {side: len(c) for side, c in result.captures.items()}
        print(f"  {video}: captures {caps}, {result.timings['total_s']} s")

    if added:
        pipe.gallery.save(pipe.gallery_path)
    print(f"Enrolled {args.name} from {added} video(s). Gallery: {pipe.gallery_path}")


if __name__ == "__main__":
    main()