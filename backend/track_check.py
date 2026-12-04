"""Scores how well a ChokePoint upload was tracked, against the dataset's own ground truth.

The ground truth marks each real person's eyes in every frame where their face shows. Each marked
person is paired with the tracker box that holds the point between their eyes, so we can count how
many tracker IDs each real person got (1 is perfect), how often their ID changed, and how much of
their time in view was tracked. Reads files only; changes nothing.

Run: python -m backend.track_check V035 P2E_S5_C1.1
     The sequence's frames must be unpacked in ~/argus-work/clean/<sequence> (or pass --frames).
"""

import argparse
import os
from collections import Counter, defaultdict
from pathlib import Path

from backend.store import DemoStore
from pipeline.chokepoint_gt import read_groundtruth
from pipeline.config import drive_root, load_config


def find_job(store: DemoStore, code: str) -> str | None:
    for job_id in store.job_ids():
        if store.read_meta(job_id).get("code", "").upper() == code.upper():
            return job_id
    return None


def box_for(point: tuple[float, float], boxes: list[dict]) -> int | None:
    """Tracker ID whose box holds the point; the smallest box wins when boxes overlap."""
    x, y = point
    inside = [(b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1]) for b in boxes]
    hits = [(area, b["id"]) for area, b in zip(inside, boxes)
            if b["box"][0] <= x <= b["box"][2] and b["box"][1] <= y <= b["box"][3]]
    return min(hits)[1] if hits else None


def main(code: str, sequence: str, frames_dir: Path):
    cfg = load_config("app")
    if os.environ.get("ARGUS_DATA_DIR"):
        cfg["data_dir"] = os.environ["ARGUS_DATA_DIR"]
    store = DemoStore(cfg)
    job_id = find_job(store, code)
    if not job_id:
        raise SystemExit(f"No video {code}")
    if not frames_dir.is_dir():
        raise SystemExit(f"Frames not found in {frames_dir}")

    # Video frame n is the n-th picture of the sequence; ground truth uses the picture numbers.
    numbers = sorted(int(p.stem) for p in frames_dir.iterdir() if p.suffix.lower() in (".jpg", ".png"))
    picture_of = dict(enumerate(numbers))

    track = load_config("tracking")["chokepoint"]
    archive = drive_root(load_config("datasets")) / track["root"] / track["groundtruth"]
    gt = read_groundtruth(archive, sequence)
    by_frame = defaultdict(list)
    for row in gt.itertuples():
        by_frame[row.frame].append((row.person, ((row.left_x + row.right_x) / 2, (row.left_y + row.right_y) / 2)))

    seen = defaultdict(int)         # analyzed frames each real person was marked in
    found = defaultdict(int)        # of those, frames a tracker box held them
    ids = defaultdict(list)         # tracker ID per found frame, in order
    tracker_ids = set()
    for e in store.read_events(job_id):
        if e.get("type") != "frame":
            continue
        tracker_ids.update(p["id"] for p in e["people"])
        for person, point in by_frame.get(picture_of.get(e["index"], -1), []):
            seen[person] += 1
            tid = box_for(point, e["people"])
            if tid is not None:
                found[person] += 1
                ids[person].append(tid)

    if not seen:
        raise SystemExit("No ground truth lined up with this video. Check the sequence name and frames folder.")

    print(f"{code}  {sequence}  real people (ground truth): {len(seen)}  tracker IDs in the video: {len(tracker_ids)}")
    print(f"{'person':<8}{'frames':>7}{'tracked':>9}{'IDs':>5}{'switches':>10}  tracker IDs (frames)")
    total_ids, switches, perfect, used = 0, 0, 0, set()
    for person in sorted(seen):
        seq = ids[person]
        count = Counter(seq)
        changes = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
        total_ids += len(count)
        switches += changes
        perfect += len(count) == 1
        used.update(count)
        cover = found[person] / seen[person]
        listed = ", ".join(f"P{t:02d} ({n})" for t, n in count.most_common())
        print(f"{person:<8}{seen[person]:>7}{cover:>8.0%}{len(count):>5}{changes:>10}  {listed or '-'}")

    people = len(seen)
    print()
    print(f"One ID for the whole time: {perfect} of {people} people")
    print(f"IDs per real person: {total_ids / people:.2f} (1.00 is perfect)")
    print(f"ID changes: {switches}")
    print(f"Time in view that was tracked: {sum(found.values()) / sum(seen.values()):.0%}")
    print(f"Tracker IDs never on a marked face: {len(tracker_ids - used)} (people facing away, reflections or false boxes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("code", help="video ID in the app, like V035")
    parser.add_argument("sequence", help="ChokePoint sequence, like P2E_S5_C1.1")
    parser.add_argument("--frames", type=Path, help="folder with the sequence's pictures")
    args = parser.parse_args()
    main(args.code, args.sequence, args.frames or Path("~/argus-work/clean").expanduser() / args.sequence)