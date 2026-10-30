"""Person detection and tracking on one ChokePoint camera sequence.

Extracts only the chosen camera's frames from the sequence archive in Drive
(including archives packed inside it), runs YOLOX and the tracker, and saves
an annotated video, every track box, the analyzed frames, and a summary.
Tracks end at recording gaps, since ChokePoint removes empty stretches.
Portal 2 was recorded on two days, so its sequences end in .1 or .2.

Example: python -m scripts.track_chokepoint --sequence P1E_S1_C1
         python -m scripts.track_chokepoint --sequence P2E_S1_C3.2
"""

import argparse
import json
import re
import tarfile
import time

import cv2
import imageio.v2 as imageio
import pandas as pd
from tqdm import tqdm

from models.person_detector import PersonDetector
from pipeline.config import drive_root, load_config, resolve_path
from pipeline.frames import VideoSource, sample_frames
from pipeline.tracker import PersonTracker

COLORS = [(214, 120, 42), (52, 104, 235), (122, 175, 27), (0, 161, 237), (164, 123, 232),
          (0, 131, 0), (214, 80, 98), (72, 73, 227)]
NESTED = (".tar", ".tar.xz", ".tar.gz", ".tgz", ".tar.bz2")
SEQUENCE = re.compile(r"^(P\d[EL]_S\d)_C\d(\.\d)?$")
SEQUENCE_FOLDER = re.compile(r"^P\d[EL]_S\d_C\d(\.\d)?$")


def _wanted_frame(name: str, sequence: str, inside: bool) -> bool:
    """A frame belongs to the sequence when its folder is the sequence, or, inside a camera
    archive, when its folder is not another sequence (such as the other recording day)."""
    if not name.endswith(".jpg"):
        return False
    folder = name.rsplit("/", 2)[-2] if "/" in name else ""
    if folder == sequence:
        return True
    return inside and not SEQUENCE_FOLDER.match(folder)


def _write_frames(tar, sequence: str, target, inside: bool, seen: list, label: str) -> int:
    """Write the sequence's JPEG frames; open the camera archive named after the sequence."""
    camera = sequence.split(".")[0]
    count = 0
    for member in tqdm(tar, desc=label, unit="file"):
        if not member.isfile():
            continue
        if len(seen) < 10:
            seen.append(member.name)
        name = member.name
        base = name.rsplit("/", 1)[-1]
        if _wanted_frame(name, sequence, inside):
            (target / base).write_bytes(tar.extractfile(member).read())
            count += 1
        elif not inside and camera in base and base.endswith(NESTED):
            with tarfile.open(fileobj=tar.extractfile(member), mode="r|*") as nested:
                count += _write_frames(nested, sequence, target, True, seen, f"reading {base}")
    return count


def extract_sequence(sequence: str, archives, work_dir):
    """Extract one camera's frames from its sequence archive, once."""
    match = SEQUENCE.match(sequence)
    if not match:
        raise SystemExit("Sequence names look like P1E_S1_C1, or P2E_S1_C1.1 for portal 2")
    target = work_dir / "chokepoint" / sequence
    done = target / ".extracted"
    if done.exists():
        return target
    archive = archives / f"{match.group(1)}.tar.xz"
    if not archive.exists():
        raise SystemExit(f"Missing {archive}")
    target.mkdir(parents=True, exist_ok=True)
    seen = []
    with tarfile.open(archive, "r|xz") as tar:
        count = _write_frames(tar, sequence, target, False, seen, f"reading {archive.name}")
    if count == 0:
        raise SystemExit(f"No frames for {sequence} in {archive.name}. First entries: {seen}")
    done.write_text(str(count))
    return target


def draw(image, tracks, trails, t, ms):
    view = image.copy()
    for track in tracks:
        color = COLORS[(track.track_id - 1) % len(COLORS)]
        x1, y1, x2, y2 = (int(v) for v in track.box)
        cv2.rectangle(view, (x1, y1), (x2, y2), color, 2)
        cv2.putText(view, f"person {track.track_id}", (x1, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 2, cv2.LINE_AA)
        points = trails.get(track.track_id, [])
        for a, b in zip(points, points[1:]):
            cv2.line(view, a, b, color, 2, cv2.LINE_AA)
    cv2.putText(view, f"t = {t:.1f} s   people in view: {len(tracks)}   {ms:.0f} ms per frame",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return view


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", default="P1E_S1_C1")
    parser.add_argument("--max-seconds", type=float)
    args = parser.parse_args()

    cfg = load_config("tracking")
    data_cfg = load_config("datasets")
    det_cfg, cp = cfg["detector"], cfg["chokepoint"]
    max_seconds = args.max_seconds or cfg["max_seconds"]
    reset_gap = cfg["tracker"]["reset_gap_seconds"]

    folder = extract_sequence(args.sequence, drive_root(data_cfg) / cp["root"],
                              resolve_path(data_cfg["paths"]["work_dir"]))
    detector = PersonDetector(resolve_path(det_cfg["weights"]), det_cfg["input_size"],
                              cfg["tracker"]["low_score"], det_cfg["nms_iou"], det_cfg["threads"])
    tracker = PersonTracker(cfg["tracker"])
    out_dir = resolve_path(cfg["output_dir"]) / args.sequence
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, frame_rows, trails, det_ms, track_ms = [], [], {}, [], []
    previous_t = None
    video_path = out_dir / "tracking.mp4"
    with imageio.get_writer(video_path, fps=cfg["video_fps"], codec="libx264", quality=8,
                            macro_block_size=1, pixelformat="yuv420p") as writer:
        for frame in tqdm(sample_frames(VideoSource(folder, cp["fps"]), cfg["sample_fps"]),
                          desc="tracking", unit="frame"):
            if frame.timestamp > max_seconds:
                break
            reset = previous_t is not None and frame.timestamp - previous_t > reset_gap
            if reset:
                tracker.reset()
                trails = {}
            previous_t = frame.timestamp

            t0 = time.perf_counter()
            detections = detector.detect(frame.image)
            t1 = time.perf_counter()
            tracks = tracker.update(detections)
            t2 = time.perf_counter()
            det_ms.append(1000 * (t1 - t0))
            track_ms.append(1000 * (t2 - t1))
            frame_rows.append({"frame": frame.index, "t": round(frame.timestamp, 3),
                               "detections": len(detections), "tracks": len(tracks), "reset": reset})
            for track in tracks:
                x1, y1, x2, y2 = (float(v) for v in track.box)
                rows.append({"t": round(frame.timestamp, 3), "frame": frame.index, "id": track.track_id,
                             "x1": x1, "y1": y1, "x2": x2, "y2": y2, "score": round(track.score, 3)})
                trails.setdefault(track.track_id, []).append((int((x1 + x2) / 2), int(y2)))
                trails[track.track_id] = trails[track.track_id][-30:]
            view = draw(frame.image, tracks, trails, frame.timestamp, det_ms[-1] + track_ms[-1])
            writer.append_data(cv2.cvtColor(view, cv2.COLOR_BGR2RGB))

    boxes = pd.DataFrame(rows, columns=["t", "frame", "id", "x1", "y1", "x2", "y2", "score"])
    boxes.to_csv(out_dir / "tracks.csv", index=False)
    frames = pd.DataFrame(frame_rows)
    frames.to_csv(out_dir / "frames.csv", index=False)
    summary = {
        "sequence": args.sequence,
        "frames_analyzed": len(det_ms),
        "seconds_analyzed": float(frames["t"].max()) if len(frames) else 0.0,
        "recording_gaps": int(frames["reset"].sum()) if len(frames) else 0,
        "people_tracked": int(boxes["id"].nunique()) if len(boxes) else 0,
        "detect_ms_per_frame_median": float(pd.Series(det_ms).median()),
        "track_ms_per_frame_median": float(pd.Series(track_ms).median()),
        "detector": det_cfg,
        "tracker": cfg["tracker"],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("detector", "tracker")}, indent=2))
    print(f"Saved {video_path}")


if __name__ == "__main__":
    main()