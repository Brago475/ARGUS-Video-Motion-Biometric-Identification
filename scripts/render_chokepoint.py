"""Renders what ARGUS sees on a ChokePoint sequence.

For each analyzed frame: people tracked, the head area of each person, both eyes found
inside it, the iris segmented, and a mark when an eye picture is captured. The side panel
zooms in on the eyes of the people in view and shows the pictures captured so far.

Uses the saved runs of track_chokepoint and capture_chokepoint, so the video shows what
those runs did. Ground-truth person IDs are shown when the run was scored.

Output: outputs/demo/chokepoint_<sequence>/what_argus_sees.mp4 and key frame images.

Example: python -m scripts.render_chokepoint --sequence P1E_S1_C1 --start 0 --seconds 40
"""

import argparse
from collections import defaultdict

import cv2
import imageio.v2 as imageio
import numpy as np
import pandas as pd
from tqdm import tqdm

from models.segmenter import IrisSegmenter
from pipeline.config import load_config, resolve_path
from pipeline.person_eyes import PersonEyes, head_region
from pipeline.render import (BLUE, DARK, GRAY, GREEN, WHITE, YELLOW, enlarge, even, iris_level,
                             paste, put, segmented, tint)
from scripts.capture_chokepoint import track_people

STEPS = ["Track each person", "Find the eyes in the head", "Segment the iris", "Capture clear eyes"]
MAX_PANEL_PEOPLE = 2
KEY_FRAMES = 12


def draw_people(view, scale, image, rows, finder, segmenter, people, captured, frame, shots):
    """Draws every tracked person and their eyes; returns what the side panel shows."""
    shown = []
    for r in rows.itertuples():
        track = int(r.id)
        box = (r.x1, r.y1, r.x2, r.y2)
        eyes = finder.detect(track, image, box)
        masks = segmenter.masks([e.crop for e in eyes]) if eyes else []

        x1, y1, x2, y2 = (int(round(v * scale)) for v in box)
        cv2.rectangle(view, (x1, y1), (x2, y2), BLUE, 2)
        label = f"person {track}" + (f" (true {people[track]})" if people.get(track) else "")
        put(view, label, (x1, max(16, y1 - 8)), 0.5, BLUE)
        region = head_region(box, image.shape, finder.cfg)
        if region is not None:
            hx1, hy1, hx2, hy2 = (int(round(v * scale)) for v in region)
            cv2.rectangle(view, (hx1, hy1), (hx2, hy2), GRAY, 1)

        eye_items = []
        for eye, mask in zip(eyes, masks):
            ex1, ey1, ex2, ey2 = (int(round(v * scale)) for v in eye.bbox)
            if ex2 <= ex1 or ey2 <= ey1:
                continue
            small = cv2.resize(mask.astype(np.uint8), (ex2 - ex1, ey2 - ey1),
                               interpolation=cv2.INTER_NEAREST).astype(bool)
            tint(view[ey1:ey2, ex1:ex2], small, GREEN)
            radius = max(2, int(round(eye.iris_diameter_px * scale / 2)))
            cv2.circle(view, ((ex1 + ex2) // 2, (ey1 + ey2) // 2), radius, YELLOW, 1, cv2.LINE_AA)
            hit = (track, eye.side, frame) in captured
            cv2.rectangle(view, (ex1, ey1), (ex2, ey2), GREEN if hit else YELLOW, 1)
            if hit:
                shots[track].append(eye.crop)
                put(view, "captured", (ex1, ey2 + 14), 0.4, GREEN)
            eye_items.append((eye, mask, hit))
        shown.append({"track": track, "label": label, "area": (r.x2 - r.x1) * (r.y2 - r.y1),
                      "eyes": eye_items})
    return sorted(shown, key=lambda s: s["area"], reverse=True)


def side_panel(height, width, thumb, shown, shots, levels):
    panel = np.full((height, width, 3), DARK, np.uint8)
    put(panel, "ARGUS-Video", (16, 36), 0.85, WHITE, 2)
    y = 66
    for i, step in enumerate(STEPS):
        put(panel, f"{i + 1}. {step}", (16, y), 0.5, WHITE)
        y += 24
    y += 8

    for person in shown[:MAX_PANEL_PEOPLE]:
        put(panel, person["label"], (16, y + 14), 0.55, BLUE)
        y += 22
        if not person["eyes"]:
            put(panel, "no eyes found in this frame", (16, y + 14), 0.45, GRAY)
            y += 30
        x = 16
        for eye, mask, hit in person["eyes"]:
            paste(panel, enlarge(segmented(eye.crop, mask), thumb), x, y)
            level, color = iris_level(eye.iris_diameter_px, levels)
            put(panel, f"{eye.side}: {eye.iris_diameter_px:.0f} px", (x, y + thumb + 16), 0.42, color)
            if hit:
                put(panel, "captured", (x, y + thumb + 32), 0.42, GREEN)
            x += thumb + 16
        if person["eyes"]:
            y += thumb + 40
        caps = shots.get(person["track"], [])
        if caps:
            put(panel, f"captured so far: {len(caps)}", (16, y + 12), 0.45, WHITE)
            y += 18
            small = int(thumb * 0.5)
            x = 16
            for crop in caps[-6:]:
                paste(panel, enlarge(crop, small), x, y)
                x += small + 4
            y += small + 12
        if y > height - thumb:
            break
    return panel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", default="P1E_S1_C1")
    parser.add_argument("--start", type=float, default=0.0, help="seconds into the sequence")
    parser.add_argument("--seconds", type=float, default=40.0)
    args = parser.parse_args()

    track_cfg, data_cfg = load_config("tracking"), load_config("datasets")
    demo_cfg, seg_cfg = load_config("demo"), load_config("segmentation")
    run_dir = resolve_path(track_cfg["output_dir"]) / args.sequence
    cap_dir = resolve_path(track_cfg["capture"]["output_dir"]) / args.sequence
    frames_dir = resolve_path(data_cfg["paths"]["work_dir"]) / "chokepoint" / args.sequence
    out_dir = resolve_path(demo_cfg["output_dir"]) / f"chokepoint_{args.sequence}"
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = pd.read_csv(run_dir / "frames.csv")
    window = frames[(frames["t"] >= args.start) & (frames["t"] <= args.start + args.seconds)]
    if window.empty:
        raise SystemExit("No analyzed frames in that time window.")
    tracks = pd.read_csv(run_dir / "tracks.csv")
    by_frame = {f: g for f, g in tracks.groupby("frame")}
    empty = tracks.iloc[0:0]
    people = track_people(run_dir)
    captured = set()
    if (cap_dir / "manifest.csv").exists():
        m = pd.read_csv(cap_dir / "manifest.csv")
        captured = {(int(r.track), r.side, int(r.frame_index)) for r in m.itertuples()}

    finder = PersonEyes(track_cfg["capture"])
    segmenter = IrisSegmenter.from_config()
    height, levels = demo_cfg["height"], seg_cfg["iris_levels"]
    shots, key_saved = defaultdict(list), 0
    video_path = out_dir / "what_argus_sees.mp4"
    with imageio.get_writer(video_path, fps=track_cfg["video_fps"], codec="libx264", quality=8,
                            macro_block_size=1, pixelformat="yuv420p") as writer:
        for row in tqdm(window.itertuples(), total=len(window), desc="rendering", unit="frame"):
            image = cv2.imread(str(frames_dir / f"{int(row.frame):08d}.jpg"))
            if image is None:
                raise SystemExit(f"Frame {row.frame} not found in {frames_dir}")
            scale = height / image.shape[0]
            view = cv2.resize(image, (int(round(image.shape[1] * scale)), height),
                              interpolation=cv2.INTER_LINEAR)
            rows = by_frame.get(row.frame, empty)
            shown = draw_people(view, scale, image, rows, finder, segmenter, people, captured,
                                int(row.frame), shots)
            put(view, f"t = {row.t:.1f} s   people in view: {len(rows)}", (12, 28), 0.7)
            frame = even(np.hstack([view, side_panel(height, demo_cfg["panel_width"],
                                                     demo_cfg["thumb_px"], shown, shots, levels)]))
            writer.append_data(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if key_saved < KEY_FRAMES and any(hit for p in shown for _, _, hit in p["eyes"]):
                cv2.imwrite(str(out_dir / f"frame_{key_saved:02d}.png"), frame)
                key_saved += 1
    finder.close()
    print(f"Saved {video_path}")
    print(f"Saved {key_saved} key frames (frames with a capture) in {out_dir}")


if __name__ == "__main__":
    main()