"""Renders what ARGUS sees on a ChokePoint sequence.

Each analyzed frame shows the people tracked, each person's head area, both eyes, the iris
segmented live, and each eye's decision: captured, or skipped with the reason. The side panel
zooms in on the eyes of the closest people with their grade, iris size, and how much of the
iris circle the segmentation finds. The final screen shows each person's captures, segmented
iris, and iris map, and their outcome at the other location when match_locations has been
run. Each person's captures are also saved as their own image for the report.

Uses the saved tracks of track_chokepoint and the quality profile of capture_chokepoint, and
runs the same capture loop per person. Ground-truth person IDs are shown when the run was scored.

Output: outputs/demo/chokepoint_<sequence>/what_argus_sees.mp4, result.png, result.json,
key frames, people/track_NNN.png

Example: python -m scripts.render_chokepoint --sequence P1E_S1_C1 --start 0 --seconds 40
"""

import argparse
import json
from collections import defaultdict

import cv2
import imageio.v2 as imageio
import numpy as np
import pandas as pd
from tqdm import tqdm

from models.segmenter import IrisSegmenter
from pipeline.capture import SIDES, CaptureSession
from pipeline.config import load_config, pipeline_config, profile_path, resolve_path
from pipeline.eye_detect import CROP_SCALE
from pipeline.iris_gate import mask_share, usable
from pipeline.iris_map import unwrap
from pipeline.person_eyes import PersonEyes, head_region
from pipeline.render import (BLUE, DARK, GRAY, GREEN, RED, WHITE, YELLOW, enlarge, even, iris_level,
                             paste, put, reason, segmented, strip_view, tint, wrap)
from scripts.capture_chokepoint import track_people
from scripts.check_segmentation import circle_mask

STEPS = ["Track each person", "Find the eyes in the head", "Segment the iris",
         "Judge and capture each eye", "Map the iris and match"]
PANEL_PEOPLE = 2
RESULT_PEOPLE = 4
RESULT_CAPTURES = 3
PERSON_CAPTURES = 6
PERSON_THUMB = 96
KEY_FRAMES = 12


def iris_in_crop(eye) -> float:
    """Iris diameter in the crop's own pixels; crops may come from an enlarged head area."""
    return eye.iris_diameter_px * eye.crop.shape[1] / max(eye.eye_width_px * CROP_SCALE, 1e-6)


def iris_found(mask: np.ndarray, diameter: float) -> float:
    """Share of the expected iris circle covered by the segmentation mask."""
    circle = circle_mask(mask.shape, diameter)
    return float((mask & circle).sum() / max(circle.sum(), 1))


def flag(value) -> bool | None:
    """CSV boolean that may be empty."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, str):
        return value == "True"
    return bool(value)


def text_value(value) -> str:
    return value if isinstance(value, str) else ""


def location2_outcome(r, other: str) -> dict:
    """Outcome for a person at location 2."""
    if r.decision == "no usable eye":
        return {"text": f"At {other}: not searched", "decision": "not searched: no usable eye", "correct": None}
    closest = f"track {int(r.location1_track)}"
    if r.decision == "same person":
        ok = flag(r.best_is_correct)
        return {"text": f"At {other}: {closest} as {r.subject_id}, score {r.score:.3f}",
                "decision": "found: right person" if ok else "found: wrong person", "correct": ok}
    text = f"At {other}: closest is {closest}, score {r.score:.3f}, below the match line"
    if not text_value(r.true_person_location2):
        return {"text": text, "decision": "no match", "correct": None}
    if flag(r.evaluated):
        return {"text": text, "decision": "missed", "correct": False}
    return {"text": text, "decision": "correctly not matched", "correct": True}


def location1_outcome(person: str, n_usable: int, other: dict | None) -> dict | None:
    """Outcome for a person at location 1 that no one at location 2 was matched to."""
    if n_usable == 0:
        return {"text": "Not enrolled", "decision": "not enrolled: no usable eye", "correct": None}
    if other is None:
        return None
    text = f"At {other['name']}: no one matched to this person"
    if not person:
        return {"text": text, "decision": "not found", "correct": None}
    rows = other["rows"]
    there = rows[rows["true_person_location2"] == person]
    if there.empty:
        return {"text": text, "decision": "correctly not found", "correct": True}
    if (there["decision"] == "no usable eye").all():
        return {"text": text, "decision": "not found: no usable eye there", "correct": None}
    return {"text": text, "decision": "missed", "correct": False}


def load_matches(matching_root, sequence: str):
    """Outcome per track of this sequence from match_locations, and the other location's rows."""
    found, other = {}, None
    for folder in sorted(matching_root.glob("*__*")):
        if folder.name.endswith("_nogate"):
            continue
        loc1, loc2 = folder.name.split("__", 1)
        path = folder / "matches.csv"
        if sequence not in (loc1, loc2) or not path.exists():
            continue
        m = pd.read_csv(path, dtype={"true_person_location1": str, "true_person_location2": str})
        if sequence == loc1:
            other = {"name": loc2, "rows": m}
            accepted = m[m["decision"] == "same person"].sort_values("score", ascending=False)
            for r in accepted.itertuples():
                track = int(r.location1_track)
                if track in found:
                    continue
                ok = flag(r.best_is_correct)
                found[track] = {
                    "text": f"At {loc2}: track {int(r.location2_track)} as {r.subject_id}, score {r.score:.3f}",
                    "decision": "found: right person" if ok else "found: wrong person", "correct": ok,
                }
        else:
            for r in m.itertuples():
                found.setdefault(int(r.location2_track), location2_outcome(r, loc1))
        break
    return found, other


def draw_frame(view, scale, image, rows, t, frame, finder, segmenter, sessions, people, crop_iris):
    """Runs and draws every tracked person in one frame; returns the people for the side panel."""
    shown = []
    for r in rows.itertuples():
        track = int(r.id)
        box = (r.x1, r.y1, r.x2, r.y2)
        eyes = finder.detect(track, image, box)
        decisions = {d.side: d for d in sessions[track].observe(eyes, t, frame) if d.side in SIDES}
        masks = segmenter.masks([e.crop for e in eyes]) if eyes else []

        x1, y1, x2, y2 = (int(round(v * scale)) for v in box)
        cv2.rectangle(view, (x1, y1), (x2, y2), BLUE, 2)
        label = f"person {track}" + (f" (true {people[track]})" if people.get(track) else "")
        put(view, label, (x1, max(16, y1 - 8)), 0.5, BLUE)
        region = head_region(box, image.shape, finder.cfg)
        if region is not None:
            hx1, hy1, hx2, hy2 = (int(round(v * scale)) for v in region)
            cv2.rectangle(view, (hx1, hy1), (hx2, hy2), GRAY, 1)

        items = []
        for k, (eye, mask) in enumerate(zip(eyes, masks)):
            diameter = iris_in_crop(eye)
            crop_iris[id(eye.crop)] = diameter
            decision = decisions.get(eye.side)
            accepted = decision is not None and decision.accepted
            ex1, ey1, ex2, ey2 = (int(round(v * scale)) for v in eye.bbox)
            if ex2 > ex1 and ey2 > ey1:
                small = cv2.resize(mask.astype(np.uint8), (ex2 - ex1, ey2 - ey1),
                                   interpolation=cv2.INTER_NEAREST).astype(bool)
                tint(view[ey1:ey2, ex1:ex2], small, GREEN)
                radius = max(2, int(round(eye.iris_diameter_px * scale / 2)))
                cv2.circle(view, ((ex1 + ex2) // 2, (ey1 + ey2) // 2), radius, YELLOW, 1, cv2.LINE_AA)
                cv2.rectangle(view, (ex1, ey1), (ex2, ey2), GREEN if accepted else GRAY, 1)
                if decision is not None:
                    text = "CAPTURED" if accepted else reason(decision.note)[:26]
                    put(view, f"{eye.side[0].upper()}: {text}", (x1, y2 + 16 + 16 * k), 0.4,
                        GREEN if accepted else WHITE)
            items.append({"eye": eye, "mask": mask, "decision": decision,
                          "found": iris_found(mask, diameter)})
        shown.append({"track": track, "label": label, "area": (r.x2 - r.x1) * (r.y2 - r.y1), "eyes": items})
    return sorted(shown, key=lambda s: s["area"], reverse=True)


def side_panel(height, width, thumb, shown, sessions, levels):
    panel = np.full((height, width, 3), DARK, np.uint8)
    put(panel, "ARGUS-Video", (16, 36), 0.85, WHITE, 2)
    y = 64
    for i, step in enumerate(STEPS):
        put(panel, f"{i + 1}. {step}", (16, y), 0.48, WHITE)
        y += 22
    y += 6
    text_x = 16 + thumb + 12

    for person in shown[:PANEL_PEOPLE]:
        if y > height - thumb - 40:
            break
        put(panel, person["label"], (16, y + 14), 0.55, BLUE)
        y += 22
        if not person["eyes"]:
            put(panel, "no eyes found in this frame", (16, y + 14), 0.45, GRAY)
            y += 28
        for item in person["eyes"]:
            if y > height - thumb:
                break
            eye, d = item["eye"], item["decision"]
            paste(panel, enlarge(segmented(eye.crop, item["mask"]), thumb), 16, y)
            level, color = iris_level(eye.iris_diameter_px, levels)
            lines = [(f"{eye.side} eye: iris {eye.iris_diameter_px:.0f} px", color),
                     (f"iris found: {item['found']:.0%}", GREEN if item["found"] >= 0.5 else YELLOW)]
            if d is not None:
                lines.append((f"grade: {d.grade}", WHITE))
                status = "CAPTURED" if d.accepted else reason(d.note)
                lines += [(line, GREEN if d.accepted else WHITE) for line in wrap(status, 30)[:2]]
            for k, (line, c) in enumerate(lines):
                put(panel, line, (text_x, y + 14 + 18 * k), 0.42, c)
            y += max(thumb, 18 * len(lines)) + 8

        kept = [c for side in SIDES for c in sessions[person["track"]].captures[side]]
        if kept:
            put(panel, f"captured so far: {len(kept)}", (16, y + 12), 0.45, WHITE)
            y += 18
            small = int(thumb * 0.45)
            x = 16
            for cap in kept[:7]:
                paste(panel, enlarge(cap.crop, small), x, y)
                x += small + 4
            y += small + 12
    return panel


def result_card(width, height, people_rows):
    card = np.full((height, width, 3), DARK, np.uint8)
    put(card, "ARGUS-Video on ChokePoint: result per person", (24, 40), 0.85, WHITE, 2)
    put(card, "each capture | its segmented iris (green) | below: iris map, dark = hidden by eyelids",
        (24, 66), 0.48, GRAY)
    top, gap = 80, 6
    row_h = (height - top - 10) // max(1, len(people_rows))
    size = max(40, int((row_h - 34) * 2 / 3))
    y = top
    for person in people_rows:
        put(card, person["label"], (24, y + 18), 0.55, BLUE)
        x = 24
        for crop, mask, imap in person["caps"]:
            paste(card, enlarge(crop, size), x, y + 24)
            paste(card, enlarge(segmented(crop, mask), size), x + size + gap, y + 24)
            paste(card, strip_view(imap, 2 * size + gap, size // 2), x, y + 24 + size + gap)
            x += 2 * size + gap + 16
        text_x = 24 + RESULT_CAPTURES * (2 * size + gap + 16) + 8
        put(card, f"{person['captures']} captures ({person['usable']} usable), "
                  f"iris visible in the map: {person['coverage']:.0%}", (text_x, y + 44), 0.5, WHITE)
        match = person.get("match")
        if match:
            lines = wrap(match["text"], 52)
            for k, line in enumerate(lines):
                put(card, line, (text_x, y + 70 + 22 * k), 0.5, WHITE)
            color = GRAY if match["correct"] is None else (GREEN if match["correct"] else RED)
            put(card, match["decision"], (text_x, y + 70 + 22 * len(lines)), 0.55, color, 2)
        y += row_h
    return even(card)


def person_strip(caps, size: int = PERSON_THUMB, gap: int = 6) -> np.ndarray:
    """One person's captures: each capture, its segmented iris, and its iris map below."""
    col_w = 2 * size + gap
    width = len(caps) * col_w + (len(caps) - 1) * 16
    height = size + gap + size // 2
    image = np.full((height, width, 3), DARK, np.uint8)
    x = 0
    for crop, mask, imap in caps:
        paste(image, enlarge(crop, size), x, 0)
        paste(image, enlarge(segmented(crop, mask), size), x + size + gap, 0)
        paste(image, strip_view(imap, col_w, size // 2), x, size + gap)
        x += col_w + 16
    return image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", default="P1E_S1_C1")
    parser.add_argument("--start", type=float, default=0.0, help="seconds into the sequence")
    parser.add_argument("--seconds", type=float, default=40.0)
    args = parser.parse_args()

    track_cfg, data_cfg = load_config("tracking"), load_config("datasets")
    demo_cfg, seg_cfg = load_config("demo"), load_config("segmentation")
    gate = track_cfg["matching"]
    run_dir = resolve_path(track_cfg["output_dir"]) / args.sequence
    frames_dir = resolve_path(data_cfg["paths"]["work_dir"]) / "chokepoint" / args.sequence
    out_dir = resolve_path(demo_cfg["output_dir"]) / f"chokepoint_{args.sequence}"
    people_dir = out_dir / "people"
    people_dir.mkdir(parents=True, exist_ok=True)
    profile = profile_path(data_cfg, f"chokepoint_{args.sequence}")
    if not profile.exists():
        raise SystemExit(f"No quality profile for {args.sequence}. "
                         f"Run: python -m scripts.capture_chokepoint --sequence {args.sequence}")
    cfg = pipeline_config(profile)

    frames = pd.read_csv(run_dir / "frames.csv")
    window = frames[(frames["t"] >= args.start) & (frames["t"] <= args.start + args.seconds)]
    if window.empty:
        raise SystemExit("No analyzed frames in that time window.")
    tracks = pd.read_csv(run_dir / "tracks.csv")
    by_frame = {f: g for f, g in tracks.groupby("frame")}
    empty = tracks.iloc[0:0]
    people = track_people(run_dir)
    matches, other = load_matches(resolve_path("outputs/matching"), args.sequence)

    finder = PersonEyes(track_cfg["capture"])
    segmenter = IrisSegmenter.from_config()
    sessions = defaultdict(lambda: CaptureSession(cfg))
    crop_iris: dict[int, float] = {}
    height, levels = demo_cfg["height"], seg_cfg["iris_levels"]
    fps = track_cfg["video_fps"]
    key_saved, width = 0, None
    video_path = out_dir / "what_argus_sees.mp4"

    with imageio.get_writer(video_path, fps=fps, codec="libx264", quality=8,
                            macro_block_size=1, pixelformat="yuv420p") as writer:
        for row in tqdm(window.itertuples(), total=len(window), desc="rendering", unit="frame"):
            image = cv2.imread(str(frames_dir / f"{int(row.frame):08d}.jpg"))
            if image is None:
                raise SystemExit(f"Frame {row.frame} not found in {frames_dir}")
            scale = height / image.shape[0]
            view = cv2.resize(image, (int(round(image.shape[1] * scale)), height),
                              interpolation=cv2.INTER_LINEAR)
            rows = by_frame.get(row.frame, empty)
            shown = draw_frame(view, scale, image, rows, float(row.t), int(row.frame), finder, segmenter,
                               sessions, people, crop_iris)
            put(view, f"t = {row.t:.1f} s   people in view: {len(rows)}", (12, 28), 0.7)
            frame = even(np.hstack([view, side_panel(height, demo_cfg["panel_width"], demo_cfg["thumb_px"],
                                                     shown, sessions, levels)]))
            width = frame.shape[1]
            writer.append_data(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            captured_now = any(i["decision"] is not None and i["decision"].accepted
                               for p in shown for i in p["eyes"])
            if key_saved < KEY_FRAMES and captured_now:
                cv2.imwrite(str(out_dir / f"frame_{key_saved:02d}.png"), frame)
                key_saved += 1

        summary_people = []
        for track, session in sessions.items():
            session.finalize()
            caps = [c for side in SIDES for c in session.captures[side]]
            if not caps:
                continue
            masks = segmenter.masks([c.crop for c in caps])
            maps = [unwrap(c.crop, m, crop_iris.get(id(c.crop), c.quality.measures["iris_diameter_px"]),
                           seg_cfg["mapping"]) for c, m in zip(caps, masks)]
            n_usable = sum(usable(mask_share(m), c.quality.grade, bool(getattr(c, "fallback", False)), gate)
                           for c, m in zip(caps, masks))
            label = f"person {track}" + (f" (true {people[track]})" if people.get(track) else "")
            match = matches.get(track)
            if match is None and (matches or other is not None):
                match = location1_outcome(people.get(track) or "", int(n_usable), other)
            all_caps = list(zip([c.crop for c in caps], masks, maps))
            image_name = f"people/track_{track:03d}.png"
            cv2.imwrite(str(out_dir / image_name), person_strip(all_caps[:PERSON_CAPTURES]))
            summary_people.append({
                "track": track, "label": label, "captures": len(caps), "usable": int(n_usable),
                "grades": [c.quality.grade for c in caps],
                "coverage": float(np.mean([m.coverage for m in maps])),
                "image": image_name,
                "caps": all_caps[:RESULT_CAPTURES],
                "match": match,
            })
        summary_people.sort(key=lambda p: (p["usable"], p["captures"]), reverse=True)
        card = result_card(width, height, summary_people[:RESULT_PEOPLE])
        for _ in range(int(demo_cfg["result_hold_s"] * fps)):
            writer.append_data(cv2.cvtColor(card, cv2.COLOR_BGR2RGB))
    finder.close()

    cv2.imwrite(str(out_dir / "result.png"), card)
    result = {
        "sequence": args.sequence, "start_s": args.start, "seconds": args.seconds,
        "frames": len(window),
        "people": [{k: v for k, v in p.items() if k != "caps"} for p in summary_people],
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))
    print(f"Saved {video_path}")
    print(f"Saved result.png, result.json, people images, and {key_saved} key frames in {out_dir}")
    for p in summary_people:
        m = p["match"]
        text = f"{m['text']} ({m['decision']})" if m else "no match run"
        print(f"  {p['label']}: {p['captures']} captures ({p['usable']} usable), "
              f"iris visible {p['coverage']:.0%}; {text}")


if __name__ == "__main__":
    main()