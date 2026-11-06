"""Draws one sheet per person from connected runs: video frame, tracked person, eyes kept
(original and with the iris marked), eyes rejected with the reason, and the match result.

With two locations, each person at the second location is shown next to the person they
matched at the first location, or their closest match there when the score is below the
match line. Eye pictures get a contrast lift for viewing only.

Output: outputs/runs/<last location>/sheets/person_<id>.png

Example: python -m scripts.render_subjects --locations portal1_entry portal1_leave
"""

import argparse
import json
import re
from pathlib import Path

import cv2
import pandas as pd

from models.segmenter import IrisSegmenter
from pipeline.config import load_config, resolve_path
from pipeline.draw import AMBER, BLUE, BOX_BGR, GREEN, LINE, MUTED, RED, TEXT, Canvas, fit_width, tile
from pipeline.person_eyes import head_region

VIDEO_TYPES = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
PAD = 32
FRAME_W = 440
HEAD = 210
KEPT = 136
REJ = 116
GAP = 10
COL_GAP = 28
MAX_KEPT = 3
MAX_REJ = 3
NAME = re.compile(r"^(\d+)_(right|left)(?:_(\d+))?\.png$")


class FrameReader:
    def __init__(self, source: str, work_dir: Path):
        self.video = Path(source).suffix.lower() in VIDEO_TYPES
        self.cap = cv2.VideoCapture(str(source)) if self.video else None
        self.folder = None if self.video else work_dir / "chokepoint" / source

    def read(self, index: int):
        if self.video:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = self.cap.read()
            return image if ok else None
        return cv2.imread(str(self.folder / f"{index:08d}.jpg"))


def load_run(location: str) -> dict:
    d = resolve_path("outputs/runs") / location
    text = {"subject": str, "best_match": str, "ground_truth": str, "best_match_truth": str}
    people = pd.read_csv(d / "people.csv", dtype=text)
    people[list(text)] = people[list(text)].fillna("")
    summary = json.loads((d / "summary.json").read_text())
    return {"dir": d, "location": location, "people": people, "summary": summary,
            "boxes": pd.read_csv(d / "boxes.csv"), "decisions": pd.read_csv(d / "decisions.csv")}


def pictures(folder: Path) -> list[tuple[int, str, int, Path]]:
    out = []
    for p in sorted(folder.glob("*.png")) if folder.exists() else []:
        m = NAME.match(p.name)
        if m:
            out.append((int(m.group(1)), m.group(2), int(m.group(3) or 0), p))
    return out


def verdict(r) -> tuple[str, tuple] | None:
    """Ground-truth badge: right, wrong, or the right person found below the line."""
    truth, best = r["ground_truth"], r["best_match_truth"]
    if not truth or r["status"] == "no usable eye":
        return None
    if r["status"] == "matched":
        return ("Right per ground truth", GREEN) if best == truth else ("Wrong per ground truth", RED)
    if best and best == truth:
        return "Right person found, below the line", AMBER
    if r["correct"] in (True, "True"):
        return "Right: not seen before", GREEN
    return "Missed per ground truth", RED


def person_row(run: dict, pid: int, reader: FrameReader, head_cfg: dict) -> dict:
    row = run["people"][run["people"]["person"] == pid].iloc[0]
    kept = sorted(pictures(run["dir"] / "captures" / f"person_{pid:03d}"), key=lambda k: (k[2], k[1]))
    rejected = pictures(run["dir"] / "rejected" / f"person_{pid:03d}")
    dec = run["decisions"]
    reasons = []
    for frame, side, _, path in rejected[:MAX_REJ]:
        hit = dec[(dec["person"] == pid) & (dec["frame"] == frame) & (dec["side"] == side) & ~dec["accepted"]]
        reasons.append((cv2.imread(str(path)), hit["note"].iloc[0] if len(hit) else "rejected"))

    boxes = run["boxes"][run["boxes"]["person"] == pid]
    frame_index = kept[0][0] if kept else int(boxes["frame"].iloc[len(boxes) // 2])
    at = boxes[boxes["frame"] == frame_index]
    box = at.iloc[0] if len(at) else boxes.iloc[len(boxes) // 2]
    image = reader.read(int(box["frame"]))
    head = None
    if image is not None:
        b = (box["x1"], box["y1"], box["x2"], box["y2"])
        region = head_region(b, image.shape, head_cfg)
        if region is not None:
            x1, y1, x2, y2 = region
            head = image[y1:y2, x1:x2].copy()
        view = image.copy()
        cv2.rectangle(view, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), BOX_BGR, 3)
        image = view
    eye_rows = dec[(dec["person"] == pid) & dec["side"].isin(["right", "left"])]
    return {"row": row, "frame": image, "t": float(box["t"]), "head": head,
            "kept": [cv2.imread(str(k[3])) for k in kept[:MAX_KEPT]], "kept_total": len(kept),
            "rejected": reasons, "eyes_seen": len(eye_rows), "eyes_rejected": int((~eye_rows["accepted"]).sum())}


def draw_row(c: Canvas, y: int, title: str, view: dict, segmenter) -> int:
    r = view["row"]
    c.text((PAD, y), title, 20, BLUE, True)
    c.text((PAD, y + 28), f"Track {r['person']}, seen {r['first_s']:.1f} to {r['last_s']:.1f} s.  "
                          f"Eyes checked: {view['eyes_seen']}, rejected: {view['eyes_rejected']}, "
                          f"kept: {view['kept_total']}." + (f"  Ground truth: {r['ground_truth']}"
                                                            if r["ground_truth"] else ""), 16, MUTED)
    top = y + 62
    x = PAD
    kept_w = MAX_KEPT * KEPT + (MAX_KEPT - 1) * GAP
    heads = ["Video frame", "Tracked person", "Eyes kept: original, then iris marked", "Eyes rejected"]
    widths = [FRAME_W, HEAD, kept_w, MAX_REJ * REJ + (MAX_REJ - 1) * GAP]
    for h, w in zip(heads, widths):
        c.text((x, top), h, 15, TEXT, True)
        x += w + COL_GAP
    top += 26

    x, bottom = PAD, top
    if view["frame"] is not None:
        frame = fit_width(view["frame"], FRAME_W)
        c.paste(frame, x, top)
        c.text((x + 8, top + 6), f"t = {view['t']:.1f} s", 15, TEXT, True)
        bottom = max(bottom, top + frame.height)
    x += FRAME_W + COL_GAP
    if view["head"] is not None and view["head"].size:
        c.paste(tile(view["head"], HEAD), x, top)
    bottom = max(bottom, top + HEAD)
    x += HEAD + COL_GAP

    if view["kept"]:
        masks = segmenter.masks(view["kept"])
        for k, (crop, mask) in enumerate(zip(view["kept"], masks)):
            kx = x + k * (KEPT + GAP)
            c.paste(tile(crop, KEPT), kx, top)
            c.paste(tile(crop, KEPT, mask), kx, top + KEPT + GAP)
        bottom = max(bottom, top + 2 * KEPT + GAP)
    else:
        c.text((x, top + 8), "No eye passed the checks", 16, AMBER)
        bottom = max(bottom, top + KEPT)
    x += kept_w + COL_GAP

    for k, (crop, reason) in enumerate(view["rejected"]):
        rx = x + k * (REJ + GAP)
        c.paste(tile(crop, REJ), rx, top)
        for j, line in enumerate(c.wrap(reason.capitalize(), 13, REJ)[:3]):
            c.text((rx, top + REJ + 6 + 17 * j), line, 13, RED)
    if not view["rejected"]:
        c.text((x, top + 8), "None saved", 16, MUTED)
    bottom = max(bottom, top + REJ + 58)
    return bottom + 24


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--locations", nargs="+", required=True, help="earlier location first")
    parser.add_argument("--person", type=int, nargs="*", help="people at the last location (default: all with a kept eye)")
    args = parser.parse_args()

    data_cfg, track_cfg = load_config("datasets"), load_config("tracking")
    work_dir = resolve_path(data_cfg["paths"]["work_dir"])
    runs = [load_run(loc) for loc in args.locations]
    last, first = runs[-1], runs[0] if len(runs) > 1 else None
    readers = {r["location"]: FrameReader(r["summary"]["source"], work_dir) for r in runs}
    segmenter = IrisSegmenter.from_config()
    head_cfg = track_cfg["capture"]
    line = last["summary"]["match_line"]

    people = last["people"]
    chosen = args.person or people[people["captures"] > 0]["person"].tolist()
    out_dir = last["dir"] / "sheets"
    out_dir.mkdir(parents=True, exist_ok=True)
    width = PAD * 2 + FRAME_W + HEAD + (MAX_KEPT * KEPT + (MAX_KEPT - 1) * GAP) + \
        (MAX_REJ * REJ + (MAX_REJ - 1) * GAP) + 3 * COL_GAP

    for pid in chosen:
        here = person_row(last, pid, readers[last["location"]], head_cfg)
        r = here["row"]
        partner, partner_title = None, ""
        if first is not None and r["status"] != "no usable eye":
            target = r["subject"] if r["status"] == "matched" else r["best_match"]
            cand = first["people"][first["people"]["subject"] == target]
            if len(cand):
                partner = person_row(first, int(cand.iloc[0]["person"]), readers[first["location"]], head_cfg)
                partner_title = (f"Matched at {first['location']}" if r["status"] == "matched"
                                 else f"Closest match at {first['location']} (below the match line)")

        c = Canvas(width, 1600)
        c.text((PAD, 24), f"Subject {r['subject'] or '(none)'}", 30, TEXT, True)
        label, color = {"matched": ("Matched", GREEN), "new subject": ("New subject", BLUE),
                        "no usable eye": ("No usable eye", AMBER)}[r["status"]]
        bx = PAD + 290
        bx += c.badge(bx, 28, label, color) + 12
        v = verdict(r)
        if v:
            c.badge(bx, 28, v[0], v[1])
        detail = f"Location: {last['location']}."
        if pd.notna(r["score"]):
            detail += f"  Best score {float(r['score']):.3f} ({r['best_match']}), match line {line:.3f}."
        c.text((PAD, 74), detail, 17, TEXT)
        c.line(PAD, 108, width - PAD, LINE, 2)

        y = draw_row(c, 124, f"Seen at {last['location']}", here, segmenter)
        if partner is not None:
            c.line(PAD, y - 8, width - PAD)
            y = draw_row(c, y + 8, partner_title, partner, segmenter)
        c.text((PAD, y + 4), "Eye pictures have a contrast lift for viewing only; matching uses the original crops. "
                             "Green marks the iris found by At-UNet.", 14, MUTED)
        sheet = c.image.crop((0, 0, width, y + 34))
        path = out_dir / f"person_{pid:03d}.png"
        sheet.save(path)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()