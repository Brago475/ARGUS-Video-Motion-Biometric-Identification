"""Draws the matching result per person for a pair of ChokePoint locations.

For each person seen at location 2: their best eye capture, the person ARGUS matched at
location 1, and the correct person at location 1 when the match is wrong. Each eye is shown
with its segmented iris. Crops are enlarged for viewing only.

Uses saved results only: match_locations output and the eye captures of both locations.

Output: outputs/matching/<location1>__<location2>/result_per_person.png

Example: python -m scripts.render_matches --location1 P1E_S1_C1 --location2 P1L_S1_C1
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from models.segmenter import IrisSegmenter
from pipeline.config import load_config, resolve_path
from pipeline.render import segmented

BG = (22, 22, 26)
PANEL = (34, 34, 40)
LINE = (58, 58, 66)
TEXT = (236, 236, 240)
MUTED = (150, 150, 160)
GREEN = (72, 199, 116)
RED = (230, 82, 82)
AMBER = (232, 174, 62)
BLUE = (100, 162, 240)

TILE = 150
GAP = 8
PAD = 32
COL_GAP = 32
RESULT_W = 380
ROW_H = TILE + 58
EYE_W = 2 * TILE + GAP
GRADE_ORDER = {"high": 0, "medium": 1, "low": 2}
FONT_FILES = {
    False: ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"],
    True: ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
           "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"],
}


def font(size: int, bold: bool = False):
    for path in FONT_FILES[bold]:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def fit(image_bgr: np.ndarray, size: int = TILE) -> Image.Image:
    """Enlarges an image into a square tile, keeping its shape."""
    h, w = image_bgr.shape[:2]
    scale = size / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    small = cv2.resize(image_bgr, (nw, nh), interpolation=cv2.INTER_CUBIC)
    tile = Image.new("RGB", (size, size), PANEL)
    tile.paste(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)), ((size - nw) // 2, (size - nh) // 2))
    return tile


def load_location(captures_root: Path, sequence: str):
    folder = captures_root / sequence
    manifest = pd.read_csv(folder / "manifest.csv", dtype={"person": str})
    manifest["person"] = manifest["person"].fillna("")
    return folder, manifest


def best_capture(folder: Path, manifest: pd.DataFrame, track: int):
    """Highest-grade capture with the largest iris, and the track's capture count."""
    rows = manifest[manifest["track"] == track]
    if rows.empty:
        return None, 0
    rows = rows.assign(_grade=rows["grade"].map(GRADE_ORDER).fillna(9))
    pick = rows.sort_values(["_grade", "iris_diameter_px"], ascending=[True, False]).iloc[0]
    return cv2.imread(str(folder / pick["path"])), len(rows)


def track_of(manifest: pd.DataFrame, person: str):
    """Track with the most captures for a ground-truth person."""
    rows = manifest[manifest["person"] == person]
    return None if rows.empty else int(rows.groupby("track").size().idxmax())


def outcome(r) -> tuple[str, tuple]:
    if r.decision == "same person":
        return ("Right person", GREEN) if r.best_is_correct else ("Wrong person", RED)
    if r.evaluated:
        return "Missed", AMBER
    return "New person", GREEN


def pick_rows(matches: pd.DataFrame, count: int) -> pd.DataFrame:
    """Right matches first (up to half), then mistakes, by score."""
    if count <= 0 or len(matches) <= count:
        return matches.sort_values("score", ascending=False)
    right = matches[matches["decision"].eq("same person") & matches["best_is_correct"]]
    right = right.sort_values("score", ascending=False).head(math.ceil(count / 2))
    rest = matches.drop(right.index).sort_values("score", ascending=False).head(count - len(right))
    return pd.concat([right, rest])


class Card:
    def __init__(self, width: int, height: int):
        self.image = Image.new("RGB", (width, height), BG)
        self.draw = ImageDraw.Draw(self.image)

    def text(self, xy, text, size=18, color=TEXT, bold=False):
        self.draw.text(xy, text, font=font(size, bold), fill=color)

    def badge(self, x, y, label, color):
        f = font(18, True)
        w = int(self.draw.textlength(label, font=f)) + 28
        self.draw.rounded_rectangle((x, y, x + w, y + 34), radius=17, fill=color)
        self.draw.text((x + 14, y + 6), label, font=f, fill=BG)

    def eye(self, x, y, crop, segmenter, caption):
        if crop is None:
            self.draw.rounded_rectangle((x, y, x + EYE_W, y + TILE), radius=8, outline=LINE)
            self.text((x + 16, y + TILE // 2 - 10), caption, 16, MUTED)
            return
        mask = segmenter.masks([crop])[0]
        self.image.paste(fit(crop), (x, y))
        self.image.paste(fit(segmented(crop, mask)), (x + TILE + GAP, y))
        self.text((x, y + TILE + 8), caption, 16, MUTED)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--location1", default="P1E_S1_C1")
    parser.add_argument("--location2", default="P1L_S1_C1")
    parser.add_argument("--rows", type=int, default=6, help="people to show; 0 shows everyone")
    args = parser.parse_args()

    track_cfg = load_config("tracking")
    captures_root = resolve_path(track_cfg["capture"]["output_dir"])
    pair_dir = resolve_path("outputs/matching") / f"{args.location1}__{args.location2}"
    summary = json.loads((pair_dir / "summary.json").read_text())
    matches = pd.read_csv(pair_dir / "matches.csv",
                          dtype={"true_person_location1": str, "true_person_location2": str})
    matches[["true_person_location1", "true_person_location2"]] = (
        matches[["true_person_location1", "true_person_location2"]].fillna(""))
    rows = pick_rows(matches, args.rows)

    folder1, man1 = load_location(captures_root, args.location1)
    folder2, man2 = load_location(captures_root, args.location2)
    segmenter = IrisSegmenter.from_config()
    threshold = summary["threshold"]
    people1 = summary["people_location1"]

    cols = [PAD + i * (EYE_W + COL_GAP) for i in range(4)]
    width = cols[3] + RESULT_W + PAD
    top = 150
    height = top + len(rows) * ROW_H + 110
    card = Card(width, height)

    card.text((PAD, 26), f"Matching across locations: {args.location1} to {args.location2}", 30, TEXT, True)
    card.text((PAD, 68), f"Each row is one person seen at location 2, compared with all {people1} people "
                         f"tracked at location 1. Green on each eye is the segmented iris.", 17, MUTED)
    headers = ["Seen at location 2", "ARGUS match at location 1", "Correct person at location 1", "Result"]
    for x, label in zip(cols, headers):
        card.text((x, 112), label, 19, BLUE, True)
    card.draw.line((PAD, top - 8, width - PAD, top - 8), fill=LINE, width=2)

    y = top + 6
    for r in rows.itertuples():
        crop2, n2 = best_capture(folder2, man2, int(r.location2_track))
        card.eye(cols[0], y, crop2, segmenter, f"Track {r.location2_track}, {n2} captures")

        crop1, n1 = best_capture(folder1, man1, int(r.location1_track))
        card.eye(cols[1], y, crop1, segmenter, f"Track {r.location1_track}, {n1} captures")

        true = r.true_person_location2
        if r.best_is_correct:
            card.text((cols[2], y + TILE // 2 - 10), "Same as the match", 17, MUTED)
        elif true and track_of(man1, true) is not None:
            t = track_of(man1, true)
            crop3, n3 = best_capture(folder1, man1, t)
            card.eye(cols[2], y, crop3, segmenter, f"Track {t}, {n3} captures")
        else:
            card.text((cols[2], y + TILE // 2 - 10), "Not seen at location 1", 17, MUTED)

        label, color = outcome(r)
        card.badge(cols[3], y + 4, label, color)
        lines = [f"Score {r.score:.3f}, match line {threshold:.3f}"]
        if not pd.isna(r.true_rank):
            lines.append(f"Correct person ranked {int(r.true_rank)} of {people1}")
        lines.append(f"Ground truth: {true or 'not labeled'}")
        for k, line in enumerate(lines):
            card.text((cols[3], y + 52 + 26 * k), line, 17, TEXT if k == 0 else MUTED)

        y += ROW_H
        card.draw.line((PAD, y - 12, width - PAD, y - 12), fill=LINE, width=1)

    chance = 100 / people1 if people1 else 0
    card.text((PAD, height - 88),
              f"Rank-1: {summary['rank1_raw'] * 100:.0f}% raw, {summary['rank1'] * 100:.0f}% adjusted "
              f"(chance {chance:.0f}%).   Accepted as the same person: {summary['accepted']} "
              f"({summary['accepted_correct']} right, {summary['accepted_wrong']} wrong).", 18, TEXT)
    card.text((PAD, height - 56),
              f"Showing {len(rows)} of {len(matches)} people. Match line comes from validation data, "
              f"not tuned for this camera. Eye crops are enlarged for viewing only.", 16, MUTED)

    out = pair_dir / "result_per_person.png"
    card.image.save(out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()