"""Renders connected runs as video: each tracked person boxed with their latest eye decision, and a
side panel with the steps, the eyes kept so far (labeled right or left, iris marked), and each
person's result once they leave. After a later location, a match card per person shows the person
at both locations (cut out and in the camera view) with their eyes, the score against the match
line, and the result.

Several locations render into one video with a title card per part and an end card.

Output: outputs/runs/<location>/video.mp4, or --out

Examples:
  python -m scripts.render_run_video --location b10_entry --start 0 --seconds 40
  python -m scripts.render_run_video --location check_entry --location check_leave --out outputs/app/demo_full.mp4 --quality 5
"""

import argparse
import textwrap

import cv2
import imageio.v2 as imageio
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from models.segmenter import IrisSegmenter
from pipeline.config import load_config, resolve_path
from pipeline.draw import font, tile
from scripts.render_subjects import NAME, FrameReader, load_run

HEIGHT = 600
PANEL = 480
THUMB = 96
CARD_EYE = 90
EYES_SHOWN = 3
RESULTS_SHOWN = 4
KEPT = (72, 199, 116)
REJECTED = (230, 82, 82)
AMBER = (240, 180, 60)
IDLE = (150, 150, 160)
INK = (236, 236, 240)
BG = (22, 22, 26)
TEXT_COLS = {"subject": str, "best_match": str, "ground_truth": str, "best_match_truth": str}
PARTS = [("entering", "ARGUS tracks each person, finds the right and left eye, keeps the best pictures, "
                      "finds the iris, and saves each person."),
         ("leaving", "The same steps, then each person is matched against the people saved at the entrance.")]
STEPS = [("1 Track", "box on each person"), ("2 Eyes", "right and left, kept or rejected"),
         ("3 Iris", "green on each kept eye"), ("4 Match", "after everyone has left")]


def short(note: str) -> str:
    note = note.split("(")[0].strip()
    return "captured" if note == "captured" else note.replace("not clear enough: ", "")


def fit(image: np.ndarray, w: int, h: int) -> Image.Image:
    ih, iw = image.shape[:2]
    s = min(w / iw, h / ih)
    resized = cv2.resize(image, (max(1, int(iw * s)), max(1, int(ih * s))), interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))


def kept_eyes(run: dict, segmenter) -> list:
    """(frame, person, side, crop, iris mask) for every kept eye picture."""
    kept = []
    for folder in sorted((run["dir"] / "captures").glob("person_*")):
        pid = int(folder.name.split("_")[1])
        for p in sorted(folder.glob("*.png")):
            m = NAME.match(p.name)
            if m:
                kept.append((int(m.group(1)), pid, p.stem.split("_")[1], cv2.imread(str(p))))
    masks = segmenter.masks([k[3] for k in kept]) if kept else []
    return [(f, pid, side, crop, mask) for (f, pid, side, crop), mask in zip(kept, masks)]


def one_per_side(eyes: list) -> list:
    first = {}
    for e in eyes:
        first.setdefault(e[2], e)
    return [first[s] for s in ("right", "left") if s in first]


def people(run: dict) -> pd.DataFrame:
    df = pd.read_csv(run["dir"] / "people.csv", dtype=TEXT_COLS)
    for col in TEXT_COLS:
        df[col] = df[col].fillna("")
    return df[df["captures"] > 0].sort_values("last_s")


def result_text(p) -> tuple[str, tuple]:
    right = " (right person)" if p.ground_truth and p.ground_truth == p.best_match_truth else ""
    if p.status == "matched":
        return f"person {p.person}: matched {p.best_match} {p.score:.2f}{right}", KEPT
    if p.best_match:
        return f"person {p.person}: closest {p.best_match} {p.score:.2f}, below line{right}", IDLE
    return f"person {p.person}: saved as {p.subject}", INK


def verdict(p) -> tuple[str, tuple]:
    same = bool(p.ground_truth) and p.ground_truth == p.best_match_truth
    if p.status == "matched":
        return ("Matched: same person", KEPT) if same else ("Matched the wrong person", REJECTED)
    if same:
        return "Right person ranked first, but below the match line: not accepted", AMBER
    if p.ground_truth:
        return "Different person: correctly not accepted", KEPT
    return "Below the match line: not accepted", IDLE


def card(size: tuple, lines: list) -> np.ndarray:
    canvas = Image.new("RGB", size, BG)
    d = ImageDraw.Draw(canvas)
    y = size[1] // 3
    for i, text in enumerate(lines):
        for part in textwrap.wrap(text, 70):
            d.text((60, y), part, font=font(30 if i == 0 else 20, i == 0), fill=INK)
            y += 44 if i == 0 else 30
        y += 12
    return np.asarray(canvas)


def match_card(size: tuple, p, now: dict, then: dict, line: float) -> np.ndarray:
    canvas = Image.new("RGB", size, BG)
    d = ImageDraw.Draw(canvas)
    d.text((30, 20), f"4 Match: person {p.person}", font=font(24, True), fill=INK)

    def column(x: int, title: str, info: dict):
        d.text((x, 62), title, font=font(18, True), fill=INK)
        d.text((x, 88), info["label"], font=font(13), fill=IDLE)
        if info["portrait"] is not None:
            canvas.paste(fit(info["portrait"], 170, 290), (x, 116))
        if info["scene"] is not None:
            canvas.paste(fit(info["scene"], 380, 190), (x + 190, 116))
        for i, (_, _, side, crop, mask) in enumerate(one_per_side(info["eyes"])):
            ex = x + 190 + i * (CARD_EYE + 12)
            canvas.paste(tile(crop, CARD_EYE, mask), (ex, 316))
            d.text((ex, 320 + CARD_EYE), f"{side} eye", font=font(13), fill=INK)

    column(30, "Now, leaving", now)
    column(size[0] // 2 + 20, f"Saved earlier as {p.best_match}", then)

    bx, by, bw, bh = 30, 470, size[0] - 60, 24
    d.text((bx, by - 28), f"Score {p.score:.2f}", font=font(18, True), fill=INK)
    d.rectangle((bx, by, bx + bw, by + bh), outline=IDLE, width=2)
    d.rectangle((bx, by, bx + int(bw * min(1.0, max(0.0, p.score))), by + bh),
                fill=KEPT if p.status == "matched" else IDLE)
    lx = bx + int(bw * line)
    d.line((lx, by - 8, lx, by + bh + 8), fill=INK, width=3)
    d.text((lx - 50, by + bh + 8), f"match line {line:.2f}", font=font(14), fill=INK)
    text, color = verdict(p)
    d.text((30, 548), text, font=font(22, True), fill=color)
    return np.asarray(canvas)


def render_location(writer, location: str, label: str, intro: str | None, args, work, segmenter, hold: int):
    run = load_run(location)
    reader = FrameReader(run["summary"]["source"], work)
    boxes, dec = run["boxes"], run["decisions"]
    end = args.start + args.seconds if args.seconds else float("inf")
    window = boxes[(boxes["t"] >= args.start) & (boxes["t"] <= end)]
    frames = sorted(window["frame"].unique())
    if not frames:
        raise SystemExit(f"{location}: no tracked people in that time window.")
    kept = kept_eyes(run, segmenter)
    ppl = people(run)
    size = None
    latest: dict[int, tuple[str, tuple]] = {}
    portraits: dict[int, tuple] = {}

    for f in frames:
        image = reader.read(int(f))
        if image is None:
            continue
        scale = HEIGHT / image.shape[0]
        view = cv2.resize(image, (int(image.shape[1] * scale), HEIGHT))
        if size is None:
            size = (view.shape[1] + PANEL, HEIGHT)
            if intro:
                intro_card = card(size, [label, intro])
                for _ in range(hold):
                    writer.append_data(intro_card)
        canvas = Image.new("RGB", size, BG)
        canvas.paste(Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)), (0, 0))
        d = ImageDraw.Draw(canvas)

        for r in dec[dec["frame"] == f].itertuples():
            if r.side in ("right", "left"):
                latest[int(r.person)] = (f"{r.side} eye: {short(r.note)}", KEPT if r.accepted else REJECTED)
        here = window[window["frame"] == f]
        for b in here.itertuples():
            ox1, oy1, ox2, oy2 = (int(v) for v in (b.x1, b.y1, b.x2, b.y2))
            area = (ox2 - ox1) * (oy2 - oy1)
            if area > portraits.get(b.person, (0,))[0]:
                crop = image[max(0, oy1):oy2, max(0, ox1):ox2]
                if crop.size:
                    scene = image.copy()
                    cv2.rectangle(scene, (ox1, oy1), (ox2, oy2), KEPT[::-1], 4)
                    portraits[b.person] = (area, crop.copy(), scene)
            x1, y1, x2, y2 = (int(v * scale) for v in (b.x1, b.y1, b.x2, b.y2))
            color = KEPT if any(k[1] == b.person and k[0] <= f for k in kept) else IDLE
            d.rectangle((x1, y1, x2, y2), outline=color, width=3)
            d.text((x1 + 4, max(36, y1 - 22)), f"person {b.person}", font=font(16, True), fill=color)
            if b.person in latest:
                text, c = latest[b.person]
                d.rectangle((x1, y2 - 24, x2, y2), fill=(0, 0, 0))
                d.text((x1 + 4, y2 - 21), text[:34], font=font(13), fill=c)

        t = float(here["t"].iloc[0])
        top = f"{label}   " if label else ""
        d.rectangle((0, 0, view.shape[1], 34), fill=(0, 0, 0))
        d.text((12, 8), f"{top}t = {t:.1f} s   people in view: {len(here)}", font=font(16, True), fill=INK)

        px = view.shape[1] + 16
        d.text((px, 12), "ARGUS-Video", font=font(22, True), fill=INK)
        for i, (name, text) in enumerate(STEPS):
            d.text((px, 46 + 20 * i), f"{name}: {text}", font=font(13), fill=INK)
        so_far = [k for k in kept if k[0] <= f]
        d.text((px, 132), f"Latest eyes kept ({len(so_far)} so far), iris in green", font=font(14, True), fill=INK)
        y = 154
        for _, pid, side, crop, mask in so_far[-EYES_SHOWN:][::-1]:
            canvas.paste(tile(crop, THUMB), (px, y))
            canvas.paste(tile(crop, THUMB, mask), (px + THUMB + 8, y))
            d.text((px + 2 * THUMB + 20, y + THUMB // 2 - 20), f"person {pid}", font=font(14), fill=INK)
            d.text((px + 2 * THUMB + 20, y + THUMB // 2 + 2), f"{side} eye", font=font(14, True), fill=KEPT)
            y += THUMB + 8
        done = [result_text(p) for p in ppl.itertuples() if p.last_s <= t]
        d.text((px, y + 4), "When each person leaves", font=font(14, True), fill=INK)
        for i, (text, c) in enumerate(done[-RESULTS_SHOWN:]):
            d.text((px, y + 26 + 19 * i), text[:58], font=font(13), fill=c)
        writer.append_data(np.asarray(canvas))
    return run["summary"], size, len(frames), kept, ppl, portraits


def person_info(pid: int, kept: list, portraits: dict, label: str) -> dict:
    _, portrait, scene = portraits.get(pid, (0, None, None))
    return {"eyes": [k for k in kept if k[1] == pid], "portrait": portrait, "scene": scene, "label": label}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--location", action="append", help="repeat for several locations, in order")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--seconds", type=float, help="default: the whole run")
    parser.add_argument("--out", help="output video (default: the run folder's video.mp4)")
    parser.add_argument("--fps", type=float, default=10)
    parser.add_argument("--quality", type=int, default=8, help="1 to 10, higher is sharper and larger")
    args = parser.parse_args()

    locations = args.location or ["b10_entry"]
    demo = bool(args.out) or len(locations) > 1
    out = resolve_path(args.out) if args.out else load_run(locations[0])["dir"] / "video.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    work = resolve_path(load_config("datasets")["paths"]["work_dir"])
    segmenter = IrisSegmenter.from_config()
    hold = int(args.fps * 3)
    card_hold = int(args.fps * 3)

    total, summary, size, saved = 0, None, None, {}
    with imageio.get_writer(out, fps=args.fps, codec="libx264", quality=args.quality, macro_block_size=1,
                            pixelformat="yuv420p") as writer:
        for i, location in enumerate(locations):
            name, intro = PARTS[min(i, 1)]
            label = f"Part {i + 1} of {len(locations)}: {name}" if demo else ""
            summary, size, n, kept, ppl, portraits = render_location(
                writer, location, label, intro if demo else None, args, work, segmenter, hold)
            total += n
            where = f"Location {i + 1}: {name}, camera {summary['source']}"
            if demo and i > 0:
                for p in ppl.itertuples():
                    if p.best_match in saved:
                        frame = match_card(size, p, person_info(p.person, kept, portraits, where),
                                           saved[p.best_match], summary["match_line"])
                        for _ in range(card_hold):
                            writer.append_data(frame)
            for p in ppl.itertuples():
                if p.status == "new subject":
                    saved[p.subject] = person_info(p.person, kept, portraits, where)
        if demo and summary:
            usable = summary["people_tracked"] - summary["no_usable_eye"]
            wrong = summary["matched"] - summary["matched_correct"]
            end = card(size, ["Result at the second entrance",
                              f"{summary['people_tracked']} people tracked, {usable} with a usable eye, "
                              f"{summary['matched']} matched, wrong person accepted: {wrong}.",
                              f"Match line {summary['match_line']}. Version {summary.get('version', '-')}."])
            for _ in range(hold):
                writer.append_data(end)
    print(f"Saved {out} ({total} frames)")


if __name__ == "__main__":
    main()