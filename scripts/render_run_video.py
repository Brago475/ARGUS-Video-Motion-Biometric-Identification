"""Renders connected runs as video: each tracked person boxed with their latest eye decision, and a
side panel with the steps, the eyes kept so far (original and iris marked), and each person's result
once they leave (saved, or matched against an earlier location).

Several locations render into one video with a title card per part and an end card.

Output: outputs/runs/<location>/video.mp4, or --out

Examples:
  python -m scripts.render_run_video --location b10_entry --start 0 --seconds 40
  python -m scripts.render_run_video --location check_entry --location check_leave --out outputs/app/demo_full.mp4 --quality 9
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
EYES_SHOWN = 3
RESULTS_SHOWN = 4
KEPT = (72, 199, 116)
REJECTED = (230, 82, 82)
IDLE = (150, 150, 160)
INK = (236, 236, 240)
BG = (22, 22, 26)
TEXT_COLS = {"subject": str, "best_match": str, "ground_truth": str, "best_match_truth": str}
PARTS = [("entering", "ARGUS tracks each person, finds the right and left eye, keeps the best pictures, "
                      "finds the iris, and saves each person."),
         ("leaving", "The same steps, then each person is matched against the people saved at the entrance.")]
STEPS = [("1 Track", "box on each person"), ("2 Eyes", "right and left, kept or rejected"),
         ("3 Iris", "green on each kept eye"), ("4 Match", "result when the person leaves")]


def short(note: str) -> str:
    note = note.split("(")[0].strip()
    return "captured" if note == "captured" else note.replace("not clear enough: ", "")


def kept_eyes(run: dict, segmenter) -> list:
    kept = []
    for folder in sorted((run["dir"] / "captures").glob("person_*")):
        pid = int(folder.name.split("_")[1])
        for p in sorted(folder.glob("*.png")):
            m = NAME.match(p.name)
            if m:
                kept.append((int(m.group(1)), pid, cv2.imread(str(p))))
    masks = segmenter.masks([k[2] for k in kept]) if kept else []
    return [(f, pid, crop, mask) for (f, pid, crop), mask in zip(kept, masks)]


def people(run: dict) -> pd.DataFrame:
    df = pd.read_csv(run["dir"] / "people.csv", dtype=TEXT_COLS)
    for col in TEXT_COLS:
        df[col] = df[col].fillna("")
    return df[df["captures"] > 0]


def result_text(p) -> tuple[str, tuple]:
    right = " (right person)" if p.ground_truth and p.ground_truth == p.best_match_truth else ""
    if p.status == "matched":
        return f"person {p.person}: matched {p.best_match} {p.score:.2f}{right}", KEPT
    if p.best_match:
        return f"person {p.person}: closest {p.best_match} {p.score:.2f}, below line{right}", IDLE
    return f"person {p.person}: saved as {p.subject}", INK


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

    for f in frames:
        image = reader.read(int(f))
        if image is None:
            continue
        scale = HEIGHT / image.shape[0]
        view = cv2.resize(image, (int(image.shape[1] * scale), HEIGHT))
        if size is None:
            size = (view.shape[1] + PANEL, HEIGHT)
            if intro:
                frame_card = card(size, [label, intro])
                for _ in range(hold):
                    writer.append_data(frame_card)
        canvas = Image.new("RGB", size, BG)
        canvas.paste(Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)), (0, 0))
        d = ImageDraw.Draw(canvas)

        for r in dec[dec["frame"] == f].itertuples():
            if r.side in ("right", "left"):
                latest[int(r.person)] = (f"{r.side} eye: {short(r.note)}", KEPT if r.accepted else REJECTED)
        here = window[window["frame"] == f]
        for b in here.itertuples():
            x1, y1, x2, y2 = (int(v * scale) for v in (b.x1, b.y1, b.x2, b.y2))
            color = KEPT if any(k[1] == b.person and k[0] <= f for k in kept) else IDLE
            d.rectangle((x1, y1, x2, y2), outline=color, width=3)
            d.text((x1 + 4, max(2, y1 - 22)), f"person {b.person}", font=font(16, True), fill=color)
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
        for _, pid, crop, mask in so_far[-EYES_SHOWN:][::-1]:
            canvas.paste(tile(crop, THUMB), (px, y))
            canvas.paste(tile(crop, THUMB, mask), (px + THUMB + 8, y))
            d.text((px + 2 * THUMB + 20, y + THUMB // 2 - 10), f"person {pid}", font=font(14), fill=INK)
            y += THUMB + 8
        done = [result_text(p) for p in ppl.itertuples() if p.last_s <= t]
        d.text((px, y + 4), "When each person leaves", font=font(14, True), fill=INK)
        for i, (text, c) in enumerate(done[-RESULTS_SHOWN:]):
            d.text((px, y + 26 + 19 * i), text[:58], font=font(13), fill=c)
        writer.append_data(np.asarray(canvas))
    return run["summary"], size, len(frames)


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

    total, summary, size = 0, None, None
    with imageio.get_writer(out, fps=args.fps, codec="libx264", quality=args.quality, macro_block_size=1,
                            pixelformat="yuv420p") as writer:
        for i, location in enumerate(locations):
            name, intro = PARTS[min(i, 1)]
            label = f"Part {i + 1} of {len(locations)}: {name}" if demo else ""
            summary, size, n = render_location(writer, location, label, intro if demo else None,
                                               args, work, segmenter, hold)
            total += n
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