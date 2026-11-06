"""Renders a connected run as a video: each tracked person boxed with their latest eye
decision, and a side panel with the eyes kept so far, original and with the iris marked.

Output: outputs/runs/<location>/video.mp4

Example: python -m scripts.render_run_video --location b10_entry --start 0 --seconds 40
"""

import argparse

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from models.segmenter import IrisSegmenter
from pipeline.config import load_config, resolve_path
from pipeline.draw import font, tile
from scripts.render_subjects import NAME, FrameReader, load_run

HEIGHT = 600
PANEL = 420
THUMB = 96
KEPT = (72, 199, 116)
REJECTED = (230, 82, 82)
IDLE = (150, 150, 160)
INK = (236, 236, 240)
BG = (22, 22, 26)


def short(note: str) -> str:
    note = note.split("(")[0].strip()
    return "captured" if note == "captured" else note.replace("not clear enough: ", "")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--location", default="b10_entry")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--seconds", type=float, default=40.0)
    args = parser.parse_args()

    data_cfg = load_config("datasets")
    run = load_run(args.location)
    reader = FrameReader(run["summary"]["source"], resolve_path(data_cfg["paths"]["work_dir"]))
    boxes, dec = run["boxes"], run["decisions"]
    window = boxes[(boxes["t"] >= args.start) & (boxes["t"] <= args.start + args.seconds)]
    frames = sorted(window["frame"].unique())
    if not frames:
        raise SystemExit("No tracked people in that time window.")

    kept = []
    for folder in sorted((run["dir"] / "captures").glob("person_*")):
        pid = int(folder.name.split("_")[1])
        for p in sorted(folder.glob("*.png")):
            m = NAME.match(p.name)
            if m:
                kept.append((int(m.group(1)), pid, cv2.imread(str(p))))
    segmenter = IrisSegmenter.from_config()
    masks = segmenter.masks([k[2] for k in kept]) if kept else []
    kept = [(f, pid, crop, mask) for (f, pid, crop), mask in zip(kept, masks)]

    latest: dict[int, tuple[str, tuple]] = {}
    out = run["dir"] / "video.mp4"
    with imageio.get_writer(out, fps=10, codec="libx264", quality=8, macro_block_size=1,
                            pixelformat="yuv420p") as writer:
        for f in frames:
            image = reader.read(int(f))
            if image is None:
                continue
            scale = HEIGHT / image.shape[0]
            view = cv2.resize(image, (int(image.shape[1] * scale), HEIGHT))
            canvas = Image.new("RGB", (view.shape[1] + PANEL, HEIGHT), BG)
            canvas.paste(Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)), (0, 0))
            d = ImageDraw.Draw(canvas)

            for r in dec[dec["frame"] == f].itertuples():
                if r.side in ("right", "left"):
                    latest[int(r.person)] = (f"{r.side}: {short(r.note)}", KEPT if r.accepted else REJECTED)
            here = window[window["frame"] == f]
            for b in here.itertuples():
                x1, y1, x2, y2 = (int(v * scale) for v in (b.x1, b.y1, b.x2, b.y2))
                has_kept = any(k[1] == b.person and k[0] <= f for k in kept)
                color = KEPT if has_kept else IDLE
                d.rectangle((x1, y1, x2, y2), outline=color, width=3)
                d.text((x1 + 4, max(2, y1 - 22)), f"person {b.person}", font=font(16, True), fill=color)
                if b.person in latest:
                    text, c = latest[b.person]
                    d.rectangle((x1, y2 - 24, x2, y2), fill=(0, 0, 0))
                    d.text((x1 + 4, y2 - 21), text[:34], font=font(13), fill=c)

            so_far = [k for k in kept if k[0] <= f]
            t = float(here["t"].iloc[0]) if len(here) else 0.0
            d.text((12, 10), f"t = {t:.1f} s   people in view: {len(here)}", font=font(17, True), fill=INK)
            px = view.shape[1] + 16
            d.text((px, 14), "ARGUS-Video", font=font(22, True), fill=INK)
            d.text((px, 46), f"Eyes kept so far: {len(so_far)}", font=font(15), fill=INK)
            d.text((px, 70), "Green box: has a scannable eye", font=font(13), fill=KEPT)
            d.text((px, 90), "Red text: eye rejected, with the reason", font=font(13), fill=REJECTED)
            d.text((px, 122), "Latest eyes kept (original, iris marked)", font=font(14, True), fill=INK)
            y = 148
            for frame_i, pid, crop, mask in so_far[-4:][::-1]:
                canvas.paste(tile(crop, THUMB), (px, y))
                canvas.paste(tile(crop, THUMB, mask), (px + THUMB + 8, y))
                d.text((px + 2 * THUMB + 20, y + THUMB // 2 - 10), f"person {pid}", font=font(14), fill=INK)
                y += THUMB + 12
            writer.append_data(np.asarray(canvas))
    print(f"Saved {out} ({len(frames)} frames)")


if __name__ == "__main__":
    main()