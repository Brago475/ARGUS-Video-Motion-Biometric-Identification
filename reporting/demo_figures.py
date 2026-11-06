"""Pictures and videos for the step-by-step demo: tracked frame, eyes in the head, every eye
decision, kept eyes with the iris and its map, the identification scores, and one video of
every step running together."""

import textwrap
from collections import defaultdict

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from pipeline.draw import fit_width, font, tile
from pipeline.person_eyes import head_region
from reporting.summary_figures import BLUE, GRAY, INK, INK2, SURFACE, _axes, _title, hbars

KEPT = (12, 150, 12)
REJECTED = (200, 50, 50)
NEUTRAL = (120, 120, 128)
BOX_BGR = (214, 120, 42)

V_BG = (22, 22, 26)
V_INK = (236, 236, 240)
V_MUTED = (120, 120, 130)
V_BLUE = (100, 162, 240)
V_GREEN = (72, 199, 116)
V_RED = (230, 82, 82)
V_ORANGE = (235, 140, 60)
STEPS = ["Track the person (YOLOX)", "Find the eyes (Face Mesh)", "Check each eye",
         "Segment the iris (At-UNet)", "Keep the best pictures", "Identify and match (ResNet50 + ArcFace)"]


def even(image: np.ndarray) -> np.ndarray:
    """Crops to even width and height, as the video encoder requires."""
    h, w = image.shape[:2]
    return image[: h - h % 2, : w - w % 2]


def boxed(image: np.ndarray, boxes: list, width: int = 900) -> Image.Image:
    view = image.copy()
    for label, (x1, y1, x2, y2) in boxes:
        cv2.rectangle(view, (int(x1), int(y1)), (int(x2), int(y2)), BOX_BGR, 4)
        cv2.putText(view, label, (int(x1) + 6, max(28, int(y1) - 10)), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    BOX_BGR, 3, cv2.LINE_AA)
    return fit_width(view, width)


def tracking_clip(frames: list, path, width: int = 720):
    """frames: list of (image, [(label, box)])."""
    with imageio.get_writer(path, fps=10, codec="libx264", quality=8, macro_block_size=1,
                            pixelformat="yuv420p") as writer:
        for image, boxes in frames:
            writer.append_data(even(np.asarray(boxed(image, boxes, width))))
    return path


def head_with_eyes(image: np.ndarray, box, eyes: list, head_cfg: dict, size: int = 560) -> Image.Image:
    """eyes: list of (side, bbox in frame pixels)."""
    region = head_region(box, image.shape, head_cfg)
    x1, y1, x2, y2 = region
    head = image[y1:y2, x1:x2].copy()
    for side, (ex1, ey1, ex2, ey2) in eyes:
        cv2.rectangle(head, (ex1 - x1, ey1 - y1), (ex2 - x1, ey2 - y1), (60, 200, 60), 2)
    scale = size / max(head.shape[:2])
    big = cv2.resize(head, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    img = Image.fromarray(cv2.cvtColor(big, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    for side, (ex1, ey1, ex2, ey2) in eyes:
        d.text(((ex1 - x1) * scale, (ey1 - y1) * scale - 26), f"{side} eye", font=font(20, True), fill=(60, 200, 60))
    return img


def decision_strip(items: list, path, cols: int = 8, size: int = 124):
    """items: list of (crop, label, color, time). Every eye picture the system looked at, in order."""
    rows = (len(items) + cols - 1) // cols
    cell_h = size + 52
    img = Image.new("RGB", (24 + cols * (size + 12), 24 + rows * cell_h), SURFACE)
    d = ImageDraw.Draw(img)
    for i, (crop, label, color, t) in enumerate(items):
        x, y = 12 + (i % cols) * (size + 12), 12 + (i // cols) * cell_h
        img.paste(tile(crop, size), (x, y))
        d.rectangle((x, y, x + size - 1, y + size - 1), outline=color, width=3)
        d.text((x, y + size + 4), f"{t:.1f} s", font=font(12), fill=INK2)
        for j, line in enumerate(textwrap.wrap(label, 18)[:2]):
            d.text((x, y + size + 18 + 15 * j), line, font=font(12, True), fill=color)
    img.save(path)
    return path


def map_view(imap, width: int, height: int) -> np.ndarray:
    strip = imap.strip.astype(np.float32)
    strip[~imap.valid] *= 0.25
    return cv2.resize(strip.clip(0, 255).astype(np.uint8), (width, height), interpolation=cv2.INTER_CUBIC)


def kept_rows(items: list, path, size: int = 170):
    """items: list of (crop, mask, iris map, caption). Original, iris marked, unrolled iris map."""
    map_w = 2 * size
    width = 24 + 2 * (size + 12) + map_w + 24 + 300
    img = Image.new("RGB", (width, 56 + len(items) * (size + 20)), SURFACE)
    d = ImageDraw.Draw(img)
    for x, title in [(12, "Eye kept"), (12 + size + 12, "Iris found"), (12 + 2 * (size + 12), "Iris map (ring unrolled)")]:
        d.text((x, 14), title, font=font(15, True), fill=INK)
    y = 44
    for crop, mask, imap, caption in items:
        img.paste(tile(crop, size), (12, y))
        img.paste(tile(crop, size, mask), (12 + size + 12, y))
        mx = 12 + 2 * (size + 12)
        img.paste(Image.fromarray(cv2.cvtColor(map_view(imap, map_w, size // 2), cv2.COLOR_BGR2RGB)), (mx, y + size // 4))
        for j, line in enumerate(caption.split("\n")):
            d.text((mx + map_w + 24, y + 30 + 22 * j), line, font=font(14), fill=INK if j == 0 else INK2)
        y += size + 20
    img.save(path)
    return path


def score_bars(names: list, scores: list, line: float, right: str):
    fig, (ax,) = _axes(1, 8, 0.5 + 0.55 * len(names))
    hbars(ax, names, scores, [BLUE if n == right else GRAY for n in names], "{:.3f}", line, f"match line {line:.3f}")
    _title(ax, "Match score against each enrolled person", "blue is the true person; only scores above the line count as a match")
    fig.tight_layout()
    return fig


def _short(note: str) -> str:
    note = note.split("(")[0].strip()
    if note.startswith(("a clearer", "not better")):
        return "fine, a clearer one kept"
    return note.replace("not clear enough: ", "")


def _steps(d, x, y, reached: int, final: bool = False):
    for i, name in enumerate(STEPS):
        on = i < reached or final
        d.ellipse((x, y + 5 + 30 * i, x + 12, y + 17 + 30 * i), fill=V_GREEN if on else V_MUTED)
        d.text((x + 22, y + 30 * i), f"{i + 1}. {name}", font=font(16, on), fill=V_INK if on else V_MUTED)


def _result_card(width, height, kept, scores, line, right, headline, detail):
    img = Image.new("RGB", (width, height), V_BG)
    d = ImageDraw.Draw(img)
    d.text((32, 24), headline, font=font(34, True), fill=V_GREEN)
    d.text((32, 74), detail, font=font(18), fill=V_INK)
    size, y = 120, 128
    d.text((32, y), "Eyes used: original, iris found, iris map", font=font(16, True), fill=V_INK)
    y += 30
    for crop, mask, imap in kept[:4]:
        img.paste(tile(crop, size), (32, y))
        img.paste(tile(crop, size, mask), (32 + size + 10, y))
        strip = Image.fromarray(cv2.cvtColor(map_view(imap, 2 * size, size // 2), cv2.COLOR_BGR2RGB))
        img.paste(strip, (32 + 2 * (size + 10), y + size // 4))
        y += size + 10
    bx, by, bw = 32 + 4 * (size + 10) + 40, 158, width - (32 + 4 * (size + 10) + 40) - 120
    d.text((bx, 128), "Match score against each enrolled person", font=font(16, True), fill=V_INK)
    top = max(max(s for _, s in scores), line) * 1.15
    for i, (name, s) in enumerate(scores):
        yy = by + 56 * i
        d.text((bx, yy + 6), name, font=font(16), fill=V_INK)
        w = int(bw * max(s, 0) / top)
        d.rectangle((bx + 110, yy, bx + 110 + w, yy + 30), fill=V_BLUE if name == right else V_MUTED)
        d.text((bx + 118 + w, yy + 5), f"{s:.3f}", font=font(16), fill=V_INK)
    lx = bx + 110 + int(bw * line / top)
    d.line((lx, by - 10, lx, by + 56 * len(scores)), fill=V_ORANGE, width=3)
    d.text((lx - 50, by + 56 * len(scores) + 6), f"match line {line:.3f}", font=font(15), fill=V_ORANGE)
    return img


def full_video(frames, eye_log, eye_masks, pid, kept, scores, line, right, headline, detail, path,
               fps: int = 5, height: int = 540, panel: int = 600, hold_s: float = 4.0):
    """Every step running together on one video, then the result screen."""
    by_frame = defaultdict(list)
    for e, m in zip(eye_log, eye_masks):
        if e["pid"] == pid:
            by_frame[e["frame"]].append((e, m))
    so_far, reached = [], 0
    width = None
    with imageio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=1,
                            pixelformat="yuv420p") as writer:
        for idx, t, image, tracks in frames:
            scale = height / image.shape[0]
            view = cv2.resize(image, (int(image.shape[1] * scale), height), interpolation=cv2.INTER_AREA)
            width = view.shape[1] + panel
            canvas = Image.new("RGB", (width, height), V_BG)
            canvas.paste(Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)), (0, 0))
            d = ImageDraw.Draw(canvas)
            for tid, (x1, y1, x2, y2) in tracks:
                d.rectangle((x1 * scale, y1 * scale, x2 * scale, y2 * scale), outline=V_ORANGE, width=4)
                d.text((x1 * scale + 6, max(4, y1 * scale - 26)), f"person {tid} (YOLOX)", font=font(18, True), fill=V_ORANGE)
            events = sorted(by_frame.get(idx, []), key=lambda em: em[0]["side"], reverse=True)
            for e, _ in events:
                ex1, ey1, ex2, ey2 = (v * scale for v in e["bbox"])
                d.rectangle((ex1, ey1, ex2, ey2), outline=V_GREEN if e["accepted"] else V_RED, width=3)
            for e, m in events:
                if e["accepted"]:
                    so_far.append((e["crop"], m))
            reached = max(reached, 1 if tracks else 0, 4 if events else 0, 5 if so_far else 0)
            d.text((12, height - 34), f"t = {t:.1f} s", font=font(18, True), fill=V_INK)

            px = view.shape[1] + 24
            d.text((px, 18), "ARGUS-Video", font=font(26, True), fill=V_INK)
            _steps(d, px, 62, reached)
            y = 62 + 30 * len(STEPS) + 14
            d.text((px, y), "Eyes in this frame (original, iris found)", font=font(15, True), fill=V_INK)
            y += 26
            for e, m in events[:2]:
                canvas.paste(tile(e["crop"], 100), (px, y))
                canvas.paste(tile(e["crop"], 100, m), (px + 108, y))
                color = V_GREEN if e["accepted"] else V_RED
                label = "kept" if e["accepted"] else _short(e["note"])
                d.text((px + 222, y + 30), f"{e['side']} eye", font=font(15, True), fill=V_INK)
                for j, line_text in enumerate(textwrap.wrap(label, 22)[:2]):
                    d.text((px + 222, y + 52 + 18 * j), line_text, font=font(14), fill=color)
                y += 108
            if not events:
                d.text((px, y), "no eyes found yet", font=font(14), fill=V_MUTED)
                y += 216
            elif len(events) == 1:
                y += 108
            d.text((px, y + 4), f"Best pictures kept so far: {len(so_far)}", font=font(15, True), fill=V_INK)
            for k, (crop, m) in enumerate(so_far[-5:]):
                canvas.paste(tile(crop, 72, m), (px + k * 80, y + 30))
            writer.append_data(even(np.asarray(canvas)))

        card = _result_card(width, height, kept, scores, line, right, headline, detail)
        d = ImageDraw.Draw(card)
        for _ in range(int(hold_s * fps)):
            writer.append_data(even(np.asarray(card)))
    return path