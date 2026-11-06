"""Pictures for the step-by-step demo: tracked frame, eyes in the head, every eye decision,
kept eyes with the iris and its map, and the identification scores."""

import textwrap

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