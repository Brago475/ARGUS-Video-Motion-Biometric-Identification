"""Drawing helpers for report figures: clean fonts, square tiles, display-only contrast, iris overlay."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BG = (22, 22, 26)
PANEL = (34, 34, 40)
LINE = (58, 58, 66)
TEXT = (236, 236, 240)
MUTED = (150, 150, 160)
GREEN = (72, 199, 116)
RED = (230, 82, 82)
AMBER = (232, 174, 62)
BLUE = (100, 162, 240)
IRIS_BGR = np.array([90, 220, 110], dtype=np.float32)
BOX_BGR = (240, 162, 100)
IRIS_ALPHA = 0.35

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


def to_rgb(image_bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))


def lift(image_bgr: np.ndarray) -> np.ndarray:
    """Local contrast lift for viewing only (CLAHE on lightness)."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def smooth_mask(mask: np.ndarray, size: tuple[int, int], scale: float) -> np.ndarray:
    """Enlarges a small mask with smooth edges instead of pixel steps."""
    m = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
    sigma = max(0.5, 0.35 * scale)
    m = cv2.GaussianBlur(m, (0, 0), sigmaX=sigma)
    return m > 0.5


def iris_overlay(image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """See-through iris fill with a thin rim."""
    out = image_bgr.astype(np.float32)
    out[mask] = out[mask] * (1 - IRIS_ALPHA) + IRIS_BGR * IRIS_ALPHA
    out = out.clip(0, 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, tuple(int(v) for v in IRIS_BGR), 1, cv2.LINE_AA)
    return out


def tile(image_bgr: np.ndarray, size: int, mask: np.ndarray | None = None, display_lift: bool = True) -> Image.Image:
    """Enlarges an image into a square tile; optionally marks the iris."""
    h, w = image_bgr.shape[:2]
    scale = size / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    big = cv2.resize(image_bgr, (nw, nh), interpolation=cv2.INTER_CUBIC)
    if display_lift:
        big = lift(big)
    if mask is not None and np.any(mask):
        big = iris_overlay(big, smooth_mask(mask, (nw, nh), scale))
    out = Image.new("RGB", (size, size), PANEL)
    out.paste(to_rgb(big), ((size - nw) // 2, (size - nh) // 2))
    return out


def fit_width(image_bgr: np.ndarray, width: int) -> Image.Image:
    h, w = image_bgr.shape[:2]
    height = max(1, round(h * width / w))
    return to_rgb(cv2.resize(image_bgr, (width, height), interpolation=cv2.INTER_AREA))


class Canvas:
    def __init__(self, width: int, height: int):
        self.image = Image.new("RGB", (width, height), BG)
        self.draw = ImageDraw.Draw(self.image)

    def text(self, xy, text, size=18, color=TEXT, bold=False):
        self.draw.text(xy, text, font=font(size, bold), fill=color)

    def wrap(self, text: str, size: int, width: int) -> list[str]:
        f, lines, line = font(size), [], ""
        for word in text.split():
            trial = f"{line} {word}".strip()
            if self.draw.textlength(trial, font=f) <= width or not line:
                line = trial
            else:
                lines.append(line)
                line = word
        return lines + ([line] if line else [])

    def badge(self, x, y, label, color, size=18):
        f = font(size, True)
        w = int(self.draw.textlength(label, font=f)) + 28
        self.draw.rounded_rectangle((x, y, x + w, y + size + 16), radius=(size + 16) // 2, fill=color)
        self.draw.text((x + 14, y + 7), label, font=f, fill=BG)
        return w

    def paste(self, image: Image.Image, x: int, y: int):
        self.image.paste(image, (x, y))

    def line(self, x1, y, x2, color=LINE, width=1):
        self.draw.line((x1, y, x2, y), fill=color, width=width)