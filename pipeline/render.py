"""Draws what ARGUS sees on each frame: tracking, eye judging, captures, iris segmentation, and the result."""

import cv2
import numpy as np

from pipeline.capture import SIDES

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, GRAY, DARK = (235, 235, 235), (140, 140, 140), (30, 30, 30)
GREEN, YELLOW, BLUE, RED = (80, 175, 76), (60, 200, 245), (210, 140, 50), (70, 70, 220)
STEPS = ["Track the face", "Judge each eye", "Capture clear shots",
         "Segment the iris", "Map the iris", "Identify"]


def put(img, text, org, scale=0.5, color=WHITE, thickness=1):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def text_width(text, scale, thickness=1):
    return cv2.getTextSize(text, FONT, scale, thickness)[0][0]


def wrap(text: str, width: int = 26) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        if line and len(line) + len(word) + 1 > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    if line:
        lines.append(line)
    return lines


def wrap_px(text: str, max_px: int, scale: float, thickness: int = 1) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if line and text_width(candidate, scale, thickness) > max_px:
            lines.append(line)
            line = word
        else:
            line = candidate
    if line:
        lines.append(line)
    return lines


def tint(region, mask, color, alpha=0.45):
    if mask.shape != region.shape[:2] or not mask.any():
        return
    region[mask] = (region[mask] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)


def enlarge(img, size):
    """Upscale with visible pixels so the true resolution is not hidden."""
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_NEAREST)


def segmented(crop, mask):
    out = crop.copy()
    tint(out, mask, GREEN)
    return out


def strip_view(iris_map, width, height):
    vis = iris_map.strip.copy()
    vis[~iris_map.valid] = vis[~iris_map.valid] // 4
    return cv2.resize(vis, (width, height), interpolation=cv2.INTER_NEAREST)


def paste(canvas, img, x, y) -> bool:
    h, w = img.shape[:2]
    if y + h > canvas.shape[0] or x + w > canvas.shape[1]:
        return False
    canvas[y:y + h, x:x + w] = img
    return True


def even(img):
    h, w = img.shape[:2]
    return img[:h - h % 2, :w - w % 2]


def reason(note: str) -> str:
    return note.replace("not clear enough: ", "")


class Renderer:
    def __init__(self, cfg: dict):
        self.height = cfg["height"]
        self.panel_width = cfg["panel_width"]
        self.thumb = cfg["thumb_px"]

    def _scaled(self, image):
        scale = self.height / image.shape[0]
        width = int(round(image.shape[1] * scale))
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        return scale, cv2.resize(image, (width, self.height), interpolation=interp)

    def _steps(self, panel, active, y=70):
        for i, step in enumerate(STEPS):
            on = i in active
            cv2.circle(panel, (24, y - 5), 7, GREEN if on else GRAY, -1 if on else 1, cv2.LINE_AA)
            put(panel, f"{i + 1}. {step}", (40, y), 0.5, WHITE if on else GRAY)
            y += 26
        return y + 6

    def frame(self, image, face_box, eyes, decisions, masks, captures, t, complete):
        """One analyzed frame: annotated video on the left, steps and zoomed eyes on the right."""
        scale, view = self._scaled(image)
        if face_box is not None:
            x1, y1, x2, y2 = (int(round(v * scale)) for v in face_box)
            cv2.rectangle(view, (x1, y1), (x2, y2), BLUE, 2)
            put(view, "face tracked", (x1, max(16, y1 - 8)), 0.5, BLUE)

        for eye in eyes:
            x1, y1, x2, y2 = (int(round(v * scale)) for v in eye.bbox)
            if x2 <= x1 or y2 <= y1:
                continue
            d = decisions.get(eye.side)
            color = GREEN if d is not None and d.accepted else GRAY
            if eye.side in masks:
                m = cv2.resize(masks[eye.side].astype(np.uint8), (x2 - x1, y2 - y1),
                               interpolation=cv2.INTER_NEAREST).astype(bool)
                tint(view[y1:y2, x1:x2], m, GREEN)
            radius = max(2, int(round(eye.iris_diameter_px * scale / 2)))
            cv2.circle(view, ((x1 + x2) // 2, (y1 + y2) // 2), radius, YELLOW, 1, cv2.LINE_AA)
            cv2.rectangle(view, (x1, y1), (x2, y2), color, 2)
            if d is not None:
                text = "CAPTURED" if d.accepted else reason(d.note)
                put(view, f"{eye.side[0].upper()}: {text}", (x1, y2 + 18), 0.45, color)

        put(view, f"t = {t:.1f} s", (12, 28), 0.7)
        if complete:
            put(view, "Enough clear captures: stop reading", (12, self.height - 18), 0.7, GREEN, 2)

        active = set()
        if face_box is not None:
            active.add(0)
        if eyes:
            active |= {1, 3}
        if any(d.accepted for d in decisions.values()):
            active.add(2)

        panel = np.full((self.height, self.panel_width, 3), DARK, np.uint8)
        put(panel, "ARGUS-Video", (16, 36), 0.85, WHITE, 2)
        y = self._steps(panel, active)

        size = self.thumb
        for side in SIDES:
            eye = next((e for e in eyes if e.side == side), None)
            put(panel, f"{side} eye", (16, y + 14), 0.5, WHITE)
            y += 22
            if eye is None:
                put(panel, "not visible", (16, y + 14), 0.45, GRAY)
                y += 30
                continue
            mask = masks.get(side, np.zeros(eye.crop.shape[:2], bool))
            paste(panel, enlarge(segmented(eye.crop, mask), size), 16, y)
            d = decisions.get(side)
            if d is not None:
                status = "CAPTURED" if d.accepted else reason(d.note)
                lines = [f"grade: {d.grade}"] + wrap(status)
                for k, line in enumerate(lines[:4]):
                    put(panel, line, (size + 28, y + 18 + 20 * k), 0.45, GREEN if d.accepted else WHITE)
            y += size + 10

        put(panel, "Captured so far", (16, y + 14), 0.5, WHITE)
        y += 22
        small = int(size * 0.6)
        for side in SIDES:
            x = 16
            for cap in captures[side]:
                paste(panel, enlarge(cap.crop, small), x, y)
                x += small + 6
            y += small + 6
        return even(np.hstack([view, panel]))

    def result(self, width, captures, masks, maps, headline, success, lines):
        """Final screen: captures, segmented irises, and iris maps on the left; the result on the right."""
        card = np.full((self.height, width, 3), DARK, np.uint8)
        put(card, "ARGUS-Video: result", (24, 44), 0.9, WHITE, 2)
        put(card, "each capture | its segmented iris (green) | below: iris map, pupil edge on top, "
                  "iris edge at the bottom, dark = hidden by eyelids", (24, 76), 0.48, GRAY)

        top, label_h, gap = 96, 26, 6
        count = max([len(captures[s]) for s in SIDES] + [1])
        text_min = 460
        fit_h = (self.height - top - len(SIDES) * (label_h + gap + 18)) / (1.5 * len(SIDES))
        fit_w = (width - 48 - text_min - count * 24) / (2 * count)
        size = max(64, int(min(fit_h, fit_w)))

        y = top
        for side in SIDES:
            put(card, f"{side} eye", (24, y + 18), 0.6, WHITE)
            y += label_h
            x = 24
            for cap, mask, imap in zip(captures[side], masks.get(side, []), maps.get(side, [])):
                paste(card, enlarge(cap.crop, size), x, y)
                paste(card, enlarge(segmented(cap.crop, mask), size), x + size + gap, y)
                paste(card, strip_view(imap, 2 * size + gap, size // 2), x, y + size + gap)
                x += 2 * size + gap + 24
            y += size + gap + size // 2 + 18

        x0 = 24 + count * (2 * size + gap + 24) + 16
        max_px = width - x0 - 24
        y = top + 30
        for line in wrap_px(headline, max_px, 0.9, 2):
            put(card, line, (x0, y), 0.9, GREEN if success else RED, 2)
            y += 40
        y += 10
        for text in lines:
            for line in wrap_px(text, max_px, 0.6):
                put(card, line, (x0, y), 0.6, WHITE)
                y += 28
            y += 8
        return even(card)