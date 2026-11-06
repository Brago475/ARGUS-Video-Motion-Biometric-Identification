"""Charts and pictures for the summary report: one meaning per color, gray for before or
untrained or wrong person, blue for after or trained or right person, values on every bar."""

import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from pipeline.draw import font, tile

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e8e7e2"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
GRAY = "#a9a8a2"


def _axes(n: int, width: float, height: float):
    fig, axes = plt.subplots(1, n, figsize=(width, height), dpi=130)
    fig.patch.set_facecolor(SURFACE)
    axes = list(np.atleast_1d(axes))
    for ax in axes:
        ax.set_facecolor(SURFACE)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=INK2, length=0, labelsize=9)
        ax.set_axisbelow(True)
    return fig, axes


def _title(ax, text: str, sub: str = ""):
    ax.set_title(text, loc="left", fontsize=11, color=INK, fontweight="bold", pad=14 if sub else 8)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=8.5, color=INK2)


def hbars(ax, labels, values, colors, fmt="{:.0f}", ref=None, ref_label=""):
    y = np.arange(len(labels))
    ax.barh(y, values, height=0.55, color=colors)
    ax.set_yticks(y, labels, color=INK, fontsize=9.5)
    ax.invert_yaxis()
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    top = max(max(values), ref or 0) * 1.18 or 1
    ax.set_xlim(0, top)
    for i, v in enumerate(values):
        ax.text(v + top * 0.01, i, fmt.format(v), va="center", fontsize=9, color=INK)
    if ref is not None:
        ax.axvline(ref, color=INK2, lw=1.2, ls="--")
        ax.text(ref, -0.75, ref_label, fontsize=8.5, color=INK2, ha="center")


def timeline(milestones):
    """milestones: list of (date, title, result). One dot per milestone on a single line."""
    fig, (ax,) = _axes(1, 12, 3.6)
    n = len(milestones)
    x = np.arange(n)
    ax.plot(x, np.zeros(n), color=BLUE, lw=2, zorder=1)
    ax.scatter(x, np.zeros(n), s=70, color=BLUE, zorder=2, edgecolor=SURFACE, linewidth=2)
    for i, (when, title, result) in enumerate(milestones):
        up = i % 2 == 0
        y = 0.18 if up else -0.18
        va = "bottom" if up else "top"
        body = "\n".join(textwrap.wrap(result, 26))
        ax.text(i, y, f"{when}\n{title}" if up else f"{body}", ha="center", va=va, fontsize=8.5,
                color=INK if up else INK2, fontweight="bold" if up else "normal")
        ax.text(i, -y, body if up else f"{when}\n{title}", ha="center", va="top" if up else "bottom",
                fontsize=8.5, color=INK2 if up else INK, fontweight="normal" if up else "bold")
    ax.set_ylim(-1.1, 1.1)
    ax.set_xlim(-0.6, n - 0.4)
    ax.axis("off")
    ax.set_title("How ARGUS-Video got here", loc="left", fontsize=12, color=INK, fontweight="bold")
    fig.tight_layout()
    return fig


def stage_lines(panels):
    """panels: list of (title, subtitle, stage labels, values, value format). One line per panel."""
    fig, axes = _axes(len(panels), 5.4 * len(panels), 3.0)
    for ax, (title, sub, stages, values, fmt) in zip(axes, panels):
        x = np.arange(len(stages))
        ax.plot(x, values, color=BLUE, lw=2, marker="o", markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
        top = max(values) * 1.3 or 1
        for i, v in enumerate(values):
            ax.text(i, v + top * 0.05, fmt.format(v), ha="center", fontsize=9.5, color=INK)
        ax.set_xticks(x, stages, fontsize=8.5, color=INK2)
        ax.set_ylim(0, top)
        ax.set_xlim(-0.4, len(stages) - 0.6)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        _title(ax, title, sub)
    fig.tight_layout(w_pad=4)
    return fig


def tracking_bars(groups, coverage, note):
    fig, (ax,) = _axes(1, 7.5, 2.6)
    hbars(ax, groups, coverage, BLUE, "{:.1f}%")
    ax.set_xlim(0, 115)
    _title(ax, "YOLOX: frames where a visible face had a track", note)
    fig.tight_layout()
    return fig


def iris_found_bars(names, found):
    fig, (ax,) = _axes(1, 7.5, 1.9)
    hbars(ax, names, found, BLUE, "{:.1f}%")
    ax.set_xlim(0, 115)
    _title(ax, "At-UNet: eye pictures where the iris was found", "large-iris datasets")
    fig.tight_layout()
    return fig


def dataset_charts(stats):
    fig, (a, b) = _axes(2, 11, 3.2)
    labels = stats["Dataset"].tolist()
    hbars(a, labels, stats["Iris size, median (px)"].tolist(), BLUE, "{:.0f} px", 30, "iris texture usable")
    _title(a, "How big the iris is", "median iris diameter in the video, in pixels")
    hbars(b, labels, stats["Sharpness, median"].tolist(), BLUE, "{:.0f}", 8, "floor (8)")
    _title(b, "How sharp the eyes are", "median sharpness of the eye pictures kept")
    fig.tight_layout(w_pad=4)
    return fig


def training_bars(names, rank1, eer, trained_mask):
    fig, (a, b) = _axes(2, 11, 2.6)
    colors = [BLUE if t else GRAY for t in trained_mask]
    hbars(a, names, rank1, colors, "{:.1f}%")
    a.set_xlim(0, 115)
    _title(a, "Right person ranked first", "test people never seen in training (higher is better)")
    hbars(b, names, eer, colors, "{:.1f}%")
    _title(b, "Mistakes at the match line (EER)", "share of wrong decisions (lower is better)")
    fig.tight_layout(w_pad=4)
    return fig


def training_curves(histories: dict):
    """histories: run name -> DataFrame with an epoch column, a loss column, and a validation Rank-1 column."""
    fig, (a, b) = _axes(2, 11, 3.0)
    for (name, h), color in zip(list(histories.items())[:3], [BLUE, ORANGE, AQUA]):
        loss = next(c for c in h.columns if "loss" in c)
        r1 = next((c for c in h.columns if "rank1" in c), None)
        a.plot(h["epoch"], h[loss], color=color, lw=2, label=name)
        if r1:
            b.plot(h["epoch"], 100 * h[r1] if h[r1].max() <= 1 else h[r1], color=color, lw=2, label=name)
    for ax in (a, b):
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_xlabel("epoch", fontsize=9, color=INK2)
        ax.legend(frameon=False, fontsize=8.5)
    _title(a, "Training loss", "goes down as the model learns")
    _title(b, "Validation: right person first (%)", "people held out for choosing the best epoch")
    fig.tight_layout(w_pad=4)
    return fig


def before_after(items):
    """items: list of (title, subtitle, before label, before, after label, after, value format)."""
    fig, axes = _axes(len(items), 3.1 * len(items), 2.4)
    for ax, (title, sub, l0, v0, l1, v1, fmt) in zip(axes, items):
        hbars(ax, [l0, l1], [v0, v1], [GRAY, BLUE], fmt)
        _title(ax, title, sub)
    fig.tight_layout(w_pad=3)
    return fig


def score_chart(right, wrong, lines: dict, ravdess: dict, ravdess_line: float):
    fig, (a, b) = _axes(2, 11, 3.0)
    bins = np.linspace(min(wrong.min(), right.min()) - 0.02, max(wrong.max(), right.max()) + 0.02, 30)
    a.hist(wrong, bins=bins, color=GRAY, alpha=0.9, label=f"wrong person ({len(wrong)})", density=True)
    a.hist(right, bins=bins, color=BLUE, alpha=0.75, label=f"right person ({len(right)})", density=True)
    top = a.get_ylim()[1]
    for name, value in lines.items():
        a.axvline(value, color=INK2, lw=1, ls="--")
        a.text(value, top * 0.97, name, fontsize=8, color=INK2, ha="center", bbox=dict(fc=SURFACE, ec="none", pad=1))
    a.set_yticks([])
    a.set_xlabel("match score", fontsize=9, color=INK2)
    a.legend(frameon=False, fontsize=8.5, loc="upper left")
    _title(a, "ChokePoint: right and wrong scores overlap", "match lines let through 1%, 5%, 10% of wrong-person scores")
    labels = list(ravdess)
    hbars(b, labels, [ravdess[k] for k in labels], [BLUE, GRAY], "{:.3f}", ravdess_line, f"match line {ravdess_line:.3f}")
    _title(b, "RAVDESS: clearly apart", "same person at a second location vs a stranger")
    fig.tight_layout(w_pad=4)
    return fig


def flow_picture(steps, path):
    """steps: list of (name, tool, time text). Saved as a light picture."""
    box_w, box_h, gap, pad = 196, 104, 34, 24
    width = pad * 2 + len(steps) * box_w + (len(steps) - 1) * gap
    img = Image.new("RGB", (width, box_h + pad * 2 + 30), SURFACE)
    d = ImageDraw.Draw(img)
    for i, (name, tool, time) in enumerate(steps):
        x = pad + i * (box_w + gap)
        d.rounded_rectangle((x, pad, x + box_w, pad + box_h), radius=12, fill="#eef4fc", outline=BLUE, width=2)
        d.text((x + 14, pad + 14), name, font=font(17, True), fill=INK)
        d.text((x + 14, pad + 44), tool, font=font(14), fill=INK2)
        if time:
            d.text((x + 14, pad + 72), time, font=font(14, True), fill=BLUE)
        if i < len(steps) - 1:
            ax_, ay = x + box_w + 6, pad + box_h // 2
            d.line((ax_, ay, ax_ + gap - 12, ay), fill=INK2, width=2)
            d.polygon([(ax_ + gap - 12, ay - 6), (ax_ + gap - 4, ay), (ax_ + gap - 12, ay + 6)], fill=INK2)
    d.text((pad, pad + box_h + 12), "Times are per video frame on 4 CPU cores, ChokePoint, from the saved run.",
           font=font(13), fill=INK2)
    img.save(path)
    return path


def segmentation_grid(rows, path, size=150):
    """rows: list of (label, [(crop, mask), ...]). Each eye shown original, then with the iris marked."""
    per = max(len(r[1]) for r in rows)
    pad, label_w, gap = 20, 190, 8
    pair_w = 2 * size + gap
    width = pad * 2 + label_w + per * pair_w + (per - 1) * 24
    height = pad * 2 + 34 + len(rows) * (size + 26)
    img = Image.new("RGB", (width, height), SURFACE)
    d = ImageDraw.Draw(img)
    d.text((pad + label_w, pad), "Each eye: original, then the iris found by At-UNet (green)", font=font(15, True), fill=INK)
    y = pad + 34
    for label, items in rows:
        d.text((pad, y + size // 2 - 20), label, font=font(16, True), fill=INK)
        x = pad + label_w
        for crop, mask in items:
            img.paste(tile(crop, size), (x, y))
            img.paste(tile(crop, size, mask), (x + size + gap, y))
            x += pair_w + 24
        y += size + 26
    img.save(path)
    return path