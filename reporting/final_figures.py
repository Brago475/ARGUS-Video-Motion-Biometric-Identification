"""Charts for the full report: K sweep, deblurring, and grouped comparisons."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from reporting.exp_figures import INK, MUTED, SERIES, _style


def ksweep_lines(df: pd.DataFrame, chosen_k: int = 5):
    d = df[df["scope"] == "all"].sort_values("k")
    tar = next(c for c in d.columns if c.startswith("TAR@"))
    panels = [("rank1", 100, "Rank-1 (%)", "Right person ranked first (higher is better)"),
              ("eer", 100, "EER (%)", "Equal error rate (lower is better)"),
              (tar, 100, f"TAR at FAR {tar[4:]} (%)", "Right person accepted, strict line (higher is better)"),
              ("ready_median_s", 1, "Seconds", "Video time needed, median (lower is better)")]
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.4))
    for ax, (col, mul, ylabel, title) in zip(axes, panels):
        ax.plot(d["k"], d[col] * mul, color=SERIES[0], lw=2, marker="o", ms=6)
        ax.axvline(chosen_k, color=MUTED, lw=1, ls="--")
        ax.set_xticks(d["k"])
        _style(ax, title, "Pictures per eye (K)", ylabel)
    fig.text(0.01, -0.03, f"All test datasets together. Dashed line: K = {chosen_k}, used by the app.",
             fontsize=7, color=MUTED)
    fig.tight_layout()
    return fig


def grouped_bars(groups: list, series: dict, title: str, ylabel: str, fmt: str = "{:.1f}"):
    x = np.arange(len(groups))
    n = len(series)
    width = 0.8 / n
    fig, ax = plt.subplots(figsize=(max(6.5, 1.3 * len(groups) * n + 2), 3.4))
    for i, (name, values) in enumerate(series.items()):
        bars = ax.bar(x + (i - (n - 1) / 2) * width, values, width, color=SERIES[i % len(SERIES)], label=name)
        for bar, v in zip(bars, values):
            ax.annotate(fmt.format(v), (bar.get_x() + bar.get_width() / 2, v), xytext=(0, 2),
                        textcoords="offset points", ha="center", fontsize=7, color=INK)
    ax.set_xticks(x, groups)
    _style(ax, title, "", ylabel)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def restorer_curves(hist: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, (metric, label) in zip(axes, [("rank1", "Rank-1 (%)"), ("eer", "EER (%)")]):
        ax.plot(hist["epoch"], 100 * hist[f"{metric}_restored"], color=SERIES[0], lw=2, marker="o",
                label="restored by ARGUS restorer")
        if f"{metric}_damaged" in hist:
            ax.axhline(100 * hist[f"{metric}_damaged"].iloc[0], color=SERIES[1], ls="--", lw=1.5,
                       label="blurred, no restorer")
        if f"{metric}_clear" in hist:
            ax.axhline(100 * hist[f"{metric}_clear"].iloc[0], color=SERIES[2], ls=":", lw=1.5,
                       label="clear original")
        _style(ax, f"{label} on blurred validation eyes, by training epoch", "Epoch", label)
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig