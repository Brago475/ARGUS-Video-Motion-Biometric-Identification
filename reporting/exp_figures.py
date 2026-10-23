"""Charts for the proposal experiments."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"


def scope_colors(scopes) -> dict:
    """Fixed color per scope: all datasets first, then datasets by name."""
    ordered = ["all"] * ("all" in set(scopes)) + sorted(s for s in set(scopes) if s != "all")
    return {s: SERIES[i % len(SERIES)] for i, s in enumerate(ordered)}


def _style(ax, title: str, xlabel: str, ylabel: str):
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_xlabel(xlabel, fontsize=8, color=MUTED)
    ax.set_ylabel(ylabel, fontsize=8, color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def roc_det(roc: pd.DataFrame, mark_far: float = 0.001):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for scope, color in scope_colors(roc["scope"]).items():
        d = roc[(roc["scope"] == scope) & (roc["far"] > 0)].sort_values("far")
        axes[0].plot(d["far"] * 100, d["tar"] * 100, color=color, lw=2, label=scope)
        axes[1].plot(d["far"] * 100, np.clip(d["frr"], 1e-4, None) * 100, color=color, lw=2, label=scope)
    for ax in axes:
        ax.set_xscale("log")
        ax.axvline(mark_far * 100, color=MUTED, lw=1, ls="--")
    axes[1].set_yscale("log")
    _style(axes[0], "ROC: true accepts vs. false accepts", "False accept rate (%)", "True accept rate (%)")
    _style(axes[1], "DET: errors on both sides (lower left is better)", "False accept rate (%)",
           "False reject rate (%)")
    axes[0].legend(fontsize=8, frameon=False)
    fig.text(0.01, -0.02, f"Dashed line: FAR {mark_far * 100:g}%", fontsize=7, color=MUTED)
    fig.tight_layout()
    return fig


def _by_scope_lines(df, x, x_label, panels, title_prefix=""):
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.4), squeeze=False)
    colors = scope_colors(df["Scope"])
    for ax, (col, title) in zip(axes[0], panels):
        for scope, color in colors.items():
            d = df[df["Scope"] == scope].sort_values(x)
            ax.plot(d[x], d[col], color=color, lw=2, marker="o", ms=6, label=scope)
        _style(ax, f"{title_prefix}{title}", x_label, col)
    axes[0][0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def topk_lines(topk: pd.DataFrame):
    return _by_scope_lines(topk, "K", "Best K captures per eye used by the probe",
                           [("Rank-1 (%)", "Rank-1 vs. K (higher is better)"),
                            ("EER (%)", "EER vs. K (lower is better)")])


def motion_lines(motion: pd.DataFrame):
    return _by_scope_lines(motion, "Blur (% of crop width)", "Motion blur length (% of eye crop width)",
                           [("Rank-1 (%)", "Rank-1 as motion blur grows"),
                            ("Grader would skip as blurry (%)", "Share the quality grader would skip")])


def speed_bars(stages: pd.DataFrame):
    d = stages[stages["Unit"] == "ms per frame"]
    fig, ax = plt.subplots(figsize=(7, 2.8))
    bars = ax.barh(d["Stage"], d["Mean"], color=SERIES[0], height=0.6)
    for bar, v in zip(bars, d["Mean"]):
        ax.annotate(f"{v:.1f} ms", (bar.get_width(), bar.get_y() + bar.get_height() / 2),
                    xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.invert_yaxis()
    _style(ax, "Time per analyzed frame, by stage (server CPU)", "Milliseconds per frame", "")
    fig.tight_layout()
    return fig