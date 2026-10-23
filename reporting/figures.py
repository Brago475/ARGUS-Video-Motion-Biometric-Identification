"""Charts and image sheets for the report."""

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PALETTE = ["#9aa0a6", "#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
CAPTURED, SKIPPED = "#2e7d32", "#9e9e9e"
MUTED, GRID = "#52514e", "#e6e5e1"


def _axes(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_xlabel(xlabel, fontsize=8, color=MUTED)
    ax.set_ylabel(ylabel, fontsize=8, color=MUTED)
    ax.tick_params(labelsize=8, colors=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def contact_sheet(captures_root, caps: pd.DataFrame, dataset: str, people: int, per_person: int, seed: int):
    rng = np.random.default_rng(seed)
    subjects = sorted(caps["subject_id"].unique())
    chosen = sorted(rng.choice(subjects, size=min(people, len(subjects)), replace=False))
    fig, axes = plt.subplots(len(chosen), per_person, figsize=(per_person * 1.7, len(chosen) * 1.9), squeeze=False)
    for r, sid in enumerate(chosen):
        rows = caps[caps["subject_id"] == sid]
        pick = rows.sample(n=min(per_person, len(rows)), random_state=seed)
        for c in range(per_person):
            ax = axes[r][c]
            ax.axis("off")
            if c >= len(pick):
                continue
            row = pick.iloc[c]
            img = cv2.imread(str(captures_root / dataset / row["path"]))
            if img is None:
                continue
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ax.set_title(f"{sid.split('_', 1)[-1]} {row['side']}\n{row['grade']}, {row['iris_diameter_px']:.0f} px",
                         fontsize=7)
    fig.suptitle(f"{dataset}: sample captures (person, eye, grade, iris size)", fontsize=10)
    fig.tight_layout()
    return fig


def _label_bars(ax, bars, fmt="{:.2f}"):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(fmt.format(h), (bar.get_x() + bar.get_width() / 2, h),
                    ha="center", va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")


def results_bars(results: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    colors = PALETTE[:len(results)]
    for ax, col, title in [(axes[0], "Test Rank-1 (%)", "Rank-1 on unseen people (higher is better)"),
                           (axes[1], "Test EER (%)", "Equal error rate (lower is better)")]:
        bars = ax.bar(results["Run"], results[col], color=colors)
        _label_bars(ax, bars)
        _axes(ax, title, "Training run (Control = no training)", col)
    axes[0].set_ylim(min(80, results["Test Rank-1 (%)"].min() - 5), 101)
    fig.tight_layout()
    return fig


def per_dataset_bars(per_dataset: pd.DataFrame):
    datasets = sorted(per_dataset["Dataset"].unique())
    runs = list(dict.fromkeys(per_dataset["Run"]))
    width = 0.8 / len(runs)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = np.arange(len(datasets))
    for i, run in enumerate(runs):
        sub = per_dataset[per_dataset["Run"] == run].set_index("Dataset").reindex(datasets)
        bars = ax.bar(x + i * width - 0.4 + width / 2, sub["Rank-1 (%)"], width, label=run, color=PALETTE[i])
        _label_bars(ax, bars, "{:.1f}")
    ax.set_xticks(x, datasets)
    ax.set_ylim(min(80, per_dataset["Rank-1 (%)"].min() - 5), 102)
    _axes(ax, "Test Rank-1 by dataset and training run", "Dataset", "Rank-1 (%)")
    ax.legend(fontsize=8, frameon=False, ncol=len(runs), title="Run", title_fontsize=8)
    fig.tight_layout()
    return fig


def timeline_strip(entries: list):
    """entries: (crop, caption, captured) in time order."""
    cols = min(6, len(entries))
    rows = (len(entries) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.9, rows * 2.2), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (crop, caption, captured) in zip(axes.flat, entries):
        ax.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        ax.set_title(caption, fontsize=7, color=CAPTURED if captured else SKIPPED)
        for side in ax.spines.values():
            side.set_visible(True)
            side.set_color(CAPTURED if captured else SKIPPED)
            side.set_linewidth(2)
    fig.suptitle("Right eye, frame by frame: green = captured, gray = skipped (time, grade, decision)", fontsize=9)
    fig.tight_layout()
    return fig