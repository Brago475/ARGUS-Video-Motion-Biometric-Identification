"""Charts for the training run 2 report."""

import numpy as np

from reporting.summary_figures import BLUE, GRAY, GRID, INK, _axes, _title, hbars


def input_comparison(names, rank1, eer):
    fig, (a, b) = _axes(2, 11, 2.4)
    colors = [BLUE] + [GRAY] * (len(names) - 1)
    hbars(a, names, rank1, colors, "{:.1f}%")
    a.set_xlim(0, 115)
    _title(a, "Right person ranked first", "same 47 RAVDESS and MEAD people (higher is better)")
    hbars(b, names, eer, colors, "{:.1f}%")
    _title(b, "Mistakes at the match line (EER)", "lower is better")
    fig.tight_layout(w_pad=4)
    return fig


def old_vs_new(datasets, old, new):
    """Two bars per dataset: gray old model, blue new model; missing old values are skipped."""
    fig, (ax,) = _axes(1, 9, 0.6 + 0.75 * len(datasets))
    y = np.arange(len(datasets))
    h = 0.36
    for i, (o, n) in enumerate(zip(old, new)):
        if o is not None:
            ax.barh(y[i] - h / 2, o, height=h, color=GRAY)
            ax.text(o + 1, y[i] - h / 2, f"{o:.1f}%", va="center", fontsize=9, color=INK)
        ax.barh(y[i] + h / 2, n, height=h, color=BLUE)
        ax.text(n + 1, y[i] + h / 2, f"{n:.1f}%", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, datasets, color=INK, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 115)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.barh([], [], color=GRAY, label="old model (Oct 18)")
    ax.barh([], [], color=BLUE, label="new model (run 2)")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    _title(ax, "Right person ranked first, per dataset", "test people never seen in training")
    fig.tight_layout()
    return fig