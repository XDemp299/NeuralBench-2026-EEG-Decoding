"""Render the README comparison from aggregate CSVs, without EEG data."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def read_scores(name):
    table = pd.read_csv(ROOT / "results" / name).set_index("split").sort_index()
    if list(table.index) != [1, 2, 3] or list(table.cells) != [8, 4, 4]:
        raise ValueError(f"Unexpected splits or cell counts in {name}")
    return table


def main():
    seeds = read_scores("sinc_split_summary.csv")
    scales = read_scores("multiscale_summary.csv")
    final = read_scores("deployment_comparison.csv")
    np.testing.assert_allclose(seeds.sinc5, scales.baseline)
    values = np.array([seeds.eegnet5, seeds.sinc5, scales.multiscale,
                       final.current, final.candidate]) * 100
    pooled = np.average(values, axis=1, weights=seeds.cells)
    labels = ["EEGNet", "SincShallowNet", "Multi-scale Sinc",
              "HeadNorm", "Log-variance blend"]
    sizes = [5, 5, 10, 10, 15]
    ink, muted, accent = "#152D45", "#50667A", "#006D65"
    fig = plt.figure(figsize=(11, 5.1), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def label(x, y, text, size=12, color=ink, bold=False, align="left"):
        ax.text(x, y, text, ha=align, va="center", fontsize=size,
                color=color, weight="bold" if bold else "normal")

    label(.035, .918, "EEG decoding across participant splits", 20, bold=True)
    label(.035, .835, "Local balanced accuracy (%)    /    Higher is better", 12, muted)
    cols = [.46, .58, .70, .82, .95]
    label(.035, .72, "Ensemble", 11, muted, True)
    for x, title in zip(cols, ["Models", "Split 1", "Split 2", "Split 3", "Pooled"]):
        label(x, .72, title, 11, muted, True, "right")
    for i, name in enumerate(labels):
        y = .625 - i * .105
        selected = i == 3
        if selected:
            ax.axhspan(y-.052, y+.052, .02, .975, color="#DDF5EF", lw=0)
        ax.hlines(y+.052, .02, .975, color="#DAE4EB", lw=.8)
        label(.035, y, name, 12, accent if selected else ink, selected)
        if selected:
            label(.235, y, "DEFAULT", 9, accent, True)
        for j, value in enumerate([str(sizes[i]), *[f"{v:.2f}" for v in values[i]],
                                   f"{pooled[i]:.2f}"]):
            label(cols[j], y, value, 13, accent if selected else ink,
                  selected or j == 4, "right")
    ax.hlines(.15, .02, .975, color="#DAE4EB", lw=.8)
    label(.035, .079, "Pooled scores weight the three splits by their evaluation cell counts (8, 4, 4).", 11, muted)
    target = ROOT / "figures" / "ensemble_comparison.png"
    target.parent.mkdir(exist_ok=True)
    fig.savefig(target, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
