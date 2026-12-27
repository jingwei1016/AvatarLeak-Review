"""Regenerate evaluation plots from the results of reproduce.py."""

import argparse
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from data import OUT


def draw(directory):
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    data = pd.read_csv(directory / "fig4.csv")
    fig, ax = plt.subplots(1, 3, figsize=(5.6, 2.2), sharey=True, layout="constrained")
    colors = ["#5479b0", "#e5854e", "#349484"]
    for a, t, c in zip(ax, ["anime", "furry", "human"], colors):
        sub = data[data.type == t]
        a.bar(sub.app, sub["mean"], yerr=sub["std"], capsize=2, color=c)
        a.tick_params(axis="x", rotation=47, labelsize=8)
        a.set_title(t.title(), fontsize=8)
        a.set_ylim(bottom=0)
    ax[0].set_ylabel("Top-1 accuracy (%)")
    fig.savefig(directory / "fig4.pdf")
    plt.close(fig)
    from verification_plot import plot_verification
    plot_verification(directory)
    duration(directory)


def duration(directory):
    table = pd.read_csv(directory / "fig6.csv")
    seconds = table.seconds.tolist()
    auc = table.auc.tolist()
    figure_dir = directory
    from math import isclose

    assert seconds == [6.4, 10, 20, 40, 80]
    mpl.rcParams["pdf.fonttype"] = 42
    ink, blue = "#1B2C3C", "#0A5C8E"
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#596675",
            "axes.labelcolor": ink,
            "axes.linewidth": 0.65,
            "xtick.color": ink,
            "ytick.color": ink,
            "xtick.major.size": 2.2,
            "ytick.major.size": 2.2,
            "svg.fonttype": "path",
        }
    )
    fig, ax = plt.subplots(figsize=(3.55, 1.94))
    fig.subplots_adjust(left=0.158, right=0.98, bottom=0.236, top=0.947)
    ax.set_xscale("linear")
    ax.set_xlim(0, 85)
    ax.set_xticks(range(10, 81, 10))
    ax.set_ylim(54, 66.6)
    ax.set_yticks([54, 56, 58, 60, 62, 64, 66])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D9E0E6", linewidth=0.48)
    ax.set_xlabel("Observation duration (s)", labelpad=3)
    ax.set_ylabel("AUC (%)", labelpad=3)
    ax.plot(
        seconds,
        auc,
        color=blue,
        linewidth=1.55,
        marker="o",
        ms=4.1,
        markeredgewidth=1.25,
        markerfacecolor="white",
        solid_capstyle="round",
    )
    for x, y in zip(seconds, auc):
        dx, dy, align = {6.4: (4, -5, "left"), 10: (4, -1, "left"), 80: (-1, 5, "center")}.get(
            x, (0, 5, "center")
        )
        ax.annotate(
            f"{y:.2f}",
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            color=ink,
            fontsize=7.4,
            ha=align,
            va="bottom" if dy > 0 else "top",
            fontweight="medium",
            bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none"),
        )
    fig.canvas.draw()
    positions = [ax.transData.transform((x, 0))[0] for x in seconds]
    gaps = [v - u for u, v in zip(positions, positions[1:])]
    assert all(
        isclose(g / gaps[0], (v - u) / 3.6) for g, u, v in zip(gaps, seconds, seconds[1:])
    )
    print("Relative distances with 3.6 seconds as unit:", [round(g / gaps[0], 4) for g in gaps])
    fig.savefig(
        figure_dir / "fig_duration_end.pdf",
        bbox_inches="tight",
        pad_inches=0.034,
        facecolor="white",
        metadata={
            "Title": "AvatarLeak — Effect of observation duration (five folds, training-only blink selection)"
        },
    )
    fig.savefig(
        figure_dir / "fig_duration_end.png", dpi=240, bbox_inches="tight", pad_inches=0.034
    )
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exclude-flagged-test", action="store_true")
    draw(OUT / ("test_filter" if parser.parse_args().exclude_flagged_test else "paper"))
