"""Plot the five-fold curves without changing their coordinates."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GRID = np.linspace(0., 1., 501)
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]


@dataclass(frozen=True)
class Series:
    label: str
    curve: np.ndarray


def configure_style() -> None:
    """Use a compact full-width-paper style with readable bold labels."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.4,
            "font.weight": "bold",
            "axes.labelsize": 8.4,
            "axes.labelweight": "bold",
            "axes.titlesize": 8.4,
            "axes.titleweight": "bold",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.6,
            "lines.linewidth": 2.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def curve_eer(curve: np.ndarray) -> tuple[float, float, float]:
    """Return TNR, TPR, and EER (all fractions) at TPR=TNR."""
    difference = curve - GRID
    crossings = np.flatnonzero(difference[:-1] * difference[1:] <= 0.0)
    if crossings.size == 0:
        index = int(np.argmin(np.abs(difference)))
        x_value = float(GRID[index])
        y_value = float(curve[index])
    else:
        index = int(crossings[0])
        x0, x1 = GRID[index], GRID[index + 1]
        d0, d1 = difference[index], difference[index + 1]
        weight = 0.0 if d0 == d1 else float(d0 / (d0 - d1))
        x_value = float(x0 + weight * (x1 - x0))
        y_value = float(curve[index] + weight * (curve[index + 1] - curve[index]))
    return x_value, y_value, 1.0 - 0.5 * (x_value + y_value)


def plot_panel(
    ax: plt.Axes,
    series: list[Series],
    title: str,
) -> None:
    for index, item in enumerate(series):
        color = COLORS[index]
        ax.plot(GRID, item.curve, color=color, linewidth=2.0, label=item.label)
        eer_tnr, eer_tpr, _ = curve_eer(item.curve)
        ax.scatter(
            eer_tnr,
            eer_tpr,
            s=30,
            facecolor=color,
            edgecolor="white",
            linewidth=0.8,
            zorder=5,
        )

    # Random-guess reference.
    ax.plot(
        GRID,
        1.0 - GRID,
        color="#777777",
        linestyle=(0, (4, 3)),
        linewidth=0.9,
        alpha=0.85,
        zorder=0,
    )
    ax.set_title(title, pad=4)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks((0.0, 0.5, 1.0))
    ax.set_yticks((0.0, 0.5, 1.0))
    ax.grid(True, color="#C9C9C9", linewidth=0.5, alpha=0.42)
    ax.legend(
        loc="lower left",
        frameon=True,
        framealpha=0.94,
        edgecolor="#777777",
        ncol=1,
        handlelength=1.45,
        handletextpad=0.45,
        borderpad=0.28,
        labelspacing=0.18,
        prop={"weight": "bold", "size": 6.6},
    )
    for label in (*ax.get_xticklabels(), *ax.get_yticklabels()):
        label.set_fontweight("bold")
    for spine in ax.spines.values():
        spine.set_linewidth(0.9)


def plot_verification(directory: Path):
    with np.load(directory / "fig5.npz", allow_pickle=False) as z:
        np.testing.assert_allclose(z["grid"], GRID, rtol=0, atol=1e-15)
        panels = {k: [] for k in "abcd"}
        for key in z.files:
            if key == "grid":
                continue
            family, name, scope = key.split("/")
            if scope == "cross":
                panel = {"same_avatar": "a", "different_avatar": "b", "cross_type": "c"}[family]
                panels[panel].append(Series(name.replace("--", "–").title(), z[key]))
        for scope in ["same", "cross"]:
            curves = [z[key] for key in z.files if key.endswith("/" + scope)]
            assert len(curves) == 9
            panels["d"].append(Series(scope.title() + "-App", np.mean(curves, axis=0)))
    with plt.rc_context(plt.rcParamsDefault):
        configure_style()
        draw_panels(panels, directory)


def draw_panels(panels, directory):
    titles = {
        "a": "(a) Same Appearance",
        "b": "(b) Different Appearances",
        "c": "(c) Different Types",
        "d": "(d) Application Effect",
    }
    figure, axes = plt.subplots(
        1,
        4,
        figsize=(7.25, 2.15),
        sharex=True,
        sharey=True,
        constrained_layout=False,
    )
    for panel, ax in zip(("a", "b", "c", "d"), axes):
        plot_panel(ax, panels[panel], titles[panel])

    for ax in axes:
        ax.set_xlabel("TNR", fontweight="bold", labelpad=2)
    axes[0].set_ylabel("TPR", fontweight="bold", labelpad=2)
    figure.subplots_adjust(
        left=0.065,
        right=0.995,
        bottom=0.19,
        top=0.90,
        wspace=0.18,
    )

    figure.savefig(directory / "fig5.pdf", bbox_inches="tight")
    plt.close(figure)
