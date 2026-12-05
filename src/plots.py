"""Matplotlib charts for the results. Colours are a fixed categorical order:
each approach keeps its colour in every chart."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from features import LABEL_NAMES

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
COLORS = {
    "XGBoost": "#257de0",          # blue
    "Random Forest": "#f47230",    # orange
    "Bookmaker odds": "#00b894",   # aqua
    "Always home win": "#f2a600",  # yellow
}
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 11, "text.color": INK, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.edgecolor": AXIS,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "figure.dpi": 130, "savefig.bbox": "tight",
})


def _save(fig, path):
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def accuracy_bars(backtest, live, path):
    """Accuracy of each approach, on the backtest season and (if any) this season so far."""
    names = list(backtest)
    groups = [("2025-26 season", backtest)] + ([("2026-27 so far", live)] if live else [])
    fig, axes = plt.subplots(1, len(groups), figsize=(5.2 * len(groups), 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (label, res) in zip(axes, groups):
        acc = [res[n]["accuracy"] * 100 for n in names]
        y = np.arange(len(names))[::-1]
        ax.barh(y, acc, height=0.6, color=[COLORS[n] for n in names])
        for yi, a in zip(y, acc):
            ax.text(a + 0.8, yi, f"{a:.1f}%", va="center", color=INK)
        ax.set_yticks(y, names)
        ax.set_xlim(0, 70)
        ax.set_xlabel("Correct results (%)")
        ax.set_title(label)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    fig.suptitle("How often each approach predicted the right result",
                 x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout()
    _save(fig, path)


def confusion(cm, path):
    fig, ax = plt.subplots(figsize=(5, 4.3))
    ax.imshow(cm, cmap=BLUES)
    for i in range(3):
        for j in range(3):
            share = cm[i, j] / cm[i].sum() if cm[i].sum() else 0
            dark = cm[i, j] > cm.max() * 0.55
            ax.text(j, i, f"{cm[i, j]}\n{share:.0%} of row", ha="center", va="center",
                    color="white" if dark else INK, fontsize=10)
    ax.set_xticks(range(3), LABEL_NAMES)
    ax.set_yticks(range(3), LABEL_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual result")
    ax.set_title("XGBoost: predicted vs actual, 2025-26")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    _save(fig, path)


def feature_importance(importance, path):
    imp = importance[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.barh(range(len(imp)), imp.values, height=0.6, color=COLORS["XGBoost"])
    ax.set_yticks(range(len(imp)), [n.replace("_", " ") for n in imp.index])
    ax.set_xlabel("Increase in log loss when the feature is shuffled")
    ax.set_title("Elo rating difference does most of the work")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    _save(fig, path)


def rolling_accuracy(dates, results, path, skip=30):
    """Season-to-date accuracy after each match (first `skip` matches hidden: too noisy)."""
    import matplotlib.dates as mdates
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = pd.Series(dates.to_numpy())
    for name, r in results.items():
        correct = pd.Series(r["correct"])
        to_date = correct.cumsum() / (correct.index + 1) * 100
        ax.plot(x[skip:], to_date[skip:], color=COLORS[name], linewidth=2,
                linestyle="--" if name == "Always home win" else "-", label=name)
    ax.set_ylabel("Accuracy so far this season (%)")
    ax.set_ylim(30, 65)
    ax.set_title("Accuracy as the 2025-26 season went on")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.legend(loc="upper right", frameon=False, ncol=2, fontsize=9)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.margins(x=0.01)
    _save(fig, path)
