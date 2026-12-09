"""Charts: vintage bad-rate curves and the quarterly monitoring panel.

Colors follow the portfolio palette: the scorecard is gray-blue, LightGBM is the first
series color. Every line is also named in a legend or on the axis, so color is never the
only way to tell them apart.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only, so it works on servers with no screen

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from . import config as C  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES_1 = "#2a78d6"  # LightGBM
SERIES_2 = "#c2571a"  # scorecard
WATCH = "#b8860b"
ACT = "#b3261e"


def _style(ax: Axes) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)


def _save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE, metadata={"Software": None})
    plt.close(fig)
    return path


def plot_vintage_curves(curves: pd.DataFrame, path: Path, min_year: int = 2009) -> Path:
    """One line per issue year: share of the vintage charged off by months on book."""
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    years = [y for y in curves.columns if int(y) >= min_year]
    cmap = plt.get_cmap("viridis")
    for i, y in enumerate(years):
        color = cmap(i / max(len(years) - 1, 1))
        ax.plot(curves.index, curves[y] * 100, color=color, linewidth=1.8)
        ax.annotate(
            str(y),
            (curves.index[-1], curves[y].iloc[-1] * 100),
            xytext=(4, 0),
            textcoords="offset points",
            fontsize=8,
            color=INK_SECONDARY,
            va="center",
        )
    ax.set_xlim(0, curves.index[-1] + 3)
    ax.set_xlabel("Months on book (issue date to last payment, a proxy)", color=INK_SECONDARY)
    ax.set_ylabel("Share of vintage charged off (%)", color=INK_SECONDARY)
    ax.set_title("Vintage curves, 36-month loans by issue year", loc="left", color=INK, fontsize=11)
    return _save(fig, path)


def plot_quarterly(q: pd.DataFrame, in_time_auc: dict[str, float], path: Path) -> Path:
    """Three stacked panels over issue quarters: AUC, score PSI, predicted vs observed."""
    fig, axes = plt.subplots(3, 1, figsize=(8, 9), dpi=150, sharex=True)
    fig.patch.set_facecolor(SURFACE)
    x = list(q["issue_quarter"])
    a, b, c = axes
    for ax in axes:
        _style(ax)

    a.plot(x, q["auc_lightgbm"], "o-", color=SERIES_1, label="LightGBM", markersize=4)
    a.plot(x, q["auc_scorecard"], "o-", color=SERIES_2, label="Scorecard", markersize=4)
    if "auc_se_lightgbm" in q:  # 95% sampling band, from the class counts of each quarter
        for m, color in (("lightgbm", SERIES_1), ("scorecard", SERIES_2)):
            half = C.Z_AMBER * q[f"auc_se_{m}"]
            a.fill_between(x, q[f"auc_{m}"] - half, q[f"auc_{m}"] + half, color=color, alpha=0.15)
    a.axhline(in_time_auc["lightgbm"], color=SERIES_1, linestyle=":", linewidth=1)
    a.axhline(in_time_auc["scorecard"], color=SERIES_2, linestyle=":", linewidth=1)
    a.set_ylabel("ROC-AUC (dotted: in-time; band: 95%)", color=INK_SECONDARY)
    a.set_title("Each issue quarter after training", loc="left", color=INK, fontsize=11)
    a.legend(frameon=False, fontsize=8)

    b.plot(x, q["score_psi_lightgbm"], "o-", color=SERIES_1, markersize=4)
    b.plot(x, q["score_psi_scorecard"], "o-", color=SERIES_2, markersize=4)
    b.axhline(C.PSI_WATCH, color=WATCH, linestyle="--", linewidth=1)
    b.axhline(C.PSI_ACT, color=ACT, linestyle="--", linewidth=1)
    b.set_ylabel("Score PSI vs training", color=INK_SECONDARY)
    b.text(0, C.PSI_WATCH, " watch", color=WATCH, fontsize=8, va="bottom")
    b.text(0, C.PSI_ACT, " act", color=ACT, fontsize=8, va="bottom")

    c.plot(x, q["bad_rate"] * 100, "o-", color=INK, label="Observed bad rate", markersize=4)
    c.plot(
        x,
        q["mean_pd_lightgbm"] * 100,
        "o--",
        color=SERIES_1,
        label="LightGBM mean PD",
        markersize=3,
    )
    c.plot(
        x,
        q["mean_pd_scorecard"] * 100,
        "o--",
        color=SERIES_2,
        label="Scorecard mean PD",
        markersize=3,
    )
    c.set_ylabel("Default rate (%)", color=INK_SECONDARY)
    c.legend(frameon=False, fontsize=8)
    c.set_xlabel("Issue quarter", color=INK_SECONDARY)
    step = max(len(x) // 8, 1)
    c.set_xticks(range(0, len(x), step), [x[i] for i in range(0, len(x), step)], rotation=45)
    return _save(fig, path)
