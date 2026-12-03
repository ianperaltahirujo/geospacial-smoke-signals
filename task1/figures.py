"""Static figures for Task 1."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from . import query

OUTSIDE, INSIDE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"

STYLE = {
    "font.family": ["Segoe UI", "DejaVu Sans"], "text.color": INK,
    "axes.labelcolor": MUTED, "axes.edgecolor": "#c2c2c2", "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "axes.titlesize": 11, "figure.dpi": 100,
}


def distributions(daily: pd.DataFrame, path: Path) -> None:
    """Box plots of daily PM2.5 outside vs inside Medium/Heavy plumes, per event."""
    fig, axes = plt.subplots(1, len(query.EVENTS), figsize=(9, 4.6), sharey=True)
    for ax, event in zip(axes, query.EVENTS):
        part = query.in_period(daily, event)
        part = part[part["smoke_main"].notna()]
        inside = part["smoke_main"].astype(bool)
        groups = [part.loc[~inside, "pm25_ugm3"], part.loc[inside, "pm25_ugm3"]]
        boxes = ax.boxplot(groups, widths=0.5, patch_artist=True,
                           medianprops={"color": INK, "linewidth": 2},
                           flierprops={"marker": "o", "markersize": 3,
                                       "markeredgecolor": MUTED})
        for box, color in zip(boxes["boxes"], (OUTSIDE, INSIDE)):
            box.set(facecolor=color, edgecolor=color, alpha=0.75)
        labels = []
        for x, (name, values) in enumerate(zip(("Outside", "Inside"), groups), start=1):
            if len(values):
                ax.annotate(f"median {values.median():.1f}", (x + 0.28, values.median()),
                            va="center", fontsize=8.5)
            labels.append(f"{name}\n{len(values):,} monitor-days")
        ax.set_xticks([1, 2], labels)
        ax.set_xlim(0.5, 2.9)
        ax.set_title(event)
    axes[0].set_ylabel("Daily mean PM2.5 (µg/m³)")
    fig.suptitle("PM2.5 at Pennsylvania monitors, outside vs inside Medium/Heavy smoke plumes",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def timeline(daily: pd.DataFrame, event: str, path: Path) -> None:
    """Daily medians inside and outside, with the share of monitors under plume below."""
    part = query.in_period(daily, event)
    part = part[part["smoke_main"].notna()].assign(
        inside=lambda d: d["smoke_main"].astype(bool))
    days = pd.date_range(*query.PERIODS[event])
    med = part.groupby(["date", "inside"])["pm25_ugm3"].median().unstack()
    med = med.reindex(index=days, columns=[False, True])
    share = part.groupby("date")["inside"].mean().reindex(days)

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True,
                                      height_ratios=[2.4, 1])
    for flag, color in ((False, OUTSIDE), (True, INSIDE)):
        top.plot(days, med[flag], color=color, linewidth=2, marker="o", markersize=4)
    top.set_ylabel("Median PM2.5 (µg/m³)")
    top.set_ylim(bottom=0)
    top.legend(handles=[Line2D([], [], color=INSIDE, linewidth=2, label="Inside Medium/Heavy"),
                        Line2D([], [], color=OUTSIDE, linewidth=2, label="Outside")],
               frameon=False)
    top.set_title(f"{event}: daily median PM2.5 by plume status (gaps = no monitor in that group)")
    bottom.bar(days, share * 100, color=MUTED, width=0.7)
    bottom.set_ylim(0, 100)
    bottom.set_ylabel("Monitors under\nplume (%)")
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def make_all(daily: pd.DataFrame, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / "pm25_inside_vs_outside.png"]
    with plt.rc_context(STYLE):
        distributions(daily, paths[0])
        for event in query.EVENTS:
            path = out / f"timeline_{event.lower().replace(' ', '_')}.png"
            timeline(daily, event, path)
            paths.append(path)
    return paths
