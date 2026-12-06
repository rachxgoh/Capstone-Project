"""
Part 2 – Task 3: Matplotlib visualisations of traffic patterns.

Three figures, saved to figures/:
    1. fig1_hourly_weekday_vs_weekend.png – average traffic by hour, weekday vs weekend
    2. fig2_traffic_distribution.png     – distribution of hourly traffic with the
                                            quartile cut-offs used for congestion_category
    3. fig3_congestion_by_weather.png     – share of hours in each congestion
                                            category for each weather condition
"""

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only, no window needed
import matplotlib.pyplot as plt
import pandas as pd

from feature_engineering import CONGESTION_LABELS

logger = logging.getLogger(__name__)

# Colours (colour-blind-safe pair for two series; one blue ramp for ordered categories).
BLUE = "#257de0"
ORANGE = "#f47230"
CATEGORY_COLOURS = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # Low -> Severe
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e5e5e5"


def _style_axes(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Saved figure: %s/%s", path.parent.name, path.name)


def plot_hourly_weekday_vs_weekend(df: pd.DataFrame, out_dir: Path) -> Path:
    """Figure 1: average traffic for each hour, weekdays vs weekends."""
    hourly = df.groupby(["is_weekend", "hour"])["traffic_volume"].mean().unstack(level=0)
    weekday, weekend = hourly[0], hourly[1]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(weekday.index, weekday.values, color=BLUE, linewidth=2, marker="o",
            markersize=4, label="Weekday (Mon–Fri)")
    ax.plot(weekend.index, weekend.values, color=ORANGE, linewidth=2, marker="o",
            markersize=4, label="Weekend (Sat–Sun)")

    # Weekday label above, weekend below, so they don't overlap.
    for series, offset, va in ((weekday, (0, 10), "bottom"), (weekend, (45, -14), "top")):
        peak_hour = int(series.idxmax())
        ax.annotate(f"peak {peak_hour}:00\n{series.max():,.0f}",
                    xy=(peak_hour, series.max()), xytext=offset,
                    textcoords="offset points", ha="center", va=va, fontsize=9, color=TEXT)

    ax.set_title("Average traffic by hour of day: weekday vs weekend", color=TEXT, loc="left")
    ax.set_xlabel("Hour of day (0 = midnight)", color=TEXT)
    ax.set_ylabel("Average vehicles per hour", color=TEXT)
    ax.set_xticks(range(0, 24, 2))
    ax.set_ylim(0, max(weekday.max(), weekend.max()) * 1.15)
    ax.legend(frameon=False)
    _style_axes(ax)

    logger.info("Figure 1 values: weekday peak at %d:00 (%.0f vehicles/hour), "
                "weekend peak at %d:00 (%.0f vehicles/hour)",
                int(weekday.idxmax()), weekday.max(), int(weekend.idxmax()), weekend.max())

    path = out_dir / "fig1_hourly_weekday_vs_weekend.png"
    _save(fig, path)
    return path


def plot_traffic_distribution(df: pd.DataFrame, out_dir: Path) -> Path:
    """Figure 2: histogram of hourly traffic, with the quartile cut-offs."""
    volume = df["traffic_volume"]
    quartiles = volume.quantile([0.25, 0.5, 0.75])

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(volume, bins=60, color=BLUE, edgecolor="white", linewidth=0.5)
    for q, value in quartiles.items():
        ax.axvline(value, color=TEXT, linestyle="--", linewidth=1)
        ax.annotate(f"Q{int(q * 4)} = {value:,.1f}", xy=(value, ax.get_ylim()[1]),
                    xytext=(4, -14), textcoords="offset points", fontsize=9, color=TEXT)

    # Name the four congestion bands between the cut-offs.
    edges = [volume.min(), *quartiles.values, volume.max()]
    for label, left, right in zip(CONGESTION_LABELS, edges[:-1], edges[1:]):
        ax.text((left + right) / 2, ax.get_ylim()[1] * 0.80, label, ha="center",
                fontsize=10, color=MUTED, fontweight="bold")

    ax.set_title("Distribution of hourly traffic volume with congestion-category cut-offs",
                 color=TEXT, loc="left")
    ax.set_xlabel("Vehicles per hour", color=TEXT)
    ax.set_ylabel("Number of hours", color=TEXT)
    _style_axes(ax)

    path = out_dir / "fig2_traffic_distribution.png"
    _save(fig, path)
    return path


def plot_congestion_by_weather(df: pd.DataFrame, out_dir: Path) -> Path:
    """Figure 3: share of hours in each congestion category, per weather condition."""
    shares = pd.crosstab(df["weather_main"], df["congestion_category"], normalize="index")
    shares = shares.reindex(columns=CONGESTION_LABELS, fill_value=0) * 100
    counts = df["weather_main"].value_counts()
    shares = shares.sort_values("Severe")  # highest Severe share ends up on top

    fig, ax = plt.subplots(figsize=(9, 6))
    left = pd.Series(0.0, index=shares.index)
    for label, colour in zip(CONGESTION_LABELS, CATEGORY_COLOURS):
        ax.barh(shares.index, shares[label], left=left, color=colour, label=label,
                edgecolor="white", linewidth=1)
        left += shares[label]

    ax.set_yticks(range(len(shares.index)))
    ax.set_yticklabels([f"{w} (n={counts[w]:,})" for w in shares.index])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of hours (%)", color=TEXT)
    ax.set_title("Congestion category share by weather condition", color=TEXT, loc="left")
    ax.legend(title="Congestion category", frameon=False, ncol=4,
              loc="upper center", bbox_to_anchor=(0.5, -0.1))
    _style_axes(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)

    severe = shares["Severe"].sort_values(ascending=False)
    logger.info("Figure 3 values: Severe share by weather – %s",
                ", ".join(f"{w}={v:.1f}%" for w, v in severe.items()))

    path = out_dir / "fig3_congestion_by_weather.png"
    _save(fig, path)
    return path


def create_all_figures(df: pd.DataFrame, out_dir: Path) -> list:
    """Create every figure and return the saved file paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Creating figures in %s/", out_dir.name)
    paths = [
        plot_hourly_weekday_vs_weekend(df, out_dir),
        plot_traffic_distribution(df, out_dir),
        plot_congestion_by_weather(df, out_dir),
    ]
    logger.info("All %d figures saved", len(paths))
    return paths
