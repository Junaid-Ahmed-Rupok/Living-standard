"""README figures. Each one is drawn twice, for GitHub's light and dark themes."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure

from living_standard.models import undp_hdi
from living_standard.schema import EDUCATION, GDP, LIFE, TARGET


@dataclass(frozen=True, slots=True)
class Theme:
    name: str
    surface: str
    ink: str
    muted: str
    grid: str
    quiet: str
    blue: str
    orange: str
    aqua: str
    ramp: tuple[str, str]


THEMES = (
    Theme(
        "light", "#ffffff", "#1f2328", "#59636e", "#e4e7ea", "#b4bcc4",
        "#257de0", "#f47230", "#00b894", ("#b6d5f8", "#0e3d7e"),
    ),
    Theme(
        "dark", "#0d1117", "#f0f6fc", "#9198a1", "#262c34", "#59636e",
        "#338ced", "#e76624", "#00a888", ("#173a63", "#b6d5f8"),
    ),
)  # fmt: skip

CITY_COORDINATES = {
    "Barishal": (90.35, 22.70),
    "Chattogram": (91.80, 22.35),
    "Dhaka": (90.40, 23.80),
    "Khulna": (89.55, 22.82),
    "Mymensingh": (90.40, 24.75),
    "Rajshahi": (88.60, 24.37),
    "Rangpur": (89.25, 25.75),
    "Sylhet": (91.87, 24.90),
}


def _style(t: Theme) -> Any:
    return {
        "font.family": ["Inter", "DejaVu Sans"],
        "font.size": 11,
        "figure.facecolor": t.surface,
        "axes.facecolor": t.surface,
        "savefig.facecolor": t.surface,
        "text.color": t.ink,
        "axes.labelcolor": t.muted,
        "axes.edgecolor": t.grid,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.axisbelow": True,
        "xtick.color": t.muted,
        "ytick.color": t.muted,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "grid.color": t.grid,
        "legend.frameon": False,
    }


def _title(fig: Figure, text: str, subtitle: str, t: Theme) -> None:
    """Left-aligned headline and subtitle, placed in inches so all figures match."""
    width, height = fig.get_size_inches()
    fig.text(0.25 / width, 1 - 0.38 / height, text, size=15, weight="bold", va="center")
    fig.text(0.25 / width, 1 - 0.70 / height, subtitle, size=10.5, color=t.muted, va="center")


def city_map(df: pd.DataFrame, metrics: dict[str, Any], t: Theme) -> Figure:
    means = metrics["diagnostics"]["city_mean_hdi"]
    resource = files("living_standard") / "resources" / "bangladesh.json"
    rings = json.loads(resource.read_text(encoding="utf-8"))["rings"]

    fig = plt.figure(figsize=(9, 6.6))
    ax = fig.add_axes((0.01, 0.02, 0.56, 0.84))
    for ring in rings:
        ax.fill(*np.array(ring).T, facecolor=t.grid, edgecolor=t.quiet, linewidth=0.7)
    ramp = LinearSegmentedColormap.from_list("hdi", t.ramp)
    norm = Normalize(min(means.values()), max(means.values()))
    halo = [effects.withStroke(linewidth=3, foreground=t.grid)]
    for city, (lon, lat) in CITY_COORDINATES.items():
        ax.scatter(
            lon, lat, s=230, color=ramp(norm(means[city])), edgecolor=t.surface, lw=2, zorder=3
        )
        ax.annotate(
            city, (lon, lat), xytext=(0, -17), textcoords="offset points",
            ha="center", va="center", size=9.5, path_effects=halo, zorder=4,
        )  # fmt: skip
    ax.set_aspect(1 / np.cos(np.deg2rad(23.8)))
    ax.axis("off")

    bars = fig.add_axes((0.70, 0.12, 0.23, 0.68))
    order = sorted(means, key=means.__getitem__)
    values = [means[c] for c in order]
    bars.scatter(values, order, s=110, color=[ramp(norm(v)) for v in values], zorder=3)
    for city, value in zip(order, values, strict=True):
        bars.annotate(
            f"{value:.3f}", (value, city), xytext=(10, 0),
            textcoords="offset points", va="center", size=10,
        )  # fmt: skip
    bars.set_xlim(0.62, 0.745)
    bars.set_xticks([])
    bars.grid(axis="y")
    bars.spines["bottom"].set_visible(False)
    bars.tick_params(axis="y", labelsize=10.5, labelcolor=t.ink)
    gap = max(values) - min(values)
    _title(
        fig,
        f"{order[-1]} leads {order[0]} by {gap:.2f} HDI points",
        f"Mean Human Development Index (HDI) by city, {len(df):,} records",
        t,
    )
    return fig


def leaderboard(df: pd.DataFrame, metrics: dict[str, Any], t: Theme) -> Figure:
    rows = sorted(metrics["benchmark"], key=lambda r: r["r2"])
    fig, ax = plt.subplots(figsize=(9, 5.2))
    fig.subplots_adjust(left=0.31, right=0.93, top=0.83, bottom=0.11)
    for i, row in enumerate(rows):
        chosen = row["name"] == metrics["selected"]
        color = t.blue if chosen else t.quiet
        ax.plot([0, row["r2"]], [i, i], color=color, lw=2.5, solid_capstyle="round", zorder=2)
        ax.errorbar(row["r2"], i, xerr=row["r2_se"], color=t.ink, lw=1.2, zorder=4)
        ax.scatter(row["r2"], i, s=95, color=color, zorder=3)
        left = row["r2"] < -0.05
        ax.annotate(
            f"{row['r2']:.3f}".replace("-0.001", "0.000"), (row["r2"], i),
            xytext=(-16 if left else 16, 0), textcoords="offset points", va="center",
            ha="right" if left else "left", weight="bold" if chosen else "normal",
        )  # fmt: skip
        ax.text(-0.37, i + 0.14, row["name"], ha="right", va="center", transform=ax.transData,
                weight="bold" if chosen else "normal", clip_on=False)  # fmt: skip
        ax.text(-0.37, i - 0.24, row["note"], ha="right", va="center", size=8.5, color=t.muted)
    ax.axvline(0, color=t.quiet, lw=1)
    ax.set(xlim=(-0.35, 0.56), yticks=[], xlabel="Cross-validated R² (bars: ±1 standard error)")
    ax.grid(axis="x")
    _title(
        fig,
        "No trained model beats the published formula",
        "Five-fold cross-validation on the 12,000 training rows, same folds for all",
        t,
    )
    return fig


def ceiling(df: pd.DataFrame, metrics: dict[str, Any], t: Theme) -> Figure:
    diagnostics = metrics["diagnostics"]
    top = diagnostics["noise"]["r2_ceiling"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    fig.subplots_adjust(left=0.095, right=0.77, top=0.82, bottom=0.14)
    colors = {"UNDP formula": t.blue, "Ridge": t.orange, "Hist. gradient boosting": t.aqua}
    offsets = {"UNDP formula": 10, "Ridge": 0, "Hist. gradient boosting": -14}
    for name, curve in diagnostics["learning_curves"].items():
        ax.plot(curve["n"], curve["r2"], color=colors[name], lw=2, marker="o", ms=6, label=name)
        ax.annotate(
            name, (curve["n"][-1], curve["r2"][-1]), xytext=(12, offsets[name]),
            textcoords="offset points", va="center", annotation_clip=False,
        )  # fmt: skip
    ax.axhspan(top, 0.56, color=t.grid, alpha=0.55, lw=0)
    ax.text(
        240, 0.522, f"Noise: scores above {top:.3f} are out of reach", color=t.muted, va="center"
    )
    ax.set_xscale("log")
    ax.set_xticks([250, 500, 1000, 2000, 4000, 8000, 12000])
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set(ylim=(0.34, 0.56), xlabel="Training rows (log scale)", ylabel="Cross-validated R²")
    ax.grid(axis="y")
    ax.legend(loc="lower right")
    _title(
        fig,
        "More data only helps models relearn the formula",
        "Learned models climb towards the ceiling; the formula starts there",
        t,
    )
    return fig


def noise(df: pd.DataFrame, metrics: dict[str, Any], t: Theme) -> Figure:
    stats = metrics["diagnostics"]["noise"]
    residual = df[TARGET] - undp_hdi(df[LIFE], df[EDUCATION], df[GDP])
    fig, ax = plt.subplots(figsize=(9, 4.6))
    fig.subplots_adjust(left=0.04, right=0.96, top=0.81, bottom=0.14)
    ax.hist(
        residual,
        bins=70,
        density=True,
        color=t.blue,
        alpha=0.55,
        rwidth=0.88,
        label="Actual minus formula",
    )
    grid = np.linspace(-0.15, 0.15, 400)
    sigma = stats["sigma"]
    bell = np.exp(-0.5 * ((grid - residual.mean()) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
    ax.plot(grid, bell, color=t.orange, lw=2.2, label=f"Normal curve, σ = {sigma:.3f}")
    facts = [
        ("Skew", f"{abs(stats['skew']):.3f}"),
        ("Excess kurtosis", f"{stats['excess_kurtosis']:.3f}"),
        ("Normality test p", f"{stats['normality_p']:.2f}"),
        ("R² still learnable", f"{min(0, stats['r2_learnable_from_all_features']):.3f}"),
    ]
    for i, (label, value) in enumerate(facts):
        ax.text(0.80, 0.90 - i * 0.09, label, transform=ax.transAxes, ha="right", color=t.muted)
        ax.text(0.82, 0.90 - i * 0.09, value, transform=ax.transAxes, weight="bold")
    ax.set(yticks=[], xlim=(-0.15, 0.17), xlabel="HDI left unexplained by the formula")
    ax.legend(loc="upper left")
    _title(
        fig,
        "What the formula misses is a textbook bell curve",
        f"Residuals of all {len(df):,} records: nothing left for a model to learn",
        t,
    )
    return fig


def calibration(df: pd.DataFrame, metrics: dict[str, Any], t: Theme) -> Figure:
    test = metrics["test"]
    target = 1 - metrics["interval"]["alpha"]
    cities = sorted(test["by_city"], key=lambda c: test["by_city"][c]["coverage"])
    fig, ax = plt.subplots(figsize=(9, 4.6))
    fig.subplots_adjust(left=0.19, right=0.94, top=0.81, bottom=0.14)
    for i, city in enumerate(cities):
        row = test["by_city"][city]
        margin = 1.96 * np.sqrt(target * (1 - target) / row["n"])
        ax.plot(
            [target - margin, target + margin],
            [i, i],
            color=t.grid,
            lw=13,
            solid_capstyle="butt",
            label="Expected from sampling luck (95%)" if i == 0 else None,
        )
        ax.scatter(row["coverage"], i, s=85, color=t.blue, zorder=3,
                   label="Observed coverage" if i == 0 else None)  # fmt: skip
        ax.text(0.973, i, f"{row['coverage']:.1%}", va="center", ha="right")
    ax.axvline(target, color=t.muted, lw=1.2, ls=(0, (4, 3)))
    ax.set_yticks(range(len(cities)), [f"{c}  (n={test['by_city'][c]['n']})" for c in cities])
    ax.tick_params(axis="y", labelcolor=t.ink)
    ax.set(
        xlim=(0.83, 0.975),
        ylim=(-0.6, len(cities) + 0.5),
        xlabel="Share of held-out records inside the interval",
    )
    ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
    ax.legend(loc="upper left", ncols=2, bbox_to_anchor=(-0.01, 1.03))
    _title(
        fig,
        "The 90% interval holds in every city",
        f"Overall coverage {test['coverage']:.1%} on {test['n']:,} records the model never saw",
        t,
    )
    return fig


def confounding(df: pd.DataFrame, metrics: dict[str, Any], t: Theme) -> Figure:
    rows = [r for r in metrics["diagnostics"]["confounding"] if r["within_city"] is not None]
    keep = [r for r in rows if abs(r["pooled"]) > 0.2][::-1]
    fig, ax = plt.subplots(figsize=(9, 6.4))
    fig.subplots_adjust(left=0.31, right=0.96, top=0.86, bottom=0.10)
    for i, row in enumerate(keep):
        ax.plot([row["within_city"], row["pooled"]], [i, i], color=t.quiet, lw=2, zorder=1)
    y = range(len(keep))
    ax.scatter(
        [r["pooled"] for r in keep], y, s=80, color=t.orange, zorder=2, label="Across all records"
    )
    ax.scatter(
        [r["within_city"] for r in keep],
        y,
        s=80,
        color=t.blue,
        zorder=3,
        label="Within the same city",
    )
    ax.axvline(0, color=t.muted, lw=1)
    ax.set_yticks(y, [r["feature"] for r in keep])
    ax.tick_params(axis="y", labelcolor=t.ink)
    ax.set(xlim=(-0.45, 0.65), xlabel="Correlation with HDI")
    ax.grid(axis="x")
    ax.legend(loc="lower right")
    _title(
        fig,
        "Air pollution tracks HDI only because cities differ",
        "Compare records from the same city and most correlations with HDI vanish",
        t,
    )
    return fig


FIGURES: dict[str, Callable[[pd.DataFrame, dict[str, Any], Theme], Figure]] = {
    "city-map": city_map,
    "leaderboard": leaderboard,
    "ceiling": ceiling,
    "noise": noise,
    "calibration": calibration,
    "confounding": confounding,
}


def render_all(df: pd.DataFrame, metrics: dict[str, Any], out: Path) -> Iterator[Path]:
    out.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        with mpl.rc_context(_style(theme)):
            for name, draw in FIGURES.items():
                path = out / f"{name}-{theme.name}.png"
                fig = draw(df, metrics, theme)
                fig.savefig(path, dpi=170)
                plt.close(fig)
                yield path
