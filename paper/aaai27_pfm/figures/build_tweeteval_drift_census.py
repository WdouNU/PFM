#!/usr/bin/env python3
"""Build the provenance-locked TweetEval breadth and recovery Figure 2."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle


TASKS = ("emotion", "hate", "irony", "offensive", "sentiment", "stance")
SEEDS = (42, 43, 44)
MIXTURES = ("proportional", "uniform")

INK = "#26343B"
MUTED = "#66757C"
GRID = "#D9E0E3"
FAILURE = "#C84438"
REPAIR = "#08765E"
WHITE = "#FFFFFF"
BLOCKED = "#E7EAEC"
TASK_COLORS = {
    "emotion": "#0072B2",
    "hate": "#D55E00",
    "irony": "#CC79A7",
    "offensive": "#E69F00",
    "sentiment": "#009E73",
    "stance": "#56B4E9",
}
MIXTURE_MARKERS = {"proportional": "o", "uniform": "^"}
PACKAGE_ROOT = Path(__file__).resolve().parents[3]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_path(path: Path) -> str:
    """Return a provenance path without exposing the host filesystem."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(PACKAGE_ROOT).as_posix()
    except ValueError:
        return path.name


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def load_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def as_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized not in {"true", "false"}:
        raise ValueError(f"invalid boolean: {value}")
    return normalized == "true"


def as_float(value: str | float) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"non-finite value: {value}")
    return number


def validate(summary: dict, cells: list[dict[str, str]]) -> None:
    if summary.get("status") != "complete" or summary.get("cell_count") != 36:
        raise RuntimeError("census aggregate is incomplete")
    integrity = summary.get("integrity", {})
    if not integrity or not all(value is True for value in integrity.values()):
        raise RuntimeError("census integrity audit failed")
    prevalence = summary.get("prevalence", {})
    if prevalence.get("planned_grid_complete") is not True:
        raise RuntimeError("planned census grid is incomplete")
    if prevalence.get("selection_policy") != (
        "all_cells_retained_regardless_of_source_drift_or_recovery"
    ):
        raise RuntimeError("outcome-retention policy drifted")

    expected = {
        (task, seed, mixture)
        for task in TASKS
        for seed in SEEDS
        for mixture in MIXTURES
    }
    observed = {
        (row["target"], int(row["seed"]), row["mixture"])
        for row in cells
    }
    if len(cells) != 36 or observed != expected:
        raise RuntimeError("CSV is not the complete 6 x 3 x 2 census")

    for row in cells:
        for key in ("drift_magnitude", "crossfit_gate_metric_drift", "pfm_recovery"):
            as_float(row[key])
        if not as_bool(row["shared_hash_exact"]):
            raise RuntimeError("a PFM cell changed shared parameters")
        if not as_bool(row["peer_output_hash_exact"]):
            raise RuntimeError("a PFM cell changed peer outputs")

    competent = [row for row in cells if as_bool(row["source_competent"])]
    harmful = [row for row in competent if as_bool(row["confirmed_persistent_harm"])]
    if len(competent) != 30 or len(harmful) != 28:
        raise RuntimeError("locked 30-source/28-harm census counts changed")
    if any(as_float(row["pfm_recovery"]) <= 0 for row in harmful):
        raise RuntimeError("a confirmed harmful cell lacks positive PFM recovery")

    association = summary["drift_recovery_association"]["primary_crossfit_all_cells"]
    if association.get("bootstrap_unit") != "target_cluster":
        raise RuntimeError("drift-recovery uncertainty is not target-clustered")


def lookup(cells: list[dict[str, str]]) -> dict[tuple[str, int, str], dict[str, str]]:
    return {
        (row["target"], int(row["seed"]), row["mixture"]): row
        for row in cells
    }


def loess_curve(x: np.ndarray, y: np.ndarray, fraction: float = 0.55) -> tuple[np.ndarray, np.ndarray]:
    """Small dependency-free local-linear smoother used only as a visual guide."""
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    grid = np.linspace(float(x.min()), float(x.max()), 180)
    neighbors = max(4, int(math.ceil(fraction * len(x))))
    predictions = []
    for center in grid:
        distances = np.abs(x - center)
        bandwidth = float(np.partition(distances, neighbors - 1)[neighbors - 1])
        bandwidth = max(bandwidth, 1e-9)
        scaled = np.clip(distances / bandwidth, 0.0, 1.0)
        weights = (1.0 - scaled**3) ** 3
        design = np.column_stack((np.ones_like(x), x - center))
        weighted_design = design * np.sqrt(weights)[:, None]
        weighted_y = y * np.sqrt(weights)
        coefficients, *_ = np.linalg.lstsq(weighted_design, weighted_y, rcond=None)
        predictions.append(float(coefficients[0]))
    return grid, np.asarray(predictions)


def draw_heatmap(
    ax,
    summary: dict,
    cells: list[dict[str, str]],
    panel_label: str = "a",
) -> None:
    by_key = lookup(cells)
    columns = [(seed, mixture) for seed in SEEDS for mixture in MIXTURES]
    values = np.asarray(
        [
            [100.0 * as_float(by_key[(task, seed, mixture)]["drift_magnitude"])
             for seed, mixture in columns]
            for task in TASKS
        ]
    )
    upper = math.ceil(float(values.max()) / 10.0) * 10.0
    cmap = LinearSegmentedColormap.from_list(
        "harmful_drift", [WHITE, "#F6D4CF", FAILURE]
    )
    image = ax.imshow(
        values,
        cmap=cmap,
        norm=PowerNorm(gamma=0.55, vmin=0.0, vmax=upper),
        aspect="auto",
        interpolation="none",
    )

    for row_index, task in enumerate(TASKS):
        for column_index, (seed, mixture) in enumerate(columns):
            row = by_key[(task, seed, mixture)]
            competent = as_bool(row["source_competent"])
            harmful = as_bool(row["confirmed_persistent_harm"])
            recovery_positive = as_float(row["pfm_recovery"]) > 0
            if not competent:
                ax.add_patch(
                    Rectangle(
                        (column_index - 0.5, row_index - 0.5),
                        1.0,
                        1.0,
                        facecolor=BLOCKED,
                        edgecolor=MUTED,
                        linewidth=0.55,
                        hatch="////",
                        zorder=3,
                    )
                )
                ax.text(
                    column_index,
                    row_index,
                    "x",
                    ha="center",
                    va="center",
                    fontsize=7.0,
                    fontweight=700,
                    color=MUTED,
                    zorder=5,
                )
                continue

            normalized = image.norm(values[row_index, column_index])
            text_color = WHITE if normalized > 0.60 else INK
            ax.text(
                column_index,
                row_index,
                f"{values[row_index, column_index]:.1f}",
                ha="center",
                va="center",
                fontsize=6.0,
                fontweight=600,
                color=text_color,
                zorder=5,
            )
            if harmful:
                ax.add_patch(
                    Rectangle(
                        (column_index - 0.47, row_index - 0.47),
                        0.94,
                        0.94,
                        fill=False,
                        edgecolor=INK,
                        linewidth=0.85,
                        zorder=6,
                    )
                )
            if harmful and recovery_positive:
                ax.scatter(
                    column_index + 0.31,
                    row_index - 0.29,
                    s=12,
                    marker="o",
                    facecolor=REPAIR,
                    edgecolor=WHITE,
                    linewidth=0.35,
                    zorder=7,
                )

    ax.set_xticks(range(6), ["P", "U", "P", "U", "P", "U"], fontsize=6.8)
    ax.set_yticks(range(6), [task.title() for task in TASKS], fontsize=7.2)
    ax.tick_params(length=0, pad=2)
    ax.set_xlim(-0.5, 5.5)
    ax.set_ylim(5.5, -0.5)
    for boundary in (1.5, 3.5):
        ax.axvline(boundary, color=WHITE, linewidth=2.0, zorder=8)
    for index, seed in enumerate(SEEDS):
        ax.text(
            0.5 + 2 * index,
            1.025,
            f"seed {seed}",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=6.8,
            color=MUTED,
        )
    ax.set_xlabel("other-task sampling (P: proportional, U: uniform)", fontsize=6.7, color=MUTED, labelpad=3)
    panel_prefix = f"{panel_label}   " if panel_label else ""
    ax.set_title(
        f"{panel_prefix}Harmful drift recurs across the complete grid",
        loc="left",
        y=1.18,
        fontsize=8.4,
        fontweight=700,
        pad=0,
    )
    for spine in ax.spines.values():
        spine.set_visible(False)

    colorbar = ax.figure.colorbar(
        image,
        ax=ax,
        orientation="vertical",
        fraction=0.042,
        pad=0.025,
        aspect=22,
    )
    colorbar.set_label("score drop (points)", fontsize=6.1, color=MUTED, labelpad=2)
    colorbar.ax.tick_params(labelsize=5.8, colors=MUTED, length=2, pad=1)
    colorbar.outline.set_edgecolor(GRID)

    handles = [
        Patch(facecolor="none", edgecolor=INK, linewidth=0.85, label="persistent harm"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=REPAIR, markeredgecolor=WHITE, markersize=4.5, label="PFM recovery > 0"),
        Patch(
            facecolor=BLOCKED,
            edgecolor=MUTED,
            hatch="////",
            label="initial-training criterion not met",
        ),
    ]
    ax.legend(
        handles=handles,
        frameon=False,
        fontsize=5.8,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.50, -0.22),
        handlelength=1.1,
        handletextpad=0.35,
        columnspacing=0.8,
    )
    prevalence = summary["prevalence"]["source_competent"]
    ax.text(
        0.0,
        1.10,
        f"{prevalence['confirmed_persistent_harm_count']}/{prevalence['denominator']} meeting criterion show harm; PFM recovery > 0 in 28/28",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.5,
        color=MUTED,
    )


def draw_scatter(
    ax,
    summary: dict,
    cells: list[dict[str, str]],
    panel_label: str = "b",
) -> None:
    plot_ink = "#202734"
    plot_muted = "#68717D"
    plot_grid = "#DCE1E6"
    point_color = "#6B7785"
    pfm_color = "#2F66A5"
    x = np.asarray([100.0 * as_float(row["crossfit_gate_metric_drift"]) for row in cells])
    y = np.asarray([100.0 * as_float(row["pfm_recovery"]) for row in cells])
    ax.scatter(
        x,
        y,
        s=30,
        marker="o",
        facecolor=point_color,
        edgecolor=WHITE,
        linewidth=0.7,
        alpha=0.82,
        zorder=3,
    )

    upper = max(float(x.max()), float(y.max())) * 1.07
    lower = min(-3.0, float(y.min()) * 1.15)
    ax.axhline(0.0, color=plot_muted, linewidth=0.75, zorder=0)
    guide_x, guide_y = loess_curve(x, y)
    ax.plot(guide_x, guide_y, color=pfm_color, linewidth=1.8, zorder=2)
    ax.set_xlim(0.0, upper)
    ax.set_ylim(lower, upper)
    ax.set_xlabel("Train-only drift (pt)", fontsize=9.2, color=plot_ink)
    ax.set_ylabel("Validation recovery (pt)", fontsize=9.2, color=plot_ink)
    ax.grid(color=plot_grid, linewidth=0.6, zorder=0)
    ax.tick_params(axis="both", labelsize=9.0, colors=plot_muted, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    association = summary["drift_recovery_association"]["primary_crossfit_all_cells"]
    rho = float(association["spearman"])
    ci_low, ci_high = [float(value) for value in association["ci95"]]
    ax.text(
        0.04,
        0.95,
        rf"Spearman $\rho$ = {rho:.2f}" + "\n" + rf"95% CI [{ci_low:.2f}, {ci_high:.2f}]",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.0,
        color=plot_ink,
    )


def build(
    summary: dict,
    rows: list[dict[str, str]],
    panel_labels: tuple[str, str] = ("a", "b"),
):
    matplotlib.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "text.color": INK,
            "figure.facecolor": WHITE,
            "axes.facecolor": WHITE,
        }
    )
    fig = plt.figure(figsize=(7.25, 2.90))
    grid = fig.add_gridspec(
        1,
        2,
        width_ratios=(1.08, 1.0),
        left=0.075,
        right=0.985,
        top=0.80,
        bottom=0.27,
        wspace=0.27,
    )
    draw_heatmap(fig.add_subplot(grid[0]), summary, rows, panel_labels[0])
    draw_scatter(fig.add_subplot(grid[1]), summary, rows, panel_labels[1])
    return fig


def build_single(summary: dict, rows: list[dict[str, str]], mode: str):
    """Build one inference per figure for the main paper or supplement."""
    matplotlib.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "text.color": INK,
            "figure.facecolor": WHITE,
            "axes.facecolor": WHITE,
        }
    )
    if mode == "heatmap":
        fig = plt.figure(figsize=(4.25, 2.75))
        grid = fig.add_gridspec(
            1, 1, left=0.14, right=0.94, top=0.76, bottom=0.27
        )
        draw_heatmap(fig.add_subplot(grid[0]), summary, rows, "")
        return fig
    if mode == "scatter":
        matplotlib.rcParams.update({"font.family": "DejaVu Sans"})
        fig = plt.figure(figsize=(3.35, 2.03))
        grid = fig.add_gridspec(
            1, 1, left=0.22, right=0.985, top=0.97, bottom=0.25
        )
        draw_scatter(fig.add_subplot(grid[0]), summary, rows, "")
        return fig
    raise ValueError(f"unsupported single-figure mode: {mode}")


def main() -> None:
    root = PACKAGE_ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--summary",
        type=Path,
        default=root / "artifacts/tweeteval/census/summary.json",
    )
    parser.add_argument(
        "--cells",
        type=Path,
        default=root / "artifacts/tweeteval/census/cells.csv",
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=Path(__file__).resolve().parent / "tweeteval_drift_census",
    )
    parser.add_argument(
        "--panel-labels",
        nargs=2,
        default=("a", "b"),
        metavar=("LEFT", "RIGHT"),
        help="Panel labels for embedding this plot in a larger multi-panel figure.",
    )
    parser.add_argument(
        "--mode",
        choices=("combined", "heatmap", "scatter"),
        default="combined",
        help="Render both panels, the census heatmap only, or the association scatter only.",
    )
    args = parser.parse_args()
    summary = load_json(args.summary)
    rows = load_csv(args.cells)
    validate(summary, rows)
    figure = (
        build(summary, rows, tuple(args.panel_labels))
        if args.mode == "combined"
        else build_single(summary, rows, args.mode)
    )
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "svg", "png"):
        figure.savefig(
            args.output_prefix.with_suffix(f".{suffix}"),
            dpi=320 if suffix == "png" else None,
            bbox_inches="tight",
            pad_inches=0.025,
        )
    plt.close(figure)

    association = summary["drift_recovery_association"]["primary_crossfit_all_cells"]
    panels = (
        {
            args.panel_labels[0]: "complete target x seed x other-task-sampling grid; fill is held-out target-score drift",
            args.panel_labels[1]: "cross-fitted train-only drift versus disjoint-validation PFM recovery",
        }
        if args.mode == "combined"
        else {
            "single": (
                "complete target x seed x other-task-sampling grid; fill is held-out target-score drift"
                if args.mode == "heatmap"
                else "cross-fitted train-only drift versus disjoint-validation PFM recovery"
            )
        }
    )
    provenance = {
        "status": "complete",
        "figure": f"TweetEval-6 census rendering: {args.mode}",
        "summary": package_path(args.summary),
        "summary_sha256": sha256(args.summary),
        "cells": package_path(args.cells),
        "cells_sha256": sha256(args.cells),
        "cell_count": 36,
        "source_competent_count": 30,
        "confirmed_harm_count": 28,
        "positive_recovery_confirmed_harm_count": 28,
        "association": association,
        "selection_policy": summary["prevalence"]["selection_policy"],
        "panels": panels,
        "allowed_claim": "conditional breadth in the prespecified TweetEval-6 grid, positive recovery in every confirmed-harm cell, and a cross-fitted train-only drift association with held-out recovery",
        "blocked_claim": "real-world prevalence, universal drift, function restoration in every cell, or a validated online trigger policy",
    }
    args.output_prefix.with_name(args.output_prefix.name + "_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(provenance, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
