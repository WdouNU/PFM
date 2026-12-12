#!/usr/bin/env python3
"""Reanalyze TweetEval recovery after normalizing by each cell's score drop."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


TASKS = ("emotion", "hate", "irony", "offensive", "sentiment", "stance")
# Public CSV omits private source identifiers; all scientific columns are unchanged.
EXPECTED_CELLS_SHA256 = "068e4ac4afd236d5d04f1c3c9dcb9f4ad16d682c510d292a9c02dd1375a88f94"

# Match the quantitative figure system used by Figures 3 and 4.
INK = "#202734"
MUTED = "#68717D"
GRID = "#DCE1E6"
REPAIR = "#2F66A5"
WHITE = "#FFFFFF"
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


def scalar_spearman(x: pd.Series, y: pd.Series) -> float:
    return float(spearmanr(x.to_numpy(), y.to_numpy()).statistic)


def target_cluster_bootstrap(
    frame: pd.DataFrame,
    x_column: str,
    y_column: str,
    *,
    draws: int,
    seed: int,
) -> dict:
    """Bootstrap complete target clusters; return descriptive uncertainty."""
    rng = np.random.default_rng(seed)
    targets = np.asarray(TASKS)
    groups = {
        target: (
            frame.loc[frame["target"] == target, x_column].to_numpy(),
            frame.loc[frame["target"] == target, y_column].to_numpy(),
        )
        for target in targets
    }
    estimates = []
    for _ in range(draws):
        sampled = rng.choice(targets, size=len(targets), replace=True)
        draw_x = np.concatenate([groups[target][0] for target in sampled])
        draw_y = np.concatenate([groups[target][1] for target in sampled])
        estimate = spearmanr(draw_x, draw_y).statistic
        if np.isfinite(estimate):
            estimates.append(float(estimate))
    return {
        "estimate": scalar_spearman(frame[x_column], frame[y_column]),
        "bootstrap_unit": "target",
        "draws_requested": draws,
        "draws_valid": len(estimates),
        "ci95": [
            float(np.quantile(estimates, 0.025)),
            float(np.quantile(estimates, 0.975)),
        ],
    }


def mean_target_cluster_bootstrap(
    frame: pd.DataFrame, *, draws: int, seed: int
) -> dict:
    rng = np.random.default_rng(seed)
    targets = np.asarray(TASKS)
    groups = {
        target: frame.loc[
            frame["target"] == target, "recovery_fraction"
        ].to_numpy()
        for target in targets
    }
    estimates = []
    for _ in range(draws):
        sampled = rng.choice(targets, size=len(targets), replace=True)
        draw = np.concatenate([groups[target] for target in sampled])
        estimates.append(float(draw.mean()))
    return {
        "estimate": float(frame["recovery_fraction"].mean()),
        "bootstrap_unit": "target",
        "draws": draws,
        "ci95": [
            float(np.quantile(estimates, 0.025)),
            float(np.quantile(estimates, 0.975)),
        ],
    }


def validate(frame: pd.DataFrame, source_path: Path) -> None:
    if sha256(source_path) != EXPECTED_CELLS_SHA256:
        raise RuntimeError("TweetEval census source hash changed")
    expected = {
        (task, seed, mixture)
        for task in TASKS
        for seed in (42, 43, 44)
        for mixture in ("proportional", "uniform")
    }
    observed = set(
        zip(frame["target"], frame["seed"], frame["mixture"], strict=True)
    )
    if len(frame) != 36 or observed != expected:
        raise RuntimeError("analysis source is not the packaged 6 x 3 x 2 grid")
    if int(frame["source_competent"].sum()) != 30:
        raise RuntimeError("source-competent denominator changed")
    harmful = frame[
        frame["source_competent"] & frame["confirmed_persistent_harm"]
    ]
    if len(harmful) != 28:
        raise RuntimeError("confirmed-harm denominator changed")
    recomputed = harmful["pfm_recovery"] / harmful["drift_magnitude"]
    if not np.allclose(
        recomputed.to_numpy(),
        harmful["recovery_fraction"].to_numpy(),
        atol=1e-12,
        rtol=0,
    ):
        raise RuntimeError("stored recovery fraction does not match its definition")
    if not (harmful["drift_magnitude"] > 0).all():
        raise RuntimeError("confirmed-harm analysis contains a nonpositive score drop")


def summarize(frame: pd.DataFrame, draws: int) -> tuple[dict, pd.DataFrame]:
    competent = frame[frame["source_competent"]].copy()
    harmful = competent[competent["confirmed_persistent_harm"]].copy()

    harmful["recovery_percent"] = 100.0 * harmful["recovery_fraction"]
    harmful["drift_points"] = 100.0 * harmful["drift_magnitude"]
    harmful["recovery_points"] = 100.0 * harmful["pfm_recovery"]

    per_target = (
        harmful.groupby("target", sort=False)["recovery_fraction"]
        .agg(["count", "mean", "median", "min", "max"])
        .reindex(TASKS)
        .reset_index()
    )
    per_mixture = (
        harmful.groupby("mixture")["recovery_fraction"]
        .agg(["count", "mean", "median", "min", "max"])
        .reset_index()
    )

    within_target_x = harmful.groupby("target")[
        "crossfit_gate_metric_drift"
    ].rank(pct=True, method="average")
    within_target_absolute_y = harmful.groupby("target")["pfm_recovery"].rank(
        pct=True, method="average"
    )
    within_target_fraction_y = harmful.groupby("target")[
        "recovery_fraction"
    ].rank(pct=True, method="average")

    summary = {
        "status": "complete",
        "analysis": "TweetEval recovery-fraction audit",
        "source": {
            "cells": package_path(frame.attrs["source_path"]),
            "cells_sha256": sha256(frame.attrs["source_path"]),
            "population": "locked complete 6-target x 3-seed x 2-mixture grid",
        },
        "denominators": {
            "all_cells": int(len(frame)),
            "source_competent_cells": int(len(competent)),
            "confirmed_harm_cells": int(len(harmful)),
        },
        "definition": (
            "recovery_fraction = "
            "(PFM endpoint - no-maintenance endpoint) / "
            "(post-initial_training endpoint - no-maintenance endpoint)"
        ),
        "confirmed_harm_recovery": {
            "mean": float(harmful["recovery_fraction"].mean()),
            "median": float(harmful["recovery_fraction"].median()),
            "standard_deviation": float(harmful["recovery_fraction"].std(ddof=1)),
            "minimum": float(harmful["recovery_fraction"].min()),
            "maximum": float(harmful["recovery_fraction"].max()),
            "positive": int((harmful["recovery_fraction"] > 0).sum()),
            "at_least_50_percent": int(
                (harmful["recovery_fraction"] >= 0.5).sum()
            ),
            "at_least_80_percent": int(
                (harmful["recovery_fraction"] >= 0.8).sum()
            ),
            "at_least_100_percent": int(
                (harmful["recovery_fraction"] >= 1.0).sum()
            ),
            "mean_target_cluster_bootstrap": mean_target_cluster_bootstrap(
                harmful, draws=draws, seed=20260726
            ),
        },
        "associations": {
            "original_crossfit_drift_vs_absolute_recovery_harmful": (
                target_cluster_bootstrap(
                    harmful,
                    "crossfit_gate_metric_drift",
                    "pfm_recovery",
                    draws=draws,
                    seed=20260727,
                )
            ),
            "crossfit_drift_vs_recovery_fraction_harmful": (
                target_cluster_bootstrap(
                    harmful,
                    "crossfit_gate_metric_drift",
                    "recovery_fraction",
                    draws=draws,
                    seed=20260728,
                )
            ),
            "heldout_drift_vs_recovery_fraction_harmful": (
                target_cluster_bootstrap(
                    harmful,
                    "drift_magnitude",
                    "recovery_fraction",
                    draws=draws,
                    seed=20260729,
                )
            ),
            "within_target_rank_crossfit_drift_vs_absolute_recovery": {
                "estimate": float(
                    spearmanr(within_target_x, within_target_absolute_y).statistic
                )
            },
            "within_target_rank_crossfit_drift_vs_recovery_fraction": {
                "estimate": float(
                    spearmanr(within_target_x, within_target_fraction_y).statistic
                )
            },
        },
        "per_target": per_target.to_dict(orient="records"),
        "per_mixture": per_mixture.to_dict(orient="records"),
        "interpretation": {
            "supported": (
                "PFM yields positive score recovery in every confirmed-harm cell "
                "and restores a median 81.3% of the measured held-out drop."
            ),
            "not_supported": (
                "The absolute drift-recovery correlation should not be interpreted "
                "as evidence that PFM becomes more effective as drift grows."
            ),
            "diagnostic": (
                "After normalization, recovery fraction has only a weak descriptive "
                "association with drift magnitude; there is no observed monotonic "
                "decline in repair fraction as drift increases."
            ),
        },
    }
    return summary, harmful


def draw_figure(harmful: pd.DataFrame, output_prefix: Path) -> None:
    matplotlib.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "figure.facecolor": WHITE,
            "axes.facecolor": WHITE,
        }
    )

    # Keep text at 9 pt while using a compact column-width canvas.
    fig, ax = plt.subplots(figsize=(3.35, 2.48))
    y_positions = np.arange(len(TASKS))[::-1]

    for y_position, task in zip(y_positions, TASKS, strict=True):
        rows = harmful[harmful["target"] == task].sort_values(
            ["seed", "mixture"]
        )
        values = 100.0 * rows["recovery_fraction"].to_numpy()
        # Alternate vertical lanes for neighboring x values; keep scores exact.
        lanes = np.array([-0.28, 0.0, 0.28, -0.28, 0.0, 0.28])
        if len(values) == 2:
            lanes = np.array([-0.15, 0.15])
        elif len(values) == 4:
            lanes = np.array([-0.29, 0.19, -0.05, 0.34])
        local_offsets = np.empty_like(values)
        local_offsets[np.argsort(values, kind="stable")] = lanes[:len(values)]
        ax.scatter(
            values,
            y_position + local_offsets,
            s=13.5,
            marker="o",
            facecolor=REPAIR,
            edgecolor=WHITE,
            linewidth=0.55,
            zorder=4,
        )
        median = float(np.median(values))
        ax.plot(
            [median, median],
            [y_position - 0.36, y_position + 0.36],
            color=INK,
            linewidth=1.35,
            solid_capstyle="round",
            zorder=3,
        )

    overall_median = 100.0 * float(harmful["recovery_fraction"].median())
    ax.axvline(50.0, color="#828C98", linewidth=0.9, linestyle=(0, (3, 2)), zorder=1)
    ax.axvline(100.0, color=MUTED, linewidth=0.9, linestyle=(0, (3, 2)), zorder=1)
    ax.axvline(overall_median, color=REPAIR, linewidth=1.05, zorder=2)
    ax.text(
        0.02,
        0.99,
        f"Median {overall_median:.1f}%",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.0,
        color=REPAIR,
        bbox={"facecolor": WHITE, "edgecolor": "none", "pad": 1.0},
    )

    counts = harmful.groupby("target").size().reindex(TASKS)
    task_labels = [
        f"{task.title()} ({int(counts.loc[task])}/6)" for task in TASKS
    ]
    ax.set_yticks(y_positions, task_labels)
    ax.set_xlim(0.0, 170.0)
    ax.set_ylim(-0.42, 5.68)
    ax.set_xticks([0, 50, 100, 150], ["0", "50", "100", "150"])
    ax.set_xlabel("Score drop recovered (%)", labelpad=4)
    ax.grid(axis="y", color=GRID, linewidth=0.55, zorder=0)
    ax.tick_params(axis="both", length=0, labelsize=9.0, pad=2)
    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.subplots_adjust(left=0.34, right=0.985, top=0.90, bottom=0.26)
    for suffix in ("pdf", "png", "svg"):
        path = output_prefix.with_suffix(f".{suffix}")
        fig.savefig(
            path,
            dpi=300 if suffix == "png" else None,
            facecolor=WHITE,
            bbox_inches="tight",
            pad_inches=0.02,
        )
    plt.close(fig)


def main() -> None:
    root = PACKAGE_ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cells",
        type=Path,
        default=(
            root
            / "artifacts"
            / "tweeteval"
            / "census"
            / "cells.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            root / "reproduced_figures" / "tweeteval_recovery_fraction"
        ),
    )
    parser.add_argument("--bootstrap-draws", type=int, default=20_000)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.cells)
    frame.attrs["source_path"] = args.cells
    validate(frame, args.cells)
    summary, harmful = summarize(frame, args.bootstrap_draws)

    harmful.to_csv(args.output_dir / "confirmed_harm_cells.csv", index=False)
    pd.DataFrame(summary["per_target"]).to_csv(
        args.output_dir / "per_target_summary.csv", index=False
    )
    pd.DataFrame(summary["per_mixture"]).to_csv(
        args.output_dir / "per_mixture_summary.csv", index=False
    )
    draw_figure(
        harmful,
        args.output_dir / "tweeteval_recovery_fraction_candidate",
    )

    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    provenance = {
        "status": "complete",
        "figure": package_path(
            args.output_dir
            / "tweeteval_recovery_fraction_candidate.pdf"
        ),
        "source_cells": package_path(args.cells),
        "source_cells_sha256": sha256(args.cells),
        "summary": package_path(summary_path),
        "summary_sha256": sha256(summary_path),
        "population": "28 source-competent cells with confirmed persistent harm",
        "selection_rule": (
            "locked source_competent and confirmed_persistent_harm fields; "
            "no cell selected by PFM outcome"
        ),
        "allowed_claim": summary["interpretation"]["supported"],
        "blocked_claim": summary["interpretation"]["not_supported"],
    }
    (args.output_dir / "figure_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
