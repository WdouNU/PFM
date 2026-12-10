#!/usr/bin/env python3
"""Build the QNLI PFM memory-size figure from packaged aggregates."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "pfm-memory-mpl-cache")
)
os.environ.setdefault(
    "XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "pfm-memory-xdg-cache")
)

import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIGURE_DIR = HERE / "figures"
FIGURE_DIR = Path(os.environ.get("PFM_FIGURE_OUTPUT_DIR", FIGURE_DIR)).resolve()
RESULT_DIR = (
    ROOT
    / "artifacts"
    / "qnli"
    / "memory"
)
SUMMARY_PATH = RESULT_DIR / "summary.json"
CSV_PATH = RESULT_DIR / "per_seed.csv"

EXPECTED_SHA256 = {
    SUMMARY_PATH: "43135018b5a27a95bc81efb1f3dd0ce7172299e548f22314d4c2f5f5e5ea6766",
    CSV_PATH: "053b3bd5121b0e0223ae9944e7255196a12f83468cb8b42f05cd25adde8baa2c",
}

MEMORY_SIZES = (16, 64, 256, 1024)
SEEDS = (42, 43, 44)

# Shared paper visual system.
INK = "#202734"
MUTED = "#68717D"
GRID = "#DCE1E6"
PFM = "#2F66A5"
ERROR = "#82A2C8"
WHITE = "#FFFFFF"
MIN_FONT = 9.6


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_inputs() -> None:
    for path, expected in EXPECTED_SHA256.items():
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(f"Artifact hash mismatch for {path}: {actual}")


def load_rows() -> list[dict[str, str]]:
    with CSV_PATH.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows = [
        row
        for row in rows
        if row["study"] == "memory_curve" and row["arm"] == "private_kd"
    ]
    observed = {
        (int(row["anchor_rows"]), int(row["seed"]))
        for row in rows
    }
    expected = {
        (memory_size, seed)
        for memory_size in MEMORY_SIZES
        for seed in SEEDS
    }
    if observed != expected or len(rows) != len(expected):
        raise RuntimeError(f"Unexpected memory-curve cells: {sorted(observed)}")
    return rows


def summarize(rows: list[dict[str, str]], key: str) -> tuple[np.ndarray, np.ndarray]:
    means = []
    standard_deviations = []
    for memory_size in MEMORY_SIZES:
        values = np.asarray(
            [
                float(row[key])
                for row in rows
                if int(row["anchor_rows"]) == memory_size
            ],
            dtype=float,
        )
        means.append(float(values.mean()))
        standard_deviations.append(float(values.std(ddof=1)))
    return np.asarray(means), np.asarray(standard_deviations)


def validate_summary(rows: list[dict[str, str]]) -> None:
    summary = json.loads(SUMMARY_PATH.read_text())
    entries = {
        int(entry["anchor_rows"]): entry
        for entry in summary["memory_curve"]
    }
    if tuple(sorted(entries)) != MEMORY_SIZES:
        raise RuntimeError("Memory sizes changed in aggregate summary")
    expected_values = {
        "validation_accuracy": (0.9138997395833334, 0.9248046875, 0.9306640625, 0.9296875),
        "accuracy_recovery_fraction": (
            0.8310578649420278,
            0.9111875920354083,
            0.9520844922011026,
            0.9466850815755942,
        ),
        "validation_kl": (
            0.05000367819459716,
            0.024624062921291833,
            0.015986784290765405,
            0.011918536438985966,
        ),
        "validation_agreement": (
            0.9300130208333334,
            0.95166015625,
            0.96240234375,
            0.96923828125,
        ),
    }
    for metric, expected in expected_values.items():
        csv_means, _ = summarize(rows, metric)
        aggregate_means = np.asarray(
            [entries[size]["metrics"][metric]["mean"] for size in MEMORY_SIZES],
            dtype=float,
        )
        if not np.allclose(csv_means, aggregate_means, atol=1e-12):
            raise RuntimeError(f"CSV and aggregate disagree for {metric}")
        if not np.allclose(csv_means, expected, atol=1e-12):
            raise RuntimeError(f"Locked values changed for {metric}")


def convert_outlined_svg(svg_path: Path, pdf_path: Path) -> None:
    converter = shutil.which("rsvg-convert")
    if converter is None:
        raise RuntimeError("rsvg-convert is required to build outlined PDF figures")
    subprocess.run(
        [converter, "-f", "pdf1.5", "-o", str(pdf_path), str(svg_path)],
        check=True,
    )


def style_axis(axis) -> None:
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.tick_params(colors=MUTED, labelsize=MIN_FONT, length=0)
    axis.grid(axis="y", color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)


def plot_series(
    axis,
    x: np.ndarray,
    values: np.ndarray,
    errors: np.ndarray,
    *,
    value_format: str,
    label_offset: float,
    label_offsets: tuple[float, ...] | None = None,
) -> None:
    axis.errorbar(
        x,
        values,
        yerr=errors,
        color=PFM,
        ecolor=ERROR,
        linewidth=1.7,
        elinewidth=1.1,
        capsize=2.8,
        capthick=1.1,
        marker="s",
        markersize=5.2,
        markerfacecolor=PFM,
        markeredgecolor=WHITE,
        markeredgewidth=0.7,
        zorder=3,
    )
    if label_offsets is not None and len(label_offsets) != len(values):
        raise ValueError("label_offsets must match the number of plotted values")
    for index, (x_value, value, error) in enumerate(zip(x, values, errors)):
        offset = label_offset if label_offsets is None else label_offsets[index]
        if offset >= 0:
            label_y = value + error + offset
            vertical_alignment = "bottom"
        else:
            label_y = value - error + offset
            vertical_alignment = "top"
        axis.text(
            x_value,
            label_y,
            value_format.format(value),
            ha="center",
            va=vertical_alignment,
            fontsize=MIN_FONT,
            color=INK,
            bbox={"facecolor": WHITE, "edgecolor": "none", "pad": 0.15},
        )


def main() -> None:
    validate_inputs()
    rows = load_rows()
    validate_summary(rows)

    accuracy, accuracy_std = summarize(rows, "validation_accuracy")
    recovery, recovery_std = summarize(rows, "accuracy_recovery_fraction")
    validation_kl, validation_kl_std = summarize(rows, "validation_kl")
    agreement, agreement_std = summarize(rows, "validation_agreement")
    initial_training = np.mean(
        np.asarray(
            [
                float(row["initial_training_accuracy"])
                for row in rows
                if int(row["anchor_rows"]) == MEMORY_SIZES[0]
            ]
        )
    )

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": MIN_FONT,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "svg.fonttype": "path",
        }
    )

    x = np.arange(len(MEMORY_SIZES), dtype=float)
    labels = ("16", "64", "256", "1,024")
    figure, axes = plt.subplots(
        3,
        1,
        figsize=(3.25, 4.25),
        facecolor=WHITE,
        sharex=True,
        gridspec_kw={"hspace": 0.72},
    )
    figure.subplots_adjust(left=0.205, right=0.975, top=0.95, bottom=0.11)

    for axis in axes:
        style_axis(axis)
        axis.set_xlim(-0.25, 3.25)
    axes[-1].set_xticks(x, labels)

    accuracy_points = 100.0 * accuracy
    accuracy_errors = 100.0 * accuracy_std
    axes[0].axhline(
        100.0 * initial_training,
        color=MUTED,
        linewidth=1.0,
        linestyle=(0, (3, 2)),
        zorder=1,
    )
    plot_series(
        axes[0],
        x,
        accuracy_points,
        accuracy_errors,
        value_format="{:.2f}",
        label_offset=0.06,
        label_offsets=(0.10, 0.10, -0.12, -0.12),
    )
    axes[0].text(
        3.18,
        100.0 * initial_training + 0.10,
        f"Initial {100.0 * initial_training:.2f}",
        ha="right",
        va="bottom",
        fontsize=MIN_FONT,
        color=MUTED,
        bbox={"facecolor": WHITE, "edgecolor": "none", "pad": 0.2},
    )
    axes[0].set_ylim(90.4, 94.65)
    axes[0].set_yticks((91, 92, 93, 94))
    axes[0].set_ylabel("Accuracy (%)", fontsize=MIN_FONT)
    axes[0].set_title(
        "(a) Accuracy",
        loc="left",
        fontsize=10.0,
        fontweight=600,
        pad=8,
    )

    plot_series(
        axes[1],
        x,
        validation_kl,
        validation_kl_std,
        value_format="{:.3f}",
        label_offset=0.0012,
    )
    axes[1].set_ylim(0.0, 0.074)
    axes[1].set_yticks((0.00, 0.02, 0.04, 0.06))
    axes[1].set_ylabel("KL divergence", fontsize=MIN_FONT)
    axes[1].set_title(
        "(b) KL to initial",
        loc="left",
        fontsize=10.0,
        fontweight=600,
        pad=8,
    )

    agreement_points = 100.0 * agreement
    agreement_errors = 100.0 * agreement_std
    plot_series(
        axes[2],
        x,
        agreement_points,
        agreement_errors,
        value_format="{:.2f}",
        label_offset=0.12,
    )
    axes[2].set_ylim(90.5, 99.0)
    axes[2].set_yticks((92, 94, 96, 98))
    axes[2].set_ylabel("Agreement (%)", fontsize=MIN_FONT)
    axes[2].set_title(
        "(c) Top-1 agreement",
        loc="left",
        fontsize=10.0,
        fontweight=600,
        pad=8,
    )

    figure.supxlabel(
        "Unique stored examples",
        x=0.59,
        y=0.025,
        fontsize=MIN_FONT,
        color=INK,
    )

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        suffix: FIGURE_DIR / f"qnli_memory_curve.{suffix}"
        for suffix in ("png", "svg", "pdf")
    }
    figure.savefig(outputs["png"], dpi=320, facecolor=WHITE)
    figure.savefig(outputs["svg"], facecolor=WHITE)
    plt.close(figure)
    convert_outlined_svg(outputs["svg"], outputs["pdf"])

    provenance = {
        "source_sha256": {
            str(path.relative_to(ROOT)): expected
            for path, expected in EXPECTED_SHA256.items()
        },
        "memory_sizes": list(MEMORY_SIZES),
        "seeds": list(SEEDS),
        "fixed_total_replay_row_exposure": 2048,
        "validation_rows": 2048,
        "means": {
            "validation_accuracy": accuracy.tolist(),
            "accuracy_recovery_fraction": recovery.tolist(),
            "validation_kl": validation_kl.tolist(),
            "validation_agreement": agreement.tolist(),
        },
        "standard_deviations": {
            "validation_accuracy": accuracy_std.tolist(),
            "accuracy_recovery_fraction": recovery_std.tolist(),
            "validation_kl": validation_kl_std.tolist(),
            "validation_agreement": agreement_std.tolist(),
        },
        "claim_limit": (
            "Post-hoc sensitivity under the controlled QNLI protocol; "
            "the curve does not replace the fixed paper default."
        ),
    }
    (FIGURE_DIR / "qnli_memory_curve_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
