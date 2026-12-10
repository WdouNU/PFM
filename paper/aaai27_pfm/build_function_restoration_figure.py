#!/usr/bin/env python3
"""Build the prediction-recovery figure from packaged artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "pfm-matplotlib-cache")
)
os.environ.setdefault(
    "XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "pfm-xdg-cache")
)

import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIGURE_DIR = HERE / "figures"
FIGURE_DIR = Path(os.environ.get("PFM_FIGURE_OUTPUT_DIR", FIGURE_DIR)).resolve()

F0_PATH = (
    ROOT
    / "artifacts"
    / "tweeteval"
    / "prediction_fidelity"
    / "initial_output_summary.json"
)
FUNCTION_FIDELITY_PATH = (
    ROOT
    / "artifacts"
    / "tweeteval"
    / "prediction_fidelity"
    / "summary.json"
)
QNLI_PATH = (
    ROOT
    / "artifacts"
    / "qnli"
    / "pfm_main_three_seed.json"
)
QNLI_ACQUISITION_PATHS = {
    seed: (
        ROOT
        / "artifacts"
        / "qnli"
        / "initial_training"
        / f"seed{seed}.json"
    )
    for seed in (42, 43, 44)
}
EMOTION_ROOT = (
    ROOT
    / "artifacts"
    / "tweeteval"
    / "emotion"
)
EMOTION_MANIFEST_PATH = EMOTION_ROOT / "official_test_results.json"
EMOTION_PREDICTION_ROOT = EMOTION_ROOT / "predictions"

EXPECTED_SHA256 = {
    F0_PATH: "037da957da33169ff8eb04c7f475b686609380176f801fb24bb5acee35c7f09d",
    FUNCTION_FIDELITY_PATH: "a49127b49f49b44bd5690003a81c1059231719e26d5c1a44a31a9ebfa76f10de",
    QNLI_PATH: "625155cf12c65ae5e16b152ef82d0f3aaf4b0c957c98d5f280e32c4ce6c0411a",
    EMOTION_MANIFEST_PATH: (
        "becf7ba1bdecf37bac340019d20e79cdf1e75af5df7585efccbdc903e46ad56c"
    ),
    QNLI_ACQUISITION_PATHS[42]: (
        "7b52e53445a0bf3241c2825cd9cbabf1829596445e98f668fb61ac017e088728"
    ),
    QNLI_ACQUISITION_PATHS[43]: (
        "f140d2d2b58e27316f5e3d284fb9a53f082cc0d823bf88b3f126341c8b7e529c"
    ),
    QNLI_ACQUISITION_PATHS[44]: (
        "98969e92b45d2fb4d0c3d88e772187a2319a7b8f637976c972b6d29f40f0e013"
    ),
}

SEEDS = (42, 43, 44)
UNIVERSES = (
    ("anchor", "Stored memory"),
    ("train_cal", "Unseen train*"),
    ("validation", "Validation*"),
)

MIN_FONT = 9.25


def convert_outlined_svg(svg_path: Path, pdf_path: Path) -> None:
    converter = shutil.which("rsvg-convert")
    if converter is None:
        raise RuntimeError("rsvg-convert is required to build outlined PDF figures")
    subprocess.run(
        [converter, "-f", "pdf1.5", "-o", str(pdf_path), str(svg_path)],
        check=True,
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_locked_json(path: Path) -> dict:
    actual = sha256(path)
    expected = EXPECTED_SHA256[path]
    if actual != expected:
        raise RuntimeError(f"Artifact hash mismatch for {path}: {actual} != {expected}")
    return json.loads(path.read_text())


def load_prediction(path: Path, expected_hash: str) -> dict[str, np.ndarray]:
    actual = sha256(path)
    if actual != expected_hash:
        raise RuntimeError(f"Prediction hash mismatch for {path}: {actual}")
    with np.load(path, allow_pickle=False) as payload:
        required = {"logits", "labels", "row_ids"}
        if set(payload.files) != required:
            raise RuntimeError(f"Prediction schema drift for {path}: {payload.files}")
        return {key: payload[key].copy() for key in required}


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    scaled -= scaled.max(axis=-1, keepdims=True)
    exponentiated = np.exp(scaled)
    return exponentiated / np.clip(
        exponentiated.sum(axis=-1, keepdims=True), 1e-15, None
    )


def row_kl(
    reference_logits: np.ndarray,
    candidate_logits: np.ndarray,
    temperature: float = 2.0,
) -> np.ndarray:
    reference = softmax(reference_logits, temperature)
    candidate = softmax(candidate_logits, temperature)
    return np.sum(
        reference
        * (
            np.log(np.clip(reference, 1e-15, None))
            - np.log(np.clip(candidate, 1e-15, None))
        ),
        axis=-1,
    )


def summarize(values: list[float]) -> dict[str, float | list[float]]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "per_seed": array.tolist(),
        "mean": float(array.mean()),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def load_utility_data(qnli: dict, emotion_manifest: dict) -> dict:
    tasks = {}

    qnli_initial_training = []
    qnli_no = []
    qnli_pfm = []
    for seed in SEEDS:
        initial_training = load_locked_json(QNLI_ACQUISITION_PATHS[seed])
        if initial_training.get("status") != "completed":
            raise RuntimeError(f"QNLI initial_training is incomplete for seed {seed}")
        qnli_initial_training.append(
            float(initial_training["post_initial_training"]["active_accuracy"])
        )
        points = qnli["per_seed"][str(seed)]["points"]
        qnli_no.append(float(points["no_maintenance"]["qnli"]))
        qnli_pfm.append(float(points["private_kd"]["qnli"]))
    tasks["QNLI"] = {
        "metric": "accuracy",
        "initial_training": summarize(qnli_initial_training),
        "no_maintenance": summarize(qnli_no),
        "pfm": summarize(qnli_pfm),
    }

    emotion_values = {
        "initial_training": [],
        "no_maintenance": [],
        "pfm": [],
    }
    arm_names = {
        "initial_training": "post_initial_training",
        "no_maintenance": "no_maintenance",
        "pfm": "private_kd",
    }
    for seed in SEEDS:
        for key, arm in arm_names.items():
            entry = emotion_manifest["entries"][f"seed{seed}_{arm}"]
            emotion_values[key].append(
                float(entry["official_test_metrics"]["official_metric"])
            )
    tasks["Emotion"] = {
        "metric": "macro-F1",
        **{
            key: summarize(values)
            for key, values in emotion_values.items()
        },
    }

    expected_means = {
        ("QNLI", "initial_training"): 0.9373372395833334,
        ("QNLI", "no_maintenance"): 0.79736328125,
        ("QNLI", "pfm"): 0.9251302083333334,
        ("Emotion", "initial_training"): 0.8221848302661198,
        ("Emotion", "no_maintenance"): 0.6781329817420062,
        ("Emotion", "pfm"): 0.8215791826561008,
    }
    for (task, stage), expected in expected_means.items():
        observed = float(tasks[task][stage]["mean"])
        if abs(observed - expected) > 1e-12:
            raise RuntimeError(
                f"Utility mean drift for {task}/{stage}: {observed} != {expected}"
            )
    return tasks


def load_emotion_row_data(
    f0: dict,
    emotion_manifest: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    all_no_kl = []
    all_pfm_kl = []
    all_restored = []
    per_seed = {}
    source_hashes = {}
    canonical_rows = None

    for seed in SEEDS:
        payloads = {}
        file_suffixes = {
            "post_initial_training": "initial",
            "no_maintenance": "no_maintenance",
            "private_kd": "private_kd",
        }
        for arm, suffix in file_suffixes.items():
            path = EMOTION_PREDICTION_ROOT / f"seed{seed}_{suffix}.npz"
            entry = emotion_manifest["entries"][f"seed{seed}_{arm}"]
            payloads[arm] = load_prediction(path, entry["prediction_sha256"])
            source_hashes[str(path.relative_to(ROOT))] = entry["prediction_sha256"]

        initial_training = payloads["post_initial_training"]
        no_maintenance = payloads["no_maintenance"]
        pfm = payloads["private_kd"]
        for candidate in (no_maintenance, pfm):
            if not (
                np.array_equal(initial_training["labels"], candidate["labels"])
                and np.array_equal(initial_training["row_ids"], candidate["row_ids"])
            ):
                raise RuntimeError(f"Emotion row mismatch for seed {seed}")
        if canonical_rows is None:
            canonical_rows = initial_training["row_ids"]
        elif not np.array_equal(canonical_rows, initial_training["row_ids"]):
            raise RuntimeError(f"Emotion cross-seed row mismatch for seed {seed}")

        initial_training_logits = initial_training["logits"]
        no_logits = no_maintenance["logits"]
        pfm_logits = pfm["logits"]
        no_kl = row_kl(initial_training_logits, no_logits)
        pfm_kl = row_kl(initial_training_logits, pfm_logits)
        initial_training_prediction = initial_training_logits.argmax(axis=-1)
        no_prediction = no_logits.argmax(axis=-1)
        pfm_prediction = pfm_logits.argmax(axis=-1)
        affected = no_prediction != initial_training_prediction
        affected_no_kl = no_kl[affected]
        affected_pfm_kl = pfm_kl[affected]
        restored = pfm_prediction[affected] == initial_training_prediction[affected]

        expected = f0["tasks"]["emotion"]["per_seed"][str(seed)]
        if abs(float(no_kl.mean()) - expected["no_maintenance"]["initial_training_to_arm_kl_t2"]) > 1e-12:
            raise RuntimeError(f"Emotion no-maintenance KL drift for seed {seed}")
        if abs(float(pfm_kl.mean()) - expected["private_kd"]["initial_training_to_arm_kl_t2"]) > 1e-12:
            raise RuntimeError(f"Emotion PFM KL drift for seed {seed}")

        closer = affected_pfm_kl < affected_no_kl
        per_seed[str(seed)] = {
            "all_rows": int(len(no_kl)),
            "affected_rows": int(affected.sum()),
            "fraction_kl_closer": float(closer.mean()),
            "fraction_class_restored": float(restored.mean()),
            "affected_no_maintenance_kl_mean": float(affected_no_kl.mean()),
            "affected_pfm_kl_mean": float(affected_pfm_kl.mean()),
        }
        all_no_kl.append(affected_no_kl)
        all_pfm_kl.append(affected_pfm_kl)
        all_restored.append(restored)

    no_kl = np.concatenate(all_no_kl)
    pfm_kl = np.concatenate(all_pfm_kl)
    restored = np.concatenate(all_restored)
    summary = {
        "sample_seed_observations": int(len(SEEDS) * len(canonical_rows)),
        "affected_observations": int(len(no_kl)),
        "affected_definition": (
            "no-maintenance predicted class differs from initial_training predicted class"
        ),
        "fraction_kl_closer": float((pfm_kl < no_kl).mean()),
        "fraction_class_restored": float(restored.mean()),
        "per_seed": per_seed,
        "source_hashes": source_hashes,
    }
    if summary["sample_seed_observations"] != 4263:
        raise RuntimeError("Emotion sample-seed observation count drifted")
    if summary["affected_observations"] != 1020:
        raise RuntimeError("Emotion affected observation count drifted")
    if abs(summary["fraction_kl_closer"] - 0.942156862745098) > 1e-12:
        raise RuntimeError("Emotion affected-row KL recovery drifted")
    if abs(summary["fraction_class_restored"] - 0.6970588235294117) > 1e-12:
        raise RuntimeError("Emotion class-restoration rate drifted")
    return no_kl, pfm_kl, restored, summary


def load_generalization_data(aggregate: dict) -> list[dict]:
    emotion = aggregate["emotion_confirmatory"]["per_seed"]
    rows = []
    for key, label in UNIVERSES:
        no_kl = [
            float(
                emotion[str(seed)]["arms"]["no_maintenance"][key][
                    "initial_training_to_arm_kl_t2"
                ]
            )
            for seed in SEEDS
        ]
        pfm_kl = [
            float(
                emotion[str(seed)]["arms"]["private_kd"][key][
                    "initial_training_to_arm_kl_t2"
                ]
            )
            for seed in SEEDS
        ]
        no_agreement = [
            float(
                emotion[str(seed)]["arms"]["no_maintenance"][key][
                    "prediction_agreement"
                ]
            )
            for seed in SEEDS
        ]
        pfm_agreement = [
            float(
                emotion[str(seed)]["arms"]["private_kd"][key][
                    "prediction_agreement"
                ]
            )
            for seed in SEEDS
        ]
        rows.append(
            {
                "key": key,
                "label": label,
                "no_maintenance_kl": summarize(no_kl),
                "pfm_kl": summarize(pfm_kl),
                "no_maintenance_agreement": summarize(no_agreement),
                "pfm_agreement": summarize(pfm_agreement),
            }
        )
    return rows


def add_range_marker(
    ax,
    x: float,
    y: float,
    low: float,
    high: float,
    *,
    color: str,
    marker: str,
    size: float,
    zorder: int = 5,
) -> None:
    ax.errorbar(
        x,
        y,
        yerr=[[y - low], [high - y]],
        fmt=marker,
        markersize=size,
        markerfacecolor=color,
        markeredgecolor="white",
        markeredgewidth=0.7,
        ecolor=color,
        elinewidth=1.0,
        capsize=2.0,
        capthick=1.0,
        zorder=zorder,
    )


def add_horizontal_range_marker(
    ax,
    x: float,
    y: float,
    low: float,
    high: float,
    *,
    color: str,
    marker: str,
    size: float,
) -> None:
    ax.errorbar(
        x,
        y,
        xerr=[[x - low], [high - x]],
        fmt=marker,
        markersize=size,
        markerfacecolor=color,
        markeredgecolor="white",
        markeredgewidth=0.65,
        ecolor=color,
        elinewidth=0.9,
        capsize=1.8,
        capthick=0.9,
        zorder=5,
    )


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    function_fidelity_aggregate = load_locked_json(FUNCTION_FIDELITY_PATH)
    qnli = load_locked_json(QNLI_PATH)
    emotion_manifest = load_locked_json(EMOTION_MANIFEST_PATH)

    utility = load_utility_data(qnli, emotion_manifest)
    generalization = load_generalization_data(function_fidelity_aggregate)

    audit = {
        "schema": "function_restoration_main_figure/v3",
        "sources": {
            str(path.relative_to(ROOT)): expected
            for path, expected in EXPECTED_SHA256.items()
        },
        "panel_a_utility": utility,
        "panel_b_beyond_memory": generalization,
        "claim_boundary": (
            "Held-out initial behavior is substantially restored; "
            "the figure does not establish exact restoration on all target inputs."
        ),
    }
    (FIGURE_DIR / "function_restoration_main_data.json").write_text(
        json.dumps(audit, indent=2) + "\n"
    )

    ink = "#202734"
    muted = "#68717D"
    grid = "#DCE1E6"
    initial_training_color = "#5B6673"
    no_color = "#B64F3F"
    pfm_color = "#2F66A5"
    never_seen = "#F5F6F7"
    white = "#FFFFFF"

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": MIN_FONT,
            "axes.titlesize": 10.0,
            "axes.labelsize": MIN_FONT,
            "xtick.labelsize": MIN_FONT,
            "ytick.labelsize": MIN_FONT,
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.edgecolor": ink,
            "xtick.color": muted,
            "ytick.color": ink,
            "svg.fonttype": "path",
        }
    )

    # Seven inches maps to the AAAI full text width without LaTeX downscaling.
    # The compact canvas reduces vertical footprint without shrinking labels.
    fig = plt.figure(figsize=(7.0, 2.50), facecolor=white)
    outer = fig.add_gridspec(
        1,
        2,
        width_ratios=(0.82, 1.28),
        wspace=0.26,
        left=0.075,
        right=0.985,
        top=0.69,
        bottom=0.12,
    )
    ax_a = fig.add_subplot(outer[0, 0])
    b_grid = outer[0, 1].subgridspec(
        1,
        3,
        width_ratios=(0.86, 1.0, 1.0),
        wspace=0.12,
    )
    ax_b_labels = fig.add_subplot(b_grid[0, 0])
    ax_b_kl = fig.add_subplot(b_grid[0, 1])
    ax_b_agreement = fig.add_subplot(b_grid[0, 2])
    panel_b_left = ax_b_labels.get_position().x0
    fig.text(
        0.075,
        0.96,
        "(a) Target performance",
        ha="left",
        va="top",
        fontsize=10.0,
        fontweight="bold",
        color=ink,
    )
    fig.text(
        panel_b_left,
        0.96,
        "(b) Beyond stored examples",
        ha="left",
        va="top",
        fontsize=10.0,
        fontweight="bold",
        color=ink,
    )

    # Panel (a): dataset-native task metrics across the three states.
    stage_keys = ("initial_training", "no_maintenance", "pfm")
    x_stage = np.arange(3)
    task_line_colors = {"QNLI": "#496F95", "Emotion": "#8C7058"}
    for task in ("QNLI", "Emotion"):
        means = [100.0 * float(utility[task][key]["mean"]) for key in stage_keys]
        lows = [100.0 * float(utility[task][key]["min"]) for key in stage_keys]
        highs = [100.0 * float(utility[task][key]["max"]) for key in stage_keys]
        ax_a.plot(
            x_stage,
            means,
            color=task_line_colors[task],
            linewidth=1.25,
            zorder=2,
        )
        marker_spec = (
            (initial_training_color, "D", 5.0),
            (no_color, "o", 5.2),
            (pfm_color, "s", 5.2),
        )
        for x, value, low, high, (color, marker, size) in zip(
            x_stage, means, lows, highs, marker_spec
        ):
            add_range_marker(
                ax_a,
                x,
                value,
                low,
                high,
                color=color,
                marker=marker,
                size=size,
            )
    ax_a.set_xlim(-0.18, 2.15)
    ax_a.set_ylim(60, 100)
    ax_a.set_xticks(x_stage, ("Initial", "No\nmaintenance", "PFM-KD"))
    ax_a.set_yticks((60, 70, 80, 90, 100))
    ax_a.set_ylabel("Score (%)")
    ax_a.grid(axis="y", color=grid, linewidth=0.65, zorder=0)
    ax_a.tick_params(axis="both", length=0)
    for spine in ax_a.spines.values():
        spine.set_visible(False)
    task_handles = [
        plt.Line2D(
            [0],
            [0],
            color=task_line_colors["QNLI"],
            linewidth=1.4,
            label="QNLI acc.",
        ),
        plt.Line2D(
            [0],
            [0],
            color=task_line_colors["Emotion"],
            linewidth=1.4,
            label="Emotion F1",
        ),
    ]
    panel_a_center = 0.5 * (
        ax_a.get_position().x0 + ax_a.get_position().x1
    )
    task_legend = fig.legend(
        handles=task_handles,
        loc="center",
        bbox_to_anchor=(panel_a_center, 0.825),
        ncol=2,
        frameon=False,
        fontsize=MIN_FONT,
        handlelength=1.25,
        columnspacing=1.05,
        borderaxespad=0.0,
    )

    # Panel (b): direct fidelity measures on stored and unseen Emotion examples.
    y_rows = np.asarray((2, 1, 0), dtype=float)
    row_labels = ("Stored", "Unseen train", "Validation")

    ax_b_labels.set_xlim(0, 1)
    ax_b_labels.set_ylim(-0.55, 2.55)
    ax_b_labels.axhspan(-0.45, 1.45, color=never_seen, zorder=0)
    row_label_artists = []
    for y, label in zip(y_rows, row_labels):
        row_label_artists.append(
            ax_b_labels.text(
                0.98,
                y,
                label,
                ha="right",
                va="center",
                fontsize=MIN_FONT,
                color=ink,
            )
        )
    ax_b_labels.axis("off")

    def draw_fidelity_axis(
        ax,
        no_key: str,
        pfm_key: str,
        *,
        xlim: tuple[float, float],
        xticks: tuple[float, ...],
        xticklabels: tuple[str, ...],
        title: str,
    ) -> None:
        ax.axhspan(-0.45, 1.45, color=never_seen, zorder=0)
        for y, row in zip(y_rows, generalization):
            no_stats = row[no_key]
            pfm_stats = row[pfm_key]
            no_mean = float(no_stats["mean"])
            pfm_mean = float(pfm_stats["mean"])
            ax.plot(
                (no_mean, pfm_mean),
                (y, y),
                color="#ACB4BD",
                linewidth=1.35,
                zorder=2,
            )
            add_horizontal_range_marker(
                ax,
                no_mean,
                y,
                float(no_stats["min"]),
                float(no_stats["max"]),
                color=no_color,
                marker="o",
                size=5.4,
            )
            add_horizontal_range_marker(
                ax,
                pfm_mean,
                y,
                float(pfm_stats["min"]),
                float(pfm_stats["max"]),
                color=pfm_color,
                marker="s",
                size=5.4,
            )
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.55, 2.55)
        ax.set_xticks(xticks, xticklabels)
        ax.set_yticks(y_rows)
        ax.set_yticklabels(())
        ax.set_title(title, loc="left", fontsize=MIN_FONT, fontweight="bold", pad=1)
        ax.grid(axis="x", color=grid, linewidth=0.55, zorder=0)
        ax.tick_params(axis="both", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)

    draw_fidelity_axis(
        ax_b_kl,
        "no_maintenance_kl",
        "pfm_kl",
        xlim=(0, 1.38),
        xticks=(0, 0.6, 1.2),
        xticklabels=("0", ".6", "1.2"),
        title="KL ↓",
    )
    draw_fidelity_axis(
        ax_b_agreement,
        "no_maintenance_agreement",
        "pfm_agreement",
        xlim=(0.68, 1.03),
        xticks=(0.7, 0.85, 1.0),
        xticklabels=("70", "85", "100%"),
        title="Agreement ↑",
    )
    legend_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color=no_color,
            markerfacecolor=no_color,
            markeredgecolor=white,
            linewidth=1.1,
            markersize=5.4,
            label="No maintenance",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="s",
            color=pfm_color,
            markerfacecolor=pfm_color,
            markeredgecolor=white,
            linewidth=1.1,
            markersize=5.4,
            label="PFM-KD",
        ),
    ]
    panel_b_center = 0.5 * (
        ax_b_labels.get_position().x0 + ax_b_agreement.get_position().x1
    )
    maintenance_legend = fig.legend(
        handles=legend_handles,
        loc="center",
        bbox_to_anchor=(panel_b_center, 0.825),
        ncol=2,
        frameon=False,
        fontsize=MIN_FONT,
        handlelength=1.5,
        columnspacing=1.2,
        borderaxespad=0.0,
    )

    # Fail closed if Panel (b)'s labels ever intrude into Panel (a).
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    panel_a_right_px = ax_a.get_position().x1 * fig.bbox.width
    panel_b_left_px = ax_b_labels.get_position().x0 * fig.bbox.width
    if panel_a_right_px >= panel_b_left_px:
        raise RuntimeError(
            "Panel boundary collision: "
            f"Panel (a) ends at {panel_a_right_px:.2f}px and "
            f"Panel (b) begins at {panel_b_left_px:.2f}px."
        )
    for artist in row_label_artists:
        bbox = artist.get_window_extent(renderer)
        if bbox.x0 < panel_b_left_px - 0.5:
            raise RuntimeError(
                f"Panel (b) row label {artist.get_text()!r} crosses its "
                f"left boundary by {panel_b_left_px - bbox.x0:.2f}px."
            )
    panel_a_bbox = ax_a.get_window_extent(renderer)
    task_legend_bbox = task_legend.get_window_extent(renderer)
    if task_legend_bbox.y0 <= panel_a_bbox.y1:
        raise RuntimeError("Panel (a) task legend overlaps the plotting area.")
    if (
        task_legend_bbox.x0 < 0.055 * fig.bbox.width
        or task_legend_bbox.x1 >= panel_b_left_px
    ):
        raise RuntimeError("Panel (a) task legend leaves the panel boundary.")
    panel_b_plot_top_px = ax_b_agreement.get_position().y1 * fig.bbox.height
    maintenance_legend_bbox = maintenance_legend.get_window_extent(renderer)
    if maintenance_legend_bbox.y0 <= panel_b_plot_top_px:
        raise RuntimeError("Panel (b) maintenance legend overlaps the plotting area.")
    if (
        maintenance_legend_bbox.x0 < panel_b_left_px
        or maintenance_legend_bbox.x1 > 0.995 * fig.bbox.width
    ):
        raise RuntimeError("Panel (b) maintenance legend leaves the panel boundary.")

    svg_path = FIGURE_DIR / "function_restoration_main.svg"
    pdf_path = FIGURE_DIR / "function_restoration_main.pdf"
    png_path = FIGURE_DIR / "function_restoration_main.png"
    fig.savefig(svg_path, facecolor=white)
    fig.savefig(png_path, dpi=320, facecolor=white)
    plt.close(fig)
    convert_outlined_svg(svg_path, pdf_path)


if __name__ == "__main__":
    main()
