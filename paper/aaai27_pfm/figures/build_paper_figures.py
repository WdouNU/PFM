#!/usr/bin/env python3
"""Build the mechanism figures for the AAAI PFM manuscript.

Figure 1 is a data-free statement of the failure and minimal private repair.
Figure 3 provides causal identification through a shared-freeze counterfactual
and exact component transplants. Breadth and method-frontier results are built
from their own formal aggregates.
"""

from __future__ import annotations

import hashlib
import json
import os
from html import escape
from pathlib import Path
from statistics import mean


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUTPUT_DIR = Path(os.environ.get("PFM_FIGURE_OUTPUT_DIR", HERE)).resolve()
FROZEN_SHARED_DIAGNOSTIC_PATH = ROOT / "artifacts/qnli/frozen_shared_diagnostic.json"
TRANSPLANT_ROOT = ROOT / "artifacts/tweeteval/component_swaps"

# One color, one meaning throughout the paper.
INK = "#39434D"
MUTED = "#66737C"
GRID = "#D8DEE2"
SHARED = "#C67C1A"
SHARED_PALE = "#FFF7EB"
PRIVATE = "#0F8B8D"
PRIVATE_PALE = "#EDF8F7"
FAILURE = "#C94F45"
FAILURE_PALE = "#FDF1EF"
REPAIR = "#1C8D6A"
REPAIR_PALE = "#EEF8F3"
WHITE = "#FFFFFF"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_close(label: str, observed: float, expected: float, tol: float = 1e-12) -> None:
    if abs(observed - expected) > tol:
        raise RuntimeError(f"{label} provenance drift: {observed} != {expected}")


def text(x, y, value, size=18, weight=400, anchor="start", fill=INK):
    return (
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{fill}" '
        f'font-size="{size}" font-weight="{weight}">{escape(str(value))}</text>'
    )


def rich_text(x, y, markup, size=18, weight=400, anchor="start", fill=INK):
    return (
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{fill}" '
        f'font-size="{size}" font-weight="{weight}">{markup}</text>'
    )


def multiline(x, y, lines, size=17, weight=400, anchor="middle", fill=INK, gap=21):
    spans = []
    for index, value in enumerate(lines):
        dy = 0 if index == 0 else gap
        spans.append(f'<tspan x="{x}" dy="{dy}">{escape(str(value))}</tspan>')
    return (
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{fill}" '
        f'font-size="{size}" font-weight="{weight}">' + "".join(spans) + "</text>"
    )


def rect(x, y, width, height, fill=WHITE, stroke=GRID, radius=6, stroke_width=1.5, dash=None):
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="{radius}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width}"{dash_attr}/>'
    )


def line(x1, y1, x2, y2, stroke=INK, width=2, dash=None, arrow=False):
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    marker = ' marker-end="url(#arrow)"' if arrow else ""
    return (
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" '
        f'stroke-width="{width}"{dash_attr}{marker}/>'
    )


def circle(cx, cy, radius, fill, stroke=WHITE, width=1.5):
    return (
        f'<circle cx="{cx}" cy="{cy}" r="{radius}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="{width}"/>'
    )


def diamond(cx, cy, radius, fill, stroke=INK, width=1.8):
    points = f"{cx},{cy-radius} {cx+radius},{cy} {cx},{cy+radius} {cx-radius},{cy}"
    return f'<polygon points="{points}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>'


def rotated_text(x, y, value, size=15, fill=MUTED):
    return f'<g transform="rotate(-90 {x} {y})">{text(x, y, value, size=size, anchor="middle", fill=fill)}</g>'


def base_svg(width, height, body, description):
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"
 viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">
<title id="title">{escape(description)}</title>
<desc id="desc">{escape(description)}</desc>
<defs>
  <marker id="arrow" markerWidth="9" markerHeight="9" refX="8" refY="3"
          orient="auto" markerUnits="strokeWidth">
    <path d="M0,0 L0,6 L9,3 z" fill="context-stroke"/>
  </marker>
</defs>
<style>text {{ font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; }}</style>
{body}
</svg>
'''


def _subscript(base: str, sub: str, *, prime: bool = False, size: int = 22) -> str:
    prime_markup = "&#8242;" if prime else ""
    return (
        f'{base}{prime_markup}<tspan baseline-shift="sub" '
        f'font-size="{round(size * 0.68, 1)}">{sub}</tspan>'
    )


def _component_box(x, y, label, symbol, color, *, fill=WHITE, width=132):
    return [
        rect(x, y, width, 62, fill, stroke=color, radius=5, stroke_width=2.2),
        text(x + width / 2, y + 22, label, size=13, weight=600, anchor="middle", fill=MUTED),
        rich_text(x + width / 2, y + 49, symbol, size=22, weight=700, anchor="middle", fill=color),
    ]


def _lock_icon(x, y, color=PRIVATE):
    return [
        f'<path d="M{x+3},{y+9} v-3 a6,6 0 0 1 12,0 v3" fill="none" stroke="{color}" stroke-width="2"/>',
        rect(x, y + 9, 18, 14, WHITE, stroke=color, radius=2, stroke_width=2),
    ]


def _memory_icon(x, y, color=PRIVATE):
    return [
        rect(x + 5, y, 22, 27, WHITE, stroke=color, radius=2, stroke_width=1.4),
        rect(x, y + 5, 22, 27, WHITE, stroke=color, radius=2, stroke_width=1.4),
        line(x + 5, y + 14, x + 17, y + 14, stroke=color, width=1.3),
        line(x + 5, y + 20, x + 17, y + 20, stroke=color, width=1.3),
    ]


def _composition(x, y, shared_index: int, *, private_prime=False, width=58):
    private_symbol = _subscript("P", "t", prime=private_prime, size=19)
    shared_symbol = _subscript("S", str(shared_index), size=19)
    return [
        rect(x, y, width, 42, SHARED_PALE, stroke=SHARED, radius=4, stroke_width=1.7),
        rich_text(x + width / 2, y + 28, shared_symbol, size=19, weight=700, anchor="middle", fill=SHARED),
        text(x + width + 10, y + 28, "+", size=17, weight=600, anchor="middle", fill=MUTED),
        rect(x + width + 20, y, width, 42, PRIVATE_PALE, stroke=PRIVATE, radius=4, stroke_width=1.7),
        rich_text(x + width + 20 + width / 2, y + 28, private_symbol, size=19, weight=700, anchor="middle", fill=PRIVATE),
    ]


def build_framework() -> dict:
    width, height = 1500, 330
    parts = [rect(0, 0, width, height, WHITE, stroke=WHITE, radius=0, stroke_width=0)]
    parts += [
        text(25, 34, "A fixed private path can become functionally stale when its shared path moves", size=22, weight=700),
        line(25, 50, 1475, 50, stroke=GRID, width=1.2),
    ]

    centers = (245, 750, 1255)
    stage_titles = ("ACQUIRE TASK t", "PEERS MOVE THE SHARED PATH", "PRIVATE-ONLY MAINTENANCE")
    for center, title_value in zip(centers, stage_titles):
        parts.append(text(center, 82, title_value, size=13, weight=700, anchor="middle", fill=MUTED))

    # Identical visual grammar across all three model states.
    parts += _component_box(95, 105, "shared", _subscript("S", "0"), SHARED, fill=SHARED_PALE)
    parts += [text(245, 141, "+", size=22, weight=600, anchor="middle", fill=MUTED)]
    parts += _component_box(263, 105, "target private", _subscript("P", "t"), PRIVATE, fill=PRIVATE_PALE)

    parts += _component_box(600, 105, "shared moved", f'{_subscript("S", "0")} &#8594; {_subscript("S", "1")}', SHARED, fill=SHARED_PALE)
    parts += [text(750, 141, "+", size=22, weight=600, anchor="middle", fill=MUTED)]
    parts += _component_box(768, 105, "same private", _subscript("P", "t"), PRIVATE)
    parts += _lock_icon(878, 109)

    parts += _component_box(1105, 105, "shared frozen", _subscript("S", "1"), SHARED)
    parts += [text(1255, 141, "+", size=22, weight=600, anchor="middle", fill=MUTED)]
    parts += _component_box(
        1273,
        105,
        "private retargeted",
        f'{_subscript("P", "t")} &#8594; {_subscript("P", "t", prime=True)}',
        PRIVATE,
        fill=PRIVATE_PALE,
    )

    parts += [
        rich_text(245, 202, f'f<tspan baseline-shift="sub" font-size="14">t</tspan>({_subscript("S", "0", size=20)}, {_subscript("P", "t", size=20)})', size=20, weight=650, anchor="middle"),
        rich_text(750, 202, f'f<tspan baseline-shift="sub" font-size="14">t</tspan>({_subscript("S", "1", size=20)}, {_subscript("P", "t", size=20)})', size=20, weight=650, anchor="middle", fill=FAILURE),
        rich_text(1255, 202, f'f<tspan baseline-shift="sub" font-size="14">t</tspan>({_subscript("S", "1", size=20)}, {_subscript("P", "t", prime=True, size=20)})', size=20, weight=650, anchor="middle", fill=REPAIR),
        text(245, 230, "initial_training function", size=13, anchor="middle", fill=MUTED),
        text(750, 230, "same private tensors, changed function", size=13, weight=700, anchor="middle", fill=FAILURE),
        text(1255, 230, "match initial-training outputs", size=13, weight=700, anchor="middle", fill=REPAIR),
    ]

    # Process arrows carry only the action needed to understand each transition.
    parts += [
        line(414, 136, 584, 136, stroke=SHARED, width=2.4, arrow=True),
        multiline(499, 102, ["peer tasks update", "shared path"], size=13, weight=650, fill=SHARED, gap=17),
        line(919, 136, 1089, 136, stroke=PRIVATE, width=2.4, arrow=True),
        multiline(1004, 102, ["PFM retargets", "private adapter"], size=13, weight=650, fill=PRIVATE, gap=17),
    ]
    parts += _memory_icon(972, 246)
    parts += [
        multiline(1015, 258, ["train-only anchors", "+ initial-training outputs"], size=12, anchor="start", fill=MUTED, gap=16),
        rect(1120, 271, 330, 37, REPAIR_PALE, stroke=REPAIR, radius=18, stroke_width=1.7),
        text(1285, 295, "peer outputs unchanged by the maintenance write", size=13, weight=700, anchor="middle", fill=REPAIR),
        line(25, 260, 900, 260, stroke=GRID, width=1),
        text(25, 289, "parameter isolation", size=13, weight=650, fill=PRIVATE),
        text(151, 289, "does not imply", size=13, fill=MUTED),
        text(249, 289, "functional isolation", size=13, weight=650, fill=FAILURE),
    ]

    description = (
        "A target-private adapter remains fixed while peer tasks move its shared "
        "forward path, changing the composed target function. PFM freezes the "
        "evolved shared path and retargets only the target-private adapter using "
        "train-only anchors and initial-training outputs."
    )
    (OUTPUT_DIR / "pfm_framework.svg").write_text(
        base_svg(width, height, "\n".join(parts), description)
    )
    return {"kind": "data_free_mechanism_schematic", "description": description}


def _load_causal_values() -> tuple[dict, dict[str, dict]]:
    frozen_shared = json.loads(FROZEN_SHARED_DIAGNOSTIC_PATH.read_text())
    causal = {}
    for seed in ("42", "43"):
        seed_payload = frozen_shared["per_seed"][seed]
        if not seed_payload.get("passed"):
            raise RuntimeError(f"QNLI causal gate failed for seed {seed}")
        causal[seed] = {
            "shared_evolves": 100.0 * float(seed_payload["diagnostics"]["ordinary_gain"]),
            "shared_frozen": 100.0 * float(seed_payload["diagnostics"]["frozen_gain"]),
        }
    _assert_close("Figure 2 evolves mean", mean(v["shared_evolves"] for v in causal.values()), 13.8427734375)
    _assert_close("Figure 2 frozen mean", mean(v["shared_frozen"] for v in causal.values()), -0.1953125)

    transplant = {}
    row_hash = None
    metric_pairs = (
        ("initial_training_with_overwrite_shared", "overwrite_noop"),
        ("overwrite_with_initial_training_shared", "initial_training"),
        ("overwrite_with_pfm_private", "pfm_full"),
    )
    for seed in ("42", "43", "44"):
        path = TRANSPLANT_ROOT / f"seed{seed}.json"
        payload = json.loads(path.read_text())
        if payload.get("status") != "complete" or not payload.get("formal"):
            raise RuntimeError(f"invalid formal transplant artifact for seed {seed}")
        diagnostics = payload["diagnostics"]
        if not diagnostics.get("passed") or not all(diagnostics["gates"].values()):
            raise RuntimeError(f"transplant gate failed for seed {seed}")
        if not all(payload["integrity"].values()):
            raise RuntimeError(f"transplant integrity failed for seed {seed}")
        if not all(row["passed"] for row in payload["fresh_metric_parity"].values()):
            raise RuntimeError(f"fresh evaluator parity failed for seed {seed}")
        this_hash = payload["split"]["full_row_ids_sha256"]
        row_hash = this_hash if row_hash is None else row_hash
        if this_hash != row_hash or int(payload["split"]["rows"]) != 374:
            raise RuntimeError("transplant validation row universe drifted")
        for left, right in metric_pairs:
            left_metrics = payload["metrics"][left]
            right_metrics = payload["metrics"][right]
            for metric in ("official_metric", "accuracy", "brier", "ece", "nll"):
                _assert_close(
                    f"seed {seed} {left}/{right} {metric}",
                    float(left_metrics[metric]),
                    float(right_metrics[metric]),
                )
        transplant[seed] = payload
    return causal, transplant


def build_causal_evidence() -> dict:
    causal, transplant = _load_causal_values()
    width, height = 1500, 500
    parts = [rect(0, 0, width, height, WHITE, stroke=WHITE, radius=0, stroke_width=0)]
    parts += [line(555, 22, 555, 480, stroke=GRID, width=1.5)]

    # Panel A: paired counterfactual intervention.
    parts += [
        text(24, 34, "a", size=19, weight=750),
        text(52, 34, "Removing shared movement removes the PFM gain", size=20, weight=700),
    ]
    plot_x0, plot_x1 = 100, 520
    plot_y0, plot_y1 = 82, 408
    y_min, y_max = -2.0, 16.0

    def y_coord(value):
        return plot_y1 - (value - y_min) / (y_max - y_min) * (plot_y1 - plot_y0)

    for tick in (-2, 0, 4, 8, 12, 16):
        y = y_coord(tick)
        parts += [
            line(plot_x0, y, plot_x1, y, stroke=GRID, width=1),
            text(plot_x0 - 12, y + 5, tick, size=12, anchor="end", fill=MUTED),
        ]
    parts += [
        line(plot_x0, plot_y0, plot_x0, plot_y1, stroke=INK, width=1.4),
        line(plot_x0, y_coord(0), plot_x1, y_coord(0), stroke=MUTED, width=1.5),
        rotated_text(28, (plot_y0 + plot_y1) / 2, "PFM gain over no maintenance (QNLI points)", size=13),
    ]
    x_positions = {"shared_evolves": 220, "shared_frozen": 430}
    for seed, marker in (("42", "circle"), ("43", "diamond")):
        left = (x_positions["shared_evolves"], y_coord(causal[seed]["shared_evolves"]))
        right = (x_positions["shared_frozen"], y_coord(causal[seed]["shared_frozen"]))
        parts += [line(left[0], left[1], right[0], right[1], stroke=MUTED, width=1.8)]
        if marker == "circle":
            parts += [circle(*left, 5.5, INK), circle(*right, 5.5, INK)]
        else:
            parts += [diamond(*left, 6.5, WHITE, stroke=SHARED), diamond(*right, 6.5, WHITE, stroke=SHARED)]
    evolves_mean = mean(value["shared_evolves"] for value in causal.values())
    frozen_mean = mean(value["shared_frozen"] for value in causal.values())
    parts += [
        circle(220, y_coord(evolves_mean), 8, REPAIR),
        circle(430, y_coord(frozen_mean), 8, REPAIR),
        text(220, y_coord(evolves_mean) - 18, f"mean +{evolves_mean:.2f}", size=14, weight=750, anchor="middle", fill=REPAIR),
        text(430, y_coord(frozen_mean) + 28, f"mean {frozen_mean:.2f}", size=14, weight=750, anchor="middle", fill=REPAIR),
        text(220, 437, "Shared evolves", size=14, weight=700, anchor="middle"),
        text(220, 459, "harmful drift present", size=12, anchor="middle", fill=MUTED),
        text(430, 437, "Shared frozen", size=14, weight=700, anchor="middle"),
        text(430, 459, "cause removed", size=12, anchor="middle", fill=MUTED),
        circle(345, 63, 4.5, INK),
        text(357, 68, "seed 42", size=11, fill=MUTED),
        diamond(430, 63, 5.5, WHITE, stroke=SHARED),
        text(442, 68, "seed 43", size=11, fill=MUTED),
    ]

    # Panel B: exact checkpoint surgery, organized as an intervention matrix.
    parts += [
        text(582, 34, "b", size=19, weight=750),
        text(610, 34, "Component transplants move failure and repair", size=20, weight=700),
        text(1475, 34, "Emotion validation / three seeds", size=12, anchor="end", fill=MUTED),
        text(760, 78, "START", size=11, weight=700, anchor="middle", fill=MUTED),
        text(1000, 78, "TRANSPLANT", size=11, weight=700, anchor="middle", fill=MUTED),
        text(1210, 78, "RESULT", size=11, weight=700, anchor="middle", fill=MUTED),
        text(1400, 78, "EXACT OUTPUT MATCH", size=11, weight=700, anchor="middle", fill=MUTED),
    ]

    def metric_mean(key):
        return 100.0 * mean(float(transplant[seed]["metrics"][key]["official_metric"]) for seed in transplant)

    initial_training = metric_mean("initial_training")
    no_maintenance = metric_mean("overwrite_noop")
    pfm = metric_mean("pfm_full")
    rows = (
        {
            "label": "MOVE FAILURE",
            "start_shared": 0,
            "start_prime": False,
            "start_score": initial_training,
            "action": "overwrite shared",
            "action_symbol": _subscript("S", "1", size=18),
            "action_color": SHARED,
            "result_shared": 1,
            "result_prime": False,
            "result_score": no_maintenance,
            "result_color": FAILURE,
            "match": "no-maintenance logits",
        },
        {
            "label": "REVERSE FAILURE",
            "start_shared": 1,
            "start_prime": False,
            "start_score": no_maintenance,
            "action": "initial_training shared",
            "action_symbol": _subscript("S", "0", size=18),
            "action_color": SHARED,
            "result_shared": 0,
            "result_prime": False,
            "result_score": initial_training,
            "result_color": REPAIR,
            "match": "initial_training logits",
        },
        {
            "label": "MOVE REPAIR",
            "start_shared": 1,
            "start_prime": False,
            "start_score": no_maintenance,
            "action": "PFM private",
            "action_symbol": _subscript("P", "t", prime=True, size=18),
            "action_color": PRIVATE,
            "result_shared": 1,
            "result_prime": True,
            "result_score": pfm,
            "result_color": REPAIR,
            "match": "full-PFM logits",
        },
    )
    row_centers = (157, 286, 415)
    for index, (row, center) in enumerate(zip(rows, row_centers)):
        if index:
            parts.append(line(590, center - 64, 1475, center - 64, stroke=GRID, width=1))
        parts += [
            text(600, center - 13, row["label"], size=11, weight=750, fill=row["result_color"]),
            text(600, center + 10, f"{index + 1}", size=26, weight=750, fill=GRID),
        ]
        parts += _composition(704, center - 29, row["start_shared"], private_prime=row["start_prime"])
        parts += [
            text(772, center + 33, f"{row['start_score']:.2f}", size=12, weight=700, anchor="middle", fill=MUTED),
            line(839, center - 8, 920, center - 8, stroke=row["action_color"], width=2, arrow=True),
            rect(923, center - 31, 154, 46, WHITE, stroke=row["action_color"], radius=22, stroke_width=1.7),
            text(1000, center - 12, row["action"], size=11, weight=600, anchor="middle", fill=MUTED),
            rich_text(1000, center + 7, row["action_symbol"], size=18, weight=750, anchor="middle", fill=row["action_color"]),
            line(1080, center - 8, 1122, center - 8, stroke=row["action_color"], width=2, arrow=True),
        ]
        parts += _composition(1128, center - 29, row["result_shared"], private_prime=row["result_prime"])
        parts += [
            text(1196, center + 33, f"{row['result_score']:.2f}", size=13, weight=750, anchor="middle", fill=row["result_color"]),
            rect(1305, center - 29, 172, 54, REPAIR_PALE, stroke=REPAIR, radius=5, stroke_width=1.5),
            text(1391, center - 7, "identical logits", size=11, weight=750, anchor="middle", fill=REPAIR),
            text(1391, center + 13, row["match"], size=11, anchor="middle", fill=MUTED),
        ]
    parts += [
        text(1475, 482, "All parity statements hold in 3/3 paired seeds on the same 374 rows.", size=11, anchor="end", fill=MUTED),
    ]

    description = (
        "PFM gains are large when QNLI shared parameters evolve and disappear "
        "when shared parameters are frozen. On TweetEval Emotion, exact "
        "component transplants move the no-maintenance failure, reverse it, or "
        "transfer the PFM repair in all three seeds."
    )
    (OUTPUT_DIR / "shared_drift_evidence.svg").write_text(
        base_svg(width, height, "\n".join(parts), description)
    )
    return {
        "causal": causal,
        "emotion_means": {
            "initial_training": initial_training,
            "no_maintenance": no_maintenance,
            "pfm": pfm,
        },
        "transplant_rows": 374,
        "transplant_seeds": [42, 43, 44],
        "description": description,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    framework = build_framework()
    causal = build_causal_evidence()
    sources = [FROZEN_SHARED_DIAGNOSTIC_PATH] + [
        TRANSPLANT_ROOT / f"seed{seed}.json" for seed in (42, 43, 44)
    ]
    provenance = {
        "status": "complete",
        "figure_1": framework,
        "figure_2": causal,
        "source_files": [
            {"path": str(path.relative_to(ROOT)), "sha256": _sha256(path)}
            for path in sources
        ],
        "style_contract": {
            "shared": SHARED,
            "private": PRIVATE,
            "failure": FAILURE,
            "repair": REPAIR,
            "background": WHITE,
        },
        "blocked_figure_3_claim": (
            "Do not render breadth/frontier results until both complete "
            "census and fairness aggregates pass their strict builders."
        ),
    }
    (OUTPUT_DIR / "paper_figures_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )
    print("built pfm_framework.svg and shared_drift_evidence.svg")


if __name__ == "__main__":
    main()
