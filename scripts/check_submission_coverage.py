#!/usr/bin/env python3
"""Check release coverage, bundled protocols, and private-metadata exclusions."""

from __future__ import annotations

import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "protocols" / "paper_protocols.json"

REQUIRED = (
    "README.md",
    "REPRODUCIBILITY.md",
    "FORMAL_RUNS.md",
    "PAPER_CODE_MAP.md",
    "DATA_PREPARATION.md",
    "ENVIRONMENT.md",
    "HYPERPARAMETERS.md",
    "protocols/paper_protocols.json",
    "experiments/qnli_source_training.py",
    "experiments/qnli_pfm.py",
    "experiments/qnli_frozen_shared.py",
    "experiments/qnli_locality_controls.py",
    "experiments/tweeteval_emotion_pfm.py",
    "experiments/tweeteval_emotion_component_swaps.py",
    "experiments/tweeteval_prediction_fidelity.py",
    "experiments/tweeteval_all_target_drift_census.py",
    "experiments/tweeteval_cumulative_pfm.py",
    "experiments/qnli_olora.py",
    "experiments/qnli_independent_lora.py",
    "experiments/winogrande_pfm.py",
    "experiments/winogrande_derpp.py",
    "experiments/winogrande_full_validation_eval.py",
    "tools/aggregate_winogrande_seed45_confirmation.py",
    "tools/check_winogrande_source_gate.py",
    "pfm/commonsense_split.py",
    "protocols/qnli_replay_comparison/method.json",
    "protocols/qnli_replay_comparison/baseline.json",
    "protocols/winogrande_confirmation/formal_method.json",
    "protocols/winogrande_confirmation/formal_baseline.json",
    "protocols/winogrande_confirmation/seed45_confirmation_method.json",
    "protocols/winogrande_confirmation/seed45_confirmation_baseline.json",
    "pfm/shared_private_lora.py",
    "pfm/qnli_maintenance.py",
    "pfm/component_swap.py",
    "pfm/tweeteval_cumulative.py",
    "artifacts/qnli/pfm_main_three_seed.json",
    "artifacts/qnli/locality_controls/summary.json",
    "artifacts/tweeteval/census/cells.csv",
    "artifacts/tweeteval/cumulative_pfm/summary.json",
    "artifacts/winogrande/three_seed_summary.json",
    "scripts/materialize_protocols.py",
    "scripts/run_cpu_checks.sh",
    "scripts/run_gpu_smoke.sh",
    "scripts/verify_artifacts.py",
)

REQUIRED_PROTOCOLS = {
    "independent_lora/baseline.json",
    "independent_lora/method.json",
    "llama3_1_replication/baseline.json",
    "llama3_1_replication/method.json",
    "qnli_derpp/baseline.json",
    "qnli_derpp/method.json",
    "qnli_equal_budget_timing/method.json",
    "qnli_global_rollback/baseline.json",
    "qnli_global_rollback/data.json",
    "qnli_global_rollback/method.json",
    "qnli_locality_controls/baseline.json",
    "qnli_locality_controls/data.json",
    "qnli_locality_controls/method.json",
    "qnli_memory_ablation/baseline.json",
    "qnli_memory_ablation/data.json",
    "qnli_memory_ablation/method.json",
    "qnli_olora/baseline.json",
    "qnli_olora/method.json",
    "qnli_olora/official_source_manifest.json",
    "qnli_pfm/frozen_shared_baseline.json",
    "qnli_pfm/frozen_shared_method.json",
    "qnli_pfm/main_baseline.json",
    "qnli_pfm/main_method.json",
    "qnli_private_variants/baseline.json",
    "qnli_private_variants/data.json",
    "qnli_private_variants/method.json",
    "qnli_published_mtl_lora/method.json",
    "qnli_replay_comparison/protocol.json",
    "qnli_source_training/baseline.json",
    "qnli_source_training/method.json",
    "tweeteval_controls/emotion_baseline.json",
    "tweeteval_controls/emotion_method.json",
    "tweeteval_cumulative/baseline.json",
    "tweeteval_cumulative/consumed_feature_manifest.csv",
    "tweeteval_cumulative/method.json",
    "tweeteval_drift_census/baseline.json",
    "tweeteval_drift_census/data.json",
    "tweeteval_drift_census/method.json",
    "winogrande_pfm/baseline.json",
    "winogrande_pfm/method.json",
}

TEXT_SUFFIXES = {
    ".csv", ".json", ".md", ".py", ".sh", ".toml", ".txt", ".yaml", ".yml"
}
PROTOCOL_REFERENCE = re.compile(r"protocols/([A-Za-z0-9_./-]+\.(?:json|csv))")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
SECRET_PATTERNS = (
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"ASIA[0-9A-Z]{16}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9_]{20,}"),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY"),
)
FORBIDDEN_NAMES = {".DS_Store", ".env", ".git", ".wandb", "__MACOSX", "__pycache__"}


def main() -> None:
    missing = [relative for relative in REQUIRED if not (ROOT / relative).is_file()]
    if missing:
        raise RuntimeError(f"required reviewer files are missing: {missing}")

    payload = json.loads(BUNDLE.read_text())
    bundled = set(payload.get("files", {}))
    if payload.get("format_version") != 1 or not bundled:
        raise RuntimeError("protocol bundle has an unsupported or empty schema")
    missing_protocols = sorted(REQUIRED_PROTOCOLS - bundled)
    if missing_protocols:
        raise RuntimeError(f"required bundled protocols are missing: {missing_protocols}")

    private_tokens = ("/Users/", "/home/", "wandb.ai/", "git@github.com:", "external_run/")
    failures: list[str] = []
    referenced_protocols: set[str] = set()
    for path in ROOT.rglob("*"):
        relative = path.relative_to(ROOT)
        if any(part in FORBIDDEN_NAMES for part in relative.parts):
            failures.append(f"forbidden archive entry: {relative}")
            continue
        if path.is_symlink():
            try:
                path.resolve().relative_to(ROOT.resolve())
            except ValueError:
                failures.append(f"symlink escapes archive root: {relative}")
            continue
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        if path.resolve() == Path(__file__).resolve():
            continue
        text = path.read_text(errors="replace")
        if path.resolve() != BUNDLE.resolve():
            referenced_protocols.update(PROTOCOL_REFERENCE.findall(text))
        for token in private_tokens:
            if token in text:
                failures.append(f"{relative} contains {token!r}")
        if EMAIL.search(text):
            failures.append(f"{relative} contains an email address")
        for pattern in SECRET_PATTERNS:
            if pattern.search(text):
                failures.append(f"{relative} matches secret pattern {pattern.pattern!r}")

    unresolved = sorted(
        reference
        for reference in referenced_protocols
        if reference not in bundled and not (ROOT / "protocols" / reference).is_file()
    )
    if unresolved:
        failures.append("referenced protocols are absent from the bundle: " + ", ".join(unresolved))
    if failures:
        raise RuntimeError("review-package check failed:\n" + "\n".join(failures))

    print(
        "Review-package coverage passed: "
        f"{len(REQUIRED)} core files, {len(bundled)} bundled protocols, "
        f"and {len(referenced_protocols)} referenced protocols"
    )


if __name__ == "__main__":
    main()
