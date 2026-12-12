#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
PYTHON_BIN=${PYTHON_BIN:-python3}
export PYTHONPATH="$ROOT"
export PYTHONPYCACHEPREFIX="${TMPDIR:-/tmp}/pfm-review-test-pycache"

"$PYTHON_BIN" scripts/materialize_protocols.py

"$PYTHON_BIN" -m pytest -q \
  tests/test_release_paths.py \
  tests/test_drift_census.py \
  tests/test_qnli_frozen_shared.py \
  tests/test_component_swap.py \
  tests/test_prediction_fidelity.py \
  tests/test_qnli_parameter_set.py \
  tests/test_olora_continual.py \
  tests/test_qnli_equal_budget_timing.py \
  tests/test_tweeteval_cumulative_pfm.py \
  tests/test_winogrande_protocol.py \
  tests/test_bert_component_controls.py
