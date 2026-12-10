#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
PYTHON_BIN=${PYTHON_BIN:-python3}

export PYTHONPATH="$ROOT"
export PYTHONPYCACHEPREFIX="${TMPDIR:-/tmp}/pfm-review-pycache"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/pfm-review-mpl"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/pfm-review-xdg"
REPRODUCED_ROOT=${PFM_REPRODUCED_ROOT:-"$ROOT/reproduced"}
FIGURE_ROOT="$REPRODUCED_ROOT/main_figures"
RECOVERY_ROOT="$REPRODUCED_ROOT/tweeteval_recovery_fraction"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$FIGURE_ROOT" "$RECOVERY_ROOT"
export PFM_FIGURE_OUTPUT_DIR="$FIGURE_ROOT"

"$PYTHON_BIN" scripts/verify_artifacts.py
"$PYTHON_BIN" scripts/check_submission_coverage.py
"$PYTHON_BIN" -m compileall -q pfm experiments tools tests paper runtime
bash scripts/run_unit_tests.sh
"$PYTHON_BIN" paper/aaai27_pfm/figures/build_paper_figures.py
"$PYTHON_BIN" paper/aaai27_pfm/figures/build_tweeteval_drift_census.py \
  --output-prefix "$FIGURE_ROOT/tweeteval_drift_census"
"$PYTHON_BIN" paper/aaai27_pfm/figures/build_tweeteval_recovery_fraction.py \
  --output-dir "$RECOVERY_ROOT"
"$PYTHON_BIN" paper/aaai27_pfm/build_function_restoration_figure.py
"$PYTHON_BIN" paper/aaai27_pfm/build_qnli_memory_curve_figure.py

echo "CPU verification passed; reproduced outputs are under $REPRODUCED_ROOT"
