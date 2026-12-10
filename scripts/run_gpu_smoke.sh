#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"

if [[ $# -ne 1 ]]; then
  echo "Usage: bash scripts/run_gpu_smoke.sh /path/to/new/output/root" >&2
  exit 2
fi

OUTPUT_ROOT=$1
MODEL=${MODEL:-meta-llama/Llama-2-7b-hf}
SEED=${SEED:-42}
PYTHON_BIN=${PYTHON_BIN:-python}
ATTN_IMPLEMENTATION=${ATTN_IMPLEMENTATION:-flash_attention_2}
SOURCE_ROOT="$OUTPUT_ROOT/qnli_source"
SOURCE_RUN="$SOURCE_ROOT/seed${SEED}_residual"
PFM_RUN="$OUTPUT_ROOT/qnli_pfm/seed${SEED}_private_kd"

if [[ -e "$SOURCE_RUN" || -e "$PFM_RUN" ]]; then
  echo "Smoke output already exists; choose a new output root: $OUTPUT_ROOT" >&2
  exit 2
fi

export PYTHONPATH="$ROOT"

# The archive stores exact study protocols in one reviewer-facing bundle.
"$PYTHON_BIN" scripts/materialize_protocols.py

"$PYTHON_BIN" experiments/qnli_source_training.py \
  --topology residual \
  --seed "$SEED" \
  --model "$MODEL" \
  --attn_implementation "$ATTN_IMPLEMENTATION" \
  --output_dir "$SOURCE_RUN" \
  --smoke

"$PYTHON_BIN" experiments/qnli_pfm.py \
  --arm private_kd \
  --source_root "$SOURCE_ROOT" \
  --source_run_dir "$SOURCE_RUN" \
  --post_initial_training_checkpoint \
    "$SOURCE_RUN/post_initial_training_full_trainable.pt" \
  --output_dir "$PFM_RUN" \
  --seed "$SEED" \
  --model "$MODEL" \
  --attn_implementation "$ATTN_IMPLEMENTATION" \
  --task_residual_routing_scope all_tasks \
  --routing_correction_contract \
    protocols/qnli_replay_comparison/protocol.json \
  --smoke

"$PYTHON_BIN" scripts/check_gpu_smoke.py "$PFM_RUN/summary.json"

echo "Smoke artifacts: $OUTPUT_ROOT"
