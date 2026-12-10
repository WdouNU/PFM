# Formal Run Entry Points

Run all commands from the archive root with a Python 3.10 training
environment. Paths are supplied by the caller; the archive does not assume
the authors' filesystem layout.

Restore the exact per-study protocol paths once after extraction:

```bash
python scripts/materialize_protocols.py
```

## Required Inputs

```bash
export PYTHONPATH="$PWD"
export MODEL=meta-llama/Llama-2-7b-hf
export OUTPUT_ROOT=/path/to/new/output/root

export TWEETEVAL_ROOT=/path/to/tweeteval/datasets
export TWEETEVAL_MANIFEST=/path/to/tweeteval/data_manifest.json

export COMMONSENSE_JSON=/path/to/commonsense_170k_taskid.json
export COMMONSENSE_ELIGIBILITY=/path/to/commonsense/eligibility.json
export COMMONSENSE_PLAN_ROOT=/path/to/commonsense/plans
export COMMONSENSE_EVAL_ROOT=/path/to/commonsense/evaluation
```

Create the TweetEval manifest and commonsense stream plans by following
`DATA_PREPARATION.md`. Every formal output must use a new directory.

## One-GPU Implementation Smoke

Before a formal batch, check the complete QNLI source-to-maintenance path:

```bash
bash scripts/run_gpu_smoke.sh "$OUTPUT_ROOT/gpu-smoke"
```

The smoke run uses shortened schedules. It validates checkpoint lineage,
optimizer membership, gradient ownership, forbidden-parameter invariance, and
non-target logit invariance; it does not reproduce formal scores.

## QNLI Source and PFM

The source stage trains QNLI and saves the exact seed-specific starting
checkpoint used by the maintenance stage:

```bash
export SEED=42
export QNLI_SOURCE_ROOT="$OUTPUT_ROOT/qnli/source"
export QNLI_SOURCE_RUN="$QNLI_SOURCE_ROOT/seed${SEED}_residual"

python experiments/qnli_source_training.py \
  --topology residual \
  --seed "$SEED" \
  --model "$MODEL" \
  --output_dir "$QNLI_SOURCE_RUN"
```

Run one maintenance condition from that checkpoint:

```bash
export ARM=private_kd
python experiments/qnli_pfm.py \
  --arm "$ARM" \
  --source_root "$QNLI_SOURCE_ROOT" \
  --source_run_dir "$QNLI_SOURCE_RUN" \
  --post_initial_training_checkpoint \
    "$QNLI_SOURCE_RUN/post_initial_training_full_trainable.pt" \
  --output_dir "$OUTPUT_ROOT/qnli/pfm/seed${SEED}_${ARM}" \
  --seed "$SEED" \
  --model "$MODEL" \
  --task_residual_routing_scope all_tasks \
  --routing_correction_contract \
    protocols/qnli_replay_comparison/protocol.json
```

Repeat both stages for seeds 42, 43, and 44. The principal PFM runner accepts
`no_maintenance`, `private_label`, `private_kd`, and `shuffled_private_kd` for the
no-maintenance, label-only, output-distillation, and shuffled-output
conditions. `HYPERPARAMETERS.md` records the formal defaults.

### Same-Checkpoint Parameter-Set Comparisons

The following runner reloads the same acquired checkpoint and target-excluded
stream while changing the maintenance objective or updated parameter set:

```bash
export ARM=private_kd
export RUN_GROUP=parameter-set
python experiments/qnli_locality_controls.py \
  --arm "$ARM" \
  --study qnli_locality_controls \
  --source_root "$QNLI_SOURCE_ROOT" \
  --source_run_dir "$QNLI_SOURCE_RUN" \
  --post_initial_training_checkpoint \
    "$QNLI_SOURCE_RUN/post_initial_training_full_trainable.pt" \
  --output_dir \
    "$OUTPUT_ROOT/qnli/${RUN_GROUP}/formal_seed${SEED}_${ARM}" \
  --seed "$SEED" \
  --model "$MODEL" \
  --task_residual_routing_scope all_tasks \
  --routing_correction_contract \
    protocols/qnli_replay_comparison/protocol.json
```

The table comparisons use the paired conditions `private_kd`/`all_peft_kd`,
`private_kd_ce`/`all_peft_kd_ce`, `private_der`/`all_peft_der`, and
`private_derpp_objective`/`same_parent_derpp_full`. The last pair is displayed
in the paper as private-A/B DER++ versus all-PEFT DER++; the longer strings are
machine identifiers retained by the runner. Run each condition for all three
seeds. Keep `private_kd_ce`, `private_derpp_objective`, and
`same_parent_derpp_full` under `qnli/locality-core`; place the remaining
parameter-set comparisons under `qnli/parameter-set`. This avoids mixing
independently validated batches.
The aggregators keep the objective-specific comparisons separate:

```bash
python tools/aggregate_qnli_locality_controls.py \
  --batch_root "$OUTPUT_ROOT/qnli/locality-core" \
  --existing_controls artifacts/qnli/pfm_main_three_seed.json \
  --output_dir "$OUTPUT_ROOT/qnli/locality-core-aggregate"

python tools/aggregate_qnli_pfm_kd_parameter_set.py \
  --batch_root "$OUTPUT_ROOT/qnli/parameter-set" \
  --existing_controls artifacts/qnli/pfm_main_three_seed.json \
  --output_dir "$OUTPUT_ROOT/qnli/pfm-kd-parameter-set-aggregate"

python tools/aggregate_qnli_pfm_kd_label_parameter_set.py \
  --batch_root "$OUTPUT_ROOT/qnli/parameter-set" \
  --reference_root "$OUTPUT_ROOT/qnli/locality-core" \
  --existing_controls artifacts/qnli/pfm_main_three_seed.json \
  --output_dir "$OUTPUT_ROOT/qnli/pfm-kd-label-parameter-set-aggregate"

python tools/aggregate_qnli_der_parameter_set.py \
  --batch_root "$OUTPUT_ROOT/qnli/parameter-set" \
  --existing_controls artifacts/qnli/pfm_main_three_seed.json \
  --output_dir "$OUTPUT_ROOT/qnli/der-parameter-set-aggregate"
```

### Additional QNLI Controls

These commands expose complete options for the published MTL-LoRA topology,
global rollback, fixed-budget timing, memory, loss/timing, and rank-allocation
studies:

```bash
python experiments/qnli_published_mtl_lora.py --help
python experiments/qnli_global_rollback.py --help
python experiments/qnli_equal_budget_timing.py --help
python experiments/qnli_memory_ablation.py --help
python experiments/qnli_private_variants.py --help
python tools/aggregate_qnli_rank_allocations.py --help
```

Their JSON protocol files define the seed-matched starting checkpoints,
updated parameters, and allowed interpretations. Matching aggregators are
under `tools/`.

## TweetEval Census

Each invocation runs both prespecified later-task sampling rules for one
target and seed:

```bash
python experiments/tweeteval_all_target_drift_census.py \
  --dataset_root "$TWEETEVAL_ROOT" \
  --audit_manifest "$TWEETEVAL_MANIFEST" \
  --target_task emotion \
  --seed 42 \
  --output_dir "$OUTPUT_ROOT/tweeteval/census/emotion_seed42"
```

Repeat for the six targets and seeds 42, 43, and 44, preserving all 36
combinations. Aggregate the complete population with:

```bash
python tools/aggregate_tweeteval_all_target_drift_census.py \
  --batch_root "$OUTPUT_ROOT/tweeteval/census" \
  --output "$OUTPUT_ROOT/tweeteval/census-summary.json" \
  --cells_csv "$OUTPUT_ROOT/tweeteval/census-cells.csv"
```

Function-fidelity, component-swap, and full-data CE controls consume
the same dataset root and manifest:

```bash
python experiments/tweeteval_emotion_pfm.py --help
python experiments/tweeteval_emotion_component_swaps.py --help
python experiments/tweeteval_prediction_fidelity.py --help
python experiments/emotion_full_data_private_ce.py --help
```

## Cumulative TweetEval Sequence

The cumulative runner internally executes paired no-maintenance and
cumulative-PFM branches in the fixed order recorded in
`protocols/tweeteval_cumulative/method.json`:

```bash
for SEED in 42 43 44; do
  python experiments/tweeteval_cumulative_pfm.py \
    --dataset_root "$TWEETEVAL_ROOT" \
    --audit_manifest "$TWEETEVAL_MANIFEST" \
    --output_dir "$OUTPUT_ROOT/tweeteval/cumulative/seed${SEED}" \
    --seed "$SEED" \
    --model "$MODEL"
done

python tools/aggregate_tweeteval_cumulative_pfm.py \
  --batch "$OUTPUT_ROOT/tweeteval/cumulative"
```

Interpret the aggregate only if the runtime audit reports exact shared
trajectory parity and maintenance locality for every seed.

## Isolation Baselines

O-LoRA is trained from the pretrained initialization and is not a branch from
the post-QNLI maintenance checkpoint:

```bash
python experiments/qnli_olora.py \
  --arm total_param_matched \
  --seed "$SEED" \
  --reference_source_dir "$QNLI_SOURCE_RUN" \
  --model "$MODEL" \
  --output_dir "$OUTPUT_ROOT/qnli/olora/seed${SEED}"
```

The other separately trained isolation entry points are:

```bash
python experiments/qnli_independent_lora.py --help
python experiments/winogrande_independent_lora.py --help
```

Their protocol files and aggregators preserve the distinction between independently
trained systems and same-checkpoint maintenance interventions.

## WinoGrande

For each seed, first acquire the target adapter:

```bash
export SEED=42
export WINO_PLAN="$COMMONSENSE_PLAN_ROOT/winogrande_seed${SEED}.json"
export WINO_SOURCE="$OUTPUT_ROOT/winogrande/seed${SEED}/source"

python experiments/winogrande_pfm.py \
  --stage source \
  --target winogrande \
  --seed "$SEED" \
  --plan "$WINO_PLAN" \
  --data "$COMMONSENSE_JSON" \
  --eval-root "$COMMONSENSE_EVAL_ROOT" \
  --runtime-repo runtime \
  --eligibility-manifest "$COMMONSENSE_ELIGIBILITY" \
  --base-model "$MODEL" \
  --output-dir "$WINO_SOURCE"
```

Then reload that exact starting checkpoint for one maintenance condition:

```bash
export ARM=private_kd
python experiments/winogrande_pfm.py \
  --stage arm \
  --arm "$ARM" \
  --target winogrande \
  --seed "$SEED" \
  --plan "$WINO_PLAN" \
  --data "$COMMONSENSE_JSON" \
  --eval-root "$COMMONSENSE_EVAL_ROOT" \
  --runtime-repo runtime \
  --eligibility-manifest "$COMMONSENSE_ELIGIBILITY" \
  --base-model "$MODEL" \
  --parent "$WINO_SOURCE/post_initial_training_adapter.pt" \
  --source-summary "$WINO_SOURCE/source_summary.json" \
  --output-dir "$OUTPUT_ROOT/winogrande/seed${SEED}/${ARM}"
```

Repeat the declared conditions and attempted seeds. The qualification rule and
replacement seed are encoded in the protocol files. DER++ and Independent LoRA use
`experiments/winogrande_derpp.py` and
`experiments/winogrande_independent_lora.py`, respectively. The complete
seed directory layout expected by the formal table aggregator is implemented
and checked in `tools/aggregate_winogrande.py`; inspect its `--help`
before aggregation rather than combining the separately trained systems as
same-checkpoint arms.

## Analysis and Unit Tests

```bash
bash scripts/run_cpu_checks.sh
bash scripts/run_unit_tests.sh
```

The first command verifies immutable artifact hashes and rebuilds figures
without downloading a model. The second requires the training dependencies
but does not download model weights.
