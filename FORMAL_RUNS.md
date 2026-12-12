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
  --task_residual_routing_scope target_only
```

Repeat both stages for seeds 42, 43, and 44. The principal PFM runner accepts
`no_maintenance`, `private_label`, `private_kd`, and `shuffled_private_kd` for the
no-maintenance, label-only, output-distillation, and shuffled-output
conditions. For Tables 1 and 2, only QNLI's residual is enabled in the
later stream: use `no_maintenance` from this runner, not the source run's
endpoint. The source stage enables each task's residual. Compare
`private_kd` with `matched_shared_kd` here for Table 2(a); this updates
a count-matched subset of shared A, not all PEFT weights. The Freeze
control in `qnli_frozen_shared.py` freezes the shared factors and router.

### End-to-end replay (appendix Table 26 only)

Use the source as a reference, not as a loaded acquisition endpoint.
For the 1,024-presentation pair (repeat for each seed):

```bash
P=protocols/qnli_replay_comparison
python experiments/qnli_pfm.py --arm private_kd --model "$MODEL" --seed "$SEED" \
  --source_root "$QNLI_SOURCE_ROOT" --source_run_dir "$QNLI_SOURCE_RUN" \
  --post_initial_training_checkpoint "$QNLI_SOURCE_RUN/post_initial_training_full_trainable.pt" \
  --task_residual_routing_scope all_tasks --routing_correction_contract "$P/protocol.json" \
  --method_contract "$P/method.json" --baseline_contract "$P/baseline.json" \
  --operating_point pfm_i64_s1 --output_dir "$OUTPUT_ROOT/fair/$SEED/pfm_i64_s1"
python experiments/qnli_derpp.py --arm derpp_budget_matched --model "$MODEL" --seed "$SEED" \
  --reference_source_dir "$QNLI_SOURCE_RUN" --method_contract "$P/method.json" \
  --baseline_contract "$P/baseline.json" --operating_point derpp_i256_c05 \
  --output_dir "$OUTPUT_ROOT/fair/$SEED/derpp_i256_c05"
```

Use the other two `ROW_MATCHED_PAIRS` in `pfm/replay_accounting.py` for
512 and 2,048. Change both output paths and both operating points. These
are auxiliary row counts, not matched QNLI exposure: the DER++ reservoir
spans tasks and both stages. The method file maps the archived PMT point
prefix to the public PFM names.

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
  --task_residual_routing_scope target_only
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
  --model "$MODEL" \
  --output_dir "$OUTPUT_ROOT/tweeteval/census/runs/emotion/seed42"
```

Use `runs/<target>/seed<seed>` for each run. Leave `--data_seed` unset:
it follows the model seed. Repeat for all six targets and seeds 42-44, preserving all 36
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
export W="$OUTPUT_ROOT/winogrande/seed${SEED}"
export WINO_SOURCE="$W/source"
P=protocols/winogrande_confirmation
profile=formal
if [ "$SEED" = 45 ]; then profile=seed45_confirmation; fi
contracts=(--method-contract "$P/${profile}_method.json" --baseline-contract "$P/${profile}_baseline.json")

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
  "${contracts[@]}" --output-dir "$WINO_SOURCE"
python tools/check_winogrande_source_gate.py --source-summary "$WINO_SOURCE/source_summary.json"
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
  "${contracts[@]}" --output-dir "$W/$ARM"
```

Run under Bash. The 250-row acquisition probe and two training probes
determine eligibility; a failed gate exits 42. Retain all attempts, including
seed 44 (ineligible in the archived study). Never replace a failing seed 45.
For the confirmation, run the five `SOURCE_ARMS` in `pfm/winogrande_protocol.py`
for eligible seeds 42, 43 and 45. The archived contracts call
`no_maintenance` by its earlier name `noop_kd`. Do not report the arm's
250-row diagnostics as final scores. Re-evaluate saved endpoints on 1,267
validation rows and 250 rows per peer, then run the two baselines:

```bash
common=(--seed "$SEED" --runtime-repo runtime --eval-root "$COMMONSENSE_EVAL_ROOT" --base-model "$MODEL" "${contracts[@]}")
python experiments/winogrande_full_validation_eval.py "${common[@]}" \
  --seed-root "$W" --acquisition-source-summary "$WINO_SOURCE/source_summary.json" --output-dir "$W/full_eval"
stream=(--plan "$WINO_PLAN" --data "$COMMONSENSE_JSON" --eligibility-manifest "$COMMONSENSE_ELIGIBILITY")
parent="$WINO_SOURCE/post_initial_training_adapter.pt"
python experiments/winogrande_derpp.py "${common[@]}" "${stream[@]}" --parent "$parent" \
  --source-summary "$WINO_SOURCE/source_summary.json" --output-dir "$W/derpp_budget_matched"
python experiments/winogrande_independent_lora.py "${common[@]}" "${stream[@]}" \
  --source-parent "$parent" --output-dir "$W/independent_total_matched"
```

The replay control is post-step token KD + CE, not online logit MSE.
Independent trains separately. After all three confirmation groups:

```bash
args=()
for s in 42 43 45; do
  w="$OUTPUT_ROOT/winogrande/seed$s"
  args+=("--seed$s" "$w" "--source$s" "$w/source/source_summary.json")
done
python tools/aggregate_winogrande_seed45_confirmation.py "${args[@]}" \
  --output "$OUTPUT_ROOT/winogrande/confirmation.json"
```

`tools/aggregate_winogrande.py` retains the original 42/43/44 analysis,
not the passing-seed mean. A missing or ineligible seed is not a success.

## Analysis and Unit Tests

```bash
bash scripts/run_cpu_checks.sh
bash scripts/run_unit_tests.sh
```

The first command verifies immutable artifact hashes and rebuilds figures
without downloading a model. The second requires the training dependencies
but does not download model weights.
