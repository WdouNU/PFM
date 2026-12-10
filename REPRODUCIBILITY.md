# Reproducibility Guide

## 1. Analysis-Only Reproduction

From the archive root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-analysis.txt
export PYTHONPATH="$PWD"
bash scripts/run_cpu_checks.sh
```

The output files are written under `reproduced/`; packaged artifacts and paper
figures are never overwritten. The builders verify the hashes and expected
schemas of their input artifacts before computing any reported statistic.

The main entry points are:

```bash
python paper/aaai27_pfm/figures/build_paper_figures.py
python paper/aaai27_pfm/figures/build_tweeteval_recovery_fraction.py
python paper/aaai27_pfm/build_function_restoration_figure.py
python paper/aaai27_pfm/build_qnli_memory_curve_figure.py
```

## 2. Training Environment

The accelerator type and pinned software versions are recorded in
`ENVIRONMENT.md`; Python dependencies are pinned in
`requirements-training.txt`. Formal training used Python 3.10, as required by
the project metadata.
Install the project from the archive root:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements-training.txt
pip install flash-attn==2.8.3 --no-build-isolation
pip install -e .
export PYTHONPATH="$PWD"
```

Training was performed with CUDA accelerators using bfloat16. Model and
dataset downloads require the corresponding provider access and sufficient
local storage. FlashAttention installation depends on the local CUDA/PyTorch
toolchain. The formal versions are recorded in `ENVIRONMENT.md`; the
analysis-only workflow does not require FlashAttention or a GPU.

Before launching formal runs, a reviewer can exercise the target-private
maintenance path with:

```bash
export MODEL=meta-llama/Llama-2-7b-hf
bash scripts/run_gpu_smoke.sh /path/to/new/smoke-output
```

The smoke validator checks optimizer membership, gradient ownership,
forbidden-parameter displacement, and non-target logit displacement. It does
not test whether the short run reaches the formal paper scores.

## 3. Data Preparation

Follow `DATA_PREPARATION.md` to reproduce the TweetEval source audit and the
WinoGrande eligibility and stream manifests. GLUE tasks are loaded directly
through the pinned Hugging Face Datasets interface. Raw benchmark text is not
bundled.

## 4. Experimental Workflow

The exact protocol files are bundled in `protocols/paper_protocols.json`.
Before training, restore their original paths with:

```bash
python scripts/materialize_protocols.py
```

The restored files specify task order, seeds, updated parameters, comparison
conditions, and allowed claims. Output paths are supplied by the caller and
should point outside this archive.
`HYPERPARAMETERS.md` lists all final settings,
`DEVELOPMENT_SELECTION.md` records recoverable sweeps and selection rules,
`FORMAL_RUNS.md` gives the entry-point workflow, and `PAPER_CODE_MAP.md` maps
each paper result to source. `FORMAL_RUNS.md` also supplies executable
stage-to-stage commands, including checkpoint and manifest lineage.

### QNLI cause and repair

1. Train the target and save the post-initial-training checkpoint with
   `experiments/qnli_source_training.py`.
2. Run the main private-maintenance conditions with
   `experiments/qnli_pfm.py`.
3. Run shared-freeze controls with
   `experiments/qnli_frozen_shared.py`.
4. Aggregate all three seeds with `tools/aggregate_qnli_frozen_shared.py`.

The formal seeds are 42, 43, and 44. The default model argument is
`meta-llama/Llama-2-7b-hf`.

### QNLI topology, rollback, and timing controls

Three supplementary controls reuse the QNLI task-excluded stream:

```text
experiments/qnli_published_mtl_lora.py
tools/aggregate_qnli_published_mtl_lora.py
experiments/qnli_global_rollback.py
tools/aggregate_qnli_global_rollback.py
experiments/qnli_equal_budget_timing.py
tools/aggregate_qnli_equal_budget_timing.py
```

The published-topology control removes the added private residual and compares
trainable versus frozen shared MTL-LoRA factors. The rollback evaluator
restores the initial shared tensors after the later-task stream and performs no
optimizer step. The timing study fixes 32 private PFM-KD optimizer updates and
1,024 stored-example presentations while distributing them across 1, 4, 8, or
32 events. Deidentified three-seed aggregates are included under
`artifacts/qnli/`.

### TweetEval census

Run `experiments/tweeteval_all_target_drift_census.py` for each Cartesian
combination of:

```text
target:  emotion, hate, irony, offensive, sentiment, stance
seed:    42, 43, 44
stream:  proportional, uniform
```

Each target/seed invocation executes both fixed stream mixtures and the
no-maintenance/PFM pair. Aggregate with
`tools/aggregate_tweeteval_all_target_drift_census.py`.

### Cumulative TweetEval maintenance

The cumulative experiment uses the prespecified order
`emotion -> hate -> irony -> offensive -> sentiment -> stance`. Each task
receives 2,048 main updates; 256 train-only examples and initial_training logits
are stored at its boundary. Every 64 later-task steps, the cumulative branch
updates each earlier task's private LoRA A/B tensors on eight stored rows.

Use:

```text
experiments/tweeteval_cumulative_pfm.py
pfm/tweeteval_cumulative.py
tools/aggregate_tweeteval_cumulative_pfm.py
```

The paired no-maintenance branch uses the same initial state, task plans,
main optimizer, and RNG seed. Formal interpretation requires all runtime gates
in `artifacts/tweeteval/cumulative_pfm/runtime_gates.json` to pass.

### Function fidelity and component transplants

Use:

```text
experiments/tweeteval_emotion_component_swaps.py
experiments/tweeteval_prediction_fidelity.py
tools/aggregate_tweeteval_component_swaps.py
tools/aggregate_tweeteval_prediction_fidelity.py
```

These scripts keep the validation and stored-example row universes explicit
in their output manifests.

### QNLI memory and objective controls

Use:

```text
experiments/qnli_memory_ablation.py
experiments/qnli_locality_controls.py
experiments/qnli_private_variants.py
```

The memory curve uses nested sets of 16, 64, 256, and 1024 examples with fixed
total replay exposure. The corresponding aggregators are in `tools/`.

### Rank-allocation robustness

The $2/2$ and $1/4$ shared/private allocations use the same QNLI source,
target-excluded stream, and private-only maintenance protocol. Aggregate the
six runs with:

```text
tools/aggregate_qnli_rank_allocations.py
```

The included `artifacts/qnli/rank_allocations/summary.json` contains all three
seeds for each allocation.

### Llama-3.1-8B replication

The QNLI replication reuses the QNLI workflow above with the specified
Llama-3.1-8B revision. The TweetEval Emotion entry point is:

```text
experiments/tweeteval_emotion_llama3_1_replication.py
```

Aggregate both scenarios with
`tools/aggregate_llama3_1_replication.py`. The included aggregate reports
the two QNLI seeds and the mixed two-seed Emotion result; the prespecified
cross-scenario replication gate fails.

### WinoGrande

The WinoGrande comparison uses:

```text
experiments/winogrande_pfm.py
experiments/winogrande_derpp.py
tools/build_commonsense_streams.py
tools/aggregate_winogrande.py
```

The optional runtime under `runtime/` is needed for this path. Its
third-party license is included.

### Isolation and full-data controls

The separately trained isolation baselines and the upper-resource
full-target-data control use:

```text
experiments/qnli_olora.py
experiments/qnli_independent_lora.py
experiments/winogrande_independent_lora.py
experiments/emotion_full_data_private_ce.py
```

The matching aggregators and fidelity analyses are under `tools/` or, for the
full-data control, next to the experiment entry point.

## 5. Unit Tests

The analysis-only verification runs the selected CPU-safe model,
intervention, aggregation, and data-integrity tests. With the training
dependencies installed, the same focused suite can be run directly:

```bash
bash scripts/run_unit_tests.sh
```

The tests do not download a model. They cover maintenance masks, census and
data construction, aggregate schemas, component swaps, updated-parameter
selection, O-LoRA and Independent LoRA layers, and peer-output displacement.
