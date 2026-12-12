# Private Functional Maintenance

Core reference implementation; see the repository README for current camera-ready coverage.

This archive contains the implementation, prespecified experiment protocols,
deidentified aggregate artifacts, and analysis scripts used for the paper. It
does not redistribute model weights, checkpoints, raw benchmark examples, or
authentication credentials.

## Quick Verification

Verify the archive contents before rebuilding generated outputs:

```bash
shasum -a 256 -c MANIFEST.sha256
```

The aggregate results and quantitative figures can then be checked without a GPU:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-training.txt
pip install pytest matplotlib
export PYTHONPATH="$PWD"
bash scripts/run_cpu_checks.sh
```

For archive checks alone use the lighter analysis environment and
`python scripts/verify_release.py` as in the README. The full CPU suite also
imports the training modules. The training
entry points target Python 3.10; `pyproject.toml` records the supported range.

`rsvg-convert` is additionally required to reproduce the outlined PDF
figures. Install the system package with `brew install librsvg` on macOS or
`sudo apt-get install librsvg2-bin` on Ubuntu.

The verification script:

1. validates every included aggregate against `ARTIFACTS.sha256`;
2. checks the expected task, seed, condition, and protocol coverage;
3. compiles the Python source without writing bytecode into the archive;
4. runs the CPU-safe aggregation and data-integrity tests; and
5. rebuilds the main quantitative figures under `reproduced/`.

The command does not alter the packaged artifacts; regenerated outputs are
written under `reproduced/`.

## Reviewer GPU Smoke Test

With the training environment installed and access to Llama-2-7B, run:

```bash
export MODEL=meta-llama/Llama-2-7b-hf
bash scripts/run_gpu_smoke.sh /path/to/new/smoke-output
```

This short QNLI run executes initial target training followed by private
PFM-KD. Its validator checks that the run used the matching starting
checkpoint, that the
maintenance optimizer and gradients contain only the target-private LoRA
factors, and that forbidden parameters and non-target probe logits remain
exactly unchanged. It is an implementation smoke test, not a reproduction of
the formal endpoint values. If FlashAttention is unavailable, set
`ATTN_IMPLEMENTATION=sdpa`; formal runs used `flash_attention_2`.

## Package Layout

```text
pfm/          shared/private LoRA and maintenance implementation
experiments/  training and controlled-intervention entry points
tools/        aggregation and prediction-fidelity analyses
protocols/    bundled prespecified method, baseline, and data protocols
artifacts/    deidentified aggregate results and selected row-level logits
paper/        figure builders
runtime/      optional commonsense runtime and third-party notices
third_party/  reference source retained under its original license
tests/        focused implementation and aggregation tests
scripts/      package verification commands
```

## Evidence Map

| Paper question | Main code and artifact |
|---|---|
| Do shared updates cause the target degradation? | `experiments/qnli_frozen_shared.py`, `experiments/tweeteval_emotion_component_swaps.py`, `artifacts/qnli/frozen_shared/`, `artifacts/tweeteval/component_swaps/` |
| Does the diagnosis persist in the published MTL-LoRA topology? | `experiments/qnli_published_mtl_lora.py`, `pfm/mtl_lora_reference.py`, `artifacts/qnli/published_mtl_lora/` |
| What does globally restoring the initial shared state preserve and discard? | `experiments/qnli_global_rollback.py`, `tools/aggregate_qnli_global_rollback.py`, `artifacts/qnli/global_rollback/` |
| Does the failure recur across targets and streams? | `experiments/tweeteval_all_target_drift_census.py`, `artifacts/tweeteval/census/` |
| Can PFM maintain a growing set of earlier tasks? | `experiments/tweeteval_cumulative_pfm.py`, `pfm/tweeteval_cumulative.py`, `artifacts/tweeteval/cumulative_pfm/` |
| Does PFM recover outputs beyond stored examples? | `experiments/tweeteval_prediction_fidelity.py`, `artifacts/tweeteval/prediction_fidelity/` |
| How much memory is needed? | `experiments/qnli_memory_ablation.py`, `artifacts/qnli/memory/` |
| How does a fixed maintenance budget behave under different schedules? | `experiments/qnli_equal_budget_timing.py`, `tools/aggregate_qnli_equal_budget_timing.py`, `artifacts/qnli/equal_budget_timing/` |
| Does repair persist under other shared/private rank allocations? | `tools/aggregate_qnli_rank_allocations.py`, `artifacts/qnli/rank_allocations/` |
| Does the result replicate on Llama-3.1-8B? | `experiments/tweeteval_emotion_llama3_1_replication.py`, `tools/aggregate_llama3_1_replication.py`, `artifacts/llama3_1_replication/` |
| What changes when maintenance writes to shared parameters? | `experiments/qnli_locality_controls.py`, `artifacts/qnli/locality_controls/` |
| How does the local rule compare with replay objectives? | `artifacts/qnli/replay_comparisons/`, `artifacts/winogrande/` |
| Is the private-only restriction costly? | `artifacts/qnli/pfm_kd_parameter_set/`, `artifacts/qnli/der_parameter_set/` |
| How does repair compare with preventive isolation? | `artifacts/qnli/olora/`, `artifacts/qnli/independent_lora/` |
| What if the complete target training set remains available? | `experiments/emotion_full_data_private_ce.py`, `artifacts/tweeteval/full_data_private_ce/` |

See `REPRODUCIBILITY.md` for the training workflow and
`PAPER_CODE_MAP.md` for the claim-to-code map.

For a short reviewer reading path, inspect:

```text
pfm/shared_private_lora.py    shared and task-specific LoRA forward paths
experiments/qnli_pfm.py       end-to-end private maintenance
pfm/qnli_maintenance.py       maintenance losses and memory helpers
scripts/run_gpu_smoke.sh      executable locality check
```

The remaining checklist claims can be audited from:

```text
DATA_PREPARATION.md  public-data audit and stream construction
ENVIRONMENT.md       recorded accelerator and pinned package requirements
HYPERPARAMETERS.md   final model, optimizer, maintenance, and baseline settings
DEVELOPMENT_SELECTION.md auditable sweeps and selection rules
FORMAL_RUNS.md       training and aggregation entry points
PAPER_CODE_MAP.md    paper equations and results mapped to source functions
```

To reduce archive clutter, the exact per-study JSON and CSV protocols are
stored in `protocols/paper_protocols.json`. Run
`python scripts/materialize_protocols.py` before a GPU or formal training run;
the materializer restores the original paths byte for byte. Analysis-only
verification reads the packaged aggregate artifacts directly.

## Model and Data Access

The GPU experiments use Llama-2-7B and Llama-3.1-8B with public GLUE,
TweetEval, and WinoGrande benchmarks. Model access is governed by the
providers. The scripts use public dataset interfaces or a user-supplied local
dataset root; no benchmark text is bundled here.

## Scope

The included aggregate artifacts support exact analysis and figure
reproduction. Full training additionally requires the model, benchmark data,
CUDA hardware, and the training dependencies in
`requirements-training.txt`. The optional WinoGrande runtime has additional
requirements in `requirements-commonsense.txt`. Formal training was run on
NVIDIA A100 80GB GPUs; the minimum supported GPU memory was not measured.

The authors' original code is released under the MIT License. Third-party files remain under the licenses
listed in `THIRD_PARTY.md`.
