# Final Experimental Settings

This document lists the final settings used for the results reported in the
paper. CLI defaults in the named entry points are executable records of the
same settings; prespecified JSON protocol files reject incompatible formal
runs.

## Shared-Private Model

| Setting | QNLI / TweetEval | WinoGrande |
|---|---:|---:|
| Backbone | Llama-2-7B | Llama-2-7B |
| Adapted projections | q, k, v, o | q, k, v, o |
| Shared / private rank | 4 / 1 | 5 / 1 |
| Shared B experts | 2 | 2 |
| LoRA alpha | 16 | 16 |
| Private residual coefficient gamma | 0.75 | 0.75 |
| Router temperature tau | 0.5 | 0.5 |
| LoRA dropout | 0.05 | 0.05 |
| Model dtype | bfloat16 | bfloat16 |
| Attention | FlashAttention-2 | FlashAttention-2 |
| Maximum sequence length | 256 pair, 128 single | 512 |

The QNLI rank-allocation analysis varies both ranks and effective scaling.
At 2/2 and 1/4 the source no-maintenance comparison enables each task's
residual; the loaded-parent PFM and Freeze runs enable only QNLI's. These
are descriptive contrasts, not a single-variable rank intervention.

The supplementary Llama-3.1 check uses
`meta-llama/Llama-3.1-8B` at revision
`d04e592bb4f6aa9cfee91e2e20afa771667e1d4b`, with 32 layers, hidden size
4,096, shared/private ranks 4/1, two shared B experts, gamma 0.75, and q/k/v/o
adaptation. It otherwise retains the corresponding QNLI or TweetEval
optimization settings below and uses model seeds 42 and 43.

## Main Training

| Setting | QNLI | TweetEval | WinoGrande |
|---|---:|---:|---:|
| Optimizer | AdamW | AdamW | AdamW |
| Learning rate | 6e-5 | 6e-5 | 3e-4 |
| Adam betas | 0.9 / 0.999 | 0.9 / 0.999 | 0.9 / 0.95 |
| Weight decay | 0.01 | 0.01 | 0.0 |
| LR schedule | cosine | cosine | cosine |
| Warmup fraction | 0.06 | 0.06 | 0.03 |
| Effective batch | 32 | 32 | 4 |
| Gradient clipping | 1.0 | 1.0 | 0.3 |
| Acquisition steps | 2,048 | 2,048 | 2,048 |
| Subsequent-task steps | 2,048 | 2,048 | 2,048 |
| Early stopping | none | none | none |
| Validation-based selection | none | none | none |

QNLI and the cumulative TweetEval comparisons use model seeds 42, 43, and
44 and data seed 42. The single-target TweetEval grid instead matches the
data seed to the model seed. Its two streams share a stratified 70/10/10/10
split; the 256 maintenance examples cycle through shuffled nonempty classes
in the final fold without replacement. KD has no gold-label loss, but
selection uses labels. WinoGrande KD uses gold answer prefixes and positions.
WinoGrande attempted model seeds 42-45 with data seed 42; the reported
three-seed aggregate uses 42, 43, and 45 under the prespecified
initial-training rule documented in the supplement.

## PFM

| Setting | QNLI | TweetEval | WinoGrande |
|---|---:|---:|---:|
| Default stored rows | 256 | 256 | 256 |
| Maintenance optimizer | AdamW | AdamW | AdamW |
| Maintenance learning rate | 6e-5 | 6e-5 | 6e-5 |
| Maintenance weight decay | 0.01 | 0.01 | 0.0 |
| Distillation temperature | 2 | 2 | 2 |
| Gradient clipping | 1.0 | 1.0 | 1.0 |
| Maintenance interval | 64 steps | 64 steps | 64 steps |
| Events over 2,048 steps | 32 | 32 | 32 |
| Effective rows per event | 32 | 8 | 8 |
| Parameters updated by primary PFM | target-private LoRA A/B | target-private LoRA A/B | target-private LoRA A/B |
| Frozen during maintenance | backbone, shared LoRA, router, mixing, heads, peer-private parameters | same | same |

PFM-KD minimizes temperature-scaled KL with the standard `T^2` multiplier.
PFM-label uses label cross-entropy. PFM-KD+label uses
`0.5 * KL + 0.5 * CE`. The primary teacher logits are collected once,
immediately after initial target training. The memory-size experiment uses
nested sets of 16, 64, 256, and 1,024 rows, 64 maintenance updates, and
2,048 total example presentations for every memory size. The loss decomposition
uses 256 rows, 32 updates, and 1,024 example presentations.

The cumulative TweetEval experiment uses the same shared/private model,
learning rate, effective main batch, 2,048 steps per task, temperature, and
64-step maintenance interval. It differs by setting weight decay to `0.0` for
both main and maintenance optimizers, storing 256 rows for each of six tasks,
and making one eight-row private update for every earlier task at each event.
This yields 1,536 unique stored rows, 480 maintenance backward calls, and
3,840 maintenance-example presentations over the fixed six-task sequence.

The four prespecified QNLI PFM operating points are:

| Artifact identifier | Interval | Updates per event | Example presentations |
|---|---:|---:|---:|
| `pfm_i128_s1` | 128 | 1 | 512 |
| `pfm_i64_s1` | 64 | 1 | 1,024 |
| `pfm_i32_s1` | 32 | 1 | 2,048 |
| `pfm_i64_s2` | 64 | 2 | 2,048 |

Appendix Table 26 reports the first three row-matched pairs.

The equal-budget timing study separately fixes 32 optimizer updates and 1,024
stored-example presentations, allocated as 1x32, 4x8, 8x4, or 32x1
events-by-updates. These schedules are reported as a timing analysis and do not
replace the default operating point above.

## Same-Checkpoint Replay and Updated-Parameter Controls

The QNLI controls in
`experiments/qnli_locality_controls.py` use the same seed-specific
post-QNLI checkpoint, subsequent-task batches, 256 stored rows, up to
2,048 validation rows per task, 2,048
later-task updates and the same optimizer initialization rule.

| Rule | Stored signal | Timing and exposure | Updated parameters |
|---|---|---|---|
| PFM-KD | initial logits, KL at T=2 | post-step every 64 steps; 32 events; 1,024 example presentations | private A/B or all PEFT |
| PFM-KD+label | initial logits and labels, equal KL/CE weights | post-step every 64 steps; 32 events; 1,024 example presentations | private A/B or all PEFT |
| DER | pre-update raw logits, MSE | online; 32 events; four 8-row draws/event; 1,024 exposures | private A/B or all PEFT |
| DER++ | pre-update raw logits and labels, equal MSE/CE contributions | online; matched operating points below | private A/B or all PEFT |

Each scheduled PFM event uses one optimizer step. The online DER/DER++ code
uses the same total later-task horizon and records example presentations, backward
calls, tokens, optimizer membership, and parameter changes.

## End-to-end operating points (appendix Table 26)

Unlike the loaded-checkpoint controls above, both procedures enable all
tasks' own residuals. PFM repeats acquisition. DER++ replays a mixed reservoir
through both stages (32 logit-MSE rows plus 32 task-weighted supervised rows
per event). Only total auxiliary row presentations are matched, not target
exposure. The three displayed DER++ points use the first three settings below.
The four prespecified DER++ points use intervals and replay coefficients
`(512, 0.5/0.5)`, `(256, 0.5/0.5)`, `(128, 0.5/0.5)`, and
`(256, 1.0/1.0)`. The first three are row-matched to the first three PFM
points above at 512, 1,024, and 2,048 replay-example presentations.

## Isolation and Upper-Resource Comparisons

| Method | Final formal setting |
|---|---|
| Independent LoRA | q/k/v/o LoRA; LR 6e-5; effective scaling 12; dropout 0.05; batch 8 x accumulation 4; 2,048 initial_training and later-task steps; data seed 42 |
| O-LoRA | q/v LoRA; rank 14 per stage; alpha 32; dropout 0.1; AdamW LR 6e-5 in both stages; weight decay 0; 6% warmup cosine; batch 8 x accumulation 4; 2,048 steps/stage; absolute A-space orthogonality coefficient 0.5 |
| Full-data Emotion private CE | all 3,257 target-train rows; private A/B only; AdamW LR 6e-5; weight decay 0.01; effective batch 32; 102 optimizer steps; maximum length 128 |

The total-parameter-matched Independent LoRA rank map is rank 1 for MNLI and
QQP and rank 2 for CoLA, MRPC, QNLI, RTE, SST-2, and STS-B. This map is fixed
from train-set size and parameter count, not validation results. Its
active-rank upper-resource arm uses rank 5 for every task.

The source files and prespecified protocols named in `PAPER_CODE_MAP.md` contain
the remaining loader, evaluation-batch, worker, checkpoint, and audit
settings. `DEVELOPMENT_SELECTION.md` separately records the auditable
development-time sweeps and their selection rules; it does not conflate them
with the final configurations listed here.
