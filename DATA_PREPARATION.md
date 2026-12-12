# Data Preparation

No raw benchmark examples are redistributed in this archive. All experiments
use public benchmarks. The commands below create the manifests and derived
stream plans consumed by the training entry points.

## GLUE / QNLI

The QNLI and related-task experiments use the public GLUE builders provided by
Hugging Face Datasets:

```bash
python -c 'from datasets import load_dataset; load_dataset("glue", "qnli")'
```

The experiment runner loads every required GLUE task through the same
interface, tokenizes it with the selected Llama tokenizer, and writes row and
stream hashes to each run directory. No separate offline preprocessing file
is required.

## TweetEval

Use the public CardiffNLP TweetEval checkout at commit
`4fbd22cd78421f05b1ecdb4fc5725bc7a7bd8f66`. Point `TWEETEVAL_ROOT` to that
checkout and build the data manifest with:

```bash
mkdir -p prepared/tweeteval
export TWEETEVAL_ROOT=/path/to/TweetEval
python tools/verify_tweeteval_data.py \
  --dataset-root "$TWEETEVAL_ROOT/datasets" \
  --source-commit 4fbd22cd78421f05b1ecdb4fc5725bc7a7bd8f66 \
  --output prepared/tweeteval/data_manifest.json
```

The expected file-manifest SHA-256 is:

```text
a076673ecd625eec802a1a8527ecf69cf7ba1d038614c959b7f422b6af68c46b
```

The census runner verifies this hash before training. It then removes
normalized train/validation text overlaps, creates deterministic stratified
train-only partitions, and constructs both proportional and uniform
target-excluded streams:

```bash
python experiments/tweeteval_all_target_drift_census.py \
  --dataset_root "$TWEETEVAL_ROOT/datasets" \
  --audit_manifest prepared/tweeteval/data_manifest.json \
  --target_task emotion \
  --seed 42 \
  --output_dir outputs/tweeteval/emotion_seed42
```

Repeat the command for the six targets and seeds 42, 43, and 44. Each command
runs both prespecified stream mixtures. The test split is not opened by the
census.

## WinoGrande / Commonsense Stream

Obtain `commonsense_170k_taskid.json` from the public MTL-LoRA repository:

```text
https://github.com/pUmpKin-Co/MTL-LoRA
commit: 7848a7057f8ee33485a42da4a3b7ed05370638a8
file:   commonsense_170k_taskid.json
rows:   170420
SHA-256:
0b595fc7cd20cb5ea45750aa5f01f0506c78291a98cb767dfdf9205cf7b0702d
```

Set the source path and verify it before constructing streams:

```bash
export COMMONSENSE_JSON=/path/to/commonsense_170k_taskid.json
shasum -a 256 "$COMMONSENSE_JSON"
```

The optional compatible runtime is included under `runtime/`. First reproduce
the exact tokenizer-based eligibility filter:

```bash
mkdir -p prepared/commonsense
python tools/verify_commonsense_eligibility.py \
  --input "$COMMONSENSE_JSON" \
  --output prepared/commonsense/eligibility.json \
  --runtime-repo runtime \
  --base-model meta-llama/Llama-2-7b-hf \
  --cutoff-len 512
```

Then construct deterministic task streams:

```bash
python tools/build_commonsense_streams.py \
  --input "$COMMONSENSE_JSON" \
  --eligibility-manifest prepared/commonsense/eligibility.json \
  --targets winogrande \
  --model-seeds 42 43 44 45 \
  --data-seed 42 \
  --batch-size 4 \
  --initial-training-steps 2048 \
  --interference-steps 2048 \
  --anchor-rows 256 \
  --output-dir prepared/commonsense/plans
```

The eligibility manifest records the source-file hash, tokenizer, cutoff,
included and excluded row indices, and taskwise counts. The stream plans
record their source and eligibility hashes and are checked by the WinoGrande
runner before training. For WinoGrande, only recognized output labels enter
the plans. The four label-stratified folds (70/10/10/10) separate fitting,
two training probes (128 rows each), and the 256-row maintenance sample.
Rebuild legacy plans that drew anchors from the fitting pool. Under
COMMONSENSE_EVAL_ROOT each task has a test.json file; the WinoGrande file
must contain the 1,267 labeled validation rows in the evaluation order.
