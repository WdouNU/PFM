# Plain Shared/Private BERT Replication

The encoder uses plain shared/private LoRA, without an MTL-LoRA expert mixture. Source files were ported by import-module renaming only; model, loss, update, state-selection, and control functions are unchanged.

## CPU Check

```bash
python -m experiments.bert_component_controls --help
python -m experiments.bert_component_controls --mode tiny-smoke --output-dir /path/to/new/bert-smoke
python -m pytest -q -p no:cacheprovider tests/test_bert_component_controls.py
```

The tiny smoke initializes a small random model on CPU. It checks topology, parameter partitions, and state transplantation, not paper performance. It does not download BERT weights.

## Full Runs

Prepare benchmark subsets according to `protocols/camera_ready/bert.json` and `docs/pfm_mtl5_second_parent_causal/data_contract.json`. The model is `google-bert/bert-base-uncased` at revision `86b5e0934494bd15c9632b12f734a8a67f723594`. Each task directory has `train.jsonl` and `test.jsonl` with `row_id`, `text`, and `label_id`; no input text is bundled.

```bash
export BERT_DATA_ROOT=/path/to/prepared/bert-benchmarks
export OUTPUT_ROOT=/path/to/new/bert-output
export SEED=42
python -m experiments.bert_component_controls --mode acquire --data-root "$BERT_DATA_ROOT" --output-dir "$OUTPUT_ROOT/acquisition/seed$SEED" --seed "$SEED"
python -m experiments.bert_component_controls --mode arm --arm normal_noop --data-root "$BERT_DATA_ROOT" --source-dir "$OUTPUT_ROOT/acquisition/seed$SEED" --output-dir "$OUTPUT_ROOT/seed$SEED/normal_noop" --seed "$SEED"
python -m experiments.bert_component_controls --mode arm --arm normal_pfm_kd --data-root "$BERT_DATA_ROOT" --source-dir "$OUTPUT_ROOT/acquisition/seed$SEED" --output-dir "$OUTPUT_ROOT/seed$SEED/normal_pfm_kd" --seed "$SEED"
```

Repeat for seeds 42, 43, and 44 and the `frozen_noop` / `frozen_pfm_kd` arms. `--mode transplant` accepts the acquisition source and two normal-arm endpoints; use `--help` for flags. Acquisition selects on training-side calibration, not test scores. Exact logits may differ across hardware/software stacks.

The supplied `seed*.npz` contain logits, labels and hashed row IDs. `scripts/verify_release.py` recomputes four-condition accuracy and component-swap identities without a model. The subset has 1,024 official AGNews test examples, 256 per class. No-op matches maintenance forward/backward passes, not the optimizer work.
