# Private Functional Maintenance (PFM)

**Private Adapters Can Forget Without Changing: Shared Drift and Private Repair in Multi-Task PEFT**

Wanying Dou, Linkai Peng, Zhixiang Wang, Ziliang Hong, Alexander Misharin, and Ulas Bagci. AAAI 2027.

- [Technical appendix](docs/supplementary_material.pdf)
- [Camera-ready evidence map](docs/CAMERA_READY_EVIDENCE.md)
- [Core training commands](FORMAL_RUNS.md)
- [BERT replication](docs/BERT_REPLICATION.md)

PFM repairs an earlier task's existing private LoRA adapter while retaining the current shared model. The objective is standard output distillation. Under task-exclusive private routing, each isolated private maintenance update leaves non-target paths unchanged.

## Verify the Reported Results

From this directory, with Python 3.10 or 3.11:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-analysis.txt
python scripts/verify_release.py
```

This checks file hashes, core evidence, the three-order TweetEval / GLUE / twelve-task means, BERT saved logits, persistent-harm selection, and the router audit's actual coverage. No model, GPU, or dataset download is needed. It verifies archived results, not training reproducibility or statistical significance.

## Inspect or Run the Method

Start with `pfm/shared_private_lora.py`, `experiments/qnli_pfm.py`, and `pfm/qnli_maintenance.py`. After installing `requirements-training.txt` and obtaining model/data access as described in [DATA_PREPARATION.md](DATA_PREPARATION.md):

```bash
export MODEL=meta-llama/Llama-2-7b-hf
bash scripts/run_gpu_smoke.sh /path/to/new/smoke-output
```

The smoke checks implementation invariants, not formal scores. [FORMAL_RUNS.md](FORMAL_RUNS.md) documents core QNLI, TweetEval, and WinoGrande entry points. BERT also provides a CPU-only tiny-model smoke:

```bash
python -m experiments.bert_component_controls --mode tiny-smoke --output-dir /path/to/new/bert-smoke
```

## Coverage

| Evidence | Included capability |
| --- | --- |
| Shared/private LoRA, KD maintenance, QNLI controls, TweetEval census, canonical reference, WinoGrande | Core implementation, training commands, tests, and saved artifacts |
| Plain shared/private BERT | Training/control source, tiny CPU smoke, three-seed saved logits and verification |
| Three TweetEval orders, six-task GLUE, twelve-task mixed stream | Exact protocols, verified task endpoints, CPU table aggregation; portable full-stream GPU commands are not bundled in this release |
| Historical time-budget Independent | Measured endpoints with shared-GPU limitations, not a clean equal-compute benchmark |

The canonical reference runner uses model-construction initialization. It is not an exact reproduction command for the task-indexed three-order comparison. The protocols remain separate. Twelve-task Independent was not run; no unverified GLUE seed44 time-budget endpoint is filled in.

Repair gains compare PFM with the same shared model without maintenance. Exposure-matched Independent has higher final means in the reported periodic cumulative comparisons. Terminal repair is a separate variant. The appendix retains these comparisons and additional analyses.

## More Detail

[docs/CORE_REPRODUCTION.md](docs/CORE_REPRODUCTION.md) gives the longer core-code reading guide. The optional `scripts/run_cpu_checks.sh` runs model unit tests and rebuilds figures; it requires PyTorch, Transformers, scikit-learn, and `rsvg-convert` in addition to the analysis dependencies. `protocols/camera_ready/` defines the added cumulative and BERT protocols. GPU training requires external model weights and benchmark data; neither is redistributed here.

## License and Citation

Original code is under [MIT](LICENSE). Third-party files retain the notices in [THIRD_PARTY.md](THIRD_PARTY.md). The software license does not replace the publication notice on the technical appendix or external model/data licenses. See [CITATION.cff](CITATION.cff).
