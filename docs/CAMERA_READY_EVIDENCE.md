# Camera-Ready Evidence Map

The bundled 28-page technical appendix corresponds to the camera-ready working version. Different initializations, budgets, native task metrics, or timing conditions are not pooled.

| Paper entry | Evidence and implementation |
| --- | --- |
| Table 1, QNLI shared-state policies | `artifacts/qnli/`, QNLI commands in `FORMAL_RUNS.md`; `scripts/verify_artifacts.py` |
| Table 2, update scope and replay | `artifacts/qnli/locality_controls/`, `artifacts/qnli/replay_comparisons/`; auxiliary scope differs from full main-training scope |
| Figure 2, 36 planned / 30 eligible / 28 harmful runs | `artifacts/tweeteval/census/`, `artifacts/camera_ready/persistent_harm_decisions.csv` |
| Figure 3, stored and held-out fidelity | `artifacts/tweeteval/prediction_fidelity/`, figure sources under `paper/` |
| Table 3, three TweetEval orders | `artifacts/camera_ready/tweeteval_orders.csv`: 9 groups, 4 methods, 6 task endpoints each |
| Table 3, six-task GLUE | `artifacts/camera_ready/glue.csv`: 3 repair pairs and exposure-matched Independent arms; time-budget seed44 unavailable |
| Table 3, twelve tasks | `artifacts/camera_ready/twelve_tasks.csv`: 3 seeds, No/default/capped PFM; no Independent arm |
| BERT replication | `artifacts/bert_replication/seed*.npz`, `experiments/bert_component_controls.py`, `protocols/camera_ready/bert.json` |
| Target-router audit | `artifacts/camera_ready/router_checkpoint_coverage.csv` and `grid_router_coverage.csv` |

Run `python scripts/verify_release.py` for the included hashes, endpoint aggregation, BERT prediction accuracy, and population/coverage checks. The core package offers training commands. The added cumulative CSVs permit saved-endpoint verification, not a claim that their full GPU runners have been ported here. Their task-indexed initialization differs from the core canonical reference; see `protocols/camera_ready/cumulative.json`.

All completed methods and seeds are retained, including comparisons favoring Independent. Historical shared-GPU timing does not establish equal FLOPs or total memory. Capping twelve-task buffers and updates sacrifices quality; count reductions are not proportional runtime savings.

Recovery summaries use the 28 persistent-harm cases, not all 30 eligible runs. QNLI's formal checkpoint pairs have measured zero target-router deltas, but the grid's router endpoint deltas remain unmeasured. Endpoint checks do not certify every intermediate optimizer step.

BERT no-op executes the same maintenance forward/backward passes but omits the optimizer step. Its total compute is not asserted equal to PFM's. Test accuracy uses a fixed, balanced 1,024-example official AGNews test subset, not the whole test split.

No raw benchmark text, model weights, training caches, private server paths, or scheduling programs are distributed. Artifact verification is not a new training run.
