# Paper-to-Code Map

This map links each claim and displayed method component to an executable
entry point or analysis script. Function names are included so the relevant
implementation can be located without relying on filenames alone.

| Paper element | Implementation |
|---|---|
| Shared and task-specific LoRA paths, Eq. `main_substrate` | `pfm/shared_private_lora.py`: `SharedPrivateLoRALinear._current_shared_B`, `forward` |
| PFM objective, Eq. `pfm` | `pfm/qnli_maintenance.py`: `maintenance_loss`; `experiments/qnli_locality_controls.py`: `run_maintenance` |
| Updated target-private parameters | `experiments/qnli_locality_controls.py`: `named_private`, `named_for_arm`, `build_maintenance_optimizer` |
| Hard-routing locality, Eq. `locality` | `run_maintenance` peer probes and forbidden-parameter audits in the QNLI and TweetEval runners |
| QNLI initial training and target-excluded stream | `experiments/qnli_source_training.py` |
| QNLI PFM and matched shared-update intervention | `experiments/qnli_pfm.py` |
| Frozen-shared control | `experiments/qnli_frozen_shared.py` |
| Published MTL-LoRA topology control | `experiments/qnli_published_mtl_lora.py`; `pfm/inject_mtl_lora_reference.py`; `pfm/mtl_lora_reference.py`; `tools/aggregate_qnli_published_mtl_lora.py` |
| Global rollback to the initial shared state | `experiments/qnli_global_rollback.py`; `tools/aggregate_qnli_global_rollback.py` |
| Emotion PFM and shuffled-output control | `experiments/tweeteval_emotion_pfm.py` |
| Emotion component swaps | `experiments/tweeteval_emotion_component_swaps.py` |
| Complete 36-combination TweetEval census | `experiments/tweeteval_all_target_drift_census.py`; `tools/aggregate_tweeteval_all_target_drift_census.py` |
| Cumulative six-task TweetEval maintenance | `experiments/tweeteval_cumulative_pfm.py`; `pfm/tweeteval_cumulative.py`; `tools/aggregate_tweeteval_cumulative_pfm.py` |
| Prediction recovery beyond stored examples | `experiments/tweeteval_prediction_fidelity.py`; `tools/aggregate_tweeteval_prediction_fidelity.py` |
| QNLI memory sensitivity | `experiments/qnli_memory_ablation.py`; `tools/aggregate_qnli_memory_ablation.py` |
| QNLI rank allocations | QNLI initial-training/PFM runners with rank flags; `tools/aggregate_qnli_rank_allocations.py` |
| PFM, DER, and DER++ updated-parameter controls | `experiments/qnli_locality_controls.py`; `tools/aggregate_qnli_der_parameter_set.py`; `tools/aggregate_qnli_pfm_kd_parameter_set.py`; `tools/peer_output_displacement.py` |
| Private-only loss and timing variants | `experiments/qnli_private_variants.py`; `artifacts/qnli/private_variants/summary.json` |
| Equal-budget maintenance timing | `experiments/qnli_equal_budget_timing.py`; `tools/aggregate_qnli_equal_budget_timing.py` |
| Full-data private CE | `experiments/emotion_full_data_private_ce.py`; `tools/aggregate_emotion_full_data_private_ce.py` |
| O-LoRA | `pfm/olora_continual.py`; `experiments/qnli_olora.py`; O-LoRA aggregators under `tools/` |
| Independent LoRA | `pfm/independent_task_lora.py`; QNLI, Emotion, and WinoGrande entry points under `experiments/` |
| WinoGrande PFM and replay | `experiments/winogrande_pfm.py`; `experiments/winogrande_derpp.py`; WinoGrande aggregators |
| Llama-3.1 replication | `experiments/tweeteval_emotion_llama3_1_replication.py`; `tools/aggregate_llama3_1_replication.py` |
| Target-router immobility check | `tools/verify_router_state.py` |
| Data preparation and validation | `tools/verify_tweeteval_data.py`, `tools/verify_commonsense_eligibility.py`, `tools/build_commonsense_streams.py` |
| Main figures and aggregate checks | `paper/aaai27_pfm/`, `scripts/verify_artifacts.py`, and `scripts/run_cpu_checks.sh` |

Release-facing paths and entry points use the terminology in the paper. Raw
checkpoints and machine-specific run directories are not included.
