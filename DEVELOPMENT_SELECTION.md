# Development-Time Configuration Record

This file distinguishes settings compared during development from the final
configurations in `HYPERPARAMETERS.md`. It reports only searches recoverable
from prespecified protocols and included aggregate artifacts. It is not presented
as an exhaustive history of every early debugging run.

## Prespecified Sweeps Reported in Full

| Question | Values tried | Count | Selection rule |
|---|---|---:|---|
| QNLI maintenance schedule | intervals 128/64/32 with one update, plus interval 64 with two updates | 4 | No best point selected; all four reported |
| DER++ replay schedule | intervals 512/256/128 at alpha=beta=0.5, plus interval 256 at alpha=beta=1.0 | 4 | No best point selected; all four reported |
| PFM memory size | 16, 64, 256, 1,024 rows | 4 | Default 256 fixed before this sensitivity study; all four reported |
| Private maintenance loss | KD, label CE, equal KD+CE, raw-logit MSE | 4 | Primary KD fixed before the decomposition; all four reported |
| Loss/timing factorial | labels, KD, pre-step KD+labels, post-step KD+labels | 4 | No result-based selection; all reported in the supplement |
| Equal-budget timing | 1x32, 4x8, 8x4, 32x1 private updates | 4 | Fixed total updates and stored-example presentations; all four schedules reported |
| Shared/private rank allocation | 4/1 primary, then 2/2 and 1/4 checks | 3 | Primary 4/1 inherited by the prespecified protocol; alternatives test robustness |
| PFM updated parameters | private A/B, all PEFT | 2 | Primary private A/B fixed by the locality claim; both formal comparisons reported |
| DER updated parameters | private A/B, all PEFT | 2 | Both reported |

## Baseline Configuration Rules

- O-LoRA tested an active-parameter-matched arm and a
  deployment-parameter-matched arm. The latter was selected before the final
  seed because its cumulative deployment parameter count matches the PFM
  reference; validation performance was not used.
- Independent LoRA tested a total-parameter-matched rank map and a rank-5
  upper-resource arm. The rank map is determined from task train-set sizes
  and parameter count, not validation outcomes.
- A two-seed exploratory run also allowed every target-exclusive parameter to
  update. It did not enter a paper claim or formal three-seed comparison and
  is therefore not included in this release.
- WinoGrande attempted seeds 42--45. The initial-training qualification rule
  was specified independently of maintenance outcomes, and all attempted
  seeds and the rule are reported in the supplement.

## Historical Limit

Early implementation and debugging runs did not use a single exhaustive
search ledger. Consequently, the reproducibility checklist marks the
development-time range question as `partial`, even though all final settings
and every prespecified sweep used for a paper claim are documented. No
unrecorded development result is used to select a displayed value.
