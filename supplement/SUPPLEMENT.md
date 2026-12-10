# Supplementary material

All values are exact match (%) on the 300 R1–R5 test facts unless stated; "capture" = share of forward questions answered with the prefix entity. Full per-seed values for every model: `per_seed_forward_runs.csv`.

## GPT-2 Large, per seed (sorted by zero-shot reverse accuracy)

| seed | fwd | rev | t-first fwd | t-first rev | held-out rev | k=1 | k=4 | fwd Q after rev demos | Note-prefix capture | fact-prefix capture |
|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 99.7 | 1.3 | 22.0 | 99.3 | 1.1 | 33.7 | 99.7 | 99.7 | 84.7 | 99.3 |
| 1 | 99.7 | 14.3 | 14.7 | 100.0 | 23.9 | 6.0 | 100.0 | 94.7 | 78.0 | 99.7 |
| 4 | 99.7 | 52.3 | 69.3 | 100.0 | 85.0 | 75.7 | 100.0 | 99.3 | 67.0 | 99.7 |
| 2 | 99.7 | 62.7 | 94.3 | 99.7 | 93.9 | 83.0 | 99.7 | 99.7 | 32.3 | 99.7 |
| 3 | 99.7 | 73.7 | 96.0 | 100.0 | 98.3 | 93.7 | 100.0 | 100.0 | 45.7 | 99.0 |

## Contents of this package

* `supplement/per_seed_forward_runs.csv` — per-seed behaviour and prefix probe for every forward-trained run.
* `audit/AUDIT_ISSUES.md` — issue inventory of the original study with evidence.
* `audit/AUDIT_REPORT.md` — issue → remedy table and status of each original claim.
* `results/tables/` — all statistics (`behav_tests.csv`: confirmatory tests, Holm-corrected; `patch_curves.csv`, `dla_layers.csv`, `ablation.csv`, `layer_sweep.csv`, `induction_enrichment.csv`: mechanistic results).
* `results/behav/`, `results/probe/`, `results/mech/` — per-prompt outputs of every run.
* `README.md` — how to reproduce everything.
