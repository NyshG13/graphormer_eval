# Tuning fixes before phase 5

In phase 4 some baselines failed with all 8 configurations at the middle level, so their choice there was close to random. They were tuned again at an easier level. Validation accuracy only, one seed.

## T1_k4

Best shortcut 0.603 (test). A model counts as learning from 0.653.

| model | chosen configuration | val | range over 8 | learns it |
|---|---|---|---|---|
| GatedGCN | 7: 24 layers of 56, dropout 0.1, lr 0.001, wd 0 | 0.549 | 0.526-0.549 | **no**: choice close to random |
| GPS + RWSE | 4: RWSE 16, 6 layers, attention dropout 0.5, dropout 0.2, lr 0.001, wd 0.01 | 0.559 | 0.525-0.559 | **no**: choice close to random |
| GRIT + RRWP | 5: RRWP 24, attention dropout 0.2, dropout 0.1, lr 0.001, wd 0.01 | 0.983 | 0.532-0.983 | yes |

## T3_k2

Best shortcut 0.777 (test). A model counts as learning from 0.827.

| model | chosen configuration | val | range over 8 | learns it |
|---|---|---|---|---|
| GatedGCN | 5: 20 layers of 62, dropout 0.2, lr 0.001, wd 0.01 | 0.931 | 0.834-0.931 | yes |
| GPS + RWSE | 4: RWSE 16, 6 layers, attention dropout 0.5, dropout 0.2, lr 0.001, wd 0.01 | 0.938 | 0.529-0.938 | yes |
| GRIT + RRWP | 5: RRWP 24, attention dropout 0.2, dropout 0.1, lr 0.001, wd 0.01 | 0.933 | 0.897-0.933 | yes |
| Graphormer | 7: path edges up to 20, dropout 0.1, 12 layers, lr 0.001, wd 0.1 | 0.988 | 0.511-0.988 | yes |

## GRIT at T1 k = 6 without early stopping

| configuration | val, stopped early | val, all epochs | best epoch | train |
|---|---|---|---|---|
| 5: RRWP 24, attention dropout 0.2, dropout 0.1, lr 0.001, wd 0.01 | 0.525 | 0.597 | 57 | 0.974 |
| 7: RRWP 24, attention dropout 0.5, dropout 0.1, lr 0.0005, wd 1e-05 | 0.532 | 0.526 | 9 | 0.685 |

Neither beats the best shortcut by 0.05, so rule 2 changes nothing. Configuration 5 did keep improving after epoch 35, where it had stopped in the tuning.

**Decided after these runs:** at T3 k = 2, two Graphormer configurations passed 0.65 only at epochs 50 and 57, so stopping after 30 epochs without progress can be too early for hard levels. In phase 5 the four baselines train for all 100 epochs at T3 k = 5, 10 and 20 and at T1 k = 6 and 8 (not with 8,000 graphs).

## Configurations used in phase 5

| level | Ours | GatedGCN | GPS + RWSE | GRIT + RRWP | Graphormer |
|---|---|---|---|---|---|
| T3_k2 | 5 | 5 | 4 | 5 | 7 |
| T3_k5 | 5 | 5 | 4 | 5 | 7 |
| T3_k10 | 5 | 5 | 4 | 5 | 7 |
| T3_k20 | 5 | 5 | 4 | 5 | 7 |
| T1_k2 | 7 | 7 | 4 | 5 | 5 |
| T1_k4 | 7 | 7 | 4 | 5 | 5 |
| T1_k6 | 7 | 7 | 4 | 5 | 5 |
| T1_k8 | 7 | 7 | 4 | 5 | 5 |
| C2 | 2 | 3 | 4 | 5 | 2 |
| C2_k1 | 2 | 3 | 4 | 5 | 2 |
| C1 | 7 | 5 | 4 | 6 | 7 |


GPU-hours, failed attempts included: 41.16.
