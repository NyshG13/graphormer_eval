# Synthetic benchmark: pilot

One seed, default configurations, 2,000 training graphs. Test accuracy at the epoch with the best validation accuracy. With 2,000 test graphs one accuracy has a standard error of about 0.01, and seeds are not repeated here, so this table checks the setup; it does not rank the models.

## Test accuracy

| model | C1 | C2 | T1_k2 | T1_k6 | T3_k5 | T3_k10 |
|---|---|---|---|---|---|---|
| *best shortcut* | *0.844* | *0.752* | *0.599* | *0.627* | *0.736* | *0.696* |
| Ours | 0.987 | 0.926 | 0.971 | 0.972 | 0.964 | 0.967 |
| GatedGCN | 0.974 | 0.710 | 0.952 | 0.502 | 0.519 | 0.502 |
| GPS + RWSE | 0.961 | 0.728 | 0.892 | 0.507 | 0.499 | 0.518 |
| GRIT + RRWP | 0.965 | 0.751 | 0.980 | 0.505 | 0.645 | 0.587 |
| Graphormer | 0.975 | 0.963 | 0.983 | 0.979 | 0.550 | 0.509 |

Training accuracy (evaluation mode, same weights); far above test = memorising.

| model | C1 | C2 | T1_k2 | T1_k6 | T3_k5 | T3_k10 |
|---|---|---|---|---|---|---|
| Ours | 1.000 | 1.000 | 0.999 | 1.000 | 1.000 | 1.000 |
| GatedGCN | 1.000 | 0.847 | 1.000 | 0.959 | 0.967 | 0.664 |
| GPS + RWSE | 1.000 | 0.759 | 1.000 | 0.739 | 0.962 | 0.984 |
| GRIT + RRWP | 0.997 | 0.761 | 0.999 | 0.669 | 0.916 | 0.785 |
| Graphormer | 1.000 | 0.987 | 1.000 | 1.000 | 1.000 | 0.601 |

The best shortcut knows the hidden weights but not the planted structure.

## Controls

Rule, fixed before the runs: a model passes if it closes at least half of the gap between the best shortcut and 1.

| model | C1 | C2 |
|---|---|---|
| Ours | PASS (0.987, needs 0.922) | PASS (0.926, needs 0.876) |
| GatedGCN | PASS (0.974, needs 0.922) | FAIL (0.710, needs 0.876) |
| GPS + RWSE | PASS (0.961, needs 0.922) | FAIL (0.728, needs 0.876) |
| GRIT + RRWP | PASS (0.965, needs 0.922) | FAIL (0.751, needs 0.876) |
| Graphormer | PASS (0.975, needs 0.922) | PASS (0.963, needs 0.876) |

**Not passed: GatedGCN on C2, GPS + RWSE on C2, GRIT + RRWP on C2. Check these before tuning.**

## Shared loop against the official script

GPS on C2, same configuration and seed: official GraphGPS main.py 0.720 (100 epochs), shared loop 0.728 (32 epochs). Difference +0.008: similar (within 0.03).

## Cost

| model | parameters | sec/epoch (median, min-max over levels) | peak GPU memory | epochs run | min per run |
|---|---|---|---|---|---|
| Ours | 391,445 | 8.0 (7.6-8.1) | 1.8 GB | 50-100 | 10.8 |
| GatedGCN | 407,281 | 5.3 (4.7-5.3) | 0.2 GB | 33-73 | 4.6 |
| GPS + RWSE | 337,921 | 6.5 (5.8-6.5) | 0.2 GB | 32-100 | 6.7 |
| GRIT + RRWP | 478,913 | 23.4 (23.3-24.1) | 9.4 GB | 32-80 | 19.4 |
| Graphormer | 493,937 | 13.7 (13.6-14.6) | 0.9 GB | 43-100 | 18.0 |

GPU-hours used by the pilot stage, failed attempts included: 6.16.

## Estimated GPU-hours for phases 4 and 5

From each model's mean pilot run time. Deeper or wider tuning configurations cost more, so the real total is probably higher. T2 is optional and listed apart.

| model | hours per run | phase 4 (4 tasks x 8) | phase 5 (3 seeds) | T2, if wanted |
|---|---|---|---|---|
| Ours | 0.18 | 5.8 | 7.7 | 3.1 |
| GatedGCN | 0.08 | 2.4 | 3.3 | 1.3 |
| GPS + RWSE | 0.11 | 3.6 | 4.7 | 1.9 |
| GRIT + RRWP | 0.32 | 10.3 | 13.8 | 5.5 |
| Graphormer | 0.30 | 9.6 | 12.8 | 5.1 |
| **total** | | **32** | **42** | **17** |
