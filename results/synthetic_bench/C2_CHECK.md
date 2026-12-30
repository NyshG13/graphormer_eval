# C2 check (added after the pilot)

In the pilot, GatedGCN, GPS and GRIT missed control C2 (source at distance 5). These runs were added afterwards to find out why. One seed, default configurations.

Rules, fixed before these runs:

- Distance 1 is passed if a model closes at least half of the gap between the best shortcut and 1, as for the other controls.
- More data helps if test accuracy rises by at least 0.05 from 2,000 to 8,000 training graphs. The same bar as above decides whether the task is learned.

## Source at distance 1 (the new node control, C2_k1)

Best shortcut 0.740, needs 0.870.

| model | test | train | result |
|---|---|---|---|
| Ours | 0.965 | 1.000 | PASS |
| GatedGCN | 0.946 | 1.000 | PASS |
| GPS + RWSE | 0.934 | 0.999 | PASS |
| GRIT + RRWP | 0.925 | 0.990 | PASS |
| Graphormer | 0.960 | 1.000 | PASS |

## Source at distance 5 (the original C2, now a long-range test)

Best shortcut 0.752, needs 0.876. The 2,000-graph runs are the pilot's; validation and test graphs are the same.

| model | test, 2,000 graphs | test, 8,000 graphs | train, 8,000 | reading |
|---|---|---|---|---|
| Ours | 0.926 | not run | | |
| GatedGCN | 0.710 | 0.742 | 0.764 | more data does not help |
| GPS + RWSE | 0.728 | 0.954 | 0.981 | learned with more data |
| GRIT + RRWP | 0.751 | 0.984 | 1.000 | learned with more data |
| Graphormer | 0.963 | not run | | |

## Verdict

All five models read the source next to the target, so their input and readout work. What fails at distance 5 is the distance, not the setup.

GPU-hours, failed attempts included: 3.42.
