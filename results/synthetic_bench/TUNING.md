# Tuning (phase 4)

One level per task, one seed, 8 configurations per model, the same 8 on every task. Chosen by validation accuracy, ties by validation loss. Test accuracy was not used and is not shown. Configuration 0 is the pilot's run.

160 of 160 runs finished.

## C1

| model | chosen configuration | val | default val | range over 8 | parameters |
|---|---|---|---|---|---|
| Ours | 7: 2 distances per head (11 heads), dropout 0.1, lr 0.002, wd 0.0003 | 0.982 | 0.982 | 0.979-0.982 | 429,093 |
| GatedGCN | 5: 20 layers of 62, dropout 0.2, lr 0.001, wd 0.01 | 0.980 | 0.974 | 0.973-0.980 | 404,675 |
| GPS + RWSE | 4: RWSE 16, 6 layers, attention dropout 0.5, dropout 0.2, lr 0.001, wd 0.01 | 0.985 | 0.964 | 0.958-0.985 | 337,801 |
| GRIT + RRWP | 6: RRWP 16, attention dropout 0.2, dropout 0.0, lr 0.001, wd 1e-05 | 0.985 | 0.975 | 0.975-0.985 | 478,273 |
| Graphormer | 7: path edges up to 20, dropout 0.1, 12 layers, lr 0.001, wd 0.1 | 0.986 | 0.968 | 0.968-0.986 | 493,937 |

## C2

| model | chosen configuration | val | default val | range over 8 | parameters |
|---|---|---|---|---|---|
| Ours | 2: contiguous blocks (8 heads), dropout 0.1, lr 0.001, wd 0.0003 | 0.953 | 0.947 | 0.933-0.953 | 429,093 |
| GatedGCN | 3: 12 layers of 80, dropout 0.2, lr 0.001, wd 0.01 | 0.736 | 0.732 | 0.712-0.736 | 407,281 |
| GPS + RWSE | 4: RWSE 16, 6 layers, attention dropout 0.5, dropout 0.2, lr 0.001, wd 0.01 | 0.951 | 0.734 | 0.717-0.951 | 337,801 |
| GRIT + RRWP | 5: RRWP 24, attention dropout 0.2, dropout 0.1, lr 0.001, wd 0.01 | 0.954 | 0.740 | 0.731-0.954 | 479,297 |
| Graphormer | 2: path edges up to 20, dropout 0.0, 12 layers, lr 0.0005, wd 0.01 | 0.982 | 0.978 | 0.971-0.982 | 493,937 |

## T1_k6

| model | chosen configuration | val | default val | range over 8 | parameters |
|---|---|---|---|---|---|
| Ours | 7: 2 distances per head (11 heads), dropout 0.1, lr 0.002, wd 0.0003 | 0.986 | 0.978 | 0.977-0.986 | 429,093 |
| GatedGCN | 0: 12 layers of 80, dropout 0.0, lr 0.001, wd 0 (default) | 0.536 | 0.536 | 0.508-0.536 | 407,281 |
| GPS + RWSE | 4: RWSE 16, 6 layers, attention dropout 0.5, dropout 0.2, lr 0.001, wd 0.01 | 0.552 | 0.533 | 0.521-0.552 | 337,801 |
| GRIT + RRWP | 4: RRWP 16, attention dropout 0.2, dropout 0.2, lr 0.0005, wd 0.01 | 0.549 | 0.530 | 0.525-0.549 | 478,273 |
| Graphormer | 5: path edges up to 5, dropout 0.1, 12 layers, lr 0.0005, wd 0.01 | 0.994 | 0.982 | 0.982-0.994 | 493,937 |

## T3_k10

| model | chosen configuration | val | default val | range over 8 | parameters |
|---|---|---|---|---|---|
| Ours | 5: contiguous blocks (8 heads), dropout 0.2, lr 0.0005, wd 0.01 | 0.976 | 0.967 | 0.962-0.976 | 429,093 |
| GatedGCN | 6: 20 layers of 62, dropout 0.1, lr 0.0005, wd 0 | 0.543 | 0.525 | 0.515-0.543 | 404,675 |
| GPS + RWSE | 6: RWSE 16, 6 layers, attention dropout 0.1, dropout 0.0, lr 0.001, wd 1e-05 | 0.533 | 0.529 | 0.520-0.533 | 337,801 |
| GRIT + RRWP | 5: RRWP 24, attention dropout 0.2, dropout 0.1, lr 0.001, wd 0.01 | 0.664 | 0.593 | 0.593-0.664 | 479,297 |
| Graphormer | 6: path edges up to 20, dropout 0.0, 6 layers, lr 0.0005, wd 0.01 | 0.557 | 0.528 | 0.528-0.557 | 492,657 |

## Which head layout wins for our model

Best validation accuracy per layout (3, 3 and 2 configurations). With 1,000 validation graphs, differences below about 0.02 are noise.

| level | single (21 heads) | 2 distances per head (11 heads) | contiguous blocks (8 heads) | winner |
|---|---|---|---|---|
| C1 | 0.982 | 0.982 | 0.982 | 2 distances per head (11 heads) |
| C2 | 0.947 | 0.945 | 0.953 | contiguous blocks (8 heads) |
| T1_k6 | 0.984 | 0.986 | 0.979 | 2 distances per head (11 heads) |
| T3_k10 | 0.967 | 0.972 | 0.976 | contiguous blocks (8 heads) |

GPU-hours, failed attempts included: 26.04.
