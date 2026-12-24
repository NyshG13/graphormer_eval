# PATTERN improve: class weights, K=3 heads, RWSE, RRWP, degree scaler

**Reported metric: test weighted accuracy** (the benchmarking-gnns SBM metric: the mean of pattern and non-pattern recall over the whole split), from the model's own predictions (argmax). The best epoch of R1-R5 is chosen by **val weighted accuracy only**; test is evaluated once, on that epoch. (EXP 1, the base, chose by plain val accuracy, as vanilla_pemb did.)

**Diagnostics**, for every run: AUROC (how well the pattern probability ranks pattern nodes above the others; it does not depend on any cutoff), the cutoff-tuned weighted accuracy (diagnostic: the cutoff with the best val weighted accuracy, applied unchanged to test; not a result to compare with papers), the predicted-pattern share, pattern / non-pattern recall (test) and the learned path gates (absolute values; their sign is arbitrary).

## Stage A: R1 = EXP 1 + class-weighted loss + selection on weighted accuracy

| run | seed(s) | **test weighted acc** | val weighted acc | plain acc (val / test) | AUROC (val / test) | cutoff-tuned weighted acc, diagnostic (val / test) | pattern recall | non-pattern recall | predicted pattern | \|path gates\| (layer 1…4) | params | sec/epoch | best epoch / epochs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| EXP 1 (base, pattern_pemb), seed 0 | 0 | **0.8084** | 0.8074 | 0.9095 / 0.9101 | 0.9420 / 0.9427 | 0.8664 / 0.8679 (cutoff 0.169) | 0.6513 | 0.9654 | 14.3% | 0.334 / 0.358 / 0.353 / 0.353 | 226,630 | 44.5 | 21 / 52 |
| EXP 1 (base, pattern_pemb), seed 1 | 1 | **0.8138** | 0.8131 | 0.9096 / 0.9101 | 0.9423 / 0.9431 | 0.8673 / 0.8677 (cutoff 0.151) | 0.6652 | 0.9625 | 14.8% | 0.355 / 0.339 / 0.388 / 0.339 | 226,630 | 44.5 | 41 / 72 |
| **EXP 1 (base, pattern_pemb), mean** | 0,1 | **0.8111 ± 0.0039** | 0.8103 ± 0.0040 | 0.9095 ± 0.0000 / 0.9101 ± 0.0000 | 0.9422 ± 0.0002 / 0.9429 ± 0.0003 | 0.8669 ± 0.0006 / 0.8678 ± 0.0002 | 0.6582 ± 0.0098 | 0.9640 ± 0.0021 | 14.6% | 0.345 / 0.349 / 0.371 / 0.346 | 226,630 | 44.5 | 21 / 52; 41 / 72 |
| R1, seed 0 | 0 | **0.8678** | 0.8667 | 0.8569 / 0.8593 | 0.9422 / 0.9430 | 0.8668 / 0.8679 (cutoff 0.507) | 0.8809 | 0.8547 | 27.5% | 0.368 / 0.395 / 0.398 / 0.343 | 226,630 | 44.9 | 24 / 60 |
| R1, seed 1 | 1 | **0.8678** | 0.8668 | 0.8604 / 0.8625 | 0.9420 / 0.9427 | 0.8668 / 0.8678 (cutoff 0.500) | 0.8759 | 0.8596 | 27.0% | 0.304 / 0.343 / 0.382 / 0.375 | 226,630 | 45.4 | 19 / 60 |
| **R1, mean** | 0,1 | **0.8678 ± 0.0000** | 0.8667 ± 0.0001 | 0.8587 ± 0.0025 / 0.8609 ± 0.0022 | 0.9421 ± 0.0001 / 0.9428 ± 0.0002 | 0.8668 ± 0.0000 / 0.8678 ± 0.0001 | 0.8784 ± 0.0035 | 0.8572 ± 0.0035 | 27.2% | 0.336 / 0.369 / 0.390 / 0.359 | 226,630 | 45.1 | 24 / 60; 19 / 60 |

R1 vs EXP 1, test weighted accuracy (mean of 2 seeds): 0.8678 vs 0.8111 (+0.0567). Stages B and C are still running.

GPU time used: 1.36 GPU-hours (budget 14). Stopping: R1 s0: 60 epochs, best 24, early stopping; R1 s1: 60 epochs, best 19, early stopping.

sec/epoch: one pass over train and val plus one test evaluation; the runs shared GPUs with other jobs, so compare it only roughly.

## Runs

| run | change | adds |
|---|---|---|
| R1 | (a) | class-weighted cross-entropy (--use_pos_weight) and the best epoch by val weighted accuracy (--select_metric weighted_acc) |
| R2 | (b) | hop layout file: 4 heads {1}, 3 heads {2}, 1 global head, K=3 (path embeddings still cover 2-edge paths, L = K-1 = 2) |
| R3 | (c) | RWSE: 16 random-walk return probabilities per node, Linear(16 -> 64) added to the node input |
| R4 | (d) | RRWP: pair features [I, M, ..., M^7], a Linear(8 -> 8 heads) bias on the attention logits in every layer, before the hop mask |
| R5 | (e) | degree scaler after each attention block (identity at init) |

Each run is the one before it plus its change. Training for all of them: up to 100 epochs (cosine over 100), early stopping (patience 30) not before epoch 60; everything else as EXP 1.

Every option that differs from EXP 1:

| option | EXP 1 | R1 | R2 | R3 | R4 | R5 |
|---|---|---|---|---|---|---|
| `cosine_epochs` | 150 | 100 | 100 | 100 | 100 | 100 |
| `degree_scaler` | False | False | False | False | False | True |
| `hop_file` | None | None | 'hops_pattern_k3_8heads.json' | 'hops_pattern_k3_8heads.json' | 'hops_pattern_k3_8heads.json' | 'hops_pattern_k3_8heads.json' |
| `hop_mode` | 'contiguous' | 'contiguous' | 'file' | 'file' | 'file' | 'file' |
| `max_epochs` | 150 | 100 | 100 | 100 | 100 | 100 |
| `max_hops` | 8 | 8 | 3 | 3 | 3 | 3 |
| `rrwp_steps` | 0 | 0 | 0 | 0 | 8 | 8 |
| `rwse_steps` | 0 | 0 | 0 | 16 | 16 | 16 |
| `use_pos_weight` | False | True | True | True | True | True |
| `select_metric` | 'acc' | 'weighted_acc' | 'weighted_acc' | 'weighted_acc' | 'weighted_acc' | 'weighted_acc' |
| `min_epochs` | 0 | 60 | 60 | 60 | 60 | 60 |

### Checks (CPU, before training)

- **Parameters** (budget 500,000): R1 226,630, R2 225,990, R3 227,078, R4 227,366, R5 227,878.
- **Class weights** from `--use_pos_weight` (metrics.compute_class_weights): non-pattern **0.3530**, pattern **1.6470**. They are inverse class frequencies over the training nodes (979,220 non-pattern, 209,900 pattern; pattern share 0.1765), w_c = N / (2 n_c), scaled to mean 1 (expected 0.3530 / 1.6470). The loss is mean over nodes, weighted: sum_i w[y_i] CE_i / sum_i w[y_i], so only their ratio matters (4.665 = n_non-pattern / n_pattern). benchmarking-gnns weights class c by (V - n_c) / V in each batch; with two classes that is the same ratio, from each batch instead of the whole training set.
- **K=3 hop layout**: heads [[0, 1], [0, 1], [0, 1], [0, 1], [0, 2], [0, 2], [0, 2], None] (0 = the node itself, None = global). Graphs with pairs at distance 3 or more: train: 2 graph(s) [3019, 8564], val: 1 graph(s) [1970], test: 0 graph(s) []; 6 such ordered pairs. Only the global head(s) [7] see them: **True**; every other pair is seen by exactly the heads whose hop set holds its distance: **True**. Path embeddings cover 2 levels (paths of up to 2 edges). (In training, the random global-head augmentation of EXP 1 still turns a head global now and then, as before.)
