# Synthetic rerun: did the current path-embedding code fix the three weaknesses?

The old results used code from 21–24 October, before `6e95f62`. This rerun uses the current code on the same datasets, with 3 seeds per setting.

## Pass rules (fixed before the runs)

Score: test accuracy, median over seeds 0, 1 and 2. Chance is 0.50.

- **PASS**: at least trivial + 0.10, and at least 0.75.
- **WEAK**: at least trivial + 0.03.
- **FAIL**: anything lower.

The trivial score is what a simple shortcut reaches, for example reading one end edge of the path. A weakness is *fixed* if every k passes, *not fixed* if every k fails, and *partly fixed* otherwise.

| task | k | trivial | WEAK from | PASS from |
|---|---|---|---|---|
| Edge order (task 4b) | 2 | 0.75 | 0.78 | 0.85 |
| Edge order (task 4b) | 5 | 0.69 | 0.72 | 0.79 |
| Edge order (task 4b) | 10 | 0.60 | 0.63 | 0.75 |
| Position lookup (task 5) | 2 | 0.75 | 0.78 | 0.85 |
| Position lookup (task 5) | 5 | 0.65 | 0.68 | 0.75 |
| Tied shortest paths (task 7 invariant) | 5 | 0.65 | 0.68 | 0.75 |

**Incomplete: 35 of 36 runs finished.** Medians over fewer than 3 seeds are marked.

## Verdicts

### Edge order (task 4b)

- Plain path embeddings: **partly fixed**.
- With `--path_pool attn`: **not fixed**.
- Best version: **plain** (`--path_pool attn` changes the median by -0.031, averaged over k).
- Memorising (did not pass, and train accuracy at least 0.15 above test): k2 plain, k2 attn, k5 plain, k5 attn, k10 plain, k10 attn.

### Position lookup (task 5)

- Plain path embeddings: **partly fixed**.
- With `--path_pool attn`: **partly fixed**.
- Best version: **`--path_pool attn`** (`--path_pool attn` changes the median by +0.080, averaged over k).
- Memorising (did not pass, and train accuracy at least 0.15 above test): k2 plain, k5 plain, k5 attn.

### Tied shortest paths (task 7 invariant)

- Plain path embeddings: **not fixed**.
- With `--path_ties uniform`: **not fixed**.
- Best version: **`--path_ties uniform`** (`--path_ties uniform` changes the median by +0.070, averaged over k).
- Memorising (did not pass, and train accuracy at least 0.15 above test): k5 plain, k5 ties.

## Recommended official version

**Official version: plain path embeddings + `--path_ties uniform`.**

- `--path_pool attn`: no clear gain (order: no, lookup: helps, and it hurts one of them).
- `--path_ties uniform`: clearly helps on tied paths. On trees it changes nothing, because every path is unique.
- Rule: an option is recommended if it raises the median by at least 0.03 on average over k and lowers it by that much at no k.

## Results

Old = the `path_only` run on the same dataset: one seed, code before `6e95f62`, random global heads on.

| task | k | version | seed 0 | seed 1 | seed 2 | **median** | result | median train | path gates, layers 1–4 | old test | old train |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4b | 2 | plain path embeddings | 0.846 | 0.932 | 0.706 | **0.846** | WEAK | 1.000 | 0.184 / 0.145 / 0.148 / 0.326 | 0.510 | 0.981 |
| 4b | 2 | + --path_pool attn | 0.882 | 0.768 | 0.752 | **0.768** | FAIL | 0.998 | 0.149 / 0.098 / 0.162 / 0.245 | 0.510 | 0.981 |
| 4b | 5 | plain path embeddings | 0.664 | 0.634 | 0.674 | **0.664** | FAIL | 0.985 | 0.122 / 0.197 / 0.189 / 0.187 | 0.604 | 0.880 |
| 4b | 5 | + --path_pool attn | 0.640 | 0.712 | 0.654 | **0.654** | FAIL | 0.915 | 0.110 / 0.139 / 0.125 / 0.151 | 0.604 | 0.880 |
| 4b | 10 | plain path embeddings | 0.604 | 0.608 | 0.596 | **0.604** | FAIL | 0.991 | 0.119 / 0.173 / 0.136 / 0.184 | 0.608 | 0.822 |
| 4b | 10 | + --path_pool attn | 0.592 | 0.618 | 0.600 | **0.600** | FAIL | 0.882 | 0.128 / 0.106 / 0.132 / 0.105 | 0.608 | 0.822 |
| 5 | 2 | plain path embeddings | 0.782 | 0.770 | 0.886 | **0.782** | WEAK | 1.000 | 0.194 / 0.212 / 0.228 / 0.112 | 0.646 | 0.881 |
| 5 | 2 | + --path_pool attn | 0.924 | 0.944 | 0.928 | **0.928** | PASS | 1.000 | 0.171 / 0.204 / 0.120 / 0.158 | 0.646 | 0.881 |
| 5 | 5 | plain path embeddings | 0.578 | 0.560 | 0.558 | **0.560** | FAIL | 0.979 | 0.145 / 0.137 / 0.116 / 0.238 | 0.562 | 0.925 |
| 5 | 5 | + --path_pool attn | 0.570 | 0.580 | – | **0.575** (2 of 3) | FAIL | 0.925 | 0.136 / 0.151 / 0.151 / 0.179 | 0.562 | 0.925 |
| 7 invariant | 5 | plain path embeddings | 0.584 | 0.610 | 0.562 | **0.584** | FAIL | 0.964 | 0.121 / 0.152 / 0.237 / 0.132 | 0.586 | 0.965 |
| 7 invariant | 5 | + --path_ties uniform | 0.604 | 0.654 | 0.714 | **0.654** | FAIL | 0.917 | 0.117 / 0.036 / 0.183 / 0.147 | 0.586 | 0.965 |

Path gates are absolute values, median over seeds. They start at 0, and a value near 0 means the path term is unused. Train accuracy is measured with dropout on, at the epoch with the best validation accuracy.

## Time

18.91 GPU-hours used, failed and stopped attempts included (cap 24). Runs shared GPUs with other jobs, so times are rough.

| task and k | version | min per run | sec per epoch | epochs run | peak GPU memory |
|---|---|---|---|---|---|
| 4b_k2 | plain | 33.7 | 23.5 | 82, 87, 87 | 11.8 GB |
| 4b_k2 | attn | 38.6 | 30.3 | 71, 71, 89 | 16.9 GB |
| 4b_k5 | plain | 18.0 | 22.8 | 54, 29, 58 | 11.8 GB |
| 4b_k5 | attn | 21.3 | 28.0 | 35, 67, 34 | 16.8 GB |
| 4b_k10 | plain | 21.9 | 24.7 | 31, 62, 68 | 11.8 GB |
| 4b_k10 | attn | 20.0 | 29.7 | 57, 30, 35 | 16.8 GB |
| 5_k2 | plain | 29.3 | 22.3 | 76, 71, 85 | 11.9 GB |
| 5_k2 | attn | 39.8 | 29.5 | 69, 97, 80 | 17.0 GB |
| 5_k5 | plain | 17.8 | 22.2 | 52, 50, 40 | 11.9 GB |
| 5_k5 | attn | 30.7 | 26.0 | 100, 37 | 17.0 GB |
| 7inv_k5 | plain | 17.6 | 21.7 | 71, 31, 46 | 11.2 GB |
| 7inv_k5 | ties | 94.7 | 121.8 | 39, 34, 75 | 13.5 GB |

## Settings

As in the old `path_only` runs: hidden_dim 64, num_heads 8, num_layers 4, ffn_ratio 4.0, dropout 0.1, hop_mode contiguous, num_global_heads 0, lr 0.001, lr_min 1e-06, weight_decay 0.0003, warmup_ratio 0.01, lr_scheduler cosine, grad_clip 5.0, batch_size 128, max_epochs 100, patience 20, mixed precision on; max_hops 42 (4b_k2), 40 (4b_k5), 40 (4b_k10), 43 (5_k2), 43 (5_k5), 26 (7inv_k5).

What differs from the old runs: the code version, the listed option, 3 seeds instead of 1, and random global heads off (old probability 0.05).

**Data.** "Same graphs" means the regenerated dataset has the old one's label threshold and graph statistics. Even with random global heads off, the model lets a head attend everywhere in a graph that has no pair at that head's distances; the old code did the same.

| dataset | same graphs as before | training graphs with such a head |
|---|---|---|
| t4b_tree_n200_d4_k2_e8_noise0.0_decauto | yes | 22% |
| t4b_tree_n200_d4_k5_e8_noise0.0_decauto | yes | 17% |
| t5_tree_n200_d4_k2_e8_noise0.0_decauto | yes | 26% |
| t7_grid_n200_d4_k5_e8_noise0.0_decauto_invariant | yes | 0% |
| t4b_tree_n200_d4_k10_e8_noise0.0_decauto | yes | 16% |
| t5_tree_n200_d4_k5_e8_noise0.0_decauto | yes | 27% |

## Older binding-test results on this machine

None found under the home folder.
