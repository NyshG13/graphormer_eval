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

## Results

None yet.

## Settings

As in the old `path_only` runs: hidden_dim 64, num_heads 8, num_layers 4, ffn_ratio 4.0, dropout 0.1, hop_mode contiguous, num_global_heads 0, lr 0.001, lr_min 1e-06, weight_decay 0.0003, warmup_ratio 0.01, lr_scheduler cosine, grad_clip 5.0, batch_size 128, max_epochs 100, patience 20, mixed precision on; max_hops 42 (4b_k2), 40 (4b_k5), 40 (4b_k10), 43 (5_k2), 43 (5_k5), 26 (7inv_k5).

What differs from the old runs: the code version, the listed option, 3 seeds instead of 1, and random global heads off (old probability 0.05).
