# Peptides-func signal fingerprint: which channels does the model rely on?

Each row switches one channel of the trained model off at test time. Nothing was retrained. The loss is the share of the gap between the unchanged model and a trivial predictor (each label's frequency in the training split) that the change costs: 0 = no loss, 100 = as bad as trivial. Higher macro AP is better.

## The model

| item | value |
|---|---|
| checkpoint | /home1/sajan_rg/graphormer_eval/checkpoints_func_v2_on_softmax/best_Peptides-func.pt |
| code dir | /home1/sajan_rg/fingerprint_func_v2/code_worktree |
| commit | worktree,HEAD,auto |
| params | 759611 |
| hop sets | [[0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [0, 6], [0, 7], [0, 8], [0, 9], [0, 10], [0, 11], [0, 12], [0, 13], [0, 14], [0, 15], [0, 16], [0, 17], [0, 18], [0, 19], [0, 20], [0, 21], [0, 22], [0, 23], [0, 24], [0, 25], [0, 26], [0, 27], [0, 28], [0, 29], None] |
| epoch | 205 |
| checkpoint best epoch | 205 |
| checkpoint best val | 0.7440415398898549 |
| checkpoint best test | 0.7378890340701878 |
| recorded val | 0.7440415398898549 |
| recorded test | 0.7378890340701878 |
| device | cuda |
| torch | 2.11.0+cu130 |
| metric | macro AP (higher is better) |
| unchanged, re-evaluated | val 0.7440, test 0.7379 |
| trivial (each label's frequency in the training split) | test 0.1647 |
| random_global_prob | 0.0, train-time only (the model applies it under `self.training`; evaluation ran in eval mode) |

## Fingerprint

| channel | test macro AP | loss (% of gap) | mean instead of zero |
|---|---|---|---|
| path term, whole | 0.6371 | 17.6 | 12.3 |
| path term, content only (distance kept) | 0.6588 | 13.8 | 20.7 |
| path term, bond content | 0.7386 | -0.1 | -0.1 |
| node (atom) features | 0.1853 | 96.4 | 88.6 |
| node (atom) features, shuffled | 0.2353 ± 0.0010 | 87.7 | n/a |
| heads: hops 1-2 (2 heads) | 0.7312 | 1.2 | 1.1 |
| heads: hops 3-5 (3 heads) | 0.7186 | 3.4 | 3.1 |
| heads: hops 6-10 (5 heads) | 0.6913 | 8.1 | 7.0 |
| heads: hops 11-20 (10 heads) | 0.5802 | 27.5 | 26.3 |
| heads: hops 21-29 (9 heads) | 0.6244 | 19.8 | 18.5 |
| heads: global head | 0.6969 | 7.2 | 6.6 |

- Channels are set to zero; the mean column replaces the channel by its mean over the test set instead, as a check. Atom types are shuffled over all test nodes (mean ± standard deviation of 3 shuffles).
- Drops do not add up: channels overlap, and later layers can make up for a loss.
- Bonds enter this model **only** through the path embeddings (`--use_edge_features` and `--use_edge_bias` are both off), so the bond-content row is the whole bond signal.
- The output projection is block-diagonal (`--block_diag_out`), so each head writes its own block of the output. Switching a head off zeroes that block, its bias included.

## Heads

Head 0 covers hop 1, head 1 covers hop 2, ..., head 28 covers hop 29; head 29 is the global head; every restricted head also attends to the node itself.

| channel | test macro AP | loss (% of gap) | mean instead of zero |
|---|---|---|---|
| heads: hop 1 head | 0.7350 | 0.5 | 0.5 |
| heads: hop 2 head | 0.7358 | 0.4 | 0.3 |
| heads: hop 3 head | 0.7354 | 0.4 | 0.5 |
| heads: hop 4 head | 0.7351 | 0.5 | 0.6 |
| heads: hop 5 head | 0.7286 | 1.6 | 1.3 |
| heads: hop 6 head | 0.7285 | 1.6 | 1.4 |
| heads: hop 7 head | 0.7284 | 1.7 | 1.2 |
| heads: hop 8 head | 0.7321 | 1.0 | 1.0 |
| heads: hop 9 head | 0.7333 | 0.8 | 0.8 |
| heads: hop 10 head | 0.7306 | 1.3 | 0.9 |
| heads: hop 11 head | 0.7321 | 1.0 | 1.2 |
| heads: hop 12 head | 0.7318 | 1.1 | 0.8 |
| heads: hop 13 head | 0.7326 | 0.9 | 0.7 |
| heads: hop 14 head | 0.7308 | 1.2 | 1.4 |
| heads: hop 15 head | 0.7318 | 1.1 | 0.7 |
| heads: hop 16 head | 0.7303 | 1.3 | 1.0 |
| heads: hop 17 head | 0.7343 | 0.6 | 0.4 |
| heads: hop 18 head | 0.7306 | 1.3 | 1.1 |
| heads: hop 19 head | 0.7331 | 0.8 | 0.6 |
| heads: hop 20 head | 0.7290 | 1.6 | 1.6 |
| heads: hop 21 head | 0.7346 | 0.6 | 0.5 |
| heads: hop 22 head | 0.7332 | 0.8 | 0.7 |
| heads: hop 23 head | 0.7323 | 1.0 | 0.9 |
| heads: hop 24 head | 0.7335 | 0.8 | 0.5 |
| heads: hop 25 head | 0.7320 | 1.0 | 1.2 |
| heads: hop 26 head | 0.7337 | 0.7 | 0.5 |
| heads: hop 27 head | 0.7322 | 1.0 | 1.1 |
| heads: hop 28 head | 0.7315 | 1.1 | 0.5 |
| heads: hop 29 head | 0.7307 | 1.3 | 1.0 |
| heads: global head | 0.6969 | 7.2 | 6.6 |

### Heads by group

Whole groups of heads switched off together.

| channel | test macro AP | loss (% of gap) | mean instead of zero |
|---|---|---|---|
| heads: hops 1-2 (2 heads) | 0.7312 | 1.2 | 1.1 |
| heads: hops 3-5 (3 heads) | 0.7186 | 3.4 | 3.1 |
| heads: hops 6-10 (5 heads) | 0.6913 | 8.1 | 7.0 |
| heads: hops 11-20 (10 heads) | 0.5802 | 27.5 | 26.3 |
| heads: hops 21-29 (9 heads) | 0.6244 | 19.8 | 18.5 |

## Sanity checks

| channel | test macro AP | loss (% of gap) | mean instead of zero |
|---|---|---|---|
| nothing off | 0.7379 | -0.0 | n/a |
| everything off | 0.1542 | 101.8 | 99.8 |

## Profile

A model *relies* on a channel when both versions of off cost at least 10% of the gap. The rule was fixed before the runs.

- **Relies on:** path term, whole, path term, content only (distance kept), node (atom) features, node (atom) features, shuffled, heads: hops 11-20 (10 heads), heads: hops 21-29 (9 heads).
- **Hardly uses:** path term, bond content, heads: hops 1-2 (2 heads), heads: hops 3-5 (3 heads), heads: hops 6-10 (5 heads), heads: global head.

### Against what the dataset is known for

Peptides-func is one of the Long Range Graph Benchmark (LRGB) datasets: the ten peptide function labels are properties of the whole chain, and the benchmark exists to show that models have to carry information over long distances. If that holds here, the heads that read far-apart residues (hops 11-20, 21-29) and the global head should cost more than the near-hop heads. Measured: the near-hop heads (1-5) cost 3% of the gap, the far-hop heads (11-29) 28%, the global head 7%. This agrees with the long-range reading. Peptides-func is also known to be close to reachable by node features alone, so read the atom-feature row next to the attention rows, not instead of them.

## Learned path gates and attention shares

| layer | gate g | head | hops | \|k\| | \|P\| | \|gP\|/\|k\| | out share | Pv/out |
|---|---|---|---|---|---|---|---|---|
| 0 | -0.531 | 0 | [0, 1] | 6.885 | 2.886 | 0.223 | 0.025 | 0.403 |
| 0 | -0.531 | 1 | [0, 2] | 6.456 | 3.740 | 0.308 | 0.027 | 0.515 |
| 0 | -0.531 | 2 | [0, 3] | 6.193 | 3.111 | 0.267 | 0.026 | 0.423 |
| 0 | -0.531 | 3 | [0, 4] | 7.079 | 2.513 | 0.189 | 0.032 | 0.262 |
| 0 | -0.531 | 4 | [0, 5] | 6.215 | 2.608 | 0.223 | 0.035 | 0.259 |
| 0 | -0.531 | 5 | [0, 6] | 6.764 | 3.021 | 0.237 | 0.028 | 0.358 |
| 0 | -0.531 | 6 | [0, 7] | 5.988 | 2.648 | 0.235 | 0.032 | 0.282 |
| 0 | -0.531 | 7 | [0, 8] | 6.572 | 3.879 | 0.313 | 0.037 | 0.358 |
| 0 | -0.531 | 8 | [0, 9] | 6.319 | 2.833 | 0.238 | 0.030 | 0.300 |
| 0 | -0.531 | 9 | [0, 10] | 6.405 | 2.721 | 0.226 | 0.031 | 0.284 |
| 0 | -0.531 | 10 | [0, 11] | 6.789 | 3.144 | 0.246 | 0.037 | 0.269 |
| 0 | -0.531 | 11 | [0, 12] | 6.741 | 4.086 | 0.322 | 0.034 | 0.358 |
| 0 | -0.531 | 12 | [0, 13] | 6.330 | 3.122 | 0.262 | 0.036 | 0.319 |
| 0 | -0.531 | 13 | [0, 14] | 6.478 | 2.284 | 0.187 | 0.039 | 0.197 |
| 0 | -0.531 | 14 | [0, 15] | 6.657 | 4.236 | 0.338 | 0.030 | 0.456 |
| 0 | -0.531 | 15 | [0, 16] | 6.067 | 2.995 | 0.262 | 0.034 | 0.294 |
| 0 | -0.531 | 16 | [0, 17] | 7.084 | 3.108 | 0.233 | 0.034 | 0.332 |
| 0 | -0.531 | 17 | [0, 18] | 6.803 | 3.044 | 0.238 | 0.035 | 0.283 |
| 0 | -0.531 | 18 | [0, 19] | 6.932 | 3.963 | 0.304 | 0.032 | 0.389 |
| 0 | -0.531 | 19 | [0, 20] | 7.020 | 2.152 | 0.163 | 0.039 | 0.182 |
| 0 | -0.531 | 20 | [0, 21] | 6.861 | 2.780 | 0.215 | 0.035 | 0.279 |
| 0 | -0.531 | 21 | [0, 22] | 6.498 | 1.992 | 0.163 | 0.034 | 0.182 |
| 0 | -0.531 | 22 | [0, 23] | 6.509 | 2.877 | 0.235 | 0.037 | 0.268 |
| 0 | -0.531 | 23 | [0, 24] | 6.235 | 2.635 | 0.224 | 0.031 | 0.258 |
| 0 | -0.531 | 24 | [0, 25] | 6.576 | 3.444 | 0.278 | 0.033 | 0.347 |
| 0 | -0.531 | 25 | [0, 26] | 6.910 | 3.379 | 0.260 | 0.029 | 0.411 |
| 0 | -0.531 | 26 | [0, 27] | 7.000 | 3.716 | 0.282 | 0.032 | 0.410 |
| 0 | -0.531 | 27 | [0, 28] | 6.763 | 3.791 | 0.298 | 0.033 | 0.402 |
| 0 | -0.531 | 28 | [0, 29] | 6.241 | 3.740 | 0.318 | 0.033 | 0.392 |
| 0 | -0.531 | 29 | GLOBAL | 5.128 | 11.030 | 1.143 | 0.051 | 0.806 |

Same quantities as the training log's diagnostics, over 10 test batches. g is the per-layer gate on the path term; out share is the head's share of the attention output's norm; Pv/out is the share of that output carried by the path term.

![fingerprint](figures/fingerprint_func.png)

Generated by `scripts/fingerprint_v2/fingerprint_v2.py` (VERSION 2), evaluation only.
