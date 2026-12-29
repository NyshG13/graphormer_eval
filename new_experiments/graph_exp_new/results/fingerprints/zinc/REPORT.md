# ZINC12k signal fingerprint: which channels does the model rely on?

Each row switches one channel of the trained model off at test time. Nothing was retrained. The loss is the share of the gap between the unchanged model and a trivial predictor (the training mean) that the change costs: 0 = no loss, 100 = as bad as trivial. Lower MAE is better.

## The model

| item | value |
|---|---|
| checkpoint | /home/sajan_rg/graphormer_eval/checkpoints_zinc_v2_adj_on_path_on_softmax/best_ZINC12k.pt |
| code dir | /home/sajan_rg/fingerprint_zinc_v2/code_f34ed95 |
| commit | f34ed95,10862c5,c794823 |
| params | 226281 |
| hop sets | [[0, 1, 2], [0, 3, 4], [0, 5], None] |
| epoch | 349 |
| checkpoint best epoch | 349 |
| checkpoint best val | 0.14296581176662584 |
| checkpoint best test | 0.10413206643052399 |
| recorded val | 0.14296581176662584 |
| recorded test | 0.10413206643052399 |
| device | cuda |
| torch | 1.13.1 |
| unchanged, re-evaluated | val 0.1430, test 0.1041 |
| trivial (training mean) | test 1.5768 |
| random_global_prob | 0.1, train-time only (the model applies it under `self.training`; evaluation ran in eval mode) |

## Fingerprint

| channel | test MAE | loss (% of gap) | mean instead of zero |
|---|---|---|---|
| path term, whole | 1.3008 | 81.3 | 207.6 |
| path term, content only (distance kept) | 2.3885 | 155.1 | 91.5 |
| path term, bond content | 1.2598 | 78.5 | 46.3 |
| adjacency-power blend | 0.5086 | 27.5 | 27.5 |
| node (atom) features | 2.0321 | 130.9 | 114.7 |
| node (atom) features, shuffled | 1.9573 ± 0.0103 | 125.8 | n/a |
| heads: hops 1-2 head | 0.9993 | 60.8 | 37.6 |
| heads: hops 3-4 head | 0.2823 | 12.1 | 13.2 |
| heads: hop 5 head | 0.1682 | 4.3 | 6.1 |
| heads: global head | 0.4186 | 21.4 | 13.9 |

- Channels are set to zero; the mean column replaces the channel by its mean over the test set instead, as a check. Atom types are shuffled over all test nodes (mean ± standard deviation of 3 shuffles).
- Drops do not add up: channels overlap, and later layers can make up for a loss.
- The adjacency-power blend row removes the score term only. The hop masks themselves are still built from powers of the adjacency matrix (`--mask_type adj_power`), which cannot be switched off without changing which nodes each head sees. A constant bias cancels inside the softmax, so its mean column equals its zero column.
- Bonds enter this model **only** through the path embeddings (`--use_edge_features` and `--use_edge_bias` are both off), so the bond-content row is the whole bond signal.

## Heads

Head 0 covers hops 1-2, head 1 hops 3-4, head 2 hop 5, head 3 is the global head; every restricted head also attends to the node itself.

| channel | test MAE | loss (% of gap) | mean instead of zero |
|---|---|---|---|
| heads: hops 1-2 head | 0.9993 | 60.8 | 37.6 |
| heads: hops 3-4 head | 0.2823 | 12.1 | 13.2 |
| heads: hop 5 head | 0.1682 | 4.3 | 6.1 |
| heads: global head | 0.4186 | 21.4 | 13.9 |

### One layer at a time

| layer | head 0 | head 1 | head 2 | head 3 |
|---|---|---|---|---|
| 0 | 3.8 | 0.6 | 0.2 | 0.9 |
| 1 | 0.3 | 0.4 | 0.5 | 0.8 |
| 2 | 0.5 | 0.1 | 0.1 | 0.4 |
| 3 | 0.2 | 0.4 | -0.1 | 0.2 |
| 4 | 0.6 | -0.1 | 0.4 | 0.3 |
| 5 | 0.3 | 0.6 | 0.4 | 0.2 |
| 6 | 0.5 | 0.3 | 0.4 | 1.2 |
| 7 | 1.0 | 1.1 | 0.3 | 4.5 |

Values are the loss in % of the gap, with that head switched off in that layer only.

## Sanity checks

| channel | test MAE | loss (% of gap) | mean instead of zero |
|---|---|---|---|
| nothing off | 0.1041 | 0.0 | n/a |
| everything off | 6.3902 | 426.8 | 260.0 |

## Profile

A model *relies* on a channel when both versions of off cost at least 10% of the gap. The rule was fixed before the runs.

- **Relies on:** path term, whole, path term, content only (distance kept), path term, bond content, adjacency-power blend, node (atom) features, node (atom) features, shuffled, heads: hops 1-2 head, heads: hops 3-4 head, heads: global head.
- **Hardly uses:** heads: hop 5 head.

### Against chemistry expectations

ZINC12k asks for constrained solubility, which is built from a molecule's atoms, its ring count and its synthetic accessibility. So atom identity and short-range bonding should matter most, rings (short cycles, i.e. the exact path structure) should matter, and very long paths should matter least. Read the table above against that: a large loss for atom types and for the near-hop heads agrees with it; a large loss for the path term says the model reads bonds and path shape rather than distance alone; a small loss for the hop-5 head says little of the signal sits at that range.

## Learned path gates and attention shares

| layer | gate g | head | hops | \|k\| | \|P\| | \|gP\|/\|k\| | out share | Pv/out |
|---|---|---|---|---|---|---|---|---|
| 0 | -0.900 | 0 | [0, 1, 2] | 1.730 | 8.239 | 4.287 | 0.330 | 0.885 |
| 0 | -0.900 | 1 | [0, 3, 4] | 1.163 | 6.676 | 5.166 | 0.207 | 0.969 |
| 0 | -0.900 | 2 | [0, 5] | 1.586 | 7.069 | 4.014 | 0.295 | 0.991 |
| 0 | -0.900 | 3 | GLOBAL | 1.982 | 6.420 | 2.916 | 0.168 | 0.918 |
| 1 | 0.933 | 0 | [0, 1, 2] | 1.588 | 8.239 | 4.840 | 0.385 | 1.037 |
| 1 | 0.933 | 1 | [0, 3, 4] | 1.465 | 6.676 | 4.251 | 0.207 | 0.993 |
| 1 | 0.933 | 2 | [0, 5] | 1.820 | 7.069 | 3.622 | 0.250 | 0.966 |
| 1 | 0.933 | 3 | GLOBAL | 1.783 | 6.420 | 3.359 | 0.158 | 1.075 |
| 2 | -0.831 | 0 | [0, 1, 2] | 2.537 | 8.239 | 2.698 | 0.373 | 1.025 |
| 2 | -0.831 | 1 | [0, 3, 4] | 2.257 | 6.676 | 2.457 | 0.203 | 0.960 |
| 2 | -0.831 | 2 | [0, 5] | 2.389 | 7.069 | 2.458 | 0.252 | 1.022 |
| 2 | -0.831 | 3 | GLOBAL | 3.269 | 6.420 | 1.631 | 0.171 | 1.056 |
| 3 | 0.805 | 0 | [0, 1, 2] | 3.908 | 8.239 | 1.697 | 0.314 | 0.951 |
| 3 | 0.805 | 1 | [0, 3, 4] | 4.330 | 6.676 | 1.241 | 0.249 | 0.962 |
| 3 | 0.805 | 2 | [0, 5] | 3.262 | 7.069 | 1.744 | 0.280 | 0.987 |
| 3 | 0.805 | 3 | GLOBAL | 4.095 | 6.420 | 1.262 | 0.157 | 1.027 |
| 4 | 0.854 | 0 | [0, 1, 2] | 3.506 | 8.239 | 2.007 | 0.322 | 1.102 |
| 4 | 0.854 | 1 | [0, 3, 4] | 4.576 | 6.676 | 1.246 | 0.258 | 0.935 |
| 4 | 0.854 | 2 | [0, 5] | 4.032 | 7.069 | 1.497 | 0.231 | 0.951 |
| 4 | 0.854 | 3 | GLOBAL | 4.892 | 6.420 | 1.121 | 0.189 | 1.037 |
| 5 | 0.875 | 0 | [0, 1, 2] | 4.018 | 8.239 | 1.794 | 0.323 | 0.916 |
| 5 | 0.875 | 1 | [0, 3, 4] | 4.710 | 6.676 | 1.241 | 0.242 | 0.947 |
| 5 | 0.875 | 2 | [0, 5] | 4.355 | 7.069 | 1.421 | 0.246 | 0.956 |
| 5 | 0.875 | 3 | GLOBAL | 4.160 | 6.420 | 1.351 | 0.190 | 0.901 |
| 6 | -0.979 | 0 | [0, 1, 2] | 4.839 | 8.239 | 1.667 | 0.306 | 0.920 |
| 6 | -0.979 | 1 | [0, 3, 4] | 6.208 | 6.676 | 1.053 | 0.251 | 0.882 |
| 6 | -0.979 | 2 | [0, 5] | 4.759 | 7.069 | 1.454 | 0.232 | 0.933 |
| 6 | -0.979 | 3 | GLOBAL | 4.950 | 6.420 | 1.270 | 0.211 | 0.965 |
| 7 | -1.014 | 0 | [0, 1, 2] | 5.296 | 8.239 | 1.577 | 0.285 | 0.901 |
| 7 | -1.014 | 1 | [0, 3, 4] | 4.966 | 6.676 | 1.363 | 0.253 | 0.846 |
| 7 | -1.014 | 2 | [0, 5] | 4.757 | 7.069 | 1.506 | 0.249 | 0.887 |
| 7 | -1.014 | 3 | GLOBAL | 4.929 | 6.420 | 1.320 | 0.212 | 0.794 |

Same quantities as the training log's diagnostics, over 10 test batches. g is the per-layer gate on the path term; out share is the head's share of the attention output's norm; Pv/out is the share of that output carried by the path term.

![fingerprint](figures/fingerprint.png)

Generated by `scripts/fingerprint_v2/fingerprint_v2.py` (VERSION 1), evaluation only.
