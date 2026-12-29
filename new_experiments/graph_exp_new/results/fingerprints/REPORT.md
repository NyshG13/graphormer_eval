# Signal fingerprints: which channels do the trained models rely on?

Each row switches one channel of a trained model off at test time. Nothing was retrained. The numbers are the score lost, as a percentage of the gap between the unchanged model and a trivial baseline: 0 = no loss, 100 = as bad as trivial. Mean ± standard deviation over seeds.

## Fingerprint

| channel | Cora (Planetoid) | Cora (60/20/20) |
|---|---|---|
| heads: self only | 0.4 ± 0.4 | 0.3 ± 0.4 |
| heads: hop 1 | 3.9 ± 1.2 | 3.5 ± 1.3 † |
| heads: hop 2 | -0.0 ± 1.3 | 0.5 ± 1.4 |
| heads: hop 3-5 | -0.3 ± 0.7 | 0.5 ± 0.6 |
| messages: self only | 3.1 ± 0.5 | 1.6 ± 1.5 |
| messages: hop 1 | 2.0 ± 0.6 | 2.6 ± 1.0 |
| messages: hop 2 | 0.3 ± 1.4 | 0.8 ± 1.4 |
| messages: hop 3-5 | -0.2 ± 0.6 | 0.5 ± 0.7 |
| node features | 125.4 ± 1.9 † | 117.5 ± 3.3 † |
| text: title + abstract | 13.6 ± 2.9 | 117.5 ± 3.3 † |
| text: LLM explanation | 26.7 ± 4.7 † | n/a |
| 2-hop GCN branch | -0.0 ± 0.1 | 0.0 ± 0.1 |
| MERW | n/a | n/a |
| LapPE | n/a | n/a |
| degree scaler | n/a | n/a |

- Channels are set to zero; node and text features are shuffled over all test nodes (mean of 3 shuffles).
- n/a: the model does not have this channel.
- †: replacing the channel by its test-set mean gives a result more than 10 points away, so read that cell with care (table below).
- **Heads** rows switch whole heads off, grouped by the bin that holds most of the head's hops. A head that covers several bins equally is listed as mixed.
- **Messages** rows remove what restricted heads receive from nodes at that exact distance, whichever head carries it. They are the cleaner view of distance.
- Drops do not add up: channels overlap, and later layers can make up for a loss.

![Fingerprint heatmap](figures/fingerprint.png)

## Profiles

A model *relies* on a channel when every version of off costs at least 10% of the gap. This rule was fixed before the runs.

- **Cora (Planetoid).** Relies mostly on node features (100%). **Disagrees.** Known to depend on text features and near neighbours. Features cost 100%, hop 1-2 attention 2%, the 2-hop GCN branch -0%.
- **Cora (60/20/20).** Relies mostly on text: title + abstract (100%), node features (100%). **Disagrees.** Known to depend on text features and near neighbours. Features cost 100%, hop 1-2 attention 3%, the 2-hop GCN branch 0%.

## Sanity checks

| dataset | model | seeds | recorded | unchanged, re-evaluated | trivial | everything off (zero) | everything off (mean) |
|---|---|---|---|---|---|---|---|
| Cora (Planetoid) | v1, title/abstract + explanation e5 | 10 | 0.8321 ± 0.0070 | 0.8321 ± 0.0070 | 0.3190 ± 0.0000 | 0.1288 ± 0.0680 | 0.3190 ± 0.0000 |
| Cora (60/20/20) | v1, title/abstract e5 | 10 | 0.8890 ± 0.0150 | 0.8890 ± 0.0150 | 0.3022 ± 0.0192 | 0.2853 ± 0.0570 | 0.3022 ± 0.0192 |

- Trivial: 0.5 for PATTERN; the most common test class for Cora; the same score for every graph (AP); the training median (MAE).
- With everything off, graph models still see the number of nodes through sum pooling, so they need not land exactly on trivial. MAE can also end up worse than trivial, because the output is then a constant the model never learned to use.
- A checkpoint is used only if the unchanged model gives its recorded score.

**Not covered: PATTERN, peptides-func, peptides-struct, ZINC** (no usable checkpoint).

**Failed checkpoints:** pattern_s0, pattern_s1, pattern_s2, pattern_s3, struct_s0, struct_s1, struct_s2, struct_s3.

Cora uses the **v1** models. The reported v2 models were saved without weights; v1 has the same architecture and features with slightly different tuning.

## Replaced by the mean instead of zero

| channel | Cora (Planetoid) | Cora (60/20/20) |
|---|---|---|
| heads: self only | 0.0 ± 0.5 | 0.3 ± 0.7 |
| heads: hop 1 | 6.1 ± 4.0 | 14.6 ± 10.8 |
| heads: hop 2 | 0.8 ± 2.2 | 1.9 ± 2.4 |
| heads: hop 3-5 | -0.5 ± 0.8 | 0.6 ± 0.9 |
| messages: self only | 1.9 ± 1.2 | 3.0 ± 2.2 |
| messages: hop 1 | 2.0 ± 1.2 | 4.7 ± 3.3 |
| messages: hop 2 | 0.6 ± 2.0 | 1.7 ± 1.8 |
| messages: hop 3-5 | -0.6 ± 0.5 | 0.6 ± 0.7 |
| node features | 100.0 ± 0.0 | 100.0 ± 0.0 |
| text: title + abstract | 5.8 ± 2.7 | 100.0 ± 0.0 |
| text: LLM explanation | 5.6 ± 5.0 | n/a |
| 2-hop GCN branch | -0.0 ± 0.1 | 0.0 ± 0.1 |

RRWP is a bias on the attention scores, and a constant bias cancels in the softmax, so its mean version equals zero.

## Loss in each dataset's own metric

Positive = worse than the unchanged model.

| channel | Cora (Planetoid) (accuracy) | Cora (60/20/20) (accuracy) |
|---|---|---|
| heads: self only | 0.0021 ± 0.0019 | 0.0015 ± 0.0023 |
| heads: hop 1 | 0.0201 ± 0.0063 | 0.0208 ± 0.0079 |
| heads: hop 2 | -0.0002 ± 0.0068 | 0.0029 ± 0.0082 |
| heads: hop 3-5 | -0.0016 ± 0.0036 | 0.0029 ± 0.0035 |
| messages: self only | 0.0160 ± 0.0027 | 0.0098 ± 0.0088 |
| messages: hop 1 | 0.0100 ± 0.0030 | 0.0153 ± 0.0061 |
| messages: hop 2 | 0.0016 ± 0.0071 | 0.0048 ± 0.0084 |
| messages: hop 3-5 | -0.0011 ± 0.0032 | 0.0031 ± 0.0040 |
| node features | 0.6433 ± 0.0114 | 0.6893 ± 0.0263 |
| text: title + abstract | 0.0699 ± 0.0148 | 0.6893 ± 0.0263 |
| text: LLM explanation | 0.1372 ± 0.0238 | n/a |
| 2-hop GCN branch | -0.0001 ± 0.0003 | 0.0002 ± 0.0006 |

## Learned gates and attention

Averages over seeds.

- **Cora (Planetoid).** |path gate| per layer: n/a. MERW gate and degree-scaler theta2: n/a. GCN branch share of the output: 0.50 (fixed). Attention mass of the restricted heads by distance: self 33%, 1 36%, 2 21%, 3-5 11%.
- **Cora (60/20/20).** |path gate| per layer: n/a. MERW gate and degree-scaler theta2: n/a. GCN branch share of the output: 0.50 (fixed). Attention mass of the restricted heads by distance: self 33%, 1 36%, 2 21%, 3-5 11%.

## One head off at a time

![Cora (Planetoid) heads](figures/heads_cora_pub.png)

**Cora (Planetoid)**

| head | hops | zero | mean |
|---|---|---|---|
| 0 | 0 | 0.4 ± 0.4 | 0.0 ± 0.5 |
| 1 | 0, 1 | 0.4 ± 0.6 | -0.4 ± 0.7 |
| 2 | 0, 1 | 0.7 ± 0.8 | 0.0 ± 0.4 |
| 3 | 0, 1 | 0.4 ± 0.6 | -0.3 ± 0.4 |
| 4 | 0, 1 | 0.2 ± 0.5 | -0.5 ± 0.7 |
| 5 | 0, 2 | -0.6 ± 0.6 | -0.5 ± 0.9 |
| 6 | 0, 2 | -0.6 ± 0.8 | -0.4 ± 1.0 |
| 7 | 0, 3 | -0.3 ± 0.7 | -0.5 ± 0.8 |

![Cora (60/20/20) heads](figures/heads_cora_602020.png)

**Cora (60/20/20)**

| head | hops | zero | mean |
|---|---|---|---|
| 0 | 0 | 0.3 ± 0.4 | 0.3 ± 0.7 |
| 1 | 0, 1 | 0.1 ± 0.7 | 0.1 ± 1.0 |
| 2 | 0, 1 | -0.1 ± 0.6 | -0.1 ± 0.9 |
| 3 | 0, 1 | 0.5 ± 0.8 | 0.2 ± 0.7 |
| 4 | 0, 1 | 0.2 ± 0.6 | 0.2 ± 0.9 |
| 5 | 0, 2 | 0.5 ± 1.0 | 0.6 ± 1.3 |
| 6 | 0, 2 | -0.0 ± 0.7 | 0.2 ± 1.1 |
| 7 | 0, 3 | 0.5 ± 0.6 | 0.6 ± 0.9 |

## How it was run

- Cora (Planetoid): code 0208592, s0/best_Cora.pt, s1/best_Cora.pt, s2/best_Cora.pt, s3/best_Cora.pt, s4/best_Cora.pt, s5/best_Cora.pt, s6/best_Cora.pt, s7/best_Cora.pt, s8/best_Cora.pt, s9/best_Cora.pt; 1 min in total on cuda:0.
- Cora (60/20/20): code 0208592, s0/best_Cora.pt, s1/best_Cora.pt, s2/best_Cora.pt, s3/best_Cora.pt, s4/best_Cora.pt, s5/best_Cora.pt, s6/best_Cora.pt, s7/best_Cora.pt, s8/best_Cora.pt, s9/best_Cora.pt; 1 min in total on cuda:0.
