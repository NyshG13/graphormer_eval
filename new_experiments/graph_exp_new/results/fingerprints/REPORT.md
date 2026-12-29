# Signal fingerprints: which channels do the trained models rely on?

**Status:** done - PATTERN (4 seeds), peptides-struct (4 seeds), ZINC (1 seed), Cora (Planetoid) (10 seeds), Cora (60/20/20) (10 seeds). Missing - peptides-func.

Each row switches one channel of a trained model off at test time. Nothing was retrained. The numbers are the score lost, as a percentage of the gap between the unchanged model and a trivial baseline: 0 = no loss, 100 = as bad as trivial. Mean ± standard deviation over seeds.

## Fingerprint

| channel | PATTERN | peptides-struct | ZINC (1 seed) | Cora (Planetoid) | Cora (60/20/20) |
|---|---|---|---|---|---|
| heads: self only | n/a | n/a | n/a | 0.4 ± 0.4 | 0.3 ± 0.4 |
| heads: hop 1 | 80.8 ± 20.6 | n/a | n/a | 3.9 ± 1.2 | 3.5 ± 1.3 † |
| heads: hop 2 | 3.4 ± 1.3 | n/a | n/a | -0.0 ± 1.3 | 0.5 ± 1.4 |
| heads: hops (mixed) 1-2 | n/a | n/a | 60.8 † | n/a | n/a |
| heads: hops (mixed) 1-3 | n/a | 4.3 ± 2.9 | n/a | n/a | n/a |
| heads: hops (mixed) 3-4 | n/a | n/a | 12.1 | n/a | n/a |
| heads: hop 5 | n/a | n/a | 4.4 | n/a | n/a |
| heads: hop 3-5 | n/a | 3.4 ± 1.5 | n/a | -0.3 ± 0.7 | 0.5 ± 0.6 |
| heads: hop 6-10 | n/a | 3.9 ± 2.5 | n/a | n/a | n/a |
| heads: hop 11+ | n/a | 150.9 ± 27.2 † | n/a | n/a | n/a |
| heads: global | 12.9 ± 9.3 † | n/a | 21.4 | n/a | n/a |
| messages: self only | 0.1 ± 0.1 | 70.3 ± 15.6 † | n/a | 3.1 ± 0.5 | 1.6 ± 1.5 |
| messages: hop 1 | 81.7 ± 19.9 | 0.4 ± 0.2 | n/a | 2.0 ± 0.6 | 2.6 ± 1.0 |
| messages: hop 2 | 3.1 ± 1.2 | 0.6 ± 0.1 | n/a | 0.3 ± 1.4 | 0.8 ± 1.4 |
| messages: hop 3-5 | n/a | 1.6 ± 0.2 | n/a | -0.2 ± 0.6 | 0.5 ± 0.7 |
| messages: hop 6-10 | n/a | 4.9 ± 2.7 | n/a | n/a | n/a |
| messages: hop 11+ | n/a | 48.4 ± 6.6 | n/a | n/a | n/a |
| messages: global head(s) | 12.9 ± 9.3 † | n/a | n/a | n/a | n/a |
| all messages between nodes | 66.4 ± 13.4 † | 67.2 ± 7.2 † | n/a | 11.4 ± 2.4 † | 12.6 ± 2.5 † |
| path term, whole | 82.2 ± 19.2 † | n/a | 81.3 † | n/a | n/a |
| path term, content only | 35.3 ± 35.4 † | n/a | 155.1 † | n/a | n/a |
| edge features (in the path term) | n/a | n/a | 78.5 † | n/a | n/a |
| adjacency-power blend | n/a | n/a | 27.5 | n/a | n/a |
| node features | 1.2 ± 0.2 | 46.9 ± 8.1 † | 125.8 † | 125.4 ± 1.9 † | 117.5 ± 3.3 † |
| text: title + abstract | n/a | n/a | n/a | 13.6 ± 2.9 | 117.5 ± 3.3 † |
| text: LLM explanation | n/a | n/a | n/a | 26.7 ± 4.7 † | n/a |
| RWSE | 86.7 ± 11.7 | n/a | n/a | n/a | n/a |
| RRWP | 0.1 ± 0.1 | n/a | n/a | n/a | n/a |
| 2-hop GCN branch | n/a | n/a | n/a | -0.0 ± 0.1 | 0.0 ± 0.1 |
| MERW | n/a | n/a | n/a | n/a | n/a |
| LapPE | n/a | n/a | n/a | n/a | n/a |
| degree scaler | n/a | n/a | n/a | n/a | n/a |

- Channels are set to zero; node and text features are shuffled over all test nodes (mean of 3 shuffles).
- n/a: the model does not have this channel.
- †: replacing the channel by its test-set mean gives a result more than 10 points away, so read that cell with care (table below).
- **Heads** rows switch whole heads off, grouped by the bin that holds most of the head's hops. A head that covers several bins equally is listed as mixed.
- **Messages** rows remove what restricted heads receive from nodes at that exact distance, whichever head carries it. They are the cleaner view of distance.
- **All messages between nodes** turns off every distance, the global heads (their self part too) and Cora's GCN branch together. Channels can cover for each other one at a time; this row shows whether the model needs its neighbours' content. Neighbours still affect how much weight a node gives itself. The row was added after the first Cora results.
- Drops do not add up: channels overlap, and later layers can make up for a loss.
- **ZINC** has channels the others do not. Bonds reach that model only through the path term (`--use_edge_features` and `--use_edge_bias` are both off), so its edge-features row is the whole bond signal. The adjacency-power blend row removes the score bias only; the hop masks themselves stay. A constant bias cancels inside the softmax, so that row's mean version equals its zero version.

![Fingerprint heatmap](figures/fingerprint.png)

## Profiles

A model *relies* on a channel when every version of off costs at least 10% of the gap. This rule was fixed before the runs.

- **PATTERN.** Relies mostly on path term, whole (82%), RWSE (79%), messages: hop 1 (72%), all messages between nodes (66%). **Agrees.** Known to depend on local structure and degree. Hops 1-2 cost 72%, RWSE/RRWP 79%, global head 13%. Degree has no channel of its own in R7.
- **peptides-struct.** Relies mostly on all messages between nodes (67%), messages: self only (52%), node features (47%), messages: hop 11+ (47%). **Agrees.** Known as long-range (LRGB). Messages from 6 or more hops away cost at most 47% of the gap, from hops 1-2 1%, global head(s) 0%.
- **ZINC.** Relies mostly on node features (115%), path term, content only (92%), path term, whole (81%), edge features (in the path term) (46%). **Agrees.** Known to depend on bonds and rings. Bond types cost 46%, the near-hop head 38%. Rings have no channel of their own, so this test says nothing about them.
- **Cora (Planetoid).** Relies mostly on node features (100%), all messages between nodes (11%). **Disagrees.** Known to depend on text features and near neighbours. Features cost 100%, hop 1-2 attention 2%, the 2-hop GCN branch -0%.
- **Cora (60/20/20).** Relies mostly on text: title + abstract (100%), node features (100%), all messages between nodes (13%). **Disagrees.** Known to depend on text features and near neighbours. Features cost 100%, hop 1-2 attention 3%, the 2-hop GCN branch 0%.

### ZINC

One seed, and run by the separate tool `scripts/fingerprint_v2/fingerprint_v2.py (VERSION 1)` on vitallab1 (code f34ed95, the `train_hop_v2` model, checkpoint `checkpoints_zinc_v2_adj_on_path_on_softmax/best_ZINC12k.pt`, torch 1.13.1 on cuda). Its own full tables, including one head off in one layer at a time, are in [zinc/REPORT.md](zinc/REPORT.md).

Ranked by the smaller of the two versions of off: node features (115%), path term, content only (92%), path term, whole (81%), edge features (in the path term) (46%), heads: hops (mixed) 1-2 (38%), adjacency-power blend (27%), heads: global (14%), heads: hops (mixed) 3-4 (12%), heads: hop 5 (4%). Its own report gives the same numbers; they can differ by 0.1 point here, which is the rounding of the MAEs this table was rebuilt from.

Bonds reach this model only through the path term, so the path rows carry both the bond types and the shape of the path. Removing the path content while keeping its distance costs more than removing the whole term, which says the distance part alone is a bias the rest of the model was fitted against, not a signal it can use. Depth is redundant: switching one head off in one layer only never costs more than 4.5% of the gap, so the eight layers cover for each other.

Every layer gates the path term on (|g| between 0.80 and 1.01) and the term carries 86%-102% of each head's attention output. What changes with depth is its weight against the keys: |gP|/|k| is 4.1 / 4.0 / 2.3 / 1.5 / 1.5 / 1.5 / 1.4 / 1.4 from the first layer to the last, so layers 0-2 are the ones where the path term dominates the content scores; from layer 3 on the keys have grown and the two are comparable.

## Sanity checks

| dataset | model | seeds | recorded | unchanged, re-evaluated | trivial | everything off (zero) | everything off (mean) |
|---|---|---|---|---|---|---|---|
| PATTERN | R7 | 4 | 0.8700 ± 0.0004 | 0.8700 ± 0.0004 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 |
| peptides-struct | Optuna #103 (PART A) | 4 | 0.2531 ± 0.0036 | 0.2531 ± 0.0036 | 0.6428 ± 0.0000 | 1.1156 ± 0.4039 | 0.7019 ± 0.0098 |
| ZINC | train_hop_v2, adj_power + path | 1 | 0.1041 | 0.1041 | 1.5768 | 6.3902 | 3.9332 |
| Cora (Planetoid) | v1, title/abstract + explanation e5 | 10 | 0.8321 ± 0.0070 | 0.8321 ± 0.0070 | 0.3190 ± 0.0000 | 0.1288 ± 0.0680 | 0.3190 ± 0.0000 |
| Cora (60/20/20) | v1, title/abstract e5 | 10 | 0.8890 ± 0.0150 | 0.8890 ± 0.0150 | 0.3022 ± 0.0192 | 0.2853 ± 0.0570 | 0.3022 ± 0.0192 |

- Trivial: 0.5 for PATTERN; the most common test class for Cora; the same score for every graph (AP); the training median for peptides-struct and the training mean for ZINC (MAE).
- With everything off, graph models still see the number of nodes through sum pooling, so they need not land exactly on trivial. MAE can also end up worse than trivial, because the output is then a constant the model never learned to use.
- A checkpoint is used only if the unchanged model gives its recorded score.

**Not covered: peptides-func** (no usable checkpoint).

Cora uses the **v1** models. The reported v2 models were saved without weights; v1 has the same architecture and features with slightly different tuning.

## Replaced by the mean instead of zero

| channel | PATTERN | peptides-struct | ZINC (1 seed) | Cora (Planetoid) | Cora (60/20/20) |
|---|---|---|---|---|---|
| heads: self only | n/a | n/a | n/a | 0.0 ± 0.5 | 0.3 ± 0.7 |
| heads: hop 1 | 72.4 ± 25.1 | n/a | n/a | 6.1 ± 4.0 | 14.6 ± 10.8 |
| heads: hop 2 | 1.7 ± 0.6 | n/a | n/a | 0.8 ± 2.2 | 1.9 ± 2.4 |
| heads: hops (mixed) 1-2 | n/a | n/a | 37.6 | n/a | n/a |
| heads: hops (mixed) 1-3 | n/a | 5.0 ± 3.6 | n/a | n/a | n/a |
| heads: hops (mixed) 3-4 | n/a | n/a | 13.2 | n/a | n/a |
| heads: hop 5 | n/a | n/a | 6.1 | n/a | n/a |
| heads: hop 3-5 | n/a | 4.4 ± 2.3 | n/a | -0.5 ± 0.8 | 0.6 ± 0.9 |
| heads: hop 6-10 | n/a | 4.0 ± 2.1 | n/a | n/a | n/a |
| heads: hop 11+ | n/a | 130.1 ± 23.6 | n/a | n/a | n/a |
| heads: global | 23.0 ± 8.8 | n/a | 14.0 | n/a | n/a |
| messages: self only | 0.1 ± 0.0 | 51.7 ± 11.8 | n/a | 1.9 ± 1.2 | 3.0 ± 2.2 |
| messages: hop 1 | 72.0 ± 25.6 | 0.3 ± 0.1 | n/a | 2.0 ± 1.2 | 4.7 ± 3.3 |
| messages: hop 2 | 1.6 ± 0.6 | 0.5 ± 0.2 | n/a | 0.6 ± 2.0 | 1.7 ± 1.8 |
| messages: hop 3-5 | n/a | 2.5 ± 0.7 | n/a | -0.6 ± 0.5 | 0.6 ± 0.7 |
| messages: hop 6-10 | n/a | 5.7 ± 2.5 | n/a | n/a | n/a |
| messages: hop 11+ | n/a | 46.8 ± 3.8 | n/a | n/a | n/a |
| messages: global head(s) | 23.0 ± 8.8 | n/a | n/a | n/a | n/a |
| all messages between nodes | 78.3 ± 21.4 | 87.1 ± 9.0 | n/a | 30.9 ± 10.4 | 49.4 ± 10.9 |
| path term, whole | 99.3 ± 1.4 | n/a | 207.6 | n/a | n/a |
| path term, content only | 15.7 ± 19.4 | n/a | 91.5 | n/a | n/a |
| edge features (in the path term) | n/a | n/a | 46.3 | n/a | n/a |
| adjacency-power blend | n/a | n/a | 27.5 | n/a | n/a |
| node features | 1.0 ± 0.4 | 156.7 ± 53.3 | 114.7 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| text: title + abstract | n/a | n/a | n/a | 5.8 ± 2.7 | 100.0 ± 0.0 |
| text: LLM explanation | n/a | n/a | n/a | 5.6 ± 5.0 | n/a |
| RWSE | 79.3 ± 11.1 | n/a | n/a | n/a | n/a |
| RRWP | 0.1 ± 0.1 | n/a | n/a | n/a | n/a |
| 2-hop GCN branch | n/a | n/a | n/a | -0.0 ± 0.1 | 0.0 ± 0.1 |

RRWP is a bias on the attention scores, and a constant bias cancels in the softmax, so its mean version equals zero.

## Loss in each dataset's own metric

Positive = worse than the unchanged model.

| channel | PATTERN (weighted accuracy) | peptides-struct (MAE) | ZINC (MAE) | Cora (Planetoid) (accuracy) | Cora (60/20/20) (accuracy) |
|---|---|---|---|---|---|
| heads: self only | n/a | n/a | n/a | 0.0021 ± 0.0019 | 0.0015 ± 0.0023 |
| heads: hop 1 | 0.2990 ± 0.0762 | n/a | n/a | 0.0201 ± 0.0063 | 0.0208 ± 0.0079 |
| heads: hop 2 | 0.0125 ± 0.0049 | n/a | n/a | -0.0002 ± 0.0068 | 0.0029 ± 0.0082 |
| heads: hops (mixed) 1-2 | n/a | n/a | 0.8952 | n/a | n/a |
| heads: hops (mixed) 1-3 | n/a | 0.0166 ± 0.0113 | n/a | n/a | n/a |
| heads: hops (mixed) 3-4 | n/a | n/a | 0.1782 | n/a | n/a |
| heads: hop 5 | n/a | n/a | 0.0641 | n/a | n/a |
| heads: hop 3-5 | n/a | 0.0132 ± 0.0061 | n/a | -0.0016 ± 0.0036 | 0.0029 ± 0.0035 |
| heads: hop 6-10 | n/a | 0.0152 ± 0.0097 | n/a | n/a | n/a |
| heads: hop 11+ | n/a | 0.5887 ± 0.1110 | n/a | n/a | n/a |
| heads: global | 0.0476 ± 0.0342 | n/a | 0.3145 | n/a | n/a |
| messages: self only | 0.0004 ± 0.0003 | 0.2736 ± 0.0584 | n/a | 0.0160 ± 0.0027 | 0.0098 ± 0.0088 |
| messages: hop 1 | 0.3024 ± 0.0735 | 0.0015 ± 0.0008 | n/a | 0.0100 ± 0.0030 | 0.0153 ± 0.0061 |
| messages: hop 2 | 0.0116 ± 0.0045 | 0.0022 ± 0.0004 | n/a | 0.0016 ± 0.0071 | 0.0048 ± 0.0084 |
| messages: hop 3-5 | n/a | 0.0064 ± 0.0008 | n/a | -0.0011 ± 0.0032 | 0.0031 ± 0.0040 |
| messages: hop 6-10 | n/a | 0.0191 ± 0.0106 | n/a | n/a | n/a |
| messages: hop 11+ | n/a | 0.1884 ± 0.0241 | n/a | n/a | n/a |
| messages: global head(s) | 0.0476 ± 0.0342 | n/a | n/a | n/a | n/a |
| all messages between nodes | 0.2456 ± 0.0497 | 0.2620 ± 0.0278 | n/a | 0.0583 ± 0.0124 | 0.0738 ± 0.0154 |
| path term, whole | 0.3040 ± 0.0710 | n/a | 1.1967 | n/a | n/a |
| path term, content only | 0.1304 ± 0.1311 | n/a | 2.2844 | n/a | n/a |
| edge features (in the path term) | n/a | n/a | 1.1557 | n/a | n/a |
| adjacency-power blend | n/a | n/a | 0.4045 | n/a | n/a |
| node features | 0.0043 ± 0.0008 | 0.1831 ± 0.0327 | 1.8532 | 0.6433 ± 0.0114 | 0.6893 ± 0.0263 |
| text: title + abstract | n/a | n/a | n/a | 0.0699 ± 0.0148 | 0.6893 ± 0.0263 |
| text: LLM explanation | n/a | n/a | n/a | 0.1372 ± 0.0238 | n/a |
| RWSE | 0.3208 ± 0.0433 | n/a | n/a | n/a | n/a |
| RRWP | 0.0004 ± 0.0004 | n/a | n/a | n/a | n/a |
| 2-hop GCN branch | n/a | n/a | n/a | -0.0001 ± 0.0003 | 0.0002 ± 0.0006 |

## Learned gates and attention

Averages over seeds.

- **PATTERN.** |path gate| per layer: 0.146 / 0.164 / 0.181 / 0.200 / 0.227 / 0.238 / 0.248 / 0.201. MERW gate and degree-scaler theta2: n/a. Attention mass of the restricted heads by distance: self 2%, 1 56%, 2 42%.
- **peptides-struct.** |path gate| per layer: n/a. MERW gate and degree-scaler theta2: n/a. Attention mass of the restricted heads by distance: self 16%, 1 2%, 2 2%, 3-5 7%, 6-10 11%, 11+ 63%. Restricted heads that act as global heads, because a graph has no pair at their distances (share of graphs): head 6 (7%), head 7 (9%), head 8 (12%), head 9 (14%), head 10 (16%), head 11 (19%), head 12 (21%), head 13 (23%), head 14 (25%), head 15 (27%).
- **ZINC.** |path gate| per layer: 0.900 / 0.933 / 0.831 / 0.805 / 0.854 / 0.875 / 0.979 / 1.014. MERW gate and degree-scaler theta2: n/a. Attention mass of the restricted heads by distance: not measured. Share of each head's attention output carried by the path term, per layer: 0.94 / 1.02 / 1.02 / 0.98 / 1.01 / 0.93 / 0.93 / 0.86; |gP|/|k| per layer: 4.1 / 4.0 / 2.3 / 1.5 / 1.5 / 1.5 / 1.4 / 1.4.
- **Cora (Planetoid).** |path gate| per layer: n/a. MERW gate and degree-scaler theta2: n/a. GCN branch: fixed weight 0.50; its values are 0.006 times the size (RMS) of the last transformer layer's output. Attention mass of the restricted heads by distance: self 33%, 1 36%, 2 21%, 3-5 11%.
- **Cora (60/20/20).** |path gate| per layer: n/a. MERW gate and degree-scaler theta2: n/a. GCN branch: fixed weight 0.50; its values are 0.003 times the size (RMS) of the last transformer layer's output. Attention mass of the restricted heads by distance: self 33%, 1 36%, 2 21%, 3-5 11%.

## One head off at a time

![PATTERN heads](figures/heads_pattern.png)

**PATTERN**

| head | hops | zero | mean |
|---|---|---|---|
| 0 | 0, 1 | 0.4 ± 0.4 | 0.5 ± 0.3 |
| 1 | 0, 1 | 0.6 ± 0.4 | 0.3 ± 0.2 |
| 2 | 0, 1 | 0.4 ± 0.2 | 0.6 ± 0.4 |
| 3 | 0, 1 | 0.4 ± 0.2 | 0.5 ± 0.2 |
| 4 | 0, 2 | 0.5 ± 0.2 | 0.3 ± 0.1 |
| 5 | 0, 2 | 0.6 ± 0.5 | 0.2 ± 0.2 |
| 6 | 0, 2 | 0.3 ± 0.1 | 0.2 ± 0.1 |
| 7 | global | 12.9 ± 9.3 | 23.0 ± 8.8 |

![peptides-struct heads](figures/heads_struct.png)

**peptides-struct**

| head | hops | zero | mean |
|---|---|---|---|
| 0 | 0, 1, 2, 3 | 4.3 ± 2.9 | 5.0 ± 3.6 |
| 1 | 0, 4, 5, 6 | 3.4 ± 1.5 | 4.4 ± 2.3 |
| 2 | 0, 7, 8, 9 | 3.9 ± 2.5 | 4.0 ± 2.1 |
| 3 | 0, 10, 11, 12 | 5.7 ± 4.7 | 7.2 ± 7.4 |
| 4 | 0, 13, 14, 15 | 2.4 ± 0.5 | 2.4 ± 0.6 |
| 5 | 0, 16, 17, 18 | 2.3 ± 0.4 | 2.8 ± 0.7 |
| 6 | 0, 19, 20, 21 | 4.5 ± 3.3 | 4.3 ± 3.2 |
| 7 | 0, 22, 23 | 5.4 ± 9.6 | 5.3 ± 9.2 |
| 8 | 0, 24, 25 | 1.8 ± 0.9 | 1.8 ± 0.9 |
| 9 | 0, 26, 27 | 6.2 ± 5.1 | 5.3 ± 3.5 |
| 10 | 0, 28, 29 | 3.2 ± 2.2 | 3.2 ± 3.3 |
| 11 | 0, 30, 31 | 9.9 ± 15.9 | 9.0 ± 13.5 |
| 12 | 0, 32, 33 | 1.3 ± 0.7 | 1.3 ± 0.5 |
| 13 | 0, 34, 35 | 2.3 ± 1.2 | 2.3 ± 1.0 |
| 14 | 0, 36, 37 | 3.9 ± 1.3 | 4.4 ± 1.1 |
| 15 | 0, 38, 39 | 8.6 ± 1.5 | 8.3 ± 2.1 |

![ZINC heads](figures/heads_zinc.png)

**ZINC**

| head | hops | zero | mean |
|---|---|---|---|
| 0 | 0, 1, 2 | 60.8 | 37.6 |
| 1 | 0, 3, 4 | 12.1 | 13.2 |
| 2 | 0, 5 | 4.4 | 6.1 |
| 3 | global | 21.4 | 14.0 |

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

- PATTERN: code a04d062, checkpoints_pattern_improve_followup/R7_s0.pt, checkpoints_pattern_improve_followup/R7_s1.pt, checkpoints_pattern_improve_followup/R7_s2.pt, checkpoints_pattern_improve_followup/R7_s3.pt; 70 min in total on cuda:0.
- peptides-struct: code 6909918, checkpoints_struct_sparse/A_s0.pt, checkpoints_struct_sparse/A_s1.pt, checkpoints_struct_sparse/A_s2.pt, checkpoints_struct_sparse/A_s3.pt; 154 min in total on cuda:0.
- ZINC: code f34ed95, checkpoints_zinc_v2_adj_on_path_on_softmax/best_ZINC12k.pt; 1 min in total on cuda on vitallab1, with scripts/fingerprint_v2/fingerprint_v2.py (VERSION 1).
- Cora (Planetoid): code 0208592, s0/best_Cora.pt, s1/best_Cora.pt, s2/best_Cora.pt, s3/best_Cora.pt, s4/best_Cora.pt, s5/best_Cora.pt, s6/best_Cora.pt, s7/best_Cora.pt, s8/best_Cora.pt, s9/best_Cora.pt; 3 min in total on cuda:0.
- Cora (60/20/20): code 0208592, s0/best_Cora.pt, s1/best_Cora.pt, s2/best_Cora.pt, s3/best_Cora.pt, s4/best_Cora.pt, s5/best_Cora.pt, s6/best_Cora.pt, s7/best_Cora.pt, s8/best_Cora.pt, s9/best_Cora.pt; 3 min in total on cuda:0.
