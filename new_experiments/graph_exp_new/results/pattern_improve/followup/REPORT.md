# PATTERN improve follow-up: R6 = R4 with 8 layers and dropout 0.1

**R6** = R4 with 8 layers instead of 4 (hidden 64) and dropout 0.1 instead of 0.2; everything else as R4 (K=3 hop layout, RWSE 16, RRWP 8, class-weighted loss, selection on val weighted accuracy, up to 100 epochs, early stopping not before epoch 60). Dropout 0.1 applies to the residual, attention and head dropout alike (attention and head dropout follow --dropout, in R4 too).

**Why:** R4 underfits: its train weighted accuracy equals val (about 0.867), and RWSE, RRWP, K=3 and the degree scaler moved AUROC by at most 0.0006. More capacity and less regularisation are the levers left.

**Decision rule:** if both seed 0 and seed 1 beat 0.8720 test weighted accuracy, seeds 2 and 3 run as well; otherwise stop. (The rule looks at test accuracy; it decides only how many seeds to run, not which epoch or model is reported.)

**Outcome:** stop at 2 seeds: not both above 0.8720: seed 0 0.8704, seed 1 0.8691.

## R6 vs R4

| run | seed(s) | **test weighted acc** | val weighted acc | plain acc (val / test) | AUROC (val / test) | cutoff-tuned weighted acc, diagnostic (val / test) | pattern recall | non-pattern recall | predicted pattern | \|path gates\| (per layer) | params | sec/epoch | best epoch / epochs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R4 (Stage C), seed 0 | 0 | **0.8688** | 0.8677 | 0.8654 / 0.8679 | 0.9427 / 0.9434 | 0.8678 / 0.8687 (cutoff 0.498) | 0.8702 | 0.8675 | 26.3% | 0.259 / 0.308 / 0.297 / 0.311 | 227,366 | 47.5 | 85 / 100 |
| R4 (Stage C), seed 1 | 1 | **0.8683** | 0.8675 | 0.8623 / 0.8645 | 0.9425 / 0.9432 | 0.8676 / 0.8682 (cutoff 0.497) | 0.8741 | 0.8624 | 26.7% | 0.273 / 0.295 / 0.323 / 0.239 | 227,366 | 46.1 | 79 / 100 |
| R4 (Stage C), seed 2 | 2 | **0.8682** | 0.8673 | 0.8636 / 0.8656 | 0.9424 / 0.9431 | 0.8674 / 0.8682 (cutoff 0.498) | 0.8722 | 0.8642 | 26.6% | 0.249 / 0.282 / 0.288 / 0.229 | 227,366 | 46.4 | 63 / 94 |
| R4 (Stage C), seed 3 | 3 | **0.8690** | 0.8675 | 0.8644 / 0.8668 | 0.9427 / 0.9434 | 0.8676 / 0.8689 (cutoff 0.495) | 0.8724 | 0.8656 | 26.4% | 0.196 / 0.296 / 0.306 / 0.256 | 227,366 | 47.6 | 88 / 100 |
| **R4 (Stage C), mean** | 0,1,2,3 | **0.8686 ± 0.0004** | 0.8675 ± 0.0002 | 0.8639 ± 0.0013 / 0.8662 ± 0.0015 | 0.9426 ± 0.0001 / 0.9433 ± 0.0001 | 0.8676 ± 0.0002 / 0.8685 ± 0.0004 | 0.8722 ± 0.0016 | 0.8649 ± 0.0021 | 26.5% | 0.244 / 0.295 / 0.304 / 0.259 | 227,366 | 46.9 | 85 / 100; 79 / 100; 63 / 94; 88 / 100 |
| R6, seed 0 | 0 | **0.8704** | 0.8691 | 0.8656 / 0.8686 | 0.9437 / 0.9443 | 0.8690 / 0.8704 (cutoff 0.500) | 0.8731 | 0.8677 | 26.3% | 0.182 / 0.328 / 0.286 / 0.245 / 0.257 / 0.235 / 0.227 / 0.149 | 427,594 | 71.7 | 85 / 100 |
| R6, seed 1 | 1 | **0.8691** | 0.8682 | 0.8644 / 0.8666 | 0.9433 / 0.9440 | 0.8682 / 0.8691 (cutoff 0.500) | 0.8729 | 0.8652 | 26.5% | 0.300 / 0.216 / 0.193 / 0.231 / 0.245 / 0.217 / 0.215 / 0.153 | 427,594 | 72.6 | 96 / 100 |
| **R6, mean** | 0,1 | **0.8697 ± 0.0010** | 0.8686 ± 0.0006 | 0.8650 ± 0.0008 / 0.8676 ± 0.0015 | 0.9435 ± 0.0003 / 0.9442 ± 0.0002 | 0.8686 ± 0.0006 / 0.8697 ± 0.0009 | 0.8730 ± 0.0001 | 0.8664 ± 0.0018 | 26.4% | 0.241 / 0.272 / 0.240 / 0.238 / 0.251 / 0.226 / 0.221 / 0.151 | 427,594 | 72.1 | 85 / 100; 96 / 100 |

Same seeds, R6 minus R4: test weighted accuracy seed 0 +0.0016, seed 1 +0.0008 (mean +0.0012); test AUROC +0.0010, +0.0008 (mean +0.0009). For scale: R4's 4 seeds span 0.0008 in test weighted accuracy.

### Underfitting check

Train weighted accuracy at the best epoch (logged in train mode, so with dropout on) against val and test. Train at or below val means the model does not fit the training graphs better than unseen ones.

| run | train weighted acc (best epoch) | val weighted acc | test weighted acc | train - val |
|---|---|---|---|---|
| R4, seed 0 | 0.8672 | 0.8677 | 0.8688 | -0.0005 |
| R4, seed 1 | 0.8668 | 0.8675 | 0.8683 | -0.0007 |
| R4, seed 2 | 0.8663 | 0.8673 | 0.8682 | -0.0010 |
| R4, seed 3 | 0.8673 | 0.8675 | 0.8690 | -0.0002 |
| R6, seed 0 | 0.8703 | 0.8691 | 0.8704 | +0.0013 |
| R6, seed 1 | 0.8685 | 0.8682 | 0.8691 | +0.0003 |

## Test weighted accuracy vs published results (%)

| model | PATTERN test weighted accuracy | source |
|---|---|---|
| **R6 (this follow-up, 2 seeds)** | **86.97 ± 0.10** | this report |
| R4 (Stage C, 4 seeds) | 86.86 ± 0.04 | REPORT.md |
| GRIT | 87.20 ± 0.08 | Ma et al., ICML 2023, Table 1 (arXiv 2305.17589) |
| GPS (GraphGPS) | 86.69 ± 0.06 | Rampášek et al., NeurIPS 2022, Table 3 (arXiv 2205.12454) |
| GatedGCN | 85.57 ± 0.09 | Dwivedi et al., Benchmarking GNNs; same value in both tables above |
| GAT | 78.27 ± 0.19 | same |

## Our configuration vs the published PATTERN configurations

|  | R4 | R6 | GRIT | GPS |
|---|---|---|---|---|
| layers | 4 (hop-masked attention, K=3) | 8 (hop-masked attention, K=3) | 10 (GritTransformer, full attention) | 6 (GatedGCN + Transformer) |
| hidden dim | 64 | 64 | 64 | 64 |
| heads | 8 | 8 | 8 | 4 |
| dropout | 0.2 | 0.1 | 0.0 | 0.0 |
| attention dropout | 0.2 | 0.1 | 0.2 | 0.5 |
| epochs | 100 (early stopping from 60) | 100 (early stopping from 60) | 100 | 100 |
| batch size | 32 | 32 | 32 | 32 |
| learning rate | 0.001 (AdamW) | 0.001 (AdamW) | 5e-4 (AdamW) | 5e-4 (AdamW) |
| weight decay | 0.0003 | 0.0003 | 1e-5 | 1e-5 |
| schedule | cosine, warmup 0.01 of the steps | cosine, warmup 0.01 of the steps | cosine, 5 warmup epochs | cosine, 5 warmup epochs |
| positional encoding | RWSE 16 + RRWP 8 (logit bias) + path embeddings | RWSE 16 + RRWP 8 (logit bias) + path embeddings | RRWP, 21 steps (+ identity) | LapPE, 16 eigenvectors, DeepSet, dim 16 |
| norm | LayerNorm | LayerNorm | BatchNorm | BatchNorm |
| loss | class-weighted CE | class-weighted CE | weighted_cross_entropy | weighted_cross_entropy |
| local message passing | none (hop masks) | none (hop masks) | none (RRWP edge features in attention) | GatedGCN |
| parameters | 227,366 | 427,594 | not checked | not checked |

GRIT: `https://raw.githubusercontent.com/LiamMa/GRIT/main/configs/GRIT/pattern-GRIT-RRWP.yaml`. GPS: `https://raw.githubusercontent.com/rampasek/GraphGPS/main/configs/GPS/pattern-GPS.yaml`. Values as in those files; the papers' parameter counts were not checked.

**Parameters:** R6 427,594 (budget 500,000); R4 227,366.

GPU time of this follow-up: 3.69 GPU-hours. Stopping: R6 s0: 100 epochs, best 85, max epochs; R6 s1: 100 epochs, best 96, max epochs.

sec/epoch: one pass over train and val plus one test evaluation; the GPUs may have been shared with other jobs, so compare it only roughly.
