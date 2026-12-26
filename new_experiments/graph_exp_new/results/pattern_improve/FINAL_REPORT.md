# PATTERN: final results, EXP 1 → R7

**Reported metric: test weighted accuracy** (the benchmarking-gnns SBM metric: the mean of pattern and non-pattern recall over the split), from the model's own predictions (argmax), at the epoch with the best **val** weighted accuracy (EXP 1: best plain val accuracy). Each run: up to 100 epochs, early stopping not before epoch 60 (R1 on).

## Summary

Final model **R7**: test weighted accuracy **87.00 ± 0.04** (4 seeds), +5.89 points over EXP 1; -0.20 vs GRIT, +0.31 vs GPS, +1.43 vs GatedGCN. Where the gain came from (differences of means, test weighted accuracy, points):

- class-weighted loss and selection on val weighted accuracy (EXP 1 -> R1): +5.67
- K=3 heads, RWSE and RRWP (R1 -> R4): +0.08
- 8 layers and dropout 0.1 (R4 -> R6): +0.12
- GRIT's optimisation settings (R6 -> R7): +0.02

AUROC went from 0.9429 (EXP 1) to 0.9444 (R7): almost all of the weighted-accuracy gain is the class-weighted loss moving the decision cutoff (EXP 1's cutoff-tuned diagnostic was already 0.8678). The ranking itself improved a little, mostly with depth: AUROC +0.0005 from R1 to R4, +0.0009 from R4 to R6, +0.0002 from R6 to R7.

R7 and R6 differ by +0.02 points on test and were chosen apart by +0.0004 in val weighted accuracy over 4 seeds (the rule used seeds 0-1): within the seed-to-seed range, so GRIT's optimisation settings neither helped nor hurt.

## Ablation: one change at a time

Each row is the run above it plus its change, except R6 (from R4: R5's degree scaler did not help) and R7 (from R6). Values are means over the seeds listed (± s.d. with 2+ seeds); *step* is the change in mean test weighted accuracy from the run it was built from (its parent: the row above, R4 for R6). AUROC does not depend on any cutoff; the cutoff-tuned accuracy (cutoff chosen on val, applied to test) is a diagnostic, not a result. *train − val*: train weighted accuracy at the best epoch (logged with dropout on) minus val; at or below 0 means the model fits the training graphs no better than unseen ones.

| run | change | seeds | **test weighted acc** | step vs parent (test w.) | val weighted acc | AUROC (test) | cutoff-tuned, diagnostic (test) | predicted pattern | train − val (best epoch) | params | sec/epoch |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **EXP1** | (base) corrected path embeddings, K=8 contiguous heads, plain CE, selection on plain val accuracy (pattern_pemb) | 0,1 | **0.8111 ± 0.0039** | n/a | 0.8103 ± 0.0040 | 0.9429 ± 0.0003 | 0.8678 ± 0.0002 | 14.6% | -0.0018 ± 0.0036 | 226,630 | 44.5 |
| **R1** | (a) class-weighted cross-entropy (--use_pos_weight) and the best epoch by val weighted accuracy (--select_metric weighted_acc) | 0,1 | **0.8678 ± 0.0000** | +0.0567 vs EXP1 | 0.8667 ± 0.0001 | 0.9428 ± 0.0002 | 0.8678 ± 0.0001 | 27.2% | -0.0024 ± 0.0003 | 226,630 | 45.1 |
| **R2** | (b) hop layout file: 4 heads {1}, 3 heads {2}, 1 global head, K=3 (path embeddings still cover 2-edge paths, L = K-1 = 2) | 0 | **0.8678** | +0.0000 vs R1 | 0.8665 | 0.9427 | 0.8679 | 26.6% | -0.0060 | 225,990 | 44.0 |
| **R3** | (c) RWSE: 16 random-walk return probabilities per node, Linear(16 -> 64) added to the node input | 0 | **0.8686** | +0.0008 vs R2 | 0.8676 | 0.9434 | 0.8686 | 26.3% | -0.0006 | 227,078 | 44.1 |
| **R4** | (d) RRWP: pair features [I, M, ..., M^7], a Linear(8 -> 8 heads) bias on the attention logits in every layer, before the hop mask | 0,1,2,3 | **0.8686 ± 0.0004** | -0.0001 vs R3 | 0.8675 ± 0.0002 | 0.9433 ± 0.0001 | 0.8685 ± 0.0004 | 26.5% | -0.0006 ± 0.0003 | 227,366 | 46.9 |
| **R5** | (e) degree scaler after each attention block (identity at init) | 0 | **0.8683** | -0.0002 vs R4 | 0.8676 | 0.9434 | 0.8684 | 26.8% | -0.0004 | 227,878 | 47.0 |
| **R6** | (from R4) R4 with 8 layers instead of 4 (hidden 64) and dropout 0.1 instead of 0.2 | 0,1,2,3 | **0.8698 ± 0.0007** | +0.0012 vs R4 | 0.8685 ± 0.0004 | 0.9442 ± 0.0002 | 0.8697 ± 0.0006 | 26.5% | +0.0009 ± 0.0004 | 427,594 | 72.4 |
| **R7** | (from R6) R6 with GRIT's optimisation settings: dropout 0 (attention dropout 0.2), weight decay 1e-5, lr 5e-4 with 5 warmup epochs | 0,1,2,3 | **0.8700 ± 0.0004** | +0.0002 vs R6 | 0.8688 ± 0.0004 | 0.9444 ± 0.0002 | 0.8700 ± 0.0003 | 26.4% | +0.0011 ± 0.0003 | 427,594 | 72.1 |

Seed-to-seed range of test weighted accuracy within one configuration (R1-R7, all selected on val weighted accuracy): 0.0000 to 0.0013. R2, R3 and R5 have one seed, so a step smaller than that is not a clear change. (EXP 1's two seeds differ by more, 0.0055: with plain CE and the 0.5 cutoff its weighted accuracy follows the predicted-pattern share.)

## Final model: R7, 4 seeds

**Rule:** if R7's mean val weighted accuracy over seeds 0-1 beats R6's, R7 runs seeds 2-3 and is the final model; otherwise R6 is. **Outcome:** R7 (R7 is higher: mean val weighted accuracy, seeds 0-1: R7 0.8687 vs R6 0.8686 (+0.0001)).

| run | seed(s) | **test weighted acc** | val weighted acc | plain acc (val / test) | AUROC (val / test) | cutoff-tuned weighted acc, diagnostic (val / test) | pattern recall | non-pattern recall | predicted pattern | \|path gates\| (per layer) | params | sec/epoch | best epoch / epochs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R7, seed 0 | 0 | **0.8701** | 0.8692 | 0.8661 / 0.8685 | 0.9436 / 0.9445 | 0.8692 / 0.8700 (cutoff 0.500) | 0.8724 | 0.8677 | 26.3% | 0.203 / 0.201 / 0.188 / 0.196 / 0.213 / 0.242 / 0.256 / 0.217 | 427,594 | 72.4 | 92 / 100 |
| R7, seed 1 | 1 | **0.8695** | 0.8683 | 0.8642 / 0.8670 | 0.9434 / 0.9441 | 0.8685 / 0.8696 (cutoff 0.487) | 0.8734 | 0.8656 | 26.5% | 0.141 / 0.160 / 0.171 / 0.176 / 0.215 / 0.239 / 0.256 / 0.206 | 427,594 | 71.9 | 98 / 100 |
| R7, seed 2 | 2 | **0.8698** | 0.8688 | 0.8644 / 0.8673 | 0.9437 / 0.9444 | 0.8689 / 0.8698 (cutoff 0.507) | 0.8737 | 0.8659 | 26.4% | 0.167 / 0.149 / 0.188 / 0.215 / 0.232 / 0.227 / 0.236 / 0.177 | 427,594 | 71.7 | 91 / 100 |
| R7, seed 3 | 3 | **0.8705** | 0.8690 | 0.8658 / 0.8689 | 0.9438 / 0.9446 | 0.8690 / 0.8704 (cutoff 0.515) | 0.8730 | 0.8680 | 26.3% | 0.075 / 0.145 / 0.179 / 0.214 / 0.249 / 0.244 / 0.244 / 0.204 | 427,594 | 72.4 | 99 / 100 |
| **R7, mean** | 0,1,2,3 | **0.8700 ± 0.0004** | 0.8688 ± 0.0004 | 0.8651 ± 0.0010 / 0.8679 ± 0.0009 | 0.9436 ± 0.0002 / 0.9444 ± 0.0002 | 0.8689 ± 0.0003 / 0.8700 ± 0.0003 | 0.8731 ± 0.0005 | 0.8668 ± 0.0012 | 26.4% | 0.146 / 0.164 / 0.181 / 0.200 / 0.227 / 0.238 / 0.248 / 0.201 | 427,594 | 72.1 | 92 / 100; 98 / 100; 91 / 100; 99 / 100 |

The other candidate, R6 (not the final model):

| run | seed(s) | **test weighted acc** | val weighted acc | plain acc (val / test) | AUROC (val / test) | cutoff-tuned weighted acc, diagnostic (val / test) | pattern recall | non-pattern recall | predicted pattern | \|path gates\| (per layer) | params | sec/epoch | best epoch / epochs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R6, seed 0 | 0 | **0.8704** | 0.8691 | 0.8656 / 0.8686 | 0.9437 / 0.9443 | 0.8690 / 0.8704 (cutoff 0.500) | 0.8731 | 0.8677 | 26.3% | 0.182 / 0.328 / 0.286 / 0.245 / 0.257 / 0.235 / 0.227 / 0.149 | 427,594 | 71.7 | 85 / 100 |
| R6, seed 1 | 1 | **0.8691** | 0.8682 | 0.8644 / 0.8666 | 0.9433 / 0.9440 | 0.8682 / 0.8691 (cutoff 0.500) | 0.8729 | 0.8652 | 26.5% | 0.300 / 0.216 / 0.193 / 0.231 / 0.245 / 0.217 / 0.215 / 0.153 | 427,594 | 72.6 | 96 / 100 |
| R6, seed 2 | 2 | **0.8694** | 0.8681 | 0.8628 / 0.8660 | 0.9432 / 0.9439 | 0.8684 / 0.8693 (cutoff 0.524) | 0.8747 | 0.8642 | 26.6% | 0.244 / 0.241 / 0.211 / 0.257 / 0.231 / 0.225 / 0.257 / 0.147 | 427,594 | 72.3 | 86 / 100 |
| R6, seed 3 | 3 | **0.8703** | 0.8685 | 0.8645 / 0.8677 | 0.9436 / 0.9444 | 0.8685 / 0.8702 (cutoff 0.493) | 0.8744 | 0.8662 | 26.4% | 0.222 / 0.217 / 0.219 / 0.208 / 0.211 / 0.233 / 0.197 / 0.170 | 427,594 | 72.8 | 91 / 100 |
| **R6, mean** | 0,1,2,3 | **0.8698 ± 0.0007** | 0.8685 ± 0.0004 | 0.8643 ± 0.0012 / 0.8672 ± 0.0012 | 0.9434 ± 0.0002 / 0.9442 ± 0.0002 | 0.8685 ± 0.0004 / 0.8697 ± 0.0006 | 0.8738 ± 0.0009 | 0.8658 ± 0.0015 | 26.5% | 0.237 / 0.250 / 0.227 / 0.235 / 0.236 / 0.227 / 0.224 / 0.155 | 427,594 | 72.4 | 85 / 100; 96 / 100; 86 / 100; 91 / 100 |

## Test weighted accuracy vs published results (%)

| model | PATTERN test weighted accuracy | params | source |
|---|---|---|---|
| **R7 (this work, 4 seeds)** | **87.00 ± 0.04** | 427,594 | this report |
| R4 (4 seeds) | 86.86 ± 0.04 | 227,366 | REPORT.md |
| GRIT | 87.20 ± 0.08 | not checked | Ma et al., ICML 2023, Table 1 (arXiv 2305.17589) |
| GPS (GraphGPS) | 86.69 ± 0.06 | not checked | Rampášek et al., NeurIPS 2022, Table 3 (arXiv 2205.12454) |
| GatedGCN | 85.57 ± 0.09 | not checked | Dwivedi et al., Benchmarking GNNs; same value in both tables above |

Published numbers as printed in the papers (mean ± s.d. over their seeds).

## How many configurations were tried

**8 configurations** in this ablation (EXP 1, R1-R7), **19 training runs** in all (EXP1 2, R1 2, R2 1, R3 1, R4 4, R5 1, R6 4, R7 4), 25.4 GPU-hours (EXP 1's included). Earlier PATTERN configurations, not in the table: EXP 2 = EXP 1 + MERW (2 seeds, pattern_pemb; no gain over EXP 1); vanilla_pemb (the old path embeddings; pattern_pemb re-evaluated its checkpoint, same AUROC as EXP 1); EXP 3 and EXP 4 (MERW variants; pattern_eval re-evaluated their checkpoints).

How each choice was made: Stage C's run (R4) by seed 0's val weighted accuracy; whether to run R6's seeds 2-3 by a rule on **test** weighted accuracy (both seeds above 0.8720; it said stop, and seeds 2-3 were run later as part of this batch anyway); R7 against R6 by mean **val** weighted accuracy of seeds 0-1. No epoch or model was chosen on test, but the sequence of experiments was steered by earlier test numbers, so the final figure is not a fully untouched estimate.

## Configuration vs GRIT and GPS

|  | R6 | R7 | GRIT | GPS |
|---|---|---|---|---|
| layers | 8 (hop-masked attention, K=3) | 8 (hop-masked attention, K=3) | 10 (GritTransformer, full attention) | 6 (GatedGCN + Transformer) |
| hidden dim | 64 | 64 | 64 | 64 |
| heads | 8 | 8 | 8 | 4 |
| dropout | 0.1 | 0.0 | 0.0 | 0.0 |
| attention dropout | 0.1 | 0.2 | 0.2 | 0.5 |
| epochs | 100 (early stopping from 60) | 100 (early stopping from 60) | 100 | 100 |
| batch size | 32 | 32 | 32 | 32 |
| learning rate | 0.001 (AdamW) | 0.0005 (AdamW) | 5e-4 (AdamW) | 5e-4 (AdamW) |
| weight decay | 0.0003 | 1e-05 | 1e-5 | 1e-5 |
| schedule | cosine, warmup 0.01 of the steps | cosine, 5 warmup epochs | cosine, 5 warmup epochs | cosine, 5 warmup epochs |
| positional encoding | RWSE 16 + RRWP 8 (logit bias) + path embeddings | RWSE 16 + RRWP 8 (logit bias) + path embeddings | RRWP, 21 steps (+ identity) | LapPE, 16 eigenvectors, DeepSet, dim 16 |
| norm | LayerNorm | LayerNorm | BatchNorm | BatchNorm |
| loss | class-weighted CE | class-weighted CE | weighted_cross_entropy | weighted_cross_entropy |
| local message passing | none (hop masks) | none (hop masks) | none (RRWP edge features in attention) | GatedGCN |
| parameters | 427,594 | 427,594 | not checked | not checked |

GRIT: `https://raw.githubusercontent.com/LiamMa/GRIT/main/configs/GRIT/pattern-GRIT-RRWP.yaml`. GPS: `https://raw.githubusercontent.com/rampasek/GraphGPS/main/configs/GPS/pattern-GPS.yaml`.

Stopping (R6, R7): R6 s0: 100 epochs, best 85, max epochs; R6 s1: 100 epochs, best 96, max epochs; R6 s2: 100 epochs, best 86, max epochs; R6 s3: 100 epochs, best 91, max epochs; R7 s0: 100 epochs, best 92, max epochs; R7 s1: 100 epochs, best 98, max epochs; R7 s2: 100 epochs, best 91, max epochs; R7 s3: 100 epochs, best 99, max epochs.

sec/epoch: one pass over train and val plus one test evaluation; the GPUs may have been shared with other jobs, so compare it only roughly.
