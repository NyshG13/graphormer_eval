# PATTERN: R8 (adjacency-power blend) and R9 (path sum / k), against R7

**Reported metric: test weighted accuracy** (mean of pattern and non-pattern recall), at the epoch with the best val weighted accuracy, as in FINAL_REPORT.md. Everything else is R7's configuration (8 layers, hidden 64, K=3 heads, RWSE 16, RRWP 8, class-weighted CE, dropout 0, attention dropout 0.2, lr 5e-4, weight decay 1e-5, 5 warmup epochs, up to 100 epochs).

- **R8** = R7 + --blend_adj_power (adjacency-power walk term on the attention scores). `--mask_type` stays `shortest_path`. The blend weight gamma (one per head and layer) starts at 0, so R8 starts as R7.
- **R9** = R8 + --path_scale k (path sum divided by k, not sqrt(k)). With K=3 only 2-edge paths change (S/2 instead of S/sqrt(2)); the LayerNorm after the path sum removes the overall scale, so what changes is the path sum's size against the distance embedding hop_emb[2].

## Results

| run | change | seeds | **test weighted acc** | step vs parent (test w.) | val weighted acc | AUROC (test) | cutoff-tuned, diagnostic (test) | predicted pattern | train − val (best epoch) | params | sec/epoch |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **R7** | the final model (FINAL_REPORT.md) | 0,1,2,3 | **0.8700 ± 0.0004** | - | 0.8688 ± 0.0004 | 0.9444 ± 0.0002 | 0.8700 ± 0.0003 | 26.4% | +0.0011 ± 0.0003 | 427,594 | 72.1 |
| **R8** | R7 + --blend_adj_power (adjacency-power walk term on the attention scores) | 0,1 | **0.8701 ± 0.0001** | +0.0002 vs R7 | 0.8689 ± 0.0000 | 0.9443 ± 0.0002 | 0.8701 ± 0.0000 | 26.4% | +0.0009 ± 0.0001 | 427,658 | 70.9 |
| **R9** | R8 + --path_scale k (path sum divided by k, not sqrt(k)) | 0,1 | **0.8701 ± 0.0004** | -0.0001 vs R8 | 0.8688 ± 0.0000 | 0.9444 ± 0.0002 | 0.8700 ± 0.0004 | 26.4% | +0.0009 ± 0.0008 | 427,658 | 71.8 |

For scale: R7's 4 seeds have s.d. 0.0004 and range 0.0010 in test weighted accuracy; the standard error of a difference of two 4-seed means is about 0.0003.

**Some seeds are still running; this report is provisional.**

## Per seed

| run | seed(s) | **test weighted acc** | val weighted acc | plain acc (val / test) | AUROC (val / test) | cutoff-tuned weighted acc, diagnostic (val / test) | pattern recall | non-pattern recall | predicted pattern | \|path gates\| (per layer) | params | sec/epoch | best epoch / epochs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R7, seed 0 | 0 | **0.8701** | 0.8692 | 0.8661 / 0.8685 | 0.9436 / 0.9445 | 0.8692 / 0.8700 (cutoff 0.500) | 0.8724 | 0.8677 | 26.3% | 0.203 / 0.201 / 0.188 / 0.196 / 0.213 / 0.242 / 0.256 / 0.217 | 427,594 | 72.4 | 92 / 100 |
| R7, seed 1 | 1 | **0.8695** | 0.8683 | 0.8642 / 0.8670 | 0.9434 / 0.9441 | 0.8685 / 0.8696 (cutoff 0.487) | 0.8734 | 0.8656 | 26.5% | 0.141 / 0.160 / 0.171 / 0.176 / 0.215 / 0.239 / 0.256 / 0.206 | 427,594 | 71.9 | 98 / 100 |
| R7, seed 2 | 2 | **0.8698** | 0.8688 | 0.8644 / 0.8673 | 0.9437 / 0.9444 | 0.8689 / 0.8698 (cutoff 0.507) | 0.8737 | 0.8659 | 26.4% | 0.167 / 0.149 / 0.188 / 0.215 / 0.232 / 0.227 / 0.236 / 0.177 | 427,594 | 71.7 | 91 / 100 |
| R7, seed 3 | 3 | **0.8705** | 0.8690 | 0.8658 / 0.8689 | 0.9438 / 0.9446 | 0.8690 / 0.8704 (cutoff 0.515) | 0.8730 | 0.8680 | 26.3% | 0.075 / 0.145 / 0.179 / 0.214 / 0.249 / 0.244 / 0.244 / 0.204 | 427,594 | 72.4 | 99 / 100 |
| **R7, mean** | 0,1,2,3 | **0.8700 ± 0.0004** | 0.8688 ± 0.0004 | 0.8651 ± 0.0010 / 0.8679 ± 0.0009 | 0.9436 ± 0.0002 / 0.9444 ± 0.0002 | 0.8689 ± 0.0003 / 0.8700 ± 0.0003 | 0.8731 ± 0.0005 | 0.8668 ± 0.0012 | 26.4% | 0.146 / 0.164 / 0.181 / 0.200 / 0.227 / 0.238 / 0.248 / 0.201 | 427,594 | 72.1 | 92 / 100; 98 / 100; 91 / 100; 99 / 100 |
| R8, seed 0 | 0 | **0.8701** | 0.8689 | 0.8657 / 0.8683 | 0.9436 / 0.9445 | 0.8689 / 0.8701 (cutoff 0.501) | 0.8728 | 0.8674 | 26.3% | 0.199 / 0.200 / 0.193 / 0.195 / 0.216 / 0.255 / 0.251 / 0.206 | 427,658 | 71.1 | 89 / 100 |
| R8, seed 1 | 1 | **0.8702** | 0.8689 | 0.8643 / 0.8672 | 0.9436 / 0.9442 | 0.8689 / 0.8701 (cutoff 0.495) | 0.8748 | 0.8655 | 26.5% | 0.152 / 0.175 / 0.177 / 0.184 / 0.228 / 0.237 / 0.257 / 0.189 | 427,658 | 70.8 | 96 / 100 |
| **R8, mean** | 0,1 | **0.8701 ± 0.0001** | 0.8689 ± 0.0000 | 0.8650 ± 0.0010 / 0.8677 ± 0.0008 | 0.9436 ± 0.0000 / 0.9443 ± 0.0002 | 0.8689 ± 0.0000 / 0.8701 ± 0.0000 | 0.8738 ± 0.0014 | 0.8664 ± 0.0013 | 26.4% | 0.175 / 0.188 / 0.185 / 0.190 / 0.222 / 0.246 / 0.254 / 0.198 | 427,658 | 70.9 | 89 / 100; 96 / 100 |
| R9, seed 0 | 0 | **0.8703** | 0.8688 | 0.8661 / 0.8690 | 0.9436 / 0.9445 | 0.8688 / 0.8703 (cutoff 0.499) | 0.8723 | 0.8683 | 26.2% | 0.206 / 0.177 / 0.180 / 0.210 / 0.221 / 0.272 / 0.252 / 0.209 | 427,658 | 70.8 | 89 / 100 |
| R9, seed 1 | 1 | **0.8698** | 0.8688 | 0.8638 / 0.8660 | 0.9434 / 0.9442 | 0.8689 / 0.8697 (cutoff 0.501) | 0.8756 | 0.8639 | 26.6% | 0.149 / 0.192 / 0.177 / 0.182 / 0.222 / 0.248 / 0.252 / 0.194 | 427,658 | 72.8 | 83 / 100 |
| **R9, mean** | 0,1 | **0.8701 ± 0.0004** | 0.8688 ± 0.0000 | 0.8649 ± 0.0016 / 0.8675 ± 0.0021 | 0.9435 ± 0.0001 / 0.9444 ± 0.0002 | 0.8689 ± 0.0000 / 0.8700 ± 0.0004 | 0.8740 ± 0.0023 | 0.8661 ± 0.0031 | 26.4% | 0.177 / 0.185 / 0.178 / 0.196 / 0.221 / 0.260 / 0.252 / 0.202 | 427,658 | 71.8 | 89 / 100; 83 / 100 |

## Learned blend weights |gamma| (R8, R9)

Mean |gamma| per layer (layer 1 first) over the heads of each kind and the seeds; gamma starts at 0. The global head attends to every node and gets no blend term, so its gamma stays 0.

| run | heads | mean |gamma| per layer | max |gamma| |
|---|---|---|---|
| R8 | hop 1 (4 heads) | 0.159 0.113 0.037 0.054 0.118 0.123 0.139 0.138 | 0.240 |
| R8 | hop 2 (3 heads) | 0.096 0.216 0.102 0.148 0.127 0.273 0.288 0.413 | 0.850 |
| R8 | global (1 heads) | 0.000 0.000 0.000 0.000 0.000 0.000 0.000 0.000 | 0.000 |
| R9 | hop 1 (4 heads) | 0.142 0.093 0.045 0.085 0.126 0.126 0.132 0.146 | 0.239 |
| R9 | hop 2 (3 heads) | 0.068 0.227 0.111 0.126 0.126 0.273 0.303 0.487 | 0.930 |
| R9 | global (1 heads) | 0.000 0.000 0.000 0.000 0.000 0.000 0.000 0.000 | 0.000 |

## Size and stopping

Parameters: R7 427,594, R8 427,658, R9 427,658 (budget 500,000).

Stopping: R8 s0: 100 epochs, best 89, max epochs; R8 s1: 100 epochs, best 96, max epochs; R9 s0: 100 epochs, best 89, max epochs; R9 s1: 100 epochs, best 83, max epochs.

sec/epoch: one pass over train and val plus one test evaluation; the GPUs may have been shared with other jobs, so compare it only roughly.
