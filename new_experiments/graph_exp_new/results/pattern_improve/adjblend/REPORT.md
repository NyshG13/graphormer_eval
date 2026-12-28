# PATTERN: R8 (adjacency-power blend) and R9 (path sum / k), against R7

**Reported metric: test weighted accuracy** (mean of pattern and non-pattern recall), at the epoch with the best val weighted accuracy, as in FINAL_REPORT.md. Everything else is R7's configuration (8 layers, hidden 64, K=3 heads, RWSE 16, RRWP 8, class-weighted CE, dropout 0, attention dropout 0.2, lr 5e-4, weight decay 1e-5, 5 warmup epochs, up to 100 epochs).

- **R8** = R7 + --blend_adj_power (adjacency-power walk term on the attention scores). `--mask_type` stays `shortest_path`. The blend weight gamma (one per head and layer) starts at 0, so R8 starts as R7.
- **R9** = R8 + --path_scale k (path sum divided by k, not sqrt(k)). With K=3 only 2-edge paths change (S/2 instead of S/sqrt(2)); the LayerNorm after the path sum removes the overall scale, so what changes is the path sum's size against the distance embedding hop_emb[2].

## Results

| run | change | seeds | **test weighted acc** | step vs parent (test w.) | val weighted acc | AUROC (test) | cutoff-tuned, diagnostic (test) | predicted pattern | train − val (best epoch) | params | sec/epoch |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **R7** | the final model (FINAL_REPORT.md) | 0,1,2,3 | **0.8700 ± 0.0004** | - | 0.8688 ± 0.0004 | 0.9444 ± 0.0002 | 0.8700 ± 0.0003 | 26.4% | +0.0011 ± 0.0003 | 427,594 | 72.1 |
| **R8** | R7 + --blend_adj_power (adjacency-power walk term on the attention scores) | 0,1,2,3 | **0.8702 ± 0.0003** | +0.0003 vs R7 | 0.8691 ± 0.0002 | 0.9444 ± 0.0002 | 0.8702 ± 0.0003 | 26.6% | +0.0011 ± 0.0004 | 427,658 | 70.8 |
| **R9** | R8 + --path_scale k (path sum divided by k, not sqrt(k)) | 0,1,2,3 | **0.8700 ± 0.0002** | -0.0002 vs R8 | 0.8690 ± 0.0003 | 0.9444 ± 0.0002 | 0.8700 ± 0.0003 | 26.5% | +0.0010 ± 0.0005 | 427,658 | 71.8 |

For scale: R7's 4 seeds have s.d. 0.0004 and range 0.0010 in test weighted accuracy; the standard error of a difference of two 4-seed means is about 0.0003.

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
| R8, seed 2 | 2 | **0.8700** | 0.8692 | 0.8619 / 0.8645 | 0.9437 / 0.9443 | 0.8693 / 0.8699 (cutoff 0.500) | 0.8783 | 0.8616 | 26.9% | 0.175 / 0.149 / 0.193 / 0.217 / 0.231 / 0.230 / 0.250 / 0.175 | 427,658 | 70.6 | 92 / 100 |
| R8, seed 3 | 3 | **0.8707** | 0.8692 | 0.8641 / 0.8670 | 0.9440 / 0.9448 | 0.8693 / 0.8706 (cutoff 0.524) | 0.8763 | 0.8650 | 26.6% | 0.072 / 0.142 / 0.178 / 0.213 / 0.246 / 0.255 / 0.239 / 0.204 | 427,658 | 70.7 | 93 / 100 |
| **R8, mean** | 0,1,2,3 | **0.8702 ± 0.0003** | 0.8691 ± 0.0002 | 0.8640 ± 0.0016 / 0.8668 ± 0.0016 | 0.9437 ± 0.0002 / 0.9444 ± 0.0002 | 0.8691 ± 0.0002 / 0.8702 ± 0.0003 | 0.8756 ± 0.0023 | 0.8649 ± 0.0024 | 26.6% | 0.149 / 0.167 / 0.185 / 0.202 / 0.230 / 0.244 / 0.249 / 0.193 | 427,658 | 70.8 | 89 / 100; 96 / 100; 92 / 100; 93 / 100 |
| R9, seed 0 | 0 | **0.8703** | 0.8688 | 0.8661 / 0.8690 | 0.9436 / 0.9445 | 0.8688 / 0.8703 (cutoff 0.499) | 0.8723 | 0.8683 | 26.2% | 0.206 / 0.177 / 0.180 / 0.210 / 0.221 / 0.272 / 0.252 / 0.209 | 427,658 | 70.8 | 89 / 100 |
| R9, seed 1 | 1 | **0.8698** | 0.8688 | 0.8638 / 0.8660 | 0.9434 / 0.9442 | 0.8689 / 0.8697 (cutoff 0.501) | 0.8756 | 0.8639 | 26.6% | 0.149 / 0.192 / 0.177 / 0.182 / 0.222 / 0.248 / 0.252 / 0.194 | 427,658 | 72.8 | 83 / 100 |
| R9, seed 2 | 2 | **0.8699** | 0.8687 | 0.8627 / 0.8654 | 0.9436 / 0.9442 | 0.8688 / 0.8698 (cutoff 0.491) | 0.8768 | 0.8630 | 26.7% | 0.164 / 0.146 / 0.185 / 0.213 / 0.217 / 0.222 / 0.257 / 0.179 | 427,658 | 72.4 | 92 / 100 |
| R9, seed 3 | 3 | **0.8701** | 0.8695 | 0.8657 / 0.8680 | 0.9438 / 0.9446 | 0.8695 / 0.8702 (cutoff 0.501) | 0.8735 | 0.8668 | 26.4% | 0.116 / 0.150 / 0.205 / 0.217 / 0.254 / 0.250 / 0.240 / 0.200 | 427,658 | 71.1 | 90 / 100 |
| **R9, mean** | 0,1,2,3 | **0.8700 ± 0.0002** | 0.8690 ± 0.0003 | 0.8646 ± 0.0016 / 0.8671 ± 0.0017 | 0.9436 ± 0.0002 / 0.9444 ± 0.0002 | 0.8690 ± 0.0003 / 0.8700 ± 0.0003 | 0.8746 ± 0.0020 | 0.8655 ± 0.0025 | 26.5% | 0.159 / 0.167 / 0.187 / 0.206 / 0.228 / 0.248 / 0.250 / 0.195 | 427,658 | 71.8 | 89 / 100; 83 / 100; 92 / 100; 90 / 100 |

## Learned blend weights |gamma| (R8, R9)

Mean |gamma| per layer (layer 1 first) over the heads of each kind and the seeds; gamma starts at 0. The global head attends to every node and gets no blend term, so its gamma stays 0.

| run | heads | mean |gamma| per layer | max |gamma| |
|---|---|---|---|
| R8 | hop 1 (4 heads) | 0.111 0.082 0.042 0.070 0.106 0.096 0.145 0.151 | 0.244 |
| R8 | hop 2 (3 heads) | 0.153 0.189 0.143 0.144 0.169 0.248 0.306 0.386 | 0.850 |
| R8 | global (1 heads) | 0.000 0.000 0.000 0.000 0.000 0.000 0.000 0.000 | 0.000 |
| R9 | hop 1 (4 heads) | 0.107 0.070 0.047 0.093 0.115 0.106 0.136 0.174 | 0.290 |
| R9 | hop 2 (3 heads) | 0.140 0.211 0.142 0.128 0.164 0.230 0.289 0.442 | 0.930 |
| R9 | global (1 heads) | 0.000 0.000 0.000 0.000 0.000 0.000 0.000 0.000 | 0.000 |

## Size and stopping

Parameters: R7 427,594, R8 427,658, R9 427,658 (budget 500,000).

Stopping: R8 s0: 100 epochs, best 89, max epochs; R8 s1: 100 epochs, best 96, max epochs; R8 s2: 100 epochs, best 92, max epochs; R8 s3: 100 epochs, best 93, max epochs; R9 s0: 100 epochs, best 89, max epochs; R9 s1: 100 epochs, best 83, max epochs; R9 s2: 100 epochs, best 92, max epochs; R9 s3: 100 epochs, best 90, max epochs.

sec/epoch: one pass over train and val plus one test evaluation; the GPUs may have been shared with other jobs, so compare it only roughly.
