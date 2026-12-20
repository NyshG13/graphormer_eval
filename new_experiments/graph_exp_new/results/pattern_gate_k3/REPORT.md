# PATTERN: does the attention gate find the noise?

**A** is the hop-masked transformer with softmax attention. **B2** is the same model with the IB gate, a keep-probability p for every query-key pair. Noise means a *cross-label* pair: one node in the planted pattern, the other not. Labels are used for this analysis only, never to train the gate.

## Verdict

**Not interpretable.** A reaches 0.5120 weighted accuracy and chance is 0.50, so the model did not learn the task. Neither its attention nor the gate had a reason to separate the labels. The numbers below are reported, but they say nothing about the gate.

## Accuracy (weighted accuracy, chance = 0.50)

| model | test, mean | test per seed | val, mean | params |
|---|---|---|---|---|
| A | 0.5120 | s0: 0.5083, s1: 0.5158 | 0.5104 | 810,626 |
| B2 (β=1) | 0.5102 | s0: 0.5202, s1: 0.5001 | 0.5106 | 810,690 |

B2's β was chosen on validation, seed 0. Test was not read for the choice:

| β | val accuracy | best epoch | epochs run |
|---|---|---|---|
| 0.1 | 0.5103 | 50 | 91 |
| 1.0 | 0.5185 | 38 | 79 |

## Noise detection on the test graphs

AUROC for ranking same-label above cross-label pairs: 1 is perfect, 0.5 is chance, below 0.5 is the wrong way round. All allowed pairs of all heads count, except a node with itself. Means over seeds.

| score | overall | per seed | pattern queries | non-pattern queries | within-query | within-query, pattern | within-query, non-pattern |
|---|---|---|---|---|---|---|---|
| A attention | 0.499 | 0.499, 0.498 | 0.502 | 0.498 | 0.501 | 0.499 | 0.502 |
| A logit (before softmax) | 0.499 | 0.499, 0.499 | 0.500 | 0.499 | 0.501 | 0.499 | 0.502 |
| **B2 gate p** | 0.502 | 0.505, 0.500 | 0.500 | 0.503 | 0.501 | 0.499 | 0.502 |
| B2 attention | 0.497 | 0.496, 0.497 | 0.511 | 0.497 | 0.502 | 0.497 | 0.504 |

*Within-query* ranks only the neighbours of one node, then averages over nodes. It is the fairer comparison: the gate is a monotone function of the same Q·K logit the attention uses, so part of any pooled gain is only that p is not divided by its row's sum.

### Gate keep-probability p

| queries | mean p, same-label | mean p, cross-label | cross-label with p < 0.1 | same-label with p < 0.1 |
|---|---|---|---|---|
| all | 0.277 | 0.276 | 0.0% | 0.0% |
| pattern | 0.276 | 0.276 | 0.0% | 0.0% |
| non-pattern | 0.277 | 0.276 | 0.0% | 0.0% |

28.4% of all pairs are cross-label. The target rate ended at r = 0.3.

### Per layer and head

"sees" is the share of node pairs the head may attend to. 100% means the head is effectively global, whatever its nominal hop range.

| layer | head | hops | sees | A attention | B2 gate | B2 gate, pattern queries | B2 gate, non-pattern queries | B2 attention | A attention, within-query | B2 gate, within-query | p same | p cross | cross with p < 0.1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 1-1 | 42% | 0.523 | 0.503 | 0.500 | 0.503 | 0.551 | 0.501 | 0.505 | 0.313 | 0.313 | 0.0% |
| 0 | 1 | 2-2 | 58% | 0.480 | 0.498 | 0.505 | 0.495 | 0.461 | 0.496 | 0.493 | 0.300 | 0.300 | 0.0% |
| 0 | 2 | none (global) | 100% | 0.499 | 0.499 | 0.499 | 0.500 | 0.497 | 0.501 | 0.500 | 0.302 | 0.302 | 0.0% |
| 0 | 3 | none (global) | 100% | 0.497 | 0.501 | 0.499 | 0.501 | 0.499 | 0.496 | 0.501 | 0.305 | 0.305 | 0.0% |
| 0 | 4 | none (global) | 100% | 0.497 | 0.499 | 0.499 | 0.500 | 0.497 | 0.496 | 0.500 | 0.300 | 0.300 | 0.0% |
| 0 | 5 | none (global) | 100% | 0.502 | 0.502 | 0.497 | 0.504 | 0.500 | 0.507 | 0.506 | 0.302 | 0.302 | 0.0% |
| 0 | 6 | none (global) | 100% | 0.496 | 0.501 | 0.498 | 0.503 | 0.498 | 0.493 | 0.504 | 0.301 | 0.301 | 0.0% |
| 0 | 7 | none (global) | 100% | 0.497 | 0.500 | 0.498 | 0.501 | 0.498 | 0.500 | 0.500 | 0.298 | 0.298 | 0.0% |
| 1 | 0 | 1-1 | 42% | 0.548 | 0.500 | 0.492 | 0.506 | 0.620 | 0.508 | 0.509 | 0.274 | 0.274 | 0.0% |
| 1 | 1 | 2-2 | 58% | 0.473 | 0.499 | 0.506 | 0.494 | 0.387 | 0.502 | 0.491 | 0.272 | 0.272 | 0.0% |
| 1 | 2 | none (global) | 100% | 0.502 | 0.507 | 0.492 | 0.511 | 0.496 | 0.509 | 0.513 | 0.266 | 0.266 | 0.0% |
| 1 | 3 | none (global) | 100% | 0.499 | 0.506 | 0.492 | 0.511 | 0.499 | 0.500 | 0.512 | 0.270 | 0.270 | 0.0% |
| 1 | 4 | none (global) | 100% | 0.503 | 0.502 | 0.496 | 0.504 | 0.497 | 0.509 | 0.506 | 0.262 | 0.262 | 0.0% |
| 1 | 5 | none (global) | 100% | 0.499 | 0.502 | 0.501 | 0.499 | 0.496 | 0.502 | 0.499 | 0.269 | 0.269 | 0.0% |
| 1 | 6 | none (global) | 100% | 0.503 | 0.500 | 0.503 | 0.496 | 0.498 | 0.509 | 0.495 | 0.265 | 0.265 | 0.0% |
| 1 | 7 | none (global) | 100% | 0.500 | 0.507 | 0.498 | 0.505 | 0.497 | 0.501 | 0.503 | 0.283 | 0.283 | 0.0% |
| 2 | 0 | 1-1 | 42% | 0.562 | 0.498 | 0.500 | 0.498 | 0.598 | 0.494 | 0.502 | 0.281 | 0.281 | 0.0% |
| 2 | 1 | 2-2 | 58% | 0.454 | 0.505 | 0.498 | 0.504 | 0.404 | 0.493 | 0.502 | 0.304 | 0.303 | 0.0% |
| 2 | 2 | none (global) | 100% | 0.498 | 0.505 | 0.499 | 0.504 | 0.497 | 0.503 | 0.500 | 0.264 | 0.264 | 0.0% |
| 2 | 3 | none (global) | 100% | 0.498 | 0.499 | 0.502 | 0.497 | 0.497 | 0.499 | 0.491 | 0.259 | 0.259 | 0.0% |
| 2 | 4 | none (global) | 100% | 0.501 | 0.499 | 0.500 | 0.500 | 0.496 | 0.506 | 0.501 | 0.257 | 0.257 | 0.0% |
| 2 | 5 | none (global) | 100% | 0.499 | 0.502 | 0.495 | 0.505 | 0.501 | 0.502 | 0.503 | 0.275 | 0.275 | 0.0% |
| 2 | 6 | none (global) | 100% | 0.498 | 0.499 | 0.506 | 0.495 | 0.498 | 0.502 | 0.494 | 0.276 | 0.276 | 0.0% |
| 2 | 7 | none (global) | 100% | 0.501 | 0.498 | 0.502 | 0.496 | 0.499 | 0.507 | 0.494 | 0.251 | 0.251 | 0.0% |
| 3 | 0 | 1-1 | 42% | 0.537 | 0.502 | 0.495 | 0.506 | 0.611 | 0.501 | 0.512 | 0.259 | 0.259 | 0.0% |
| 3 | 1 | 2-2 | 58% | 0.450 | 0.501 | 0.500 | 0.500 | 0.396 | 0.502 | 0.495 | 0.302 | 0.302 | 0.0% |
| 3 | 2 | none (global) | 100% | 0.498 | 0.496 | 0.499 | 0.498 | 0.497 | 0.501 | 0.493 | 0.250 | 0.250 | 0.0% |
| 3 | 3 | none (global) | 100% | 0.496 | 0.500 | 0.500 | 0.500 | 0.497 | 0.493 | 0.494 | 0.256 | 0.256 | 0.0% |
| 3 | 4 | none (global) | 100% | 0.502 | 0.506 | 0.493 | 0.510 | 0.497 | 0.510 | 0.510 | 0.271 | 0.270 | 0.0% |
| 3 | 5 | none (global) | 100% | 0.498 | 0.500 | 0.497 | 0.504 | 0.497 | 0.498 | 0.503 | 0.267 | 0.267 | 0.0% |
| 3 | 6 | none (global) | 100% | 0.498 | 0.504 | 0.495 | 0.507 | 0.497 | 0.500 | 0.503 | 0.271 | 0.271 | 0.0% |
| 3 | 7 | none (global) | 100% | 0.498 | 0.501 | 0.497 | 0.504 | 0.497 | 0.501 | 0.504 | 0.268 | 0.268 | 0.0% |

Picking the best of these heads afterwards would be choosing on test data; the verdict uses the overall numbers only.

## Cost

**2.34 GPU-hours** over both GPUs, including interrupted attempts and detect.py.

| run | physical GPU | s/epoch | epochs | hours | checkpoint epoch |
|---|---|---|---|---|---|
| A_s0 | 3 | 12.2 | 84 | 0.28 | 43 |
| A_s1 | 1 | 11.0 | 100 | 0.31 | 82 |
| B2_s0 |  |  |  | reuses B2_tune_b1.0_s0 | 38 |
| B2_s1 | 1 | 18.4 | 100 | 0.51 | 80 |
| B2_tune_b0.1_s0 | 1 | 19.1 | 91 | 0.49 | 50 |
| B2_tune_b1.0_s0 | 3 | 18.8 | 79 | 0.41 | 38 |

## How it was run

- No earlier PATTERN result exists in this repository, so the model is the default of `train_hop_masked_transformer.py`: K=3, contiguous hops, d=128, H=8, L=4, dropout 0.2, lr 0.001, batch 64, at most 100 epochs. Loss: class-weighted cross-entropy.
- B2's target rate r falls from 0.9 to 0.3 over the first 30 epochs, then stays there.
- For A and B2 alike, early stopping (patience 40) cannot end a run before epoch 40, and the checkpoint is the best validation epoch from epoch 30 on, so every B2 checkpoint has a finished schedule.
- Environment: python 3.10.12 | torch 1.13.1 | cuda 11.7 | gpu NVIDIA RTX A6000.

Decision rules, fixed before the results:

- **Identifies noise: yes** if the gate's overall AUROC is at least 0.80 and it is at least 0.60 for pattern and for non-pattern queries separately. **Partly** if the overall AUROC is at least 0.60. **No** otherwise.
- **Better than plain attention** if the gate's AUROC beats A's attention by at least 0.02, both overall and within-query, in every seed.
- **Accuracy kept** if B2's mean test accuracy is at most 0.5 points below A's.
- If A's mean test accuracy is below 0.55 (chance is 0.50), the model did not learn the task and the detection numbers are **not interpretable**.
