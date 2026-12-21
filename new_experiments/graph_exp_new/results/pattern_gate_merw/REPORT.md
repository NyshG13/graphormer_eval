# EXP 3 (MERW node features) with a cost-per-neighbour gate on PATTERN

The question: does the gate give a low keep-probability p to pairs of one pattern and one non-pattern node ("cross" pairs, the noise)? The model never sees labels for this; they are used only in the analysis below.

## Decision rule

Written before any result existed.

- **The gate identifies noise: yes** if the within-query AUROC of its keep-probability p is at least 0.70 on both seeds *and* clearly above the softmax control. "Clearly" means at least 0.05 higher on both seeds.
- **Partial** if the lower seed is between 0.55 and 0.70, or if both reach 0.70 but the softmax control is about as good.
- **No** if the lower seed is below 0.55.
- **Accuracy is kept** if B2's mean test accuracy is at most 1 point below EXP 3's logged 0.9020. That log reports *plain* accuracy, so plain accuracy is compared with it. Weighted accuracy is listed next to it.
- A seed with weighted accuracy below 0.55 (chance is 0.50) did not learn the task. The verdict then says so first, because its AUROC does not answer the question.

The within-query AUROC ranks the keys of one query, then averages over all queries of all heads, so neighbour counts cannot inflate it.

## Verdict

**The gate identifies noise: no.** Its within-query AUROC is seed 0: 0.504, seed 1: 0.515, and 0.5 is chance. Within a query's neighbours, p says almost nothing about which ones have the other label.

The softmax control reaches 0.478. The gate is clearly above it on 0 of 2 seeds.

On average the gate keeps same-label pairs with p = 0.316 and cross-label pairs with p = 0.318.

**Accuracy is kept:** B2 reaches 0.8994 on test against EXP 3's logged 0.9020 (-0.26 points, plain accuracy).

## Accuracy

| model | val acc | test acc | test weighted acc | checkpoint epoch | epochs run |
|---|---|---|---|---|---|
| EXP 3 (from its log, not rerun) | 0.9006 | 0.9020 | not logged | 58 |  |
| EXP 3 checkpoint, evaluated here |  | 0.9019 | 0.7919 | 58 |  |
| B2, seed 0 | 0.8958 | 0.8962 | 0.7741 | 94 | 100 (max_epochs) |
| B2, seed 1 | 0.9018 | 0.9025 | 0.8011 | 68 | 99 (early_stopping) |
| **B2, mean** | 0.8988 | **0.8994** | 0.7876 |  |  |

Plain accuracy looks high on PATTERN because about 82% of the nodes are non-pattern: always answering "non-pattern" scores about 0.82 (weighted 0.50). For scale, a small tree model that sees only how many neighbours a node has scores 0.900 (weighted 0.79) on 1,000 test graphs.

## Noise detection on the test graphs

AUROC: 1 means every same pair scores above every cross pair, 0.5 is chance. All pairs a head may attend to count, self excluded.

| score | AUROC | all queries | per seed | pattern queries | non-pattern queries |
|---|---|---|---|---|---|
| B2 gate p | within-query | 0.509 | 0.504, 0.515 | 0.484 | 0.515 |
| B2 gate p | pooled | 0.494 | 0.487, 0.501 | 0.505 | 0.492 |
| B2 attention | within-query | 0.503 | 0.514, 0.492 | 0.493 | 0.505 |
| B2 attention | pooled | 0.502 | 0.508, 0.497 | 0.494 | 0.507 |
| EXP 3 softmax attention | within-query | 0.478 | 0.478 | 0.532 | 0.466 |
| EXP 3 softmax attention | pooled | 0.492 | 0.492 | 0.517 | 0.487 |

Read the within-query rows first. The gate and the attention come from the same query-key score, so inside one query they usually rank the neighbours identically; the pooled rows also reflect how many neighbours each query has.

### Keep-probability p

| queries | mean p, same | mean p, cross | cross pairs with p < 0.1 | same pairs with p < 0.1 |
|---|---|---|---|---|
| all | 0.316 | 0.318 | 0.0% | 0.0% |
| pattern | 0.319 | 0.318 | 0.0% | 0.0% |
| non-pattern | 0.316 | 0.318 | 0.0% | 0.0% |

28.4% of all pairs are cross pairs. The target rate ended at r = 0.3: a gate that learned nothing would sit near that value for every pair.

### Per layer and head (mean over seeds)

| layer | head | hops | sees | p, within-query | p, within-query, pattern queries | p, within-query, non-pattern queries | p, pooled | B2 attention, pooled | EXP 3 softmax, within-query | p same | p cross | cross with p < 0.1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 1-1 | 42% | 0.416 | 0.628 | 0.371 | 0.434 | 0.538 | 0.347 | 0.312 | 0.325 | 0.0% |
| 0 | 1 | 2-2 | 58% | 0.472 | 0.520 | 0.462 | 0.501 | 0.386 | 0.349 | 0.303 | 0.305 | 0.0% |
| 0 | 2 | 3-3 | 100% | 0.499 | 0.475 | 0.504 | 0.510 | 0.507 | 0.355 | 0.301 | 0.301 | 0.0% |
| 0 | 3 | 4-4 | 100% | 0.488 | 0.500 | 0.485 | 0.513 | 0.503 | 0.344 | 0.302 | 0.301 | 0.0% |
| 0 | 4 | 5-5 | 100% | 0.441 | 0.597 | 0.408 | 0.433 | 0.460 | 0.443 | 0.300 | 0.300 | 0.0% |
| 0 | 5 | 6-6 | 100% | 0.401 | 0.647 | 0.348 | 0.440 | 0.470 | 0.389 | 0.302 | 0.307 | 0.0% |
| 0 | 6 | 7-7 | 100% | 0.511 | 0.490 | 0.515 | 0.536 | 0.489 | 0.574 | 0.302 | 0.302 | 0.0% |
| 0 | 7 | none | 100% | 0.602 | 0.367 | 0.652 | 0.567 | 0.485 | 0.371 | 0.300 | 0.299 | 0.0% |
| 1 | 0 | 1-1 | 42% | 0.540 | 0.449 | 0.560 | 0.503 | 0.575 | 0.526 | 0.314 | 0.319 | 0.0% |
| 1 | 1 | 2-2 | 58% | 0.509 | 0.477 | 0.515 | 0.474 | 0.426 | 0.614 | 0.310 | 0.318 | 0.0% |
| 1 | 2 | 3-3 | 100% | 0.534 | 0.461 | 0.550 | 0.513 | 0.548 | 0.602 | 0.301 | 0.303 | 0.0% |
| 1 | 3 | 4-4 | 100% | 0.472 | 0.518 | 0.462 | 0.490 | 0.494 | 0.618 | 0.301 | 0.301 | 0.0% |
| 1 | 4 | 5-5 | 100% | 0.601 | 0.426 | 0.639 | 0.602 | 0.553 | 0.497 | 0.301 | 0.301 | 0.0% |
| 1 | 5 | 6-6 | 100% | 0.592 | 0.391 | 0.635 | 0.535 | 0.564 | 0.621 | 0.299 | 0.299 | 0.0% |
| 1 | 6 | 7-7 | 100% | 0.433 | 0.578 | 0.402 | 0.476 | 0.514 | 0.346 | 0.302 | 0.304 | 0.0% |
| 1 | 7 | none | 100% | 0.524 | 0.414 | 0.547 | 0.462 | 0.511 | 0.572 | 0.301 | 0.301 | 0.0% |
| 2 | 0 | 1-1 | 42% | 0.633 | 0.295 | 0.706 | 0.497 | 0.651 | 0.630 | 0.746 | 0.746 | 0.0% |
| 2 | 1 | 2-2 | 58% | 0.537 | 0.437 | 0.559 | 0.502 | 0.455 | 0.475 | 0.512 | 0.500 | 0.0% |
| 2 | 2 | 3-3 | 100% | 0.460 | 0.573 | 0.436 | 0.474 | 0.480 | 0.507 | 0.302 | 0.302 | 0.0% |
| 2 | 3 | 4-4 | 100% | 0.523 | 0.490 | 0.530 | 0.516 | 0.503 | 0.585 | 0.301 | 0.301 | 0.0% |
| 2 | 4 | 5-5 | 100% | 0.539 | 0.423 | 0.563 | 0.485 | 0.523 | 0.477 | 0.302 | 0.302 | 0.0% |
| 2 | 5 | 6-6 | 100% | 0.530 | 0.481 | 0.541 | 0.501 | 0.512 | 0.436 | 0.302 | 0.302 | 0.0% |
| 2 | 6 | 7-7 | 100% | 0.519 | 0.484 | 0.526 | 0.480 | 0.496 | 0.487 | 0.302 | 0.302 | 0.0% |
| 2 | 7 | none | 100% | 0.485 | 0.524 | 0.476 | 0.483 | 0.534 | 0.438 | 0.302 | 0.302 | 0.0% |
| 3 | 0 | 1-1 | 42% | 0.419 | 0.613 | 0.377 | 0.434 | 0.520 | 0.352 | 0.357 | 0.381 | 0.4% |
| 3 | 1 | 2-2 | 58% | 0.494 | 0.483 | 0.497 | 0.474 | 0.463 | 0.503 | 0.414 | 0.419 | 0.0% |
| 3 | 2 | 3-3 | 100% | 0.460 | 0.536 | 0.444 | 0.485 | 0.492 | 0.509 | 0.303 | 0.304 | 0.0% |
| 3 | 3 | 4-4 | 100% | 0.520 | 0.469 | 0.531 | 0.516 | 0.495 | 0.523 | 0.303 | 0.303 | 0.0% |
| 3 | 4 | 5-5 | 100% | 0.502 | 0.491 | 0.504 | 0.483 | 0.511 | 0.380 | 0.302 | 0.302 | 0.0% |
| 3 | 5 | 6-6 | 100% | 0.595 | 0.351 | 0.647 | 0.537 | 0.547 | 0.449 | 0.303 | 0.303 | 0.0% |
| 3 | 6 | 7-7 | 100% | 0.506 | 0.472 | 0.514 | 0.479 | 0.517 | 0.518 | 0.303 | 0.303 | 0.0% |
| 3 | 7 | none | 100% | 0.544 | 0.425 | 0.569 | 0.501 | 0.509 | 0.460 | 0.302 | 0.302 | 0.0% |

"Sees" is the share of node pairs the head may attend to; 100% means it is effectively global, whatever its hop range. The verdict uses the average over all heads: picking the best head afterwards would be choosing on test data.

## Cost

**1.79 GPU-hours**: 1.77 training, 0.01 detection.

| run | physical GPU | s/epoch | epochs | training hours |
|---|---|---|---|---|
| B2_s0 | 3 | 32.2 | 100 | 0.89 |
| B2_s1 | 3 | 32.3 | 99 | 0.88 |

## How it was run

- Configuration read from: `log_pattern_merw_node.log`. Model code: revision 9a663b3.
- Model: K=8, d=64, H=8, L=4, contiguous hops, dropout 0.1, MERW 20 walks of length 3 (concat).
- Added to EXP 3: the gate, with β = 1 and a target rate r that falls from 0.9 to 0.3 over the first 30 epochs. The self pair is never gated.
- Changed from EXP 3: no early stopping before epoch 40, and the checkpoint is the best validation epoch from epoch 30 on, so its schedule is finished.
- MERW walks bring features of nearby nodes into the input, before attention. The gate does not act on them, so closing it does not remove all information from cross-label nodes.
- Environment: python 3.10.12 | torch 1.13.1 | cuda 11.7 | gpu NVIDIA RTX A6000.
