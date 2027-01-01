# Synthetic benchmark: where does the hop-masked model learn signals that others miss?

The text outside the results section was written before the final runs, from the pilot, the tuning and the tuning fixes. The results section is generated from the runs.

## Short version

- **T3 (average edge value on a path) is our main result.** After tuning, only our model learned it at k = 10 with 2,000 training graphs. At k = 2 all four baselines learn it too, so the claim is about longer paths.
- **T1 (source at an exact distance) is shared with Graphormer,** and with GRIT up to k = 4. At k = 6 GatedGCN, GPS and GRIT failed.
- **C2 (node at distance 5) no longer sets us apart.** GPS and GRIT learn it once tuned, and Graphormer scores highest.
- **Our head layout does not matter.** One, two or about three distances per head gave the same validation accuracy within 0.01.
- **T1 and T3 suit our design**, and our model has known limits. Both are described below.

## The question

Can our model learn a planted signal from limited data where other graph models struggle? The claim under test is about learning from limited data. It is not that the other models cannot express these signals: Graphormer's attention bias, for example, contains the average of the encoded edge values along a path, which is the form of the T3 label.

## How to read the tasks

| task | label depends on | role |
|---|---|---|
| T1 | the source at exactly distance k, among 8 sources | **favours our design**: each head sees only certain distances |
| T3 | the average edge value on the path from source to target | **favours our design**: path-edge embeddings are summed, and heads are tied to distances |
| C1 | the edge between target and source | control |
| C2_k1 | the target node and a source at distance 1 | control, added after the pilot |
| C2 | the target node and a source at distance 5 | long-range test |

- C2 was planned as a control. Three baselines missed it in the pilot, and it needs a lookup at distance 5, so it is now reported as a long-range test. C2_k1 replaces it as the node control.
- A win on T1 or T3 shows that our design fits such signals. It does not show that the model is better in general.
- T2 (farthest source) was not run.

## Before the final runs: pilot and tuning

One seed each. Pilot numbers are test accuracy, tuning numbers validation accuracy.

| model | C1 | C2 | T1 k = 6 | T3 k = 10 |
|---|---|---|---|---|
| Ours | 0.982 | 0.953 | 0.986 | 0.976 |
| GatedGCN | 0.980 | 0.736 | 0.536 | 0.543 |
| GPS + RWSE | 0.985 | 0.951 | 0.552 | 0.533 |
| GRIT + RRWP | 0.985 | 0.954 | 0.549 | 0.664 |
| Graphormer | 0.986 | 0.982 | 0.994 | 0.557 |

*Best of 8 configurations on validation (`TUNING.md`). The best shortcut scores 0.844, 0.752, 0.627 and 0.696 on the test set.*

- **C2 depends on tuning.** With default settings GPS and GRIT missed it (0.728 and 0.751 in the pilot) and learned it only with 8,000 graphs (`C2_CHECK.md`). Tuned, they learn it from 2,000. Defaults alone would have overstated our advantage.
- **Easier levels** (validation, `TUNING_FIX.md`). T3 at k = 2: Graphormer 0.988, GPS 0.938, GRIT 0.933, GatedGCN 0.931. T1 at k = 4: GRIT 0.983, while GPS (0.559) and GatedGCN (0.549) failed, so their T1 configurations are close to a random choice.
- **Head layout.** The best validation accuracies of our three layouts (21, 11 or 8 heads) differ by at most 0.009 on any task, which is within noise. One head per distance is not needed.

## Rules for the final results, fixed in advance

1. **"Ours better" at a level** only if the median of our 3 seeds is more than 0.05 above the best baseline's median, and all 3 of our seeds are above that median.
2. **Tuning** uses validation accuracy only: 8 configurations per model, at T1 k = 6, T3 k = 10, C1 and C2. The configuration chosen for a task is used at all its levels. C2_k1 uses the one chosen for C2.
   - **Added after the tuning, in favour of the baselines:** a model that failed at the middle level with all 8 configurations is tuned again at an easier one, T1 k = 4 (GatedGCN, GPS, GRIT) or T3 k = 2 (all four baselines), and uses that choice.
   - Two GRIT runs at T1 k = 6 may have stopped too early. They are repeated for all 100 epochs. If either beats the best shortcut by 0.05, GRIT trains without early stopping on T1. Neither did. Results: `TUNING_FIX.md`.
   - **Added after those runs, in favour of the baselines:** two Graphormer configurations began to learn T3 at k = 2 only after about 50 epochs. The four baselines therefore train for all 100 epochs at T3 k = 5, 10 and 20 and at T1 k = 6 and 8. Our model keeps early stopping. With 8,000 graphs every model keeps it, because an epoch there has four times as many steps.
3. **Exception for GatedGCN.** With fewer than k layers it cannot see the source. At such a level it uses its best configuration, by validation, with at least k layers.
4. **Attribution** is reported only where a model's median beats the best shortcut by at least 0.05.
5. **Seeds** 1, 2 and 3. Seed 0 chose the configurations, so it is not used again.
6. **Ablations** of our model use its chosen configuration and are not tuned again: path embeddings off (T3, C1) and hop masks off (T1, T3).

## Results

<!-- results:begin (written by report_final.py) -->

Not run yet.

<!-- results:end -->

## Known limits of our model

From an earlier rerun on other synthetic data (2,000 training graphs, median of 3 seeds, commit d233f38 on `virtual_node`). A result passed if it reached both 0.75 and the shortcut + 0.10.

| signal | k | best version | shortcut | result |
|---|---|---|---|---|
| order of the edges on the path | 2 | 0.846 | 0.75 | weak |
| order of the edges on the path | 5 | 0.664 | 0.69 | fail |
| order of the edges on the path | 10 | 0.604 | 0.60 | fail |
| edge at a given position on the path | 2 | 0.928 | 0.75 | pass, with `--path_pool attn` |
| edge at a given position on the path | 5 | 0.580 | 0.65 | fail |
| several tied shortest paths | 5 | 0.654 | 0.65 | fail, with `--path_ties uniform` |

- **Edge order and position lookup fail at k ≥ 5** (position lookup was not run beyond 5). The model memorises the training graphs instead.
- **Tied shortest paths are unsolved.** All graphs in this benchmark are trees, with one path per pair, so it does not test this.
- T3 only needs an average, which ignores order. Success on T3 says nothing about these limits.
- The heads cover distances 1 to 20. About 8% of node pairs are further apart and are seen only by the global head.

Our model is `hop_masked_clean` at 10862c5, the newest pushed version. The mentor's newer uncommitted work is not included.

## Proposed task that does not suit our design (not run)

**Neighbourhood sum:** the label is the sign of the sum of a·x over all nodes within distance k of the target. No node is flagged as a source.

- **Why it does not suit us:** each of our heads averages one distance, or a few. The label needs every node to count equally, and the number of nodes at each distance differs from graph to graph. Weighting all distances equally, which comes naturally to one head per distance, reaches only 0.868, 0.835, 0.810 and 0.781 at k = 2, 4, 6 and 8, even with the true hidden vector (2,000 graphs each).
- **Who it suits:** Graphormer and GRIT can give equal attention to everything within distance k. Our layouts with wider heads should cope better than one head per distance.
- **Cost:** about 17 GPU-hours, at pilot run times: 8 configurations for each of the 5 models at k = 4, then 3 seeds at k = 2, 4 and 8.

## Deviations from the official code

Listed in `synthetic_bench/BASELINES.md`: one shared training loop, a readout at the target node, linear encoders for continuous features, and the versions used.

The final runs use a different GPU and a newer PyTorch (RTX PRO 6000 Blackwell, torch 2.7.1) than the pilot and the tuning (RTX A6000, torch 1.13.1), because the older PyTorch does not support that card. All five models changed together, so the final results are comparable with each other; several runs also share each GPU, so seconds per epoch are only a rough guide and are not comparable with the earlier files. With identical weights, both versions give the same outputs (`BASELINES.md`).
