# Synthetic benchmark: where does the hop-masked model learn signals that others miss?

**Status: draft.** The rules and descriptions below were written before the tuning and final runs. Final results are not in yet.

## The question

Can our model learn a planted signal from limited data where other graph models struggle? The claim under test is about learning from limited data. It is not that the other models cannot express these signals: Graphormer's attention bias, for example, contains the average of the encoded edge values along a path, which is the form of the T3 label.

## How to read the tasks

| task | label depends on | role |
|---|---|---|
| T1 | the source at exactly distance k, among 8 sources | **favours our design**: one head per distance |
| T3 | the average edge value on the path from source to target | **favours our design**: path-edge embeddings are summed, and each distance has its own head |
| C1 | the edge between target and source | control |
| C2_k1 | the target node and a source at distance 1 | control, added after the pilot |
| C2 | the target node and a source at distance 5 | long-range test |

- C2 was planned as a control. Three baselines missed it in the pilot, and it needs a lookup at distance 5, so it is now reported as a long-range test. C2_k1 replaces it as the node control.
- A win on T1 or T3 shows that our design fits such signals. It does not show that the model is better in general.
- T2 (farthest source) was not run.

## Seen in the pilot (one seed, untuned)

- **T1: Graphormer matches our model** (0.983 against 0.971 at k = 2, 0.979 against 0.972 at k = 6). GRIT also matches at k = 2.
- **C2: Graphormer scores higher than our model** (0.963 against 0.926).
- **T3: only our model learned it** (0.964 at k = 5, 0.967 at k = 10; the best baseline reached 0.645 and 0.587). The best shortcut scores 0.736 and 0.696.

Full table: `PILOT.md`. These numbers check the setup and do not rank the models.

## Rules for the final results, fixed in advance

1. **"Ours better" at a level** only if the median of our 3 seeds is more than 0.05 above the best baseline's median, and all 3 of our seeds are above that median.
2. **Tuning** uses validation accuracy only: 8 configurations per model, at T1 k = 6, T3 k = 10, C1 and C2. The configuration chosen for a task is used at all its levels. C2_k1 uses the one chosen for C2.
3. **Exception for GatedGCN.** With fewer than k layers it cannot see the source. At such a level it uses its best configuration, by validation, with at least k layers.
4. **Attribution** is reported only where a model beats the best shortcut by at least 0.05.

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

## Results

To be added after the final runs.
