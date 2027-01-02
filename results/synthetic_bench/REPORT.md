# Synthetic benchmark: where does the hop-masked model learn signals that others miss?

The short version was rewritten after the final runs. The rules were fixed before them and have not changed. The results section is generated from the runs.

## Short version

Numbers are median test accuracy over 3 seeds, with 2,000 training graphs unless stated.

- **T3 (average edge value on a path) is our main result.** At k = 10 and 20 only our model learns it (0.968 and 0.964). No baseline beats the best shortcut there (0.696 and 0.695). At k = 2 every model learns it, and at k = 5 Graphormer matches us in 2 of 3 seeds.
- **Less data is needed than for GRIT.** At k = 10 GRIT fails with 2,000 graphs (0.651) and learns with 8,000 (0.951), where our model reaches 0.985. This is the only baseline for which the results show a difference in data needed. GatedGCN stays below the shortcut at every size. With 8,000 graphs Graphormer and GPS do not even fit the training set (accuracy 0.51 to 0.55), so their failure is one of training, and other settings might fix it.
- **500 graphs are too few for our model as well.** It is ahead of the baselines (0.720), but only 0.024 above the best shortcut, so we do not count T3 as learned there.
- **On T3 the path embeddings matter, not the hop masks.** Without masks our model scores the same at every distance (within 0.006). The T3 result is therefore evidence for the path embeddings, not for hop masking.
- **T1 (source at an exact distance) is shared with Graphormer,** which learns it at every distance, as we do. GRIT learns it up to k = 4, and in 1 of 3 seeds at k = 8. GPS and GatedGCN learn only k = 2.
- **On T1 the hop masks do matter from k = 6.** Without them the median falls from 0.979 to 0.615 at k = 6 and from 0.981 to 0.702 at k = 8. Results then vary a lot between seeds (0.504 to 0.972 at k = 8), so the masks make learning reliable; they are not strictly required.
- **C2 (node at distance 5) does not set us apart.** Graphormer is best (0.968), GPS and GRIT reach 0.949, and our model 0.941. GatedGCN fails.
- **All five models pass both controls,** so the failures above are not caused by a broken setup.
- **Models that learn a signal do use the planted items.** On T3 our model picks them out less sharply than the baselines that also learn it: at k = 2 our hit rate is 0.677 against 0.757 to 0.870, and at k = 10 with 8,000 graphs 0.726 against 0.855 for GRIT.
- **Our head layout does not matter.** In the tuning, one, two or about three distances per head gave the same validation accuracy within 0.01.

**What this supports:** on signals spread along long paths, our model learns from fewer graphs than GRIT, and where the other three baselines fail. **What it does not support:** that our model is better in general, that the baselines cannot express these signals, or that hop masking is the reason for the T3 result. T1 and T3 suit our design, and our model has known limits. Both are described below.

## The question

Can our model learn a planted signal from limited data where other graph models struggle? The claim under test is about learning from limited data. It is not that the other models cannot express these signals: Graphormer's attention bias, for example, contains the average of the encoded edge values along a path, which is the form of the T3 label.

## How to read the tasks

| task | label depends on | role |
|---|---|---|
| T1 | the source at exactly distance k, among 8 sources | **favours our design**: each head sees only certain distances |
| T3 | the average edge value on the path from source to target | **favours our design**: path-edge embeddings are summed. Heads are also tied to distances, but the ablation shows T3 does not need that |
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

Median test accuracy over 3 seeds (lowest-highest). Bold: highest median. "Ours better?" applies rule 1. A model "learns" a signal if its median beats the best shortcut by at least 0.05. In the charts, dots are medians and vertical lines run from the lowest to the highest seed.

### T3: average edge value on the path (main result)

| model | k = 2 | k = 5 | k = 10 | k = 20 |
|---|---|---|---|---|
| *best shortcut* | *0.777* | *0.736* | *0.696* | *0.695* |
| Ours | 0.973 (0.972-0.976) | **0.974** (0.968-0.975) | **0.968** (0.967-0.972) | **0.964** (0.964-0.966) |
| GatedGCN | 0.933 (0.931-0.937) | 0.568 (0.562-0.571) | 0.509 (0.502-0.527) | 0.509 (0.501-0.515) |
| GPS + RWSE | 0.942 (0.941-0.948) | 0.526 (0.524-0.533) | 0.504 (0.501-0.513) | 0.495 (0.485-0.499) |
| GRIT + RRWP | 0.940 (0.934-0.941) | 0.719 (0.682-0.735) | 0.651 (0.650-0.668) | 0.675 (0.655-0.683) |
| Graphormer | **0.984** (0.983-0.985) | 0.973 (0.507-0.978) | 0.496 (0.484-0.519) | 0.533 (0.531-0.609) |
| ours better? | no | no | **yes** | **yes** |

**Ours better than every baseline: at k = 10, k = 20.** Signal learned: Ours at every distance; GatedGCN at k = 2; GPS + RWSE at k = 2; GRIT + RRWP at k = 2; Graphormer at k = 2, k = 5.

![Accuracy against distance](figures/accuracy_vs_distance.png)

### T3 at k = 10 with less and more training data

| model | 500 graphs | 2,000 graphs | 8,000 graphs |
|---|---|---|---|
| *best shortcut* | *0.696* | *0.696* | *0.696* |
| Ours | **0.720** (0.699-0.727) | **0.968** (0.967-0.972) | **0.985** (0.985-0.987) |
| GatedGCN | 0.492 (0.477-0.520) | 0.509 (0.502-0.527) | 0.566 (0.562-0.579) |
| GPS + RWSE | 0.500 (0.497-0.503) | 0.504 (0.501-0.513) | 0.496 (0.488-0.500) |
| GRIT + RRWP | 0.538 (0.522-0.551) | 0.651 (0.650-0.668) | 0.951 (0.948-0.956) |
| Graphormer | 0.500 (0.497-0.513) | 0.496 (0.484-0.519) | 0.492 (0.482-0.492) |
| ours better? | **yes** | **yes** | no |

**Ours better than every baseline: at 500 graphs, 2,000 graphs.** Signal learned: Ours at 2,000 graphs, 8,000 graphs; GatedGCN at no size; GPS + RWSE at no size; GRIT + RRWP at 8,000 graphs; Graphormer at no size.

![Accuracy against training size](figures/accuracy_vs_data.png)

With 8,000 graphs GRIT + RRWP also learns T3, so the difference there is the amount of data needed, not what can be learned.

### T1: source at exactly distance k

| model | k = 2 | k = 4 | k = 6 | k = 8 |
|---|---|---|---|---|
| *best shortcut* | *0.599* | *0.603* | *0.627* | *0.601* |
| Ours | **0.987** (0.981-0.989) | **0.983** (0.981-0.990) | 0.979 (0.978-0.981) | 0.981 (0.978-0.983) |
| GatedGCN | 0.968 (0.968-0.976) | 0.498 (0.480-0.505) | 0.491 (0.480-0.507) | 0.506 (0.502-0.512) |
| GPS + RWSE | 0.981 (0.977-0.982) | 0.516 (0.499-0.523) | 0.547 (0.538-0.548) | 0.539 (0.536-0.552) |
| GRIT + RRWP | 0.984 (0.983-0.989) | 0.978 (0.976-0.983) | 0.538 (0.515-0.551) | 0.563 (0.552-0.949) |
| Graphormer | 0.986 (0.983-0.987) | 0.981 (0.976-0.986) | **0.989** (0.988-0.990) | **0.987** (0.983-0.988) |
| ours better? | no | no | no | no |

**Ours better than every baseline: at no distance.** Signal learned: Ours at every distance; GatedGCN at k = 2; GPS + RWSE at k = 2; GRIT + RRWP at k = 2, k = 4; Graphormer at every distance.

### C2: long-range node test

| model | C2, distance 5 |
|---|---|
| *best shortcut* | *0.752* |
| Ours | 0.941 (0.932-0.944) |
| GatedGCN | 0.728 (0.725-0.732) |
| GPS + RWSE | 0.949 (0.943-0.957) |
| GRIT + RRWP | 0.949 (0.929-0.964) |
| Graphormer | **0.968** (0.965-0.972) |
| ours better? | no |

**Ours better than every baseline: no.** Signal learned: Ours yes; GatedGCN no; GPS + RWSE yes; GRIT + RRWP yes; Graphormer yes.

### Controls

Passed if a model closes at least half of the gap between the best shortcut and 1.

| model | C1 (edge at the target), needs 0.922 | C2_k1 (node at distance 1), needs 0.870 |
|---|---|---|
| Ours | 0.979 (0.977-0.981), pass | 0.968 (0.965-0.971), pass |
| GatedGCN | 0.983 (0.978-0.984), pass | 0.958 (0.957-0.960), pass |
| GPS + RWSE | 0.988 (0.986-0.990), pass | 0.953 (0.946-0.959), pass |
| GRIT + RRWP | 0.975 (0.972-0.978), pass | 0.953 (0.949-0.954), pass |
| Graphormer | 0.989 (0.983-0.993), pass | 0.958 (0.956-0.966), pass |

### Our model with one part removed

Same configuration as the full model, trained again from scratch, not tuned again.

| level | best shortcut | full model | path embeddings off | hop masks off |
|---|---|---|---|---|
| T3_k2 | 0.777 | 0.973 (0.972-0.976) | 0.497 (0.488-0.497), -0.476 | 0.967 (0.965-0.969), -0.006 |
| T3_k5 | 0.736 | 0.974 (0.968-0.975) | 0.496 (0.465-0.499), -0.478 | 0.974 (0.966-0.978), +0.000 |
| T3_k10 | 0.696 | 0.968 (0.967-0.972) | 0.500 (0.497-0.504), -0.468 | 0.962 (0.953-0.967), -0.006 |
| T3_k20 | 0.695 | 0.964 (0.964-0.966) | 0.509 (0.506-0.510), -0.455 | 0.962 (0.961-0.969), -0.002 |
| T1_k2 | 0.599 | 0.987 (0.981-0.989) | not run | 0.980 (0.979-0.982), -0.007 |
| T1_k4 | 0.603 | 0.983 (0.981-0.990) | not run | 0.965 (0.962-0.971), -0.018 |
| T1_k6 | 0.627 | 0.979 (0.978-0.981) | not run | 0.615 (0.575-0.811), -0.364 |
| T1_k8 | 0.601 | 0.981 (0.978-0.983) | not run | 0.702 (0.504-0.972), -0.280 |
| C1 | 0.844 | 0.979 (0.977-0.981) | 0.514 (0.513-0.520), -0.465 | not run |

- **Path embeddings off:** this removes all edge features from our model, so it cannot solve T3 or C1 by construction. It confirms that nothing else gives the label away. It does not show that path embeddings beat other ways to read edges.
- **Hop masks off:** accuracy falls by more than 0.05 at T1_k6, T1_k8. The model still knows each distance, because the path embeddings include it.

![Ablations](figures/ablations.png)

### Does each model use the planted signal?

Only where a model beats the best shortcut by 0.05. In 200 test graphs, one item's features change sign at a time. **Hit rate:** share of planted items among those with the largest effect. **AUROC:** how often a planted item has a larger effect than a distractor (0.5 = chance). **Near:** only distractors that touch a planted item. Medians over 3 seeds.

| level | model | hit rate | hit rate by chance | AUROC | AUROC, near |  |
|---|---|---|---|---|---|---|
| T3_k2 | Ours | 0.677 | 0.020 | 0.936 | 0.858 |  |
| T3_k2 | GatedGCN | 0.757 | 0.020 | 0.994 | 0.888 |  |
| T3_k2 | GPS + RWSE | 0.792 | 0.020 | 0.995 | 0.893 |  |
| T3_k2 | GRIT + RRWP | 0.805 | 0.020 | 0.990 | 0.896 |  |
| T3_k2 | Graphormer | 0.870 | 0.020 | 0.977 | 0.942 |  |
| T3_k5 | Ours | 0.622 | 0.051 | 0.911 | 0.864 |  |
| T3_k5 | Graphormer | 0.724 | 0.051 | 0.944 | 0.912 |  |
| T3_k10 | Ours | 0.594 | 0.101 | 0.887 | 0.873 |  |
| T3_k10, 8,000 graphs | Ours | 0.726 | 0.101 | 0.942 | 0.930 |  |
| T3_k10, 8,000 graphs | GRIT + RRWP | 0.855 | 0.101 | 0.979 | 0.929 |  |
| T3_k20 | Ours | 0.724 | 0.202 | 0.908 | 0.898 |  |
| T1_k2 | Ours | 0.995 | 0.125 | 0.999 |  |  |
| T1_k2 | GatedGCN | 0.965 | 0.125 | 0.993 |  |  |
| T1_k2 | GPS + RWSE | 0.990 | 0.125 | 0.999 |  |  |
| T1_k2 | GRIT + RRWP | 0.990 | 0.125 | 0.997 |  |  |
| T1_k2 | Graphormer | 0.990 | 0.125 | 0.999 |  |  |
| T1_k4 | Ours | 0.995 | 0.125 | 0.999 |  |  |
| T1_k4 | GRIT + RRWP | 0.990 | 0.125 | 0.996 |  |  |
| T1_k4 | Graphormer | 0.985 | 0.125 | 0.995 |  |  |
| T1_k6 | Ours | 0.985 | 0.125 | 0.997 |  |  |
| T1_k6 | Graphormer | 0.995 | 0.125 | 0.996 |  |  |
| T1_k8 | Ours | 0.990 | 0.125 | 0.995 |  |  |
| T1_k8 | Graphormer | 0.985 | 0.125 | 0.993 |  |  |
| C2 | Ours | 0.897 | 0.020 | 0.986 | 0.978 |  |
| C2 | GPS + RWSE | 0.792 | 0.020 | 0.989 | 0.934 |  |
| C2 | GRIT + RRWP | 0.790 | 0.020 | 0.985 | 0.915 |  |
| C2 | Graphormer | 0.975 | 0.020 | 0.993 | 0.993 |  |
| C2_k1 | Ours | 0.870 | 0.020 | 0.987 | 0.972 |  |
| C2_k1 | GatedGCN | 0.800 | 0.020 | 0.996 | 0.886 |  |
| C2_k1 | GPS + RWSE | 0.833 | 0.020 | 0.993 | 0.905 |  |
| C2_k1 | GRIT + RRWP | 0.843 | 0.020 | 0.992 | 0.914 |  |
| C2_k1 | Graphormer | 0.940 | 0.020 | 0.997 | 0.975 |  |
| C1 | Ours | 1.000 | 0.010 | 1.000 | 1.000 |  |
| C1 | GatedGCN | 0.975 | 0.010 | 1.000 | 0.987 |  |
| C1 | GPS + RWSE | 1.000 | 0.010 | 1.000 | 1.000 |  |
| C1 | GRIT + RRWP | 0.990 | 0.010 | 1.000 | 0.990 |  |
| C1 | Graphormer | 0.995 | 0.010 | 1.000 | 0.998 |  |

### Which channel our model uses

Change in test accuracy when one channel of the trained model is replaced by its mean, in all layers. Median over seeds. Of the heads, only the three with the largest losses are shown; all are in `attribution.csv`. Channels overlap, so the losses do not add up.

| level | path term | path content only | node features and flags | node features only | heads with the largest loss |
|---|---|---|---|---|---|
| T3_k2 | -0.477 | -0.480 | -0.193 | +0.007 | distances 1-3 -0.344; distances 4-6 -0.001; distances 10-12 -0.000 |
| T3_k5 | -0.463 | -0.473 | -0.212 | +0.014 | distances 4-6 -0.374; distances 19-20 -0.001; distances 1-3 -0.000 |
| T3_k10 | -0.476 | -0.461 | -0.238 | -0.005 | distances 10-12 -0.341; distances 1-3 -0.000; distances 7-9 +0.000 |
| T3_k20 | -0.444 | -0.465 | -0.098 | -0.020 | distances 19-20 -0.292; distances 1-3 -0.001; distances 4-6 -0.001 |
| T1_k2 | -0.244 | -0.002 | -0.485 | -0.479 | distances 1-2 -0.491; global head -0.006; distances 7-8 -0.002 |
| T1_k4 | -0.242 | +0.000 | -0.503 | -0.503 | distances 3-4 -0.508; global head -0.015; distances 9-10 -0.007 |
| T1_k6 | -0.231 | +0.002 | -0.478 | -0.490 | distances 5-6 -0.471; global head -0.010; distances 11-12 -0.002 |
| T1_k8 | -0.234 | +0.002 | -0.468 | -0.472 | distances 7-8 -0.471; distances 3-4 -0.002; distances 17-18 -0.002 |
| C2 | +0.003 | +0.002 | -0.445 | -0.445 | distances 4-6 -0.214; distances 7-9 -0.001; global head +0.000 |
| C2_k1 | -0.205 | -0.297 | -0.472 | -0.465 | distances 1-3 -0.281; distances 4-6 -0.001; distances 10-12 +0.000 |
| C1 | -0.475 | -0.475 | -0.193 | +0.010 | distances 1-2 -0.465; distances 9-10 -0.002; distances 19-20 -0.001 |

### Configurations and cost

| levels | model | configuration | parameters | sec/epoch | train accuracy |
|---|---|---|---|---|---|
| T3_k2, T3_k5, T3_k10, T3_k20 | Ours | 5: contiguous blocks (8 heads), dropout 0.2, lr 0.0005, wd 0.01 | 429,093 | 9.6 | 1.000-1.000 |
| T3_k2 | GatedGCN | 5: 20 layers of 62, dropout 0.2, lr 0.001, wd 0.01 | 404,675 | 3.9 | 1.000-1.000 |
| T3_k2 | GPS + RWSE | 4: RWSE 16, 6 layers, attention dropout 0.5, dropout 0.2, lr 0.001, wd 0.01 | 337,801 | 9.2 | 0.998-1.000 |
| T3_k2 | GRIT + RRWP | 5: RRWP 24, attention dropout 0.2, dropout 0.1, lr 0.001, wd 0.01 | 479,297 | 20.9 | 0.998-1.000 |
| T3_k2 | Graphormer | 7: path edges up to 20, dropout 0.1, 12 layers, lr 0.001, wd 0.1 | 493,937 | 13.2 | 0.992-0.999 |
| T3_k5, T3_k10, T3_k20 | GatedGCN | 5: 20 layers of 62, dropout 0.2, lr 0.001, wd 0.01, no early stopping | 404,675 | 3.5 | 0.953-0.996 |
| T3_k5, T3_k10, T3_k20 | GPS + RWSE | 4: RWSE 16, 6 layers, attention dropout 0.5, dropout 0.2, lr 0.001, wd 0.01, no early stopping | 337,801 | 7.3 | 0.582-0.987 |
| T3_k5, T3_k10, T3_k20 | GRIT + RRWP | 5: RRWP 24, attention dropout 0.2, dropout 0.1, lr 0.001, wd 0.01, no early stopping | 479,297 | 20.9 | 0.775-0.990 |
| T3_k5, T3_k10, T3_k20 | Graphormer | 7: path edges up to 20, dropout 0.1, 12 layers, lr 0.001, wd 0.1, no early stopping | 493,937 | 11.5 | 0.531-1.000 |
| T1_k2, T1_k4, T1_k6, T1_k8 | Ours | 7: 2 distances per head (11 heads), dropout 0.1, lr 0.002, wd 0.0003 | 429,093 | 6.9 | 0.997-1.000 |
| T1_k2, T1_k4 | GatedGCN | 7: 24 layers of 56, dropout 0.1, lr 0.001, wd 0 | 395,977 | 3.6 | 0.598-1.000 |
| T1_k2, T1_k4 | GPS + RWSE | 4: RWSE 16, 6 layers, attention dropout 0.5, dropout 0.2, lr 0.001, wd 0.01 | 337,801 | 7.6 | 0.654-1.000 |
| T1_k2, T1_k4 | GRIT + RRWP | 5: RRWP 24, attention dropout 0.2, dropout 0.1, lr 0.001, wd 0.01 | 479,297 | 25.6 | 1.000-1.000 |
| T1_k2, T1_k4 | Graphormer | 5: path edges up to 5, dropout 0.1, 12 layers, lr 0.0005, wd 0.01 | 493,937 | 3.3 | 0.987-1.000 |
| T1_k6, T1_k8 | GatedGCN | 7: 24 layers of 56, dropout 0.1, lr 0.001, wd 0, no early stopping | 395,977 | 3.5 | 0.932-0.995 |
| T1_k6, T1_k8 | GPS + RWSE | 4: RWSE 16, 6 layers, attention dropout 0.5, dropout 0.2, lr 0.001, wd 0.01, no early stopping | 337,801 | 2.8 | 0.663-0.960 |
| T1_k6, T1_k8 | GRIT + RRWP | 5: RRWP 24, attention dropout 0.2, dropout 0.1, lr 0.001, wd 0.01, no early stopping | 479,297 | 21.0 | 0.964-1.000 |
| T1_k6, T1_k8 | Graphormer | 5: path edges up to 5, dropout 0.1, 12 layers, lr 0.0005, wd 0.01, no early stopping | 493,937 | 3.2 | 0.999-1.000 |
| C2, C2_k1 | Ours | 2: contiguous blocks (8 heads), dropout 0.1, lr 0.001, wd 0.0003 | 429,093 | 3.0 | 0.982-1.000 |
| C2, C2_k1 | GatedGCN | 3: 12 layers of 80, dropout 0.2, lr 0.001, wd 0.01 | 407,281 | 2.2 | 0.769-1.000 |
| C2, C2_k1 | GPS + RWSE | 4: RWSE 16, 6 layers, attention dropout 0.5, dropout 0.2, lr 0.001, wd 0.01 | 337,801 | 2.8 | 0.992-1.000 |
| C2, C2_k1 | GRIT + RRWP | 5: RRWP 24, attention dropout 0.2, dropout 0.1, lr 0.001, wd 0.01 | 479,297 | 23.4 | 0.998-1.000 |
| C2, C2_k1 | Graphormer | 2: path edges up to 20, dropout 0.0, 12 layers, lr 0.0005, wd 0.01 | 493,937 | 8.8 | 0.986-1.000 |
| C1 | Ours | 7: 2 distances per head (11 heads), dropout 0.1, lr 0.002, wd 0.0003 | 429,093 | 3.0 | 0.999-1.000 |
| C1 | GatedGCN | 5: 20 layers of 62, dropout 0.2, lr 0.001, wd 0.01 | 404,675 | 3.0 | 1.000-1.000 |
| C1 | GPS + RWSE | 4: RWSE 16, 6 layers, attention dropout 0.5, dropout 0.2, lr 0.001, wd 0.01 | 337,801 | 3.4 | 0.996-1.000 |
| C1 | GRIT + RRWP | 6: RRWP 16, attention dropout 0.2, dropout 0.0, lr 0.001, wd 1e-05 | 478,273 | 26.3 | 0.996-0.999 |
| C1 | Graphormer | 7: path edges up to 20, dropout 0.1, 12 layers, lr 0.001, wd 0.1 | 493,937 | 8.6 | 0.997-1.000 |

The runs with 500 graphs use the T3_k10 settings. Those with 8,000 do too, but always with early stopping.

Summed run time of the final stage (several runs share a GPU, so GPU-hours are lower): 57.8 hours for training, 0.8 for attribution.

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
