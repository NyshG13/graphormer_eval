# Peptides-struct model (Optuna trial #103): settings, protocol check, SOTA check

Read-only audit, 2026-12-29. Nothing was trained and no model code was changed.

## Verdict

- **Our test MAE is 0.2531 ± 0.0036 (4 seeds), worse than the state of the art.** Lower is better. A tuned plain GCN gets 0.2460, and the best deep model whose paper we checked (GCN+) gets 0.2421.
- **The 0.2445 number is a validation score.** It comes from one seed, the best of 150 trials. It must not be compared with published test scores.
- **The model has 850,059 parameters, 1.7 times the 500k limit of the benchmark.** Recent papers still keep to that limit.
- **Everything else follows the standard protocol:** official split, 4 seeds, test read at the best-validation epoch, standard MAE.
- **A peptides-struct SOTA claim is not supported** by any run found in this repository.

## 1. Where the numbers come from

| Item | What was found |
|---|---|
| Search log | `optuna_hop_mask_struct.log` (commit c453708). It holds two searches; #103 is in the second. |
| Second search | Started 2026-05-30 00:58. 150 trials: 38 finished, 112 stopped early (18 of these were invalid width/head combinations). Full training set, at most 200 epochs, patience 10, seed 0, TPE sampler with median pruning. |
| Trial #103 | Best of the 150. **Val MAE 0.24449** at epoch 61, stopped at epoch 71. **No test MAE was logged and no checkpoint was kept.** |
| Runner-up trials | #13 0.2446, #73 0.2460, #101 0.2467, #106 0.2482 (all val) |
| Optuna database | Not in any branch. The log mentions the name `optuna_struct2.db`. |
| Script | `optuna_hop_masked_search.py`, `hyperparam_tuning` branch. The log records neither the exact command nor the commit; by date, 9d6fc1e or a neighbour is most likely. Building #103 at eight nearby commits gives 850,059 parameters every time. |
| PART A | Branch `struct-sparse-attn`, results in commit 6909918. Command: `python scripts/struct_sparse/train_struct_sparse.py --variant A --seed S --eval_test` for S = 0, 1, 2, 3 |
| Checkpoints | `checkpoints_struct_sparse/A_s0.pt` to `A_s3.pt`, on the VM only. The fingerprint run used these same four files and reproduced their test scores. |
| Settings inside the checkpoints | Checked on the VM: each file stores only the weights, epoch, best val, variant, seed and attention options. The full settings are in the result files (`results/struct_sparse/partA/A_s*.json`) and the training script. |

Search space: width {128, 256, 320, 384, 512, 640}; heads {4, 8, 16, 20, 32, 40}; FFN ratio {2, 4}; layers 1–6; dropout 0.05–0.40 in steps of 0.05; hop mode {contiguous, window}; hop window 1–5; global heads 0–4; pooling {sum, mean}; learning rate 3e-4 to 3e-3 (log); weight decay 1e-5 to 1e-2 (log).

The first search in the same log (50 trials, half the training set, 20 epochs) picked a different, 7.5M-parameter model and has no link to #103.

## 2. Every setting

"Sampled" = chosen by Optuna. "Set" = given explicitly. "Default" = left at the code's default. "Absent" = the option did not exist in #103's code. The PART A column comes from the result files and the training code; the checkpoint files agree on everything they store.

### Model

| Setting | Optuna #103 | PART A | Same? | Source |
|---|---|---|---|---|
| Hidden width | 128 | 128 | yes | sampled |
| Heads | 16 (8 dims each) | 16 | yes | sampled |
| Layers | 4 | 4 | yes | sampled |
| FFN size | 512 (ratio 4, GELU) | 512 | yes | sampled |
| Max hops K | 40 | 40 | yes | set |
| Hop mode / window | contiguous / 1 | contiguous / 1 | yes | sampled |
| Hops per head | head 0: 0–3; heads 1–6: 0 plus three hops each (4–6 up to 19–21); heads 7–15: 0 plus two hops each (22–23 up to 38–39) | same | yes | follows from the above |
| Hop file | none | none | yes | absent |
| Global heads | 0 | 0 | yes | sampled |
| Head with no node pair in its hops | contributes zero | **attends to all nodes on that graph** | **NO** | code changed after #103 |
| Random hop shift in training | absent | 0.0 (default is now 0.2) | yes, in effect | set |
| random_global_prob | none | none | yes | absent |
| Path embeddings and all path_* options | none | none | yes | absent |
| Edge features / edge bias | not used | not used | yes | absent / default off |
| Node encoder | 9 atom features, embeddings summed, then Linear + GELU | same | yes | default |
| Edge encoder | none (bond features are loaded and ignored) | none | yes | default |
| LapPE | off | off | yes | default |
| RWSE, RRWP, MERW | none | none | yes | absent / default off |
| Multihop, cross-hop, block-diagonal output | off | off | yes | default (multihop absent) |
| Mixture-of-experts, virtual node, separate value size | off | off | yes | absent / default off |
| Post-GAT layers | 0 | 0 | yes | absent / default |
| Attention function | softmax | softmax | yes | default / set |
| Pooling | sum | sum | yes | sampled |
| Head | LayerNorm, Linear 128, GELU, dropout, Linear 11 | same | yes | default |
| Dropout: attention, FFN, output head | 0.05 | 0.05 | yes | sampled (one shared value) |
| Dropout: input, embedding, path | none | none | yes | no such option |
| Normalisation | LayerNorm before each block | same | yes | default |
| Residuals | ordinary; no initial residual | same | yes | default |
| Mask dropping | none | none | yes | no such option |
| Parameters | 850,059 | 850,059 | yes | counted |

The one real difference affects some graphs: in the fingerprint run, heads 6–15 switched to all-node attention on 7–27% of graphs. PART A's mean val MAE (0.2462) is within seed noise of #103's (0.2445), and seed 0 gives 0.2443.

### Training

| Setting | Optuna #103 | PART A | Same? | Source |
|---|---|---|---|---|
| Optimizer | AdamW (no decay on bias, norm and embedding weights) | same | yes | default |
| Learning rate | 4.3342e-4 | 4.3342e-4 | yes | sampled |
| Weight decay | 3.4341e-3 | 3.4341e-3 | yes | sampled |
| Schedule | linear warmup for 5% of steps, then cosine to 1e-6 over 200 epochs | same | yes | set |
| Batch size | 32 | 32 | yes | set |
| Max epochs | 200 | 200 | yes | set |
| Early stopping | patience 10 on val MAE, no minimum epochs | same | yes | set |
| Optuna pruning | on (#103 was not pruned) | none | not applicable | set |
| Gradient clipping | norm 1.0 | 1.0 | yes | set |
| Mixed precision | off | off | yes | default |
| Loss | L1 | L1 | yes | default |
| Extra target scaling by us | none | none | yes | default |
| Seeds | 0 only | 0, 1, 2, 3 | **NO** | set |
| Test set read | never | once, from the best-val checkpoint | **NO** | set |

Runs stop at epoch 48–71 of 200, so the learning rate is still high when training ends. This is allowed, but patience 10 is short (the mentor's full runs use 40).

### Data (same for both)

| Setting | Value |
|---|---|
| Source | PyTorch Geometric `LRGBDataset`, Peptides-struct |
| Split | the official LRGB split shipped with the dataset: 10,873 / 2,331 / 2,331 graphs |
| Preprocessing | shortest-path distances between nodes only |

## 3. Protocol check

| Rule | Standard | Ours | OK? |
|---|---|---|---|
| Metric | MAE averaged over 11 targets | same | yes |
| Target scale | **standardised** (see below) | same dataset values | yes |
| Split | official | official | yes |
| Seeds | 4 | 4 (PART A); #103 had 1 | yes for PART A |
| Test score | at the best-validation epoch | same | yes |
| Parameters | at most about 500k | **850,059** | **NO, 1.7 times** |

**Target scale.** The request assumed the metric is on the original, un-standardised scale. It is not: the [LRGB dataset code](https://github.com/vijaydwivedi75/lrgb) scales each target to mean 0 and standard deviation 1 before anyone sees it, and published MAEs are on that scale. Ours is too, so the numbers are comparable.

**Is the 500k limit still followed?** Yes. Tönshoff et al. call it a hard limit; S2GNN, GRED, GCN+ (2025), Fractal Nodes (2025) and PPGT (2026) all state it or stay near it. A table entry at 850k needs a clear note, or a smaller model.

**Other non-standard points**
- The tuning trial kept no test score and no checkpoint, so #103 itself cannot be re-evaluated; PART A is a retraining.
- #103 was the lowest of 150 validation scores, so 0.2445 is slightly optimistic even as a validation score.

## 4. Results

| Run | Val MAE | Test MAE | Best epoch |
|---|---|---|---|
| Optuna #103 (seed 0) | 0.2445 | not measured | 61 |
| PART A seed 0 | 0.2443 | 0.2503 | 60 |
| PART A seed 1 | 0.2482 | 0.2576 | 37 |
| PART A seed 2 | 0.2470 | 0.2544 | 39 |
| PART A seed 3 | 0.2455 | 0.2502 | 44 |
| **PART A mean ± std** | **0.2462 ± 0.0017** | **0.2531 ± 0.0036** | |

Std is the sample standard deviation over the 4 seeds. Test is about 0.007 worse than validation on average.

### Where is a SOTA claim or "best" number written?

All branches of both repositories were searched (documents, READMEs, scripts, logs). There is no paper draft, and **no sentence claims SOTA on peptides-struct with a number**. The only SOTA wording is a comment at the top of `model_hop_masked_transformer.py` and its copies, which says a different model (`model_khop_concat.py`) reaches SOTA on LRGB, with no number.

| Number | Kind | Run | Where |
|---|---|---|---|
| 0.2445 | **val** | #103, one seed | Optuna log, `train_struct_sparse.py`, `results/struct_sparse/REPORT.md` |
| 0.2531 ± 0.0036 | test | PART A, 4 seeds | `results/struct_sparse/REPORT.md` |
| 0.2517 ± 0.0021 | test | PART B1 (entmax attention), 4 seeds | same report |
| 0.2401 / **0.2454** | val / **test** | mentor's run, one run, 1.498M parameters, a different model from #103 | `hop_mask_struct_func_best_new.log` |

The mentor's 0.2454 is the best struct test score in the logs. It is level with strong published models, still behind GCN+, uses three times the parameter limit, and is a single run. An earlier log of the same size (`hop_mask_struct_func_best.log`: 1 layer, width 320, 40 heads) gave 0.2510.

### Published test MAEs

| Model | Peptides-struct test MAE | Parameters | Source |
|---|---|---|---|
| Cache-GNN + LapPE | 0.2358 ± 0.0013 | 500k | [LRGB leaderboard](https://github.com/vijaydwivedi75/lrgb); original paper not found, so **unverified** |
| GCN+ | **0.2421 ± 0.0016** | about 500k | [Luo et al. 2025](https://arxiv.org/abs/2502.09263) |
| Fingerprints + LightGBM (not a neural network) | 0.2432 (deterministic) | not stated | [Bioinformatics 2026](https://academic.oup.com/bioinformatics/article/42/5/btag179/8653978) |
| GINE + fractal nodes | 0.2446 ± 0.0018 | 500k limit | [Choi et al. 2025](https://arxiv.org/abs/2511.13010) |
| S2GCN + PE | 0.2447 ± 0.0032 | under 500k | [S2GNN 2024](https://arxiv.org/abs/2405.19121) |
| Graph ViT | 0.2449 ± 0.0016 | 561k | LRGB leaderboard |
| PPGT | 0.2450 ± 0.0017 | about 500k | [Ma et al., TMLR 2026](https://arxiv.org/abs/2504.12588) |
| GRED | 0.2455 ± 0.0013 | at most 500k | [GRED](https://arxiv.org/abs/2312.01538) |
| Tuned GCN | 0.2460 ± 0.0007 | 488k | [Tönshoff et al. 2023](https://arxiv.org/abs/2309.00367) |
| GRIT | 0.2460 ± 0.0012 | 439k | [GRIT](https://arxiv.org/abs/2305.17589) |
| Exphormer | 0.2481 ± 0.0007 | 426k | [Exphormer](https://arxiv.org/abs/2303.06147) |
| GraphGPS | 0.2500 ± 0.0005 | 504k | [GraphGPS](https://arxiv.org/abs/2205.12454) |
| Transformer + LapPE | 0.2529 ± 0.0016 | 488k | [LRGB paper](https://arxiv.org/abs/2206.08164) |
| **Ours (PART A)** | **0.2531 ± 0.0036** | **850k** | this repository |

**In plain English:** our test MAE is worse than SOTA. We are 0.007 behind a tuned GCN and 0.011 behind GCN+, about level with the 2022 Transformer baseline, and we use more parameters than every neural network in the table that states a count. This list is what the search found; a newer, stronger result may exist.

## 5. Peptides-func (G16a), quick check

| Item | Finding |
|---|---|
| Metric | macro-averaged AP, the same as LRGB |
| Split | official |
| Seeds | **1 (seed 0)**; the standard is 4 |
| Scores | val AP 0.7456, **test AP 0.7030**, at the best-val epoch (189) |
| Parameters | **849,930**, 1.7 times the limit |
| Selection | highest val AP in a sweep of 63 finished settings (`result_summary.txt`) |
| Used for a SOTA claim? | No written claim with a number was found. |

Higher is better. Published test AP: fingerprints + LightGBM 0.7460, S2GCN + PE 0.7311 ± 0.0066, GCN+ 0.7261 ± 0.0067, GRED 0.7133 ± 0.0011, GRIT 0.6988 ± 0.0082, tuned GCN 0.6860 ± 0.0050. (Sources as above; the fingerprint paper calls its metric AUPRC.)

- **G16a's test score is not SOTA.** 0.7030 is above GRIT and tuned GCN and below the first four. The 0.7456 is validation, so it must not be set against these numbers.
- **The strongest func test score in the logs is not G16a.** It is the mentor's `hop_mask_func_func_best_new_2.log`: test AP **0.7410** (val 0.7462), 1.405M parameters. That is above S2GCN + PE and below the fingerprint method, but it is one run at 2.8 times the limit.

## 6. What a claim would need

1. A model of at most 500k parameters.
2. Four seeds, with the mean test score at the best-validation epoch.
3. Settings chosen on validation only.

## 7. Checked on the VM, and what is still missing

`bash scripts/inspect_struct_config.sh` was run on the VM:

- **Checkpoints:** all four PART A files hold 850,059 numbers, softmax attention, and the epochs and val scores in section 4.
- **Data:** 10,873 / 2,331 / 2,331 graphs. Per-target means are within 0.03 of 0 and standard deviations are 0.94 to 1.03, so the targets are standardised.

Still missing:

- **Optuna database:** not on the VM, so #103's exact commit and command stay inferred (section 1).
- **G16a checkpoint and log:** not on the VM, and the mentor's folder was missing or not readable. Section 5 rests on `result_summary.txt` and the sweep script; the parameter count comes from building the model.
