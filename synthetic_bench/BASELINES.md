# Baselines: versions and deviations from the official code

All five models run in one environment: Python 3.10, torch 1.13.1 (CUDA 11.7), PyG 2.2.0, which are GraphGPS's own pins. `setup_env.sh` builds it; exact versions are in `requirements.lock.txt`. The official repositories are cloned at fixed commits and not edited.

**Phase 5 uses newer PyTorch.** It runs on an RTX PRO 6000 Blackwell, which torch 1.13 does not support, so all its runs use torch 2.7.1 (CUDA 12.8), torch_scatter 2.1.2 and torch_sparse 0.6.18 (`setup_env.sh blackwell`). Everything else is the same. The pilot, C2 check, tuning and fixes ran on torch 1.13.1 and RTX A6000 cards. Checked on CPU with identical weights and graphs (T3_k10 and C2): all five models give the same logits in both versions (difference below 1e-6). Gradients agree up to float32 rounding; for GPS and GRIT, where that rounding was largest, they agree to about 1e-12 in double precision. All CPU tests pass on both versions.

| model | code | starting config | parameters | published |
|---|---|---|---|---|
| Ours | `upstream/hop_masked_clean` 10862c5 | phase 0 config | 391,445 | |
| GatedGCN | GraphGPS 2801570 | peptides-func-GatedGCN | 407,281 | |
| GPS + RWSE | GraphGPS 2801570 | pattern-GPS | 337,921 | 337,201 (PATTERN) |
| GRIT + RRWP | GRIT 6c988ea | pattern-GRIT-RRWP | 478,913 | 477,953 (PATTERN) |
| Graphormer | Graphormer c55f569, fairseq 98ebe4f (its pinned commit) | graphormer_slim, zinc.sh dropouts | 493,937 | |

## Kept exactly as in the official code

- GPS: RWSE from `compute_posenc_stats`. GRIT: RRWP from its own `add_full_rrwp`, computed on access.
- Graphormer: `preprocess_item` (shortest paths, edges along paths), `collator`, spatial, degree and edge encodings.
- All layers, normalisation, initialisation and prediction heads.

## Deviations

1. **One shared training loop** (`train.py`) for all models: BCE, AdamW, warmup then cosine, clipping at 1.0, batch 32, at most 100 epochs, early stopping after 30 epochs without a better validation accuracy. The pilot checks it against GraphGPS's own `main.py` (`official_gps.py`).
2. **Target-node readout.** GatedGCN, GPS and GRIT use the official `inductive_node` head, read at the target. Graphormer uses its official output layers on the target's token in place of the graph token.
3. **Continuous edge features** go through a linear layer (GatedGCN, GPS, GRIT). The official linear edge encoder is hard-wired to a few datasets.
4. **Graphormer's categorical tables** for atoms and bonds are replaced by linear layers on the 10 node and 8 edge features. The official preprocessing runs on row numbers, which select those features afterwards. `test_models.py` checks that the attention bias from the target to the source is the average, over all path edges up to `multi_hop_max_dist`, of the encoded edge values, and that no other edge changes it. Unused table rows are dropped (degrees up to 63, path positions up to 20), and so is a layer the official code creates but never uses.
5. **fairseq is used from source, not compiled.** Graphormer's model only needs its Python modules.
6. **Reach in the pilot.** GatedGCN has 12 layers of width 80 (official 5 of width 138), and Graphormer reads 20 path edges (official 5). With the defaults, k = 6 and 10 would only measure those limits. Both are tuned in phase 4.
7. **GPS** uses RWSE (20 steps, ZINC settings) in place of the PATTERN config's Laplacian encoding.

8. **Phase 5** trains the chosen configurations with seeds 1, 2 and 3. Early stopping is off for the four baselines at T3 k = 5, 10 and 20 and at T1 k = 6 and 8, because some of them start learning late (`TUNING_FIX.md`). It stays on for our model, at the easier levels and with 8,000 graphs.

In `data.py` of the hop-masked model, one import is guarded so that it loads on torch 1.13. The model itself is unchanged.
