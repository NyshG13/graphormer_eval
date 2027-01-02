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

## Official recipes (experiment 1)

The four baselines again with their authors' settings, not tuned here, next to the tuned runs. Code: `configs.OFFICIAL`. `test_official.py` compares the values with the official files and the linear schedule with fairseq's own code.

| | GatedGCN | GPS + RWSE | GRIT + RRWP | Graphormer |
|---|---|---|---|---|
| source | GraphGPS `vocsuperpixels-GatedGCN` | GraphGPS `pattern-GPS` | GRIT `pattern-GRIT-RRWP` | Graphormer `zinc.sh`, graphormer_slim |
| layers / width / heads | 8 / 107 / - | 6 / 64 / 4 | 10 / 64 / 8 | 12 / 80 / 8 |
| dropout / attention dropout | 0 / - | 0 / 0.5 | 0 / 0.2 | 0, activation 0.1 / 0.1 |
| optimiser, peak lr, weight decay | Adam, 5e-4, 0 | AdamW, 5e-4, 1e-5 | AdamW, 5e-4, 1e-5 | Adam with decoupled decay (= AdamW), 2e-4, 0.01 |
| schedule | halved after 10 epochs without a lower validation loss, minimum 1e-5 | 5% warm-up, cosine to 0 | 5% warm-up, cosine to 0 | 15% warm-up, linear to 1e-9 |
| batch, epochs, clipping | 32, 500, none | 32, 100, 1.0 | 32, 100, 1.0 | 64, 500, 5.0 |
| encoding | none | RWSE, 20 steps | RRWP, 21 steps | multi-hop edges up to distance 20 |
| parameters | 491,024 | 337,921 | 478,913 | 493,937 |

Changes to the official recipes:

1. **GatedGCN width 108 -> 107.** With our inputs, 108 gives 500,149 parameters, just above the 500k budget. The repository has no PATTERN or CLUSTER config for GatedGCN, so its node-level superpixel config is used.
2. **GatedGCN keeps its official 8 layers.** It cannot see a source further away than 8 edges, so at T3 k = 10 and 20 it must fail. Those cells are marked "8 layers < source distance".
3. **GPS: RWSE in place of the Laplacian encoding** of its PATTERN config, with the settings of its ZINC config.
4. **Graphormer: 500 epochs in place of about 2,560** (400,000 steps of batch 64 on 10,000 ZINC graphs). Warm-up share and linear decay are kept. With 2,000 graphs this is 16,000 steps, 4% of the official number. One extra run (T3 k = 10, seed 1) therefore trains for all 400,000 steps, with the official 60,000 warm-up steps.
5. **Graphormer: path edges up to distance 20 in place of 5**, on every task. 5 is the default of the current code, which `zinc.sh` uses. The ZINC script of the original release (branch v1.0) uses 20.
6. **Graphormer: `zinc.sh` rather than the paper.** They differ in batch size (64 or 256) and warm-up (60,000 or 40,000 of 400,000 steps). `zinc.sh` belongs to the code used here, and batch 256 would leave only 4,000 steps in 500 epochs.
7. **Warm-up and cosine are applied per step** in place of per epoch (GPS, GRIT). Graphormer trains in 32-bit precision in place of 16-bit.
8. **Same as in all other runs:** target-node head, linear feature encoders, loss, data and evaluation. Weight decay covers all parameters, as in the official optimisers; the tuned runs exclude biases and norms.
9. **No early stopping,** as in the official code. The weights with the best validation accuracy are tested.
