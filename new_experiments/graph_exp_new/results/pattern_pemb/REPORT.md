# PATTERN: corrected path embeddings, with and without MERW

**Weighted accuracy** is the benchmarking-gnns SBM metric: the mean of the pattern and non-pattern recall, over the whole split, from the model's own predictions (argmax, i.e. pattern probability above 0.5). It is the reported metric. **Plain accuracy** is the share of all nodes that are right (what the logs report and what the best epoch is selected on). Recall and predicted-pattern share are on test.

Two **diagnostics** that do not depend on the 0.5 cutoff: **AUROC**, how well the pattern probability ranks pattern nodes above the others (1 = perfectly, 0.5 = chance); and the **cutoff-tuned weighted accuracy (diagnostic)**: the cutoff on the pattern probability with the highest weighted accuracy on val, applied unchanged to test. It is not a result to compare with published numbers; it shows how much of a weighted-accuracy difference is only where the cutoff falls.

## Results

| run | seed(s) | plain acc (val / test) | weighted acc (val / test) | AUROC (val / test) | cutoff-tuned weighted acc, diagnostic (val / test) | pattern recall | non-pattern recall | predicted pattern | path gates (layer 1…4) | MERW gate | params | sec/epoch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| EXP 3 (MERW only, pattern_eval) | 0 | 0.9006 / 0.9020 | 0.7914 / 0.7919 | 0.9303 / 0.9317 | 0.8523 / 0.8539 (cutoff 0.164) | 0.6218 | 0.9619 | 14.1% | n/a | -0.796 | 0.239M | 22.1 |
| vanilla_pemb (old path embeddings) | 0 | 0.9094 / 0.9100 | 0.8064 / 0.8074 | 0.9421 / 0.9429 | 0.8665 / 0.8680 (cutoff 0.163) | 0.6489 | 0.9659 | 14.2% | +0.349 / +0.365 / -0.373 / -0.374 | n/a | 0.222M | 82.5 |
| EXP 1: corrected path embeddings, seed 0 | 0 | 0.9095 / 0.9101 | 0.8074 / 0.8084 | 0.9420 / 0.9427 | 0.8664 / 0.8679 (cutoff 0.169) | 0.6513 | 0.9654 | 14.3% | +0.334 / +0.358 / -0.353 / +0.353 | n/a | 0.227M | 44.5 |
| EXP 1: corrected path embeddings, seed 1 | 1 | 0.9096 / 0.9101 | 0.8131 / 0.8138 | 0.9423 / 0.9431 | 0.8673 / 0.8677 (cutoff 0.151) | 0.6652 | 0.9625 | 14.8% | -0.355 / -0.339 / -0.388 / -0.339 | n/a | 0.227M | 44.5 |
| **EXP 1: corrected path embeddings, mean** | 0,1 | 0.9095 ± 0.0000 / 0.9101 ± 0.0000 | **0.8103 ± 0.0040 / 0.8111 ± 0.0039** | 0.9422 ± 0.0002 / 0.9429 ± 0.0003 | 0.8669 ± 0.0006 / 0.8678 ± 0.0002 | 0.6582 ± 0.0098 | 0.9640 ± 0.0021 | 14.6% | \|g\| 0.345 / 0.349 / 0.371 / 0.346 | n/a | 0.227M | 44.5 |
| EXP 2: corrected path embeddings + MERW, seed 0 | 0 | 0.9096 / 0.9101 | 0.8077 / 0.8086 | 0.9419 / 0.9427 | 0.8663 / 0.8680 (cutoff 0.168) | 0.6518 | 0.9653 | 14.3% | -0.307 / -0.422 / +0.368 / +0.366 | +0.064 | 0.261M | 54.4 |
| EXP 2: corrected path embeddings + MERW, seed 1 | 1 | 0.9094 / 0.9097 | 0.8161 / 0.8164 | 0.9422 / 0.9429 | 0.8670 / 0.8677 (cutoff 0.144) | 0.6724 | 0.9605 | 15.1% | +0.341 / -0.375 / +0.430 / +0.367 | +0.056 | 0.261M | 54.1 |
| **EXP 2: corrected path embeddings + MERW, mean** | 0,1 | 0.9095 ± 0.0001 / 0.9099 ± 0.0002 | **0.8119 ± 0.0059 / 0.8125 ± 0.0056** | 0.9421 ± 0.0002 / 0.9428 ± 0.0002 | 0.8666 ± 0.0005 / 0.8678 ± 0.0002 | 0.6621 ± 0.0146 | 0.9629 ± 0.0034 | 14.7% | \|g\| 0.324 / 0.398 / 0.399 / 0.366 | +0.060 | 0.261M | 54.2 |

17.6% of test nodes are pattern nodes. Mean rows: mean ± standard deviation over the seeds; their path gates are the mean of the absolute values (\|g\|), because a gate's sign is arbitrary: the weights it scales can flip sign with it, so signed gates of two seeds can cancel. EXP 1 and EXP 2 use the best val epoch (plain accuracy) and evaluate test once on it. EXP 3 and vanilla_pemb are single earlier runs, evaluated again from their checkpoints.

**sec/epoch** is one pass over train, val and test. Compare it only between EXP 1 and EXP 2, which ran with the same code at the same time. EXP 3's and vanilla_pemb's come from their old logs: older code, run at another time on a GPU shared with other jobs. A smaller number for EXP 1 than for vanilla_pemb does not show that the current code is faster.

GPU time used by EXP 1 and EXP 2: 3.34 GPU-hours (budget 8).

Epochs: EXP1 s0: 52 epochs, best 21, stopped by early stopping; EXP1 s1: 72 epochs, best 41, stopped by early stopping; EXP2 s0: 65 epochs, best 34, stopped by early stopping; EXP2 s1: 74 epochs, best 43, stopped by early stopping.

## Conclusions

A difference counts only if it is larger than the seed-to-seed spread: the largest gap between two seeds of the same experiment, 0.0079 weighted accuracy (at least 0.002). With two seeds this is a rough yardstick.

**(a) Did the path-embedding fix change the results?** No clear change. EXP 1 (corrected) has test weighted accuracy 0.8111; vanilla_pemb (old code, one run) has 0.8074 (+0.0037). Plain test accuracy: 0.9101 vs 0.9100 (+0.0001, no clear difference). The two differ in the path-embedding code and in no other part of the model (see *Is EXP 1 vanilla_pemb's configuration?*), but vanilla_pemb is a single seed, so a difference this size can also be the seed. Diagnostics (test): AUROC EXP 1 0.9429 vs vanilla_pemb 0.9429 (-0.0000); cutoff-tuned weighted accuracy 0.8678 vs 0.8680 (-0.0002).

**(b) Do corrected path embeddings beat EXP 3 on weighted accuracy?** Yes. EXP 1 0.8111 vs EXP 3 0.7919 on test (+0.0192); val 0.8103 vs 0.7914. Pattern recall 0.658 vs 0.622. Diagnostics (test): AUROC EXP 1 0.9429 vs EXP 3 0.9317 (+0.0111); cutoff-tuned weighted accuracy 0.8678 vs 0.8539 (+0.0139).

**(c) Does MERW add anything on top of path embeddings?** No clear gain. EXP 2 0.8125 vs EXP 1 0.8111 on test (+0.0014); val 0.8119 vs 0.8103. The MERW gate ended at +0.060 (EXP 3's: -0.796); a gate far from 0 means MERW reaches the model, not that it helps. Diagnostics (test): AUROC EXP 2 0.9428 vs EXP 1 0.9429 (-0.0000); cutoff-tuned weighted accuracy 0.8678 vs 0.8678 (+0.0000).

**(d) Which run should be the base for the next experiment?** EXP 1 (corrected path embeddings, no MERW): EXP 2 is ahead on val by no more than the seed spread, so the simpler model without MERW (val weighted accuracy: EXP 1 0.8103, EXP 2 0.8119, EXP 3 0.7914). The choice uses val only; test played no part. All of them select epochs on plain accuracy with an unweighted loss, which is what keeps pattern recall low.

## The free check: vanilla_pemb's own checkpoint

- Log: `/home/naysha_g/graphormer_eval/graphormer_ensemble/new_experiments/graph_exp_new/log_pattern_vanilla_pemb.log`
- Checkpoint: `/home/naysha_g/graphormer_eval/graphormer_ensemble/new_experiments/graph_exp_new/checkpoints_pattern_vanilla_pemb/best_PATTERN.pt` (arguments and best epoch, val and test all match the log)
- Model code: revision b3e26d0 (its training script has exactly the checkpoint's options)
- Reproduces the log: **exactly** (logged val / test 0.9094 / 0.9100, evaluated 0.9094 / 0.9100; best epoch 27 of 58)
- Learned path gates (layer 1…4): +0.349 / +0.365 / -0.373 / -0.374

| split | nodes | plain acc | weighted acc | pattern recall | non-pattern recall | predicted pattern | true pattern |
|---|---|---|---|---|---|---|---|
| train | 1,189,120 | 0.9103 | 0.8076 | 0.6488 | 0.9663 | 14.2% | 17.7% |
| val | 237,146 | 0.9094 | 0.8064 | 0.6469 | 0.9659 | 14.3% | 17.7% |
| test | 238,225 | 0.9100 | 0.8074 | 0.6489 | 0.9659 | 14.2% | 17.6% |

## Is EXP 1 vanilla_pemb's configuration?

The run script built vanilla_pemb's own model (its revision) and EXP 1's model (current code), copied the 84 weight tensors they share, and compared their outputs on 2 val batches. The path gates start at 0, so the path embedder, the only part that differs, does not reach the output yet. Largest logit difference: 0.0e+00 in eval mode, 0.0e+00 in train mode (dropout and random global heads drawn from the same seed). So every other part of the model is the same, including the heads.

- Path embedder, only in the old code: `path_embedder.W_e.weight`, `path_embedder.edge_enc.proj.weight`
- Path embedder, only in the corrected code: `path_embedder.edge_enc.proj.weight`, `path_embedder.edge_pos_in_e.weight`, `path_embedder.edge_pos_in_p.weight`, `path_embedder.edge_pos_out.bias`, `path_embedder.edge_pos_out.weight`
- Parameters: vanilla_pemb 222,406, EXP 1 226,630; the path embedder's edge encoder is now 1 input wide (PATTERN's edge_feat_dim since 9a663b3) instead of hidden_dim wide. PATTERN has no edge features, so neither version uses it.
- Weight decay no longer applied (6e95f62 added `_emb.` to the no-decay names): `path_embedder.hop_emb.weight`, `path_embedder.pos_emb.weight`

Heads (hop sets; None = global): vanilla_pemb's code [[0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [0, 6], [0, 7], None]; EXP 1 [[0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [0, 6], [0, 7], None].

What still differs from vanilla_pemb, apart from the path embedder:
- The old script also ran a ReduceLROnPlateau scheduler. The per-step cosine overwrote its learning rate at the next step, so a cut lasted one batch. That is left out.
- Test is evaluated once at the end, not every epoch. Test never influenced the old run either (selection is on val).
- Initial weights differ even with the same seed, because the corrected path embedder has other parameters.

Every option (EXP 2 differs only in the MERW rows):

| option | EXP 1 | EXP 2 | vanilla_pemb | why |
|---|---|---|---|---|
| `adj_self_loops` | False | False | False | vanilla_pemb's log |
| `amp` | False | False | False | vanilla_pemb's log |
| `attn_dropout` | None | None | '(no such option)' | default (option added after vanilla_pemb; the default is what its code did) |
| `batch_size` | 32 | 32 | 32 | vanilla_pemb's log |
| `blend_adj_power` | False | False | False | vanilla_pemb's log |
| `block_diag_out` | False | False | False | vanilla_pemb's log |
| `cosine_epochs` | 150 | 150 | '(no such option)' | set: vanilla_pemb's script always ran a per-step warmup + cosine over max_epochs |
| `dataset` | 'PATTERN' | 'PATTERN' | 'PATTERN' | vanilla_pemb's log |
| `dropout` | 0.2 | 0.2 | 0.2 | vanilla_pemb's log |
| `dynamic_cross_hop` | False | False | False | vanilla_pemb's log |
| `egonet_hops` | 2 | 2 | 2 | vanilla_pemb's log |
| `egonet_max_nodes` | 1024 | 1024 | 1024 | vanilla_pemb's log |
| `embed_dropout` | 0.0 | 0.0 | '(no such option)' | default (option added after vanilla_pemb; the default is what its code did) |
| `ffn_ratio` | 4.0 | 4.0 | 4.0 | vanilla_pemb's log |
| `final_norm` | False | False | '(no such option)' | default (option added after vanilla_pemb; the default is what its code did) |
| `grad_clip` | 5.0 | 5.0 | 5.0 | vanilla_pemb's log |
| `graph_pool` | 'sum' | 'sum' | 'sum' | vanilla_pemb's log |
| `head_dropout` | None | None | '(no such option)' | default (option added after vanilla_pemb; the default is what its code did) |
| `head_norm` | 'layer' | 'layer' | '(no such option)' | default (option added after vanilla_pemb; the default is what its code did) |
| `hidden_dim` | 64 | 64 | 64 | vanilla_pemb's log |
| `hop_file` | None | None | None | vanilla_pemb's log |
| `hop_mode` | 'contiguous' | 'contiguous' | 'contiguous' | vanilla_pemb's log |
| `hop_window` | 1 | 1 | 1 | vanilla_pemb's log |
| `linear_head` | False | False | '(no such option)' | default (option added after vanilla_pemb; the default is what its code did) |
| `link_num_neg` | 1 | 1 | '(no such option)' | default (option added after vanilla_pemb; the default is what its code did) |
| `lr` | 0.001 | 0.001 | 0.001 | vanilla_pemb's log |
| `lr_min` | 1e-06 | 1e-06 | 1e-06 | vanilla_pemb's log |
| `lr_scheduler` | 'cosine' | 'cosine' | '(no such option)' | set: vanilla_pemb's script always ran a per-step warmup + cosine over max_epochs |
| `mask_type` | 'shortest_path' | 'shortest_path' | 'shortest_path' | vanilla_pemb's log |
| `max_epochs` | 150 | 150 | 150 | vanilla_pemb's log |
| `max_hops` | 8 | 8 | 8 | vanilla_pemb's log |
| `merw_feature_type` | 'node' | 'node' | '(no such option)' | as EXP 3 (used by EXP 2 only) |
| `merw_merge` | 'concat' | 'concat' | '(no such option)' | as EXP 3 (used by EXP 2 only) |
| `merw_num_paths` | 20 | 20 | '(no such option)' | as EXP 3 (used by EXP 2 only) |
| `merw_path_len` | 3 | 3 | '(no such option)' | as EXP 3 (used by EXP 2 only) |
| `mrr_mode` | 'raw' | 'raw' | '(no such option)' | default (option added after vanilla_pemb; the default is what its code did) |
| `multihop_attn` | False | False | False | vanilla_pemb's log |
| `multihop_no_global` | False | False | False | vanilla_pemb's log |
| `multihop_readout` | 'sum' | 'sum' | 'sum' | vanilla_pemb's log |
| `no_random_global` | False | False | '(no such option)' | default (option added after vanilla_pemb; the default is what its code did) |
| `norm_type` | 'layer' | 'layer' | 'layer' | vanilla_pemb's log |
| `normalize_features` | False | False | '(no such option)' | default (option added after vanilla_pemb; the default is what its code did) |
| `num_gat_heads` | 4 | 4 | 4 | vanilla_pemb's log |
| `num_global_heads` | 1 | 1 | 0 | set to 1: vanilla_pemb's code made its 1 self-only head(s) (hop set [0]) global; the current code does not |
| `num_heads` | 8 | 8 | 8 | vanilla_pemb's log |
| `num_layers` | 4 | 4 | 4 | vanilla_pemb's log |
| `num_parts` | 3 | 3 | 3 | vanilla_pemb's log |
| `num_post_gat_layers` | 0 | 0 | 0 | vanilla_pemb's log |
| `one_linear` | False | False | '(no such option)' | default: two-layer per-edge MLP; cross-hop mixer output as set by one_linear_crosshop |
| `one_linear_crosshop` | False | False | '(no such option)' | default (option added after vanilla_pemb; the default is what its code did) |
| `one_linear_path` | False | False | '(no such option)' | default: the corrected per-edge term keeps its two-layer MLP (part of 6e95f62) |
| `path_attn_heads` | 4 | 4 | '(no such option)' | default: only used by path_pool attn |
| `path_node_terms` | 'all' | 'all' | '(no such option)' | default: all inputs (x_u, edge, x_v) in the per-edge term; the old linear term also used all three |
| `path_norm` | 'sum' | 'sum' | '(no such option)' | default: LayerNorm after the path sum, as before |
| `path_pool` | 'sum' | 'sum' | '(no such option)' | default: the edges of a path summed with equal weight, as before |
| `path_rebuild` | 'none' | 'none' | '(no such option)' | default: P built once from the encoder output and shared by all layers, as before |
| `path_ties` | 'single' | 'single' | '(no such option)' | default: one Floyd-Warshall shortest path per pair, as before |
| `patience` | 30 | 30 | 30 | vanilla_pemb's log |
| `random_global_prob` | None | None | '(no such option)' | default (option added after vanilla_pemb; the default is what its code did) |
| `random_mask` | 'off' | 'off' | '(no such option)' | default (option added after vanilla_pemb; the default is what its code did) |
| `reduce_lr_patience` | 10 | 10 | 10 | vanilla_pemb's log |
| `subgraph_mode` | 'partition' | 'partition' | 'partition' | vanilla_pemb's log |
| `use_edge_bias` | False | False | False | vanilla_pemb's log |
| `use_edge_features` | False | False | False | vanilla_pemb's log |
| `use_merw` | False | True | '(no such option)' | EXP 2 only (MERW on) |
| `use_path_embeddings` | True | True | True | vanilla_pemb's log |
| `use_pos_weight` | False | False | False | vanilla_pemb's log |
| `warmup_ratio` | 0.01 | 0.01 | 0.01 | vanilla_pemb's log |
| `weight_decay` | 0.0003 | 0.0003 | 0.0003 | vanilla_pemb's log |

## Published PATTERN results (test, weighted accuracy, %)

| model | PATTERN | source |
|---|---|---|
| GRIT | 87.196 ± 0.076 | Ma et al., ICML 2023, Table 1 (arXiv 2305.17589) |
| GPS (GraphGPS) | 86.685 ± 0.059 | Rampášek et al., NeurIPS 2022, Table 3 (arXiv 2205.12454) |
| GatedGCN | 85.568 ± 0.088 | Dwivedi et al., Benchmarking GNNs; same value in both tables above |
| GAT | 78.271 ± 0.186 | same |
| GCN | 71.892 ± 0.334 | same |
