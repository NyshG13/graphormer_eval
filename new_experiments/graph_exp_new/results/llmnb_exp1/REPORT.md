# LLMNodeBed EXP1: HopMasked as a drop-in GNN on Cora

## Primary comparisons, declared in advance

HopMasked vs their GNN (GCN) in `equal_budget` mode, for each pipeline (GCN_LLMEmb, TAPE) and setting (semi-supervised, supervised): 4 comparisons. The verdict uses the paired t-test with Holm correction over these 4, at alpha = 0.05. Everything else is secondary and uncorrected.

Seeds: [0, 1, 2, 3]. With 4 paired seeds, the two-sided Wilcoxon p-value cannot go below 0.125, so that test cannot reach 0.05 here. It is shown for completeness, and only large or very consistent differences can reach significance.

| Pipeline, setting | Diff (points) | 95% CI | Wins | p (t) | p (Wilcoxon) | p (t, Holm) | p (Wilcoxon, Holm) | HopMasked is |
|---|---|---|---|---|---|---|---|---|
| GNN_LLMEmb, semi-supervised | +0.97 | [-0.85, +2.78] | 3/4 (1 ties) | 0.1885 | 0.1088 | 0.4826 | 0.4352 | **tied** |
| GNN_LLMEmb, supervised | +0.42 | [-1.20, +2.03] | 3/4 | 0.4704 | 0.3750 | 0.4826 | 0.7500 | **tied** |
| TAPE, semi-supervised | +0.77 | [-0.37, +1.92] | 3/4 | 0.1207 | 0.2500 | 0.4826 | 0.7500 | **tied** |
| TAPE, supervised | -0.97 | [-2.61, +0.66] | 1/4 | 0.1545 | 0.2500 | 0.4826 | 0.7500 | **tied** |

## Verdicts

- **GNN_LLMEmb, semi-supervised: HopMasked tied.** HopMasked 83.64% vs GCN 82.67%, difference +0.97 points, 95% CI [-0.85, +2.78], Holm p = 0.4826. No significant difference was detected. This does not prove the models are equal: the CI shows which differences remain possible.
- **GNN_LLMEmb, supervised: HopMasked tied.** HopMasked 87.59% vs GCN 87.17%, difference +0.42 points, 95% CI [-1.20, +2.03], Holm p = 0.4826. No significant difference was detected. This does not prove the models are equal: the CI shows which differences remain possible.
- **TAPE, semi-supervised: HopMasked tied.** HopMasked 84.95% vs GCN 84.17%, difference +0.77 points, 95% CI [-0.37, +1.92], Holm p = 0.4826. No significant difference was detected. This does not prove the models are equal: the CI shows which differences remain possible.
- **TAPE, supervised: HopMasked tied.** HopMasked 87.27% vs GCN 88.24%, difference -0.97 points, 95% CI [-2.61, +0.66], Holm p = 0.4826. No significant difference was detected. This does not prove the models are equal: the CI shows which differences remain possible.

## Decision guide

Primary comparisons: 0 better, 4 tied, 0 worse, 0 incomplete.

- **EXP2 (my full approach on LLMNodeBed's protocol):** **Not supported as a claim of superiority.** Every primary comparison is tied. If the CIs still include differences you care about, add seeds first (`RUNS=10`). Continuing is reasonable only if your claim is parity, or if the full approach adds something beyond the GNN swap.
- **EXP4 (ablation):** **Low priority.** With no detected gain there is nothing to attribute. An ablation could still test whether hop masks matter inside HopMasked, but it would need more seeds.

## Step 0: reproduction check (GCN)

| Pipeline, setting | Published | Ours (grid, chosen by val) | Diff | Within published std | Ours (their script's default config) | Best grid config by test (configs run) |
|---|---|---|---|---|---|---|
| GNN_LLMEmb, semi-supervised | 83.33 ± 0.75 | 82.92 ± 0.42 | -0.41 | yes | 81.83 ± 0.87 | 83.75 (12/12) |
| GNN_LLMEmb, supervised | 88.15 ± 1.79 | 87.68 ± 0.99 | -0.47 | yes | 87.82 ± 1.58 | 88.38 (12/12) |
| TAPE, semi-supervised | 84.04 ± 0.24 | 83.79 ± 0.96 | -0.25 | **NO** | 84.22 ± 0.80 | 84.44 (12/12) |
| TAPE, supervised | 88.05 ± 1.76 | 88.70 ± 1.57 | +0.65 | yes | 88.79 ± 1.87 | 88.79 (12/12) |

The last column is a diagnostic only. Their grid-search CSV records test accuracy and no validation accuracy, so it shows how far choosing by test could move the number. Nothing else here uses it.

## Results

### GNN_LLMEmb, semi-supervised: `published` (secondary)

| Model | Test acc (%) | Val acc (%) | Params | Train time (s) | Median best epoch | Trainings that hit the epoch cap |
|---|---|---|---|---|---|---|
| GCN | 83.17 ± 0.53 | 84.15 ± 1.48 | 1117447 | 1.6 | 118 | 0/4 |
| GAT | 75.94 ± 3.74 | 76.35 ± 3.72 | 525845 | 2.1 | 133 | 0/4 |
| SAGE | 82.02 ± 1.48 | 83.20 ± 1.30 | 2233351 | 1.7 | 84 | 0/4 |
| HopMasked | 82.16 ± 0.62 | 79.50 ± 0.35 | 790535 | 26.0 | 78 | 0/4 |

### GNN_LLMEmb, semi-supervised: `equal_budget` (primary)

| Model | Test acc (%) | Val acc (%) | Params | Train time (s) | Median best epoch | Trainings that hit the epoch cap |
|---|---|---|---|---|---|---|
| GCN | 82.67 ± 1.01 | 84.00 ± 1.40 | 1117447 | 0.9 | 33 | 0/4 |
| GAT | 77.91 ± 1.36 | 79.55 ± 1.12 | 133845 | 5.6 | 185 | 0/4 |
| SAGE | 82.07 ± 0.89 | 83.65 ± 0.87 | 2233351 | 2.0 | 130 | 0/4 |
| HopMasked | 83.64 ± 0.33 | 82.80 ± 0.99 | 790535 | 16.7 | 12 | 0/4 |

### GNN_LLMEmb, supervised: `published` (secondary)

| Model | Test acc (%) | Val acc (%) | Params | Train time (s) | Median best epoch | Trainings that hit the epoch cap |
|---|---|---|---|---|---|---|
| GCN | 87.73 ± 1.13 | 89.90 ± 0.59 | 262791 | 0.8 | 84 | 0/4 |
| GAT | 87.36 ± 1.22 | 88.42 ± 0.53 | 267349 | 2.6 | 66 | 0/4 |
| SAGE | 88.38 ± 1.53 | 90.13 ± 0.61 | 1050759 | 1.5 | 113 | 0/4 |
| HopMasked | 87.82 ± 2.24 | 90.09 ± 0.89 | 790535 | 26.8 | 77 | 0/4 |

### GNN_LLMEmb, supervised: `equal_budget` (primary)

| Model | Test acc (%) | Val acc (%) | Params | Train time (s) | Median best epoch | Trainings that hit the epoch cap |
|---|---|---|---|---|---|---|
| GCN | 87.17 ± 1.63 | 89.85 ± 0.52 | 1051143 | 0.9 | 99 | 0/4 |
| GAT | 86.76 ± 0.46 | 88.75 ± 0.40 | 559893 | 5.1 | 149 | 0/4 |
| SAGE | 87.13 ± 1.55 | 90.31 ± 0.44 | 262695 | 1.4 | 130 | 0/4 |
| HopMasked | 87.59 ± 1.41 | 90.18 ± 0.74 | 790535 | 29.5 | 86 | 0/4 |

### TAPE, semi-supervised: `published` (secondary)

| Model | Test acc (%) | Val acc (%) | Params | Train time (s) | Median best epoch | Trainings that hit the epoch cap |
|---|---|---|---|---|---|---|
| GCN | 83.97 ± 0.84 | 83.25 ± 1.15 | 331790 | 1.1 | 18 | 0/8 |
| HopMasked | 83.57 ± 0.29 | 81.50 ± 1.16 | 794638 | 26.5 | 33 | 0/8 |

### TAPE, semi-supervised: `equal_budget` (primary)

| Model | Test acc (%) | Val acc (%) | Params | Train time (s) | Median best epoch | Trainings that hit the epoch cap |
|---|---|---|---|---|---|---|
| GCN | 84.17 ± 0.72 | 83.10 ± 1.54 | 298254 | 1.3 | 30 | 0/8 |
| HopMasked | 84.95 ± 0.69 | 82.80 ± 0.71 | 794638 | 34.4 | 66 | 0/8 |

### TAPE, supervised: `published` (secondary)

| Model | Test acc (%) | Val acc (%) | Params | Train time (s) | Median best epoch | Trainings that hit the epoch cap |
|---|---|---|---|---|---|---|
| GCN | 88.70 ± 1.57 | 89.44 ± 0.65 | 264718 | 1.2 | 28 | 0/8 |
| HopMasked | 87.41 ± 1.24 | 88.56 ± 0.66 | 794638 | 17.1 | 6 | 0/8 |

### TAPE, supervised: `equal_budget` (primary)

| Model | Test acc (%) | Val acc (%) | Params | Train time (s) | Median best epoch | Trainings that hit the epoch cap |
|---|---|---|---|---|---|---|
| GCN | 88.24 ± 0.66 | 88.79 ± 1.08 | 331790 | 1.8 | 29 | 0/8 |
| HopMasked | 87.27 ± 1.32 | 88.28 ± 0.96 | 794638 | 19.7 | 18 | 0/8 |

± is the sample standard deviation over seeds. TAPE params and time are summed over its two GNNs.

## Secondary comparisons (HopMasked minus baseline, uncorrected)

| Pipeline, setting | Tuning | Baseline | Diff (points) | 95% CI | Wins | p (t) | p (Wilcoxon) |
|---|---|---|---|---|---|---|---|
| GNN_LLMEmb, semi-supervised | published | GCN | -1.02 | [-1.77, -0.26] | 0/4 | 0.0231 | 0.1250 |
| GNN_LLMEmb, semi-supervised | published | GAT | +6.21 | [+0.10, +12.33] | 4/4 | 0.0480 | 0.1250 |
| GNN_LLMEmb, semi-supervised | published | SAGE | +0.13 | [-1.57, +1.84] | 1/4 (1 ties) | 0.8178 | 1.0000 |
| GNN_LLMEmb, supervised | published | GCN | +0.09 | [-2.34, +2.52] | 2/4 | 0.9113 | 0.8750 |
| GNN_LLMEmb, supervised | published | GAT | +0.46 | [-1.84, +2.77] | 2/4 | 0.5687 | 0.8750 |
| GNN_LLMEmb, supervised | published | SAGE | -0.55 | [-1.88, +0.78] | 1/4 | 0.2776 | 0.3750 |
| TAPE, semi-supervised | published | GCN | -0.40 | [-1.40, +0.60] | 1/4 | 0.2931 | 0.3750 |
| TAPE, supervised | published | GCN | -1.30 | [-3.17, +0.58] | 0/4 | 0.1150 | 0.1250 |
| GNN_LLMEmb, semi-supervised | equal_budget | GAT | +5.73 | [+3.53, +7.93] | 4/4 | 0.0037 | 0.1250 |
| GNN_LLMEmb, semi-supervised | equal_budget | SAGE | +1.57 | [+0.20, +2.94] | 4/4 | 0.0355 | 0.1250 |
| GNN_LLMEmb, supervised | equal_budget | GAT | +0.83 | [-0.70, +2.36] | 3/4 | 0.1819 | 0.2500 |
| GNN_LLMEmb, supervised | equal_budget | SAGE | +0.46 | [-0.72, +1.64] | 3/4 | 0.3029 | 0.3750 |

## Selected hyperparameters

| Pipeline, setting | Model | Mode | Configs tried | Val acc | Config |
|---|---|---|---|---|---|
| GNN_LLMEmb, semi-supervised | GCN | equal_budget | 30 | 84.80 | `{"batch_norm": 0, "dropout": 0.5, "hidden_dim": 256, "lr": 0.005, "n_layers": 3, "residual_conn": 0, "weight_decay": 0.0005}` |
| GNN_LLMEmb, semi-supervised | GCN | published (grid) | 12 | 84.30 | `{"batch_norm": 0, "dropout": 0.5, "hidden_dim": 256, "lr": 0.01, "n_layers": 3, "residual_conn": 0, "weight_decay": 0.0005}` |
| GNN_LLMEmb, semi-supervised | GAT | equal_budget | 30 | 80.80 | `{"batch_norm": 0, "dropout": 0.3, "hidden_dim": 32, "lr": 0.005, "n_layers": 4, "residual_conn": 0, "weight_decay": 0.0005}` |
| GNN_LLMEmb, semi-supervised | GAT | published (grid) | 12 | 78.35 | `{"batch_norm": 0, "dropout": 0.7, "hidden_dim": 128, "lr": 0.01, "n_layers": 2, "residual_conn": 0, "weight_decay": 0.0005}` |
| GNN_LLMEmb, semi-supervised | SAGE | equal_budget | 30 | 84.10 | `{"batch_norm": 0, "dropout": 0.5, "hidden_dim": 256, "lr": 0.01, "n_layers": 3, "residual_conn": 0, "weight_decay": 0.0005}` |
| GNN_LLMEmb, semi-supervised | SAGE | published (grid) | 12 | 84.35 | `{"batch_norm": 0, "dropout": 0.5, "hidden_dim": 256, "lr": 0.01, "n_layers": 3, "residual_conn": 0, "weight_decay": 0.0005}` |
| GNN_LLMEmb, semi-supervised | HopMasked | equal_budget | 30 | 83.60 | `{"consistency_temp": 0.5, "consistency_weight": 1.0, "drop_mask_prob": 0.2, "dropout": 0.2, "embed_dropout": 0.2, "in_dropout": 0.2, "in_weight_decay": 0.002, "init_residual_alpha": 0.15, "lr": 0.001, "sgc_alpha": 0.7, "weight_decay": 0.0005}` |
| GNN_LLMEmb, supervised | GCN | equal_budget | 30 | 90.22 | `{"batch_norm": 0, "dropout": 0.7, "hidden_dim": 256, "lr": 0.005, "n_layers": 2, "residual_conn": 0, "weight_decay": 0.0005}` |
| GNN_LLMEmb, supervised | GCN | published (grid) | 12 | 89.95 | `{"batch_norm": 1, "dropout": 0.7, "hidden_dim": 64, "lr": 0.01, "n_layers": 2, "residual_conn": 0, "weight_decay": 0.0005}` |
| GNN_LLMEmb, supervised | GAT | equal_budget | 30 | 89.02 | `{"batch_norm": 1, "dropout": 0.7, "hidden_dim": 128, "lr": 0.01, "n_layers": 4, "residual_conn": 1, "weight_decay": 5e-05}` |
| GNN_LLMEmb, supervised | GAT | published (grid) | 12 | 88.75 | `{"batch_norm": 1, "dropout": 0.5, "hidden_dim": 64, "lr": 0.01, "n_layers": 3, "residual_conn": 0, "weight_decay": 0.0005}` |
| GNN_LLMEmb, supervised | SAGE | equal_budget | 30 | 90.31 | `{"batch_norm": 1, "dropout": 0.5, "hidden_dim": 32, "lr": 0.01, "n_layers": 2, "residual_conn": 1, "weight_decay": 5e-05}` |
| GNN_LLMEmb, supervised | SAGE | published (grid) | 12 | 90.17 | `{"batch_norm": 1, "dropout": 0.7, "hidden_dim": 128, "lr": 0.01, "n_layers": 2, "residual_conn": 0, "weight_decay": 0.0005}` |
| GNN_LLMEmb, supervised | HopMasked | equal_budget | 30 | 90.13 | `{"consistency_temp": 0.5, "consistency_weight": 1.0, "drop_mask_prob": 0.2, "dropout": 0.4, "embed_dropout": 0.5, "in_dropout": 0.6, "in_weight_decay": 0.002, "init_residual_alpha": 0.15, "lr": 0.001, "sgc_alpha": 0.3, "weight_decay": 5e-05}` |
| TAPE, semi-supervised | GCN | equal_budget | 30 | 83.90 | `{"batch_norm": 0, "dropout": 0.5, "hidden_dim": 128, "lr": 0.005, "n_layers": 3, "residual_conn": 1, "weight_decay": 0.0005}` |
| TAPE, semi-supervised | GCN | published (grid) | 12 | 83.35 | `{"batch_norm": 0, "dropout": 0.5, "hidden_dim": 128, "lr": 0.01, "n_layers": 4, "residual_conn": 0, "weight_decay": 0.0}` |
| TAPE, semi-supervised | HopMasked | equal_budget | 30 | 83.10 | `{"consistency_temp": 0.5, "consistency_weight": 0.5, "drop_mask_prob": 0.2, "dropout": 0.2, "embed_dropout": 0.5, "in_dropout": 0.2, "in_weight_decay": 0.002, "init_residual_alpha": 0.15, "lr": 0.0005, "sgc_alpha": 0.7, "weight_decay": 5e-05}` |
| TAPE, supervised | GCN | equal_budget | 30 | 89.76 | `{"batch_norm": 1, "dropout": 0.3, "hidden_dim": 128, "lr": 0.01, "n_layers": 4, "residual_conn": 1, "weight_decay": 5e-05}` |
| TAPE, supervised | GCN | published (grid) | 12 | 89.44 | `{"batch_norm": 1, "dropout": 0.5, "hidden_dim": 128, "lr": 0.01, "n_layers": 2, "residual_conn": 0, "weight_decay": 0.0}` |
| TAPE, supervised | HopMasked | equal_budget | 30 | 88.66 | `{"consistency_temp": 0.5, "consistency_weight": 0.5, "drop_mask_prob": 0.2, "dropout": 0.4, "embed_dropout": 0.5, "in_dropout": 0.2, "in_weight_decay": 0.0005, "init_residual_alpha": 0.15, "lr": 0.0005, "sgc_alpha": 0.7, "weight_decay": 5e-05}` |

HopMasked `published` uses `configs/cora_llm_v2/`: `ta_e5` for the LLM and TA streams, `e_e5` for E, with Planetoid configs for semi-supervised and 60/20/20 configs for supervised.

## Deviations and choices (LLMNodeBed EXP1)

Reference: LLMNodeBed commit `c3d89a2`, paper arXiv 2502.00829v2, HuggingFace dataset `xxwu/LLMNodeBed` at `bba716f`.
No cached feature from my own pipeline is used. Text, graph, labels, masks and TAPE explanations are theirs.

### Where the paper, the code and the README disagree

1. **Number of runs.** The paper says 4 runs. `LLMEncoder/GNN/main.py` defaults to 5 and the TAPE scripts use 4. We use 4 (seeds 0-3) for both pipelines.
2. **RoBERTa epochs in supervised TAPE.** `run.sh` uses 10 for Cora, the README example uses 6, and the paper lists 4 for RoBERTa as a standalone baseline. We use 10, from their reproduction script. Semi-supervised uses 10, where the README and config agree.
3. **Hyperparameter grid for GCN_LLMEmb.** The paper lists a larger grid than the Cora script. `published` mode uses the script's grid (`reprocude.sh`): hidden 64/128/256, layers 2/3, dropout 0.5/0.7, BatchNorm off for semi-supervised and on for supervised. GAT and SAGE use the same grid, because the script only covers GCN.
4. **Hyperparameter grid for TAPE.** `published` mode uses the paper's grid (layers 2/3/4, hidden 128/256, BatchNorm on/off) with the code's dropout of 0.5. The report also shows their script's default config.
5. **Semi-supervised test size.** The masks in their `cora.pt` are 140/500/2068. We use them unchanged, so these numbers are not comparable with the 1000-node Planetoid public test set.

### Changes to their procedure

6. **Config selection by validation.** Their grid-search script logs only test accuracy and does not state a selection rule. We choose by mean validation accuracy over the seeds. The reproduction table also shows the best config by test, as a diagnostic.
7. **Restated training loop.** Their GNN loop sits inside a `__main__` script, so it is rewritten in `core.py`. It uses their dataloader, `GNNEncoder`, seeding and metric files. A unit test checks that it gives the same accuracies as their scripts.
8. **LM fine-tuning arguments.** Their step-based evaluation and checkpointing would first trigger at step 1562, after training has ended, so `load_best_model_at_end` has no effect. We leave these arguments out, which also avoids an argument renamed in newer `transformers` versions. Data is loaded in the main process instead of one worker; the batches are the same.
9. **LM batch size.** If batch 32 does not fit in GPU memory, gradient accumulation keeps the effective batch at 32. `lm_finetune.json` records the accumulation used.
10. **Library versions.** They pin torch 2.0.0 and transformers 4.42.4. We use their transformers version, installed in a private folder, with the torch version already on the VM (1.13.1). Both are recorded in `lm_finetune.json`.
11. **`torch_sparse` stub.** Their package imports it for H2GCN, which is not used here. It is stubbed if it is not installed.

### HopMasked

12. **Training recipe.** HopMasked keeps its cora-llm-v2 recipe: AdamW with parameter groups, warmup plus cosine schedule, gradient clipping, the consistency loss and the SGC branch. Their GNNs keep plain Adam with cross-entropy.
13. **Epoch budget.** Every model in a pipeline gets that pipeline's budget: 500 epochs with patience 100 for GNN_LLMEmb, and 200 with patience 50 for TAPE. v2 used 500/100, so HopMasked trains for less time in TAPE than it was tuned for, and its cosine schedule spans 200 epochs. The report shows how many trainings hit the cap.
14. **`published` configs for HopMasked.** These were tuned in v2 (60 trials) on other features and splits of the same graph: `ta_e5` is used for the LLM and TA streams and `e_e5` for E. Some v2 validation nodes are test nodes here, so this mode carries a small hyperparameter-level advantage. It is secondary. `equal_budget` does not start from these configs.

### Equal-budget tuning

15. **Budget.** 30 Optuna TPE trials per (pipeline, setting, model), with no warm start for any model. The objective is mean validation accuracy over seeds 0 and 1, which are also two of the final seeds. This is the same for every model.
16. **One config per TAPE model.** As in their code, both GNNs in TAPE share one config, and the objective is the ensemble's validation accuracy.
17. **Baseline search space.** It covers the paper's full design space (layers, hidden size, dropout, BatchNorm, residual) plus learning rate and weight decay, because HopMasked's v2 space tunes those too.
