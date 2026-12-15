# Deviations and choices (LLMNodeBed EXP1)

Reference: LLMNodeBed commit `c3d89a2`, paper arXiv 2502.00829v2, HuggingFace dataset `xxwu/LLMNodeBed` at `bba716f`.
No cached feature from my own pipeline is used. Text, graph, labels, masks and TAPE explanations are theirs.

## Where the paper, the code and the README disagree

1. **Number of runs.** The paper says 4 runs. `LLMEncoder/GNN/main.py` defaults to 5 and the TAPE scripts use 4. We use 4 (seeds 0-3) for both pipelines.
2. **RoBERTa epochs in supervised TAPE.** `run.sh` uses 10 for Cora, the README example uses 6, and the paper lists 4 for RoBERTa as a standalone baseline. We use 10, from their reproduction script. Semi-supervised uses 10, where the README and config agree.
3. **Hyperparameter grid for GCN_LLMEmb.** The paper lists a larger grid than the Cora script. `published` mode uses the script's grid (`reprocude.sh`): hidden 64/128/256, layers 2/3, dropout 0.5/0.7, BatchNorm off for semi-supervised and on for supervised. GAT and SAGE use the same grid, because the script only covers GCN.
4. **Hyperparameter grid for TAPE.** `published` mode uses the paper's grid (layers 2/3/4, hidden 128/256, BatchNorm on/off) with the code's dropout of 0.5. The report also shows their script's default config.
5. **Semi-supervised test size.** The masks in their `cora.pt` are 140/500/2068. We use them unchanged, so these numbers are not comparable with the 1000-node Planetoid public test set.

## Changes to their procedure

6. **Config selection by validation.** Their grid-search script logs only test accuracy and does not state a selection rule. We choose by mean validation accuracy over the seeds. The reproduction table also shows the best config by test, as a diagnostic.
7. **Restated training loop.** Their GNN loop sits inside a `__main__` script, so it is rewritten in `core.py`. It uses their dataloader, `GNNEncoder`, seeding and metric files. A unit test checks that it gives the same accuracies as their scripts.
8. **LM fine-tuning arguments.** Their step-based evaluation and checkpointing would first trigger at step 1562, after training has ended, so `load_best_model_at_end` has no effect. We leave these arguments out, which also avoids an argument renamed in newer `transformers` versions. Data is loaded in the main process instead of one worker; the batches are the same.
9. **LM batch size.** If batch 32 does not fit in GPU memory, gradient accumulation keeps the effective batch at 32. `lm_finetune.json` records the accumulation used.
10. **Library versions.** They pin torch 2.0.0 and transformers 4.42.4. We use their transformers version, installed in a private folder, with the torch version already on the VM (1.13.1). Both are recorded in `lm_finetune.json`.
11. **`torch_sparse` stub.** Their package imports it for H2GCN, which is not used here. It is stubbed if it is not installed.

## HopMasked

12. **Training recipe.** HopMasked keeps its cora-llm-v2 recipe: AdamW with parameter groups, warmup plus cosine schedule, gradient clipping, the consistency loss and the SGC branch. Their GNNs keep plain Adam with cross-entropy.
13. **Epoch budget.** Every model in a pipeline gets that pipeline's budget: 500 epochs with patience 100 for GNN_LLMEmb, and 200 with patience 50 for TAPE. v2 used 500/100, so HopMasked trains for less time in TAPE than it was tuned for, and its cosine schedule spans 200 epochs. The report shows how many trainings hit the cap.
14. **`published` configs for HopMasked.** These were tuned in v2 (60 trials) on other features and splits of the same graph: `ta_e5` is used for the LLM and TA streams and `e_e5` for E. Some v2 validation nodes are test nodes here, so this mode carries a small hyperparameter-level advantage. It is secondary. `equal_budget` does not start from these configs.

## Equal-budget tuning

15. **Budget.** 30 Optuna TPE trials per (pipeline, setting, model), with no warm start for any model. The objective is mean validation accuracy over seeds 0 and 1, which are also two of the final seeds. This is the same for every model.
16. **One config per TAPE model.** As in their code, both GNNs in TAPE share one config, and the objective is the ensemble's validation accuracy.
17. **Baseline search space.** It covers the paper's full design space (layers, hidden size, dropout, BatchNorm, residual) plus learning rate and weight decay, because HopMasked's v2 space tunes those too.
