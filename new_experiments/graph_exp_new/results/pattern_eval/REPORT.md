# PATTERN: the true numbers of the best runs

Evaluation only: every number below comes from each run's own checkpoint, evaluated again on train, val and test. Nothing was trained.

**Weighted accuracy** is the benchmarking-gnns SBM metric: the accuracy on pattern nodes and the accuracy on non-pattern nodes, averaged with equal weight. Published PATTERN results use it. **Plain accuracy** is the share of all nodes that are right; it is what the logs report.

## Results

| run | K | loss | selection metric | plain acc (val / test) | weighted acc (val / test) | per-class acc, test (pattern / non-pattern) |
|---|---|---|---|---|---|---|
| EXP 3 | 8 | plain CE | plain accuracy | 0.9006 / 0.9020 | **0.7914 / 0.7919** | 0.6218 / 0.9619 |
| EXP 4 | 8 | plain CE | plain accuracy | 0.9008 / 0.9015 | **0.7741 / 0.7746** | 0.5786 / 0.9706 |

### All splits

| run | split | nodes | plain acc | weighted acc | pattern acc | non-pattern acc | predicted pattern | true pattern |
|---|---|---|---|---|---|---|---|---|
| EXP 3 | train | 1,189,120 | 0.9022 | 0.7927 | 0.6235 | 0.9619 | 14.1% | 17.7% |
| EXP 3 | val | 237,146 | 0.9006 | 0.7914 | 0.6225 | 0.9604 | 14.3% | 17.7% |
| EXP 3 | test | 238,225 | 0.9020 | 0.7919 | 0.6218 | 0.9619 | 14.1% | 17.6% |
| EXP 4 | train | 1,189,120 | 0.9026 | 0.7771 | 0.5831 | 0.9711 | 12.7% | 17.7% |
| EXP 4 | val | 237,146 | 0.9008 | 0.7741 | 0.5778 | 0.9703 | 12.7% | 17.7% |
| EXP 4 | test | 238,225 | 0.9015 | 0.7746 | 0.5786 | 0.9706 | 12.6% | 17.6% |

### Does the checkpoint reproduce the log?

| run | logged val | evaluated val | logged test | evaluated test | difference (test) | reproduces |
|---|---|---|---|---|---|---|
| EXP 3 | 0.9006 | 0.9006 | 0.9020 | 0.9020 | -0.0000 | exactly |
| EXP 4 | 0.9008 | 0.9008 | 0.9015 | 0.9015 | +0.0000 | exactly |

"exactly" means within 6e-05 (the logs print 4 decimals); "closely" within 0.002. MERW walks are sampled once per graph and cached, so a cache sampled again gives slightly different inputs. Each checkpoint is run with every version of the model code that loads it, and the version whose val accuracy matches the log is kept (see *Where each number comes from*).

## Why plain and weighted accuracy differ

17.6% of the test nodes are pattern nodes. Plain accuracy weighs each class by its size, so it is 82.4% the non-pattern accuracy and 17.6% the pattern accuracy. Weighted accuracy gives each class half.

A model that answers "non-pattern" for every node scores 0.8238 plain and 0.5000 weighted. So plain accuracy starts at 0.82, and a model can score high on it while missing many pattern nodes.

- **EXP 3** gets 96.2% of the non-pattern nodes and 62.2% of the pattern nodes right. It predicts 14.1% of the nodes as pattern; 17.6% are.
- **EXP 4** gets 97.1% of the non-pattern nodes and 57.9% of the pattern nodes right. It predicts 12.6% of the nodes as pattern; 17.6% are.

## Against published results

Published values (test, weighted accuracy in percent, mean ± s.d. over seeds), checked in the papers:

| model | PATTERN | source |
|---|---|---|
| GRIT | 87.196 ± 0.076 | Ma et al., ICML 2023, Table 1 (arXiv 2305.17589) |
| GPS (GraphGPS) | 86.685 ± 0.059 | Rampášek et al., NeurIPS 2022, Table 3 (arXiv 2205.12454) |
| GatedGCN | 85.568 ± 0.088 | Dwivedi et al., Benchmarking GNNs; same value in both tables above |
| GAT | 78.271 ± 0.186 | same |
| GCN | 71.892 ± 0.334 | same |

- **EXP 3**: 79.19 weighted accuracy on test, 7.5 points below GPS (86.685) and 8.0 points below GRIT (87.196).
- **EXP 4**: 77.46 weighted accuracy on test, 9.2 points below GPS (86.685) and 9.7 points below GRIT (87.196).

The published level is indeed about 86–87%: GPS 86.685, GRIT 87.196.

How the comparison is not exact:
- These runs used one seed each; the papers average 10 (GPS) or 4 (GRIT).
- benchmarking-gnns and GraphGPS train with a class-weighted cross-entropy (weight of a class = share of the other class in the batch) and pick the best epoch by weighted accuracy. The runs here pick it by plain accuracy, which favours the majority class.
- GraphGPS computes the metric over the whole split, as here; benchmarking-gnns averages it over batches, which can differ slightly.
- GPS uses Laplacian positional encodings on PATTERN; these runs have no positional or degree encoding.

## Configuration of each run

| run |  | value |
|---|---|---|
| EXP 3 | max hops K | 8, set explicitly in the command |
| EXP 3 | hop_mode | contiguous |
| EXP 3 | layers / heads / hidden dim | 4 / 8 / 64 |
| EXP 3 | heads that never see a real neighbour | 5 of 8 heads in every layer (their hops all exceed the largest distance, 3, in PATTERN, or they attend only to the node itself); the code it was trained with turns such heads into global heads, which attend to every node |
| EXP 3 | loss | plain CE |
| EXP 3 | selection metric | plain accuracy on val (the log's metric is `accuracy`) |
| EXP 3 | node input | the 3 PATTERN node features (linear encoder) |
| EXP 3 | edge input | no edge features in attention |
| EXP 3 | structural input | shortest-path hop masks (K=8), MERW walks (node features, 20 walks of length 3, concat); no degree, centrality or Laplacian encoding |
| EXP 3 | training | dropout 0.1, lr 0.001, batch 32, 89 of 100 epochs, best epoch 58, 0.239M parameters |
| EXP 4 | max hops K | 8, set explicitly in the command |
| EXP 4 | hop_mode | contiguous |
| EXP 4 | layers / heads / hidden dim | 4 / 8 / 64 |
| EXP 4 | heads that never see a real neighbour | 5 of 8 heads in every layer (their hops all exceed the largest distance, 3, in PATTERN, or they attend only to the node itself); the code it was trained with turns such heads into global heads, which attend to every node |
| EXP 4 | loss | plain CE |
| EXP 4 | selection metric | plain accuracy on val (the log's metric is `accuracy`) |
| EXP 4 | node input | the 3 PATTERN node features (linear encoder) |
| EXP 4 | edge input | no edge features in attention; edge features along the MERW walks |
| EXP 4 | structural input | shortest-path hop masks (K=8), MERW walks (edge features, 20 walks of length 3, concat); no degree, centrality or Laplacian encoding |
| EXP 4 | training | dropout 0.1, lr 0.001, batch 32, 100 of 100 epochs, best epoch 83, 0.235M parameters |

The model code was checked for degree, centrality and Laplacian encodings: `use_lap_pe` is fixed to False in the training script, and the model has no degree embedding.

## Where each number comes from

### EXP 3 (job 1442282)

- Log: `/home/naysha_g/graphormer_eval/graphormer_ensemble/new_experiments/graph_exp_new/log_pattern_merw_node.log`
- Checkpoint: `/home/naysha_g/graphormer_eval/graphormer_ensemble/new_experiments/graph_exp_new/checkpoints_pattern_merw_node/best_PATTERN.pt` (arguments and best epoch, val and test all match the log)
- Run folder: git b660b69 2026-12-09 12:23:09 +0530 Add Cora Exp 14 (error-overlap diagnostic, TAPE exact splits, bge-large OOF LM), branch `virtual_node`
- Model code used: revision 9a663b3 (identified by the checkpoint's argument list)
- `train_hop_masked_light.py`: same file as in commit 418556e 2026-11-30 of this repository; **changed after the log was written**
- `model_hop_masked_light.py`: same file as in commit 418556e 2026-11-30 of this repository; **changed after the log was written**
- `data.py`: same file as in commit 6cb36e9 2026-11-30 of this repository; **changed after the log was written**
- `metrics.py`: same file as in commit 418556e 2026-11-30 of this repository; **changed after the log was written**
- Commands found:
  - `/home/naysha_g/.bash_history`: `CUDA_VISIBLE_DEVICES=3 nohup python -u train_hop_masked_light.py  --dataset PATTERN  --max_hops 8  --hidden_dim 64  --num_heads 8  --ffn_ratio 4.0  --num_layers 4  --dropout 0.1  --lr 1e-3  --max_epochs 100  --patience 30  --batch_size 32  --save_dir checkpoints_pattern_merw_node  --use_merw  --merw_feature_type node  --merw_num_paths 20  --merw_path_len 3  --merw_merge concat  > log_pattern_merw_`
  - `/home/naysha_g/.bash_history`: `tail -f log_pattern_merw_node.log`
  - `/home/naysha_g/.bash_history`: `tail -100 log_pattern_merw_node.log`
  - `/home/naysha_g/.bash_history`: `export EXP3_LOG=/path/to/log_pattern_merw_node.log`
  - `/home/naysha_g/.bash_history`: `export EXP3_LOG=/home/naysha_g/graphormer_eval/graphormer_ensemble/new_experiments/graph_exp_new/log_pattern_merw_node.log`
  - `/home/naysha_g/.bash_history`: `scp <user>@<cluster>:<WorkDir>/log_pattern_merw_node.log ~/exp3/`
  - `/home/naysha_g/.bash_history`: `export EXP3_LOG=~/exp3/log_pattern_merw_node.log`
  - `/home/naysha_g/.bash_history`: `export EXP3_LOG=$E/log_pattern_merw_node.log`

### EXP 4 (job 1591899)

- Log: `/home/naysha_g/graphormer_eval/graphormer_ensemble/new_experiments/graph_exp_new/log_pattern_merw_edge.log`
- Checkpoint: `/home/naysha_g/graphormer_eval/graphormer_ensemble/new_experiments/graph_exp_new/checkpoints_pattern_merw_edge/best_PATTERN.pt` (arguments and best epoch, val and test all match the log)
- Run folder: git b660b69 2026-12-09 12:23:09 +0530 Add Cora Exp 14 (error-overlap diagnostic, TAPE exact splits, bge-large OOF LM), branch `virtual_node`
- Model code used: revision 9a663b3 (identified by the checkpoint's argument list)
- `train_hop_masked_light.py`: same file as in commit 418556e 2026-11-30 of this repository; **changed after the log was written**
- `model_hop_masked_light.py`: same file as in commit 418556e 2026-11-30 of this repository; **changed after the log was written**
- `data.py`: same file as in commit 6cb36e9 2026-11-30 of this repository; **changed after the log was written**
- `metrics.py`: same file as in commit 418556e 2026-11-30 of this repository; **changed after the log was written**
- Commands found:
  - `/home/naysha_g/.bash_history`: `CUDA_VISIBLE_DEVICES=3 nohup python -u train_hop_masked_light.py  --dataset PATTERN  --max_hops 8  --hidden_dim 64  --num_heads 8  --ffn_ratio 4.0  --num_layers 4  --dropout 0.1  --lr 1e-3  --max_epochs 100  --patience 30  --batch_size 32  --save_dir checkpoints_pattern_merw_edge  --use_merw  --merw_feature_type edge  --merw_num_paths 20  --merw_path_len 3  --merw_merge concat  > log_pattern_merw_`
  - `/home/naysha_g/.bash_history`: `tail -f  log_pattern_merw_edge.log`
  - `/home/naysha_g/.bash_history`: `tail -100  log_pattern_merw_edge.log`

## The PATTERN dataset

| split | graphs | nodes | nodes per graph | pattern nodes | disconnected graphs |
|---|---|---|---|---|---|
| train | 10,000 | 1,189,120 | 118.9 | 17.7% | 0 |
| val | 2,000 | 237,146 | 118.6 | 17.7% | 0 |
| test | 2,000 | 238,225 | 119.1 | 17.6% | 0 |

Largest shortest-path distance in each graph (number of graphs):

| max distance | train | val | test |
|---|---|---|---|
| 2 | 9,998 | 1,999 | 2,000 |
| 3 | 2 | 1 | 0 |

So hops above 3 never occur: a head that attends only to hops above 3 has no neighbour to look at.

Inputs: node features have 3 dimensions and take 3 distinct values (first 500 training graphs). There are no edge features.

Environment: python 3.10.12 | torch 1.13.1 | cuda 11.7 | gpu NVIDIA RTX A6000.
