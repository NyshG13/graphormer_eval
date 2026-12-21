# EXP 3 (MERW node features) with the cost-per-neighbour gate

EXP 3 is the best PATTERN run (job 1442282, `log_pattern_merw_node.log`, test accuracy 0.9020 at epoch 58). This experiment trains the same configuration with the IB gate (B2) added, on two seeds, and measures whether the gate gives a low keep-probability to pairs of one pattern and one non-pattern node. No baseline is rerun. Labels are used for that measurement only, never to train the gate.

Run everything from `new_experiments/graph_exp_new`:

```bash
export EXP3_LOG=/path/to/log_pattern_merw_node.log      # needed
export EXP3_CKPT=/path/to/best_PATTERN.pt               # optional, for the softmax control

python scripts/pattern_gate_merw/test_pattern_gate_merw.py     # CPU
bash scripts/pattern_gate_merw/run.sh --quick                  # 2 epochs, prints a runtime estimate
mkdir -p logs/pattern_gate_merw
nohup bash scripts/pattern_gate_merw/run.sh > logs/pattern_gate_merw/nohup.out 2>&1 &
tail -f logs/pattern_gate_merw/progress.txt
pkill -f scripts/pattern_gate_merw                             # stop; the same nohup command resumes
```

Seed 0 runs on physical GPU 1 and seed 1 on GPU 3. With `GPUS=3` in front of the command, both seeds run on GPU 3, one after the other. The options (`GPUS`, `BUDGET_HOURS`, `ALLOW_BUSY`) are described at the top of `run.sh`. The result is `results/pattern_gate_merw/REPORT.md`.

## Where EXP 3's configuration comes from

The configuration is not in this repository. `train_hop_masked_light.py` prints every argument on the first line of its log and also saves them in the checkpoint, so `exp3.py` reads them from there. If the two variables above are not set, it searches the repository and the home folder.

- It accepts a log or checkpoint only if it says epoch 58, validation 0.9006 and test 0.9020. Every PATTERN run saves to the same default file name, so the name proves nothing.
- If neither file is found, or the two disagree, the run stops. It does not guess a configuration.
- If both files are lost but you still have the command, set `EXP3_ARGS="--dataset PATTERN --use_merw ..."`. The report then says that the configuration was typed by hand.
- The model must have the number of parameters printed in the log.
- The number of arguments in the log shows which revision of the script was used. If the model code changed since, the old model file is loaded from git.

## How the gate is added

`gate.py` attaches the gate from outside, so `model_hop_masked_light.py` is not edited. With the gate off, all outputs are bitwise identical. The gate is the one from `scripts/struct_sparse/sparse_attn.py`. In multi-hop attention, one keep/drop decision per pair and head is shared by all hop views.

MERW walks add features of nearby nodes to the input, before attention. The gate does not act on them.

## What is fixed in advance

- β = 1. The target rate r falls from 0.9 to 0.3 over the first 30 epochs and then stays there.
- A node's pair with itself is never gated.
- Early stopping cannot end a run before epoch 40. The checkpoint is the best validation epoch from epoch 30 on.
- Total cost is at most 6 GPU-hours: 2.7 hours of training per seed, and the rest for the detection step.
- The verdict thresholds are constants at the top of `report.py`.

## Read this before the accuracy numbers

The log's "Acc" is plain accuracy. About 82% of the nodes in PATTERN are non-pattern, so always answering "non-pattern" already scores about 0.82. A small tree model that sees only how many neighbours a node has scores 0.900. The report therefore also lists weighted accuracy, the usual PATTERN metric.

## Files

| file | what it does |
|---|---|
| `run.sh` | two seeds in parallel, detection, control, report, push |
| `exp3.py` | finds EXP 3's configuration and rebuilds its model |
| `gate.py` | attaches the gate to that model |
| `train.py` | one training run, resumable after every epoch |
| `detect.py` | AUROC and gate statistics from a saved checkpoint |
| `estimate.py` | runtime estimate from the quick run |
| `report.py` | `REPORT.md` and `results.csv` |
| `test_pattern_gate_merw.py` | CPU tests |
