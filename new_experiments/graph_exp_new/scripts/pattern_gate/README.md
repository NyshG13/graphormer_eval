# PATTERN: does the cost-per-neighbour gate switch off the noise?

On PATTERN the noise is known: an attention pair is noise when its two nodes have different labels. This experiment compares **A** (softmax attention) with **B2** (the same model with the IB gate) and measures how well the gate's keep-probability p separates same-label from cross-label pairs. Labels are used in that analysis only, never to train the gate.

Run everything from `new_experiments/graph_exp_new`:

```bash
python scripts/pattern_gate/test_pattern_gate.py            # CPU, about a minute
bash scripts/pattern_gate/run.sh --quick                    # 2 epochs, prints a runtime estimate
mkdir -p logs/pattern_gate
nohup bash scripts/pattern_gate/run.sh > logs/pattern_gate/nohup.out 2>&1 &
tail -f logs/pattern_gate/progress.txt
pkill -f scripts/pattern_gate                               # stop; the same nohup command resumes
```

The options (`MAX_HOPS`, `GPUS`, `BUDGET_HOURS`, `ALLOW_BUSY`) are described at the top of `run.sh`. The result is `results/pattern_gate/REPORT.md`.

## Read this first: K = 40 hides the graph

PATTERN's largest shortest-path distance is 2 (3 in 3 of the 14,000 graphs). With K = 40 and 8 contiguous heads, head 0 covers hops 1 to 5, which is every pair, and the other heads cover hops that do not exist, so they fall back to global attention. Node features are random, and edges reach the model only through the hop masks. The model therefore cannot use the graph: replacing every edge changes its output by exactly 0. Expect about 50% weighted accuracy, and a gate that has nothing to learn from.

`MAX_HOPS=3` gives head 0 hop 1, head 1 hop 2, and leaves 6 global heads. Its results go to separate folders ending in `_k3`. The default stays at K = 40.

One more setting matters at K = 3. The default hop-offset augmentation (probability 0.2) shifts the hop ranges, and for those training graphs the hop structure is lost. It is the same for A and B2, so it is left as it is.

## What is fixed in advance

- B2's target rate r falls from 0.9 to 0.3 over the first 30 epochs and then stays there.
- Early stopping cannot end a run before epoch 40.
- The checkpoint is the best validation epoch from epoch 30 on, for A and B2 alike. Without this, B2's best epoch could come from the middle of the schedule.
- β is chosen on validation accuracy. Tuning runs never evaluate on test.
- The verdict thresholds are constants at the top of `report.py`.

## Files

| file | what it does |
|---|---|
| `run.sh` | two GPU workers, stages with barriers, report, push |
| `jobs.py` | the job queue, GPU-hour budget, choice of β |
| `train.py` | one training run, resumable after every epoch |
| `detect.py` | AUROC and gate statistics from a saved checkpoint |
| `report.py` | `REPORT.md` and `results.csv` |
| `common.py` | model config, data, loss, metric |
| `test_pattern_gate.py` | CPU tests |

The gate itself is in `scripts/struct_sparse/sparse_attn.py`.
