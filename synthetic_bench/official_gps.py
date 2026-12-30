"""Check of the shared loop: the same GPS configuration trained by GraphGPS's own
main.py (its loader, optimiser, scheduler, training loop and metrics).

Our dataset, target-node head and edge encoder are registered as GraphGym modules;
main.py itself is run unmodified. It has no early stopping: 100 epochs, and the
epoch with the best validation accuracy is reported, as its own agg_runs does.

  python -m synthetic_bench.official_gps --level C2 --out run.json
"""
from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
import time
from functools import partial

import torch
from torch_geometric.data import InMemoryDataset
import torch_geometric.graphgym.register as register

from synthetic_bench import adapters, tasks
from synthetic_bench.configs import DEFAULT, TRAIN
from synthetic_bench.train import git_commit, write_json


@register.register_config("synth_edge_dim")
def _cfg(cfg):
    cfg.synth_edge_dim = tasks.DIM


# Registered before graphgps, so it is asked before the official master loader (which
# raises on unknown formats). It then follows that loader's own steps.
@register.register_loader("synth")
def load(format, name, dataset_dir):
    if format != "Synth":
        return None
    from graphgps.loader.split_generator import set_dataset_splits
    from graphgps.transform.posenc_stats import compute_posenc_stats
    from graphgps.transform.transforms import pre_transform_in_memory
    from torch_geometric.graphgym.config import cfg
    graphs, splits = [], []
    for sp in ("train", "val", "test"):
        gs = tasks.load(dataset_dir, name, sp, LIMIT if sp == "train" else None)
        splits.append(list(range(len(graphs), len(graphs) + len(gs))))
        graphs += [adapters._slim(g) for g in gs]

    class DS(InMemoryDataset):
        def __init__(self):
            super().__init__(None)
            self.data, self.slices = self.collate(graphs)
    ds = DS()
    pe = cfg.posenc_RWSE
    pe.kernel.times = list(range(1, DEFAULT["gps"]["rwse_steps"] + 1))
    pre_transform_in_memory(ds, partial(compute_posenc_stats, pe_types=["RWSE"],
                                        is_undirected=True, cfg=cfg))
    set_dataset_splits(ds, splits)
    return ds


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--level", default="C2")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data", default=os.path.join("external", "synthetic_bench_data"))
    p.add_argument("--quick", action="store_true")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    LIMIT = None if a.quick else 2000
    c = DEFAULT["gps"]
    out, data = os.path.abspath(a.out), os.path.abspath(a.data)
    work = os.path.join(adapters.ROOT, "external", "synthetic_bench_official",
                        f"{a.level}_s{a.seed}" + ("_quick" if a.quick else ""))
    repo = adapters._use("GraphGPS")
    import graphgps  # noqa: F401  registers the official modules
    adapters.register_heads_and_encoders("graphgps")
    opts = {**c["set"], "dataset.format": "Synth", "dataset.name": a.level, "dataset.dir": data,
            "metric_best": "accuracy", "model.loss_fun": "cross_entropy", "wandb.use": False,
            "optim.base_lr": c["lr"], "optim.weight_decay": c["wd"], "seed": a.seed,
            "train.batch_size": TRAIN["batch_size"], "out_dir": work,
            "optim.max_epoch": 1 if a.quick else TRAIN["max_epochs"],
            "optim.num_warmup_epochs": 0 if a.quick else 5}
    sys.argv = ["main.py", "--cfg", os.path.join(repo, c["yaml"])] + [
        str(v) for kv in opts.items() for v in kv]
    t = time.time()
    runpy.run_path(os.path.join(repo, "main.py"), run_name="__main__")
    run_dir = os.path.join(work, "pattern-GPS", str(a.seed))
    rows = {}
    for sp in ("val", "test"):
        with open(os.path.join(run_dir, sp, "stats.json")) as f:
            rows[sp] = {r["epoch"]: r for r in map(json.loads, f)}
    best = max(rows["val"], key=lambda e: (rows["val"][e]["accuracy"], -rows["val"][e]["loss"]))
    write_json(out, dict(model="gps_official_script", level=a.level, seed=a.seed, best_epoch=best,
                         epochs=len(rows["val"]), val_acc=rows["val"][best]["accuracy"],
                         test_acc=rows["test"][best]["accuracy"],
                         params=int(rows["val"][best].get("params", 0)),
                         seconds=round(time.time() - t, 1), commit=git_commit()))
    print(f"RESULT official script {a.level}: test {rows['test'][best]['accuracy']:.4f}")
