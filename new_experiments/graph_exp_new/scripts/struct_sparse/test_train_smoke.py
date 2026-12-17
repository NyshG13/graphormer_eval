"""CPU smoke test of the trainer wiring, on a tiny synthetic dataset.

No GPU, no download: ``get_loaders`` is replaced by loaders over ~40 random
9-node graphs shaped like Peptides-struct (x int64 (N, 9), y float (1, 11)).
It checks that A / B1 / B2 / B3 all train, that the IB penalty reaches the
loss, that the best-val checkpoint is what test is read from, that an existing
result JSON makes a run a no-op, and that the extra-random-edge path works.

    python -m scripts.struct_sparse.test_train_smoke
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from functools import partial

import numpy as np
import torch
import torch_geometric
from scipy.sparse.csgraph import floyd_warshall
from torch.utils.data import DataLoader as TorchDataLoader

# Make this repo importable however the file is invoked: as a module
# (``python -m scripts.struct_sparse.<name>``) or as a script
# (``python scripts/struct_sparse/<name>.py``), from any working directory.
import os as _os
import sys as _sys

_EXP_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(
    _os.path.abspath(__file__))))
if _EXP_DIR not in _sys.path:
    _sys.path.insert(0, _EXP_DIR)

# Scratch space under $REPO/external/tmp, never the shared /tmp,
# which this VM sweeps while jobs are still running. Importing it
# also redirects TMPDIR for this process and its subprocesses.
from scripts.struct_sparse.scratch import scratch_dir
# The dataset loader prints debug banners on every call; drop them so the
# pass/fail lines stay readable (STRUCT_SPARSE_VERBOSE=1 shows them).
from scripts.struct_sparse.quiet import install_loader_filter


from data import DistMaskDataset, collate_with_dist_masks
from scripts.struct_sparse import train_struct_sparse as T
from scripts.struct_sparse.extra_edges import add_random_edges, extra_edge_test_loader

_FAILURES = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        _FAILURES.append(name)


# ---------------------------------------------------------------------------
def _random_graph(rng, n_min=8, n_max=14):
    n = int(rng.randint(n_min, n_max))
    # A random tree plus a few extra edges: connected, diameter a few hops.
    src, dst = [], []
    for v in range(1, n):
        u = int(rng.randint(v))
        src += [u, v]
        dst += [v, u]
    for _ in range(int(rng.randint(0, 3))):
        u, v = int(rng.randint(n)), int(rng.randint(n))
        if u != v:
            src += [u, v]
            dst += [v, u]
    ei = torch.tensor([src, dst], dtype=torch.long)
    x = torch.from_numpy(rng.randint(0, 5, size=(n, 9))).long()
    return torch_geometric.data.Data(
        x=x, edge_index=ei,
        edge_attr=torch.from_numpy(rng.randint(0, 3, size=(ei.shape[1], 3))).long(),
        y=torch.from_numpy(rng.randn(1, 11)).float())


class _ListDataset(list):
    """A list of graphs that also answers len()/getitem like a PyG dataset."""


def _dist(data, max_hops=40):
    n = int(data.num_nodes)
    adj = np.zeros((n, n), dtype=np.float32)
    ei = data.edge_index.numpy()
    adj[ei[0], ei[1]] = 1.0
    d = floyd_warshall(adj, directed=False, unweighted=True)
    return np.where(np.isfinite(d) & (d < max_hops), d, -1).astype(np.int16)


def _loaders(batch_size=8, **_):
    """Stand-in for data.get_loaders with the same return contract."""
    rng = np.random.RandomState(0)
    graphs = [_random_graph(rng) for _ in range(48)]
    splits = (_ListDataset(graphs[:24]), _ListDataset(graphs[24:36]),
              _ListDataset(graphs[36:]))
    collate_fn = partial(collate_with_dist_masks, max_hops=40)
    out = []
    for i, ds in enumerate(splits):
        wrapped = DistMaskDataset(ds, [_dist(g) for g in ds])
        out.append(TorchDataLoader(wrapped, batch_size=batch_size,
                                   shuffle=(i == 0), num_workers=0,
                                   collate_fn=collate_fn))
    info = {"output_dim": 11, "task_type": "regression", "level": "graph",
            "node_encoder": "atom_categorical", "node_feat_dim": 9,
            "metric_name": "mae", "source": "lrgb", "name": "Peptides-struct"}
    return (*out, *splits, info)


def _resume_path(args) -> str:
    """Where the trainer keeps this run's resume state."""
    ckpt = args.ckpt or os.path.splitext(args.out)[0] + ".pt"
    return os.path.splitext(ckpt)[0] + "_resume.pt"


def _args(tmp, variant, tag=None, **over):
    argv = ["--variant", variant, "--seed", "0",
            "--out", os.path.join(tmp, f"{tag or variant}.json"),
            "--max_epochs", "2", "--patience", "2", "--batch_size", "8",
            "--num_workers", "0", "--device", "cpu", "--eval_test"]
    for k, v in over.items():
        argv += [f"--{k}", str(v)]
    return T.build_parser().parse_args(argv)


def test_variants(tmp):
    print("1. every variant trains, and the result JSON is complete")
    variants = {
        "A": {},
        "B1": {"attn_activation": "entmax", "entmax_alpha_mode": "learnable",
               "entmax_warmup_frac": 0.1},
        "B2": {"attn_ib": "on", "ib_beta": 1.0, "ib_r_final": 0.7},
        "B3": {"attn_activation": "entmax", "entmax_alpha_mode": "learnable",
               "attn_ib": "on"},
    }
    results = {}
    for name, over in variants.items():
        args = _args(tmp, name, **over)
        cfg = T.config_from_args(args)
        res = T.train(args, cfg)
        results[name] = res
        ok = (np.isfinite(res["best_val_mae"]) and res["test_mae"] is not None
              and np.isfinite(res["test_mae"]) and res["epochs_run"] == 2
              and os.path.exists(res["checkpoint"]))
        check(f"{name}: trains, checkpoints, reads test", ok,
              f"val {res['best_val_mae']:.4f} test {res['test_mae']:.4f} "
              f"params {res['n_params']:,}")

    check("B1 records per-layer alpha and zero fractions",
          all("alpha" in s and "zero_frac" in s
              for s in results["B1"]["val_diagnostics_at_best"]),
          f"layer alphas {[round(s['alpha'][0], 3) for s in results['B1']['val_diagnostics_at_best']]}")
    check("B2 records per-layer mean p and p<0.1 fraction",
          all("p_mean" in s and "p_low_frac" in s
              for s in results["B2"]["val_diagnostics_at_best"]))
    check("B3 records both",
          all({"alpha", "zero_frac", "p_mean"} <= set(s)
              for s in results["B3"]["val_diagnostics_at_best"]))
    check("variants differ in parameter count as expected",
          (results["A"]["n_params"], results["B1"]["n_params"],
           results["B2"]["n_params"], results["B3"]["n_params"])
          == (results["A"]["n_params"], results["A"]["n_params"] + 64,
              results["A"]["n_params"] + 128, results["A"]["n_params"] + 192))
    return results


def test_ib_in_loss(tmp):
    print("2. the IB penalty actually enters the loss")
    args = _args(tmp, "B2", tag="ib_probe", attn_ib="on", ib_beta=1.0)
    cfg = T.config_from_args(args)
    loaders = _loaders(batch_size=8)
    from metrics import build_task
    task = build_task("Peptides-struct", dataset_info=loaders[-1])
    torch.manual_seed(0)
    model = T.build_model(cfg, task, "cpu")
    with torch.no_grad():
        for sp in model.modules():
            if hasattr(sp, "ib_bias") and getattr(sp, "ib_bias", None) is not None:
                sp.ib_bias.fill_(3.0)      # p ~ 0.953, far from r = 0.9
    from scripts.struct_sparse.sparse_attn import ib_penalty, set_progress
    set_progress(model, 0.0)
    model.train()
    batch = next(iter(loaders[0]))
    pyg, dm, nm = T._move(batch, "cpu")
    logits, _, aux = model(pyg, dm, nm)
    pen = ib_penalty(model)
    check("penalty is positive when p != r", float(pen) > 0,
          f"KL = {float(pen):.5f}")
    base = task.loss(logits, pyg.y) + aux
    total = base + cfg.ib_beta * pen
    check("penalty changes the total loss",
          abs(float(total) - float(base)) > 1e-8,
          f"{float(base):.5f} -> {float(total):.5f}")
    total.backward()
    g = [p.grad for n, p in model.named_parameters() if n.endswith("ib_bias")]
    check("the gate's bias receives a gradient",
          all(x is not None and torch.isfinite(x).all() and (x != 0).any()
              for x in g))


def test_resume_equals_uninterrupted(tmp):
    print("3. stopping and resuming reproduces the uninterrupted run exactly")
    # Reference: four epochs in one go.
    ref_args = _args(tmp, "B3", tag="resume_ref", max_epochs=4, patience=4,
                     attn_activation="entmax", entmax_alpha_mode="learnable",
                     attn_ib="on")
    ref = T.train(ref_args, T.config_from_args(ref_args))

    # Same run, stopped after 2 epochs, then resumed with the same command.
    cut_args = _args(tmp, "B3", tag="resume_cut", max_epochs=4, patience=4,
                     attn_activation="entmax", entmax_alpha_mode="learnable",
                     attn_ib="on")
    cut_args.stop_after_epochs = 2
    first = T.train(cut_args, T.config_from_args(cut_args))
    check("a stopped run writes no result", first is None)
    resume_path = _resume_path(cut_args)
    check("a stopped run leaves a resume state", os.path.exists(resume_path))

    cut_args.stop_after_epochs = 0
    got = T.train(cut_args, T.config_from_args(cut_args))
    check("the resumed run finishes", got is not None and got["epochs_run"] == 4)
    same = [abs(a["val_mae"] - b["val_mae"]) for a, b
            in zip(ref["history"], got["history"])]
    check("every epoch's validation MAE matches the uninterrupted run",
          max(same) == 0.0,
          "val MAE per epoch: "
          + ", ".join(f"{h['val_mae']:.6f}" for h in got["history"]))
    check("the same epoch is selected as best",
          ref["best_epoch"] == got["best_epoch"]
          and ref["best_val_mae"] == got["best_val_mae"],
          f"epoch {got['best_epoch']}, val {got['best_val_mae']:.6f}")
    check("the resume state is removed once the run completes",
          not os.path.exists(resume_path))

    # A resume state from a different config must be ignored, not applied.
    other = _args(tmp, "A", tag="resume_other", max_epochs=4, patience=4)
    other.stop_after_epochs = 2
    T.train(other, T.config_from_args(other))
    stolen = _args(tmp, "A", tag="resume_stolen", max_epochs=4, patience=4,
                   batch_size=4)
    shutil.copy(_resume_path(other), _resume_path(stolen))
    res = T.train(stolen, T.config_from_args(stolen))
    check("a resume state from another configuration is ignored",
          res is not None and res["epochs_run"] == 4)


def test_resume_skip(tmp):
    print("4. an existing result JSON makes the run a no-op")
    out = os.path.join(tmp, "skip.json")
    with open(out, "w") as f:
        json.dump({"variant": "A", "best_val_mae": 0.1}, f)
    argv = ["--variant", "A", "--out", out, "--device", "cpu"]
    saved, sys.argv = sys.argv, ["prog"] + argv
    try:
        rc = T.main()
    finally:
        sys.argv = saved
    with open(out) as f:
        kept = json.load(f)
    check("skips and leaves the file untouched",
          rc == 0 and kept == {"variant": "A", "best_val_mae": 0.1})


def test_extra_edges(tmp, results):
    print("5. extra random edges: counts, determinism, mask recomputation")
    rng = np.random.RandomState(1)
    g = _random_graph(rng, 20, 21)
    e0 = g.edge_index.shape[1] // 2
    for frac in (0.05, 0.10):
        p = add_random_edges(g, frac, np.random.RandomState(7))
        e1 = p.edge_index.shape[1] // 2
        check(f"{frac:.0%}: edge count grows by round(frac*E)",
              e1 - e0 == int(round(frac * e0)),
              f"{e0} -> {e1} undirected edges")
        check(f"{frac:.0%}: edge_index stays symmetric",
              set(zip(p.edge_index[0].tolist(), p.edge_index[1].tolist()))
              == set(zip(p.edge_index[1].tolist(), p.edge_index[0].tolist())))
        check(f"{frac:.0%}: no self-loops added",
              not bool((p.edge_index[0] == p.edge_index[1]).any()))
        check(f"{frac:.0%}: edge_attr padded to match",
              p.edge_attr.shape[0] == p.edge_index.shape[1])

    a = add_random_edges(g, 0.1, np.random.RandomState(7)).edge_index
    b = add_random_edges(g, 0.1, np.random.RandomState(7)).edge_index
    check("same seed gives the same perturbation", bool(torch.equal(a, b)))

    # Hop masks must actually change (shorter distances after extra edges).
    from scripts.struct_sparse.extra_edges import _dist_matrix
    d0, d1 = _dist_matrix(g, 40), _dist_matrix(
        add_random_edges(g, 0.1, np.random.RandomState(7)), 40)
    check("hop masks are recomputed (distances shrink)",
          bool((d1 <= d0).all()) and bool((d1 < d0).any()),
          f"max distance {int(d0.max())} -> {int(d1.max())}")

    # End-to-end robustness evaluation from the A checkpoint.
    args = _args(tmp, "A")
    args.robust_from = results["A"]["checkpoint"]
    args.extra_edge_frac = [0.05, 0.10]
    out = T.robustness(args, T.config_from_args(args))
    keys = set(out["by_extra_edge_frac"])
    check("robustness reports 0%, 5% and 10%",
          keys == {"0.0", "0.05", "0.1"},
          ", ".join(f"{k}: {v:.4f}" for k, v in out["by_extra_edge_frac"].items()))
    check("the unperturbed robustness MAE matches the training run's test MAE",
          abs(out["by_extra_edge_frac"]["0.0"] - results["A"]["test_mae"]) < 1e-6)


def main() -> int:
    install_loader_filter()
    T.get_loaders = _loaders                      # inject the tiny dataset
    tmp = scratch_dir("struct_sparse_smoke_")
    print(f"CPU smoke test of the trainer (scratch dir {tmp})\n")
    try:
        results = test_variants(tmp)
        print()
        test_ib_in_loss(tmp)
        print()
        test_resume_equals_uninterrupted(tmp)
        print()
        test_resume_skip(tmp)
        print()
        test_extra_edges(tmp, results)
        print()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if _FAILURES:
        print(f"{len(_FAILURES)} FAILED: {', '.join(_FAILURES)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
