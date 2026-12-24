"""PATTERN improve: the runs R1-R5, built one change at a time on EXP 1.

BASE = EXP 1 of pattern_pemb (results/pattern_pemb/config.json): corrected path
embeddings, no MERW, K=8 contiguous heads. Training: up to 100 epochs (cosine over
100), early stopping not before epoch 60, otherwise as EXP 1 (patience 30, AdamW,
lr, warmup, clipping, batch 32).

    R1 = EXP 1 + (a) class-weighted CE (--use_pos_weight) + selection on val
                     weighted accuracy (--select_metric weighted_acc)
    R2 = R1 + (b) hop layout file: 4 heads {1}, 3 heads {2}, 1 global head, K=3
    R3 = R2 + (c) --rwse_steps 16
    R4 = R3 + (d) --rrwp_steps 8
    R5 = R4 + (e) --degree_scaler

Checks written into the config (CPU, real data): parameters of every run (budget
500k), the class weights, and that the K=3 layout gives PATTERN's distance-3 pairs
to the global head only. Building R5's data first writes every cache (distances,
paths, RWSE, RRWP) before the GPU workers start.

    python scripts/pattern_improve/config.py --base results/pattern_pemb/config.json \
        --out C.json [--num_workers 0]
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from scripts.pattern_gate import common as C  # noqa: E402  (sys.path, TMPDIR)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import metrics as MET  # noqa: E402
import train_hop_masked_light as TL  # noqa: E402
from scripts.pattern_gate_merw import exp3 as X  # noqa: E402
from scripts.pattern_pemb import config as CF  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
HOP_FILE = "hops_pattern_k3_8heads.json"         # in this folder
RUNS = ("R1", "R2", "R3", "R4", "R5")
PARAM_BUDGET = 500_000
TRAINING = {"max_epochs": 100, "cosine_epochs": 100}
TRAIN_DEFAULTS = {"select_metric": "acc", "min_epochs": 0}   # = pattern_pemb's driver
# run -> (letter, what it adds, model/data options, training options)
CHANGES = {
    "R1": ("a", "class-weighted cross-entropy (--use_pos_weight) and the best epoch by "
                "val weighted accuracy (--select_metric weighted_acc)",
           {"use_pos_weight": True}, {"select_metric": "weighted_acc"}),
    "R2": ("b", "hop layout file: 4 heads {1}, 3 heads {2}, 1 global head, K=3 (path "
                "embeddings still cover 2-edge paths, L = K-1 = 2)",
           {"hop_mode": "file", "hop_file": HOP_FILE, "max_hops": 3}, {}),
    "R3": ("c", "RWSE: 16 random-walk return probabilities per node, Linear(16 -> 64) "
                "added to the node input", {"rwse_steps": 16}, {}),
    "R4": ("d", "RRWP: pair features [I, M, ..., M^7], a Linear(8 -> 8 heads) bias on "
                "the attention logits in every layer, before the hop mask",
           {"rrwp_steps": 8}, {}),
    "R5": ("e", "degree scaler after each attention block (identity at init)",
           {"degree_scaler": True}, {}),
}
NEW_OPTIONS = ("rwse_steps", "rrwp_steps", "degree_scaler")


class ConfigError(RuntimeError):
    pass


def hop_file_path(name):
    """A hop file named in a config is looked up in this folder (runs start elsewhere)."""
    if name and not os.path.isabs(name):
        return os.path.join(HERE, name)
    return name


def resolved(a: dict) -> dict:
    """A run's arguments as they are built: the hop file's full path, and
    PI_DIST_WORKERS (the tests: 1) for the cache workers if it is set."""
    out = dict(a, hop_file=hop_file_path(a.get("hop_file")))
    if os.environ.get("PI_DIST_WORKERS"):
        out["dist_mask_workers"] = int(os.environ["PI_DIST_WORKERS"])
    return out


def build_runs(base: dict) -> dict:
    """{'R1': {'args', 'train', 'letter', 'change'}, ...}; each run adds one change."""
    a = dict(CF.defaults(), **{k: v for k, v in base.items() if k not in X.RUNTIME})
    unknown = sorted(set(base) - set(CF.defaults()) - X.RUNTIME)
    if unknown:
        raise ConfigError(f"the base has options this code lacks: {unknown}")
    if not a["use_path_embeddings"] or a["use_merw"]:
        raise ConfigError("the base must be EXP 1: path embeddings on, MERW off")
    a.update(TRAINING)
    t = dict(TRAIN_DEFAULTS, min_epochs=60)
    out = {}
    for r in RUNS:
        letter, text, model_opts, train_opts = CHANGES[r]
        a = dict(a, **model_opts)
        t = dict(t, **train_opts)
        out[r] = {"args": dict(a), "train": dict(t), "letter": letter, "change": text}
    return out


def option_rows(base: dict, runs: dict) -> list:
    """Every option that differs from EXP 1 in some run, with its value per run."""
    b = dict(CF.defaults(), **base)
    keys = sorted({k for r in runs.values() for k in r["args"] if r["args"][k] != b.get(k)})
    rows = [{"option": k, "EXP1": b.get(k), **{r: runs[r]["args"][k] for r in runs}}
            for k in keys]
    for k in TRAIN_DEFAULTS:
        rows.append({"option": k, "EXP1": TRAIN_DEFAULTS[k],
                     **{r: runs[r]["train"][k] for r in runs}})
    return rows


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def class_weights(task, train_loader) -> dict:
    """The weights --use_pos_weight gives, and what they are."""
    w = task.loss_fn.weight
    if w is None:
        raise ConfigError("--use_pos_weight gave no class weights")
    labels = TL._gather_node_labels(train_loader, 2)
    counts = np.bincount(labels, minlength=2).astype(int)
    inv = counts.sum() / (2.0 * counts)
    return {"weights": [float(x) for x in w.cpu()], "train_counts": counts.tolist(),
            "train_pattern_share": float(counts[1] / counts.sum()),
            "inverse_frequency_mean_1": [float(x) for x in inv / inv.mean()],
            "reduction": "mean over nodes, weighted: sum_i w[y_i] CE_i / sum_i w[y_i]",
            "same_as_compute_class_weights": bool(np.allclose(
                w.cpu().numpy(), MET.compute_class_weights(labels, 2), atol=1e-6))}


def hop_check(model, loaders, K: int) -> dict:
    """Graphs with pairs at distance >= K: only global heads may see those pairs
    (with K=3 in PATTERN: 2 train graphs and 1 val graph, distance 3)."""
    hs = model.head_hop_sets
    glob = [h for h, s in enumerate(hs) if s is None]
    out = {"hop_sets": [None if s is None else list(s) for s in hs], "global_heads": glob,
           "graphs": {}, "pairs": 0, "only_global_heads_see_them": True,
           "near_pairs_follow_the_layout": True, "path_levels": None}
    for split, loader in zip(("train", "val", "test"), loaders):
        ds = loader.dataset
        far = [i for i in range(len(ds)) if int(np.asarray(ds.dist_store[i]).max()) >= K
               or (np.asarray(ds.dist_store[i]) < 0).any()]
        out["graphs"][split] = far
        for i in far:
            batch = loader.collate_fn([ds[i]])
            g, dist_masks, nm, path, _, _ = TL._move_batch_to_device(batch, "cpu", K)
            mask = model._build_per_head_mask(dist_masks, hs)[0]          # (H, N, N)
            d = torch.as_tensor(np.asarray(ds.dist_store[i]).astype(np.int64))
            n = d.shape[0]
            far_pairs = (d >= K) | (d < 0)
            out["pairs"] += int(far_pairs.sum())
            for h, s in enumerate(hs):
                seen = mask[h, :n, :n]
                if s is None:
                    ok = bool(seen[far_pairs].all())
                else:
                    ok = not bool(seen[far_pairs].any())
                    allowed = torch.zeros_like(far_pairs)
                    for k in s:
                        allowed |= d == k
                    if not torch.equal(seen, allowed):
                        out["near_pairs_follow_the_layout"] = False
                out["only_global_heads_see_them"] &= ok
            if path is not None and out["path_levels"] is None:
                out["path_levels"] = int(path["levels"]["ptr"].numel() - 1)
    return out


def checks(runs: dict, num_workers: int) -> dict:
    """Build every run on CPU: R1 first (the largest K, so the distance cache is
    written for K=8 and K=3 reuses it), then R5 (writes the RWSE / RRWP caches), then
    the rest. Parameters, class weights (R1), hop layout (R2)."""
    out = {"params": {}, "param_budget": PARAM_BUDGET}
    order = sorted(RUNS, key=lambda r: (-runs[r]["args"]["max_hops"], r != "R5", r))
    for r in order:
        a, (tr, va, te), task, model = CF.build_current(resolved(runs[r]["args"]), 0,
                                                        "cpu", num_workers)
        out["params"][r] = n_params(model)
        if r == "R1":
            out["class_weight"] = class_weights(task, tr)
        if r == "R2":
            out["hops"] = hop_check(model, (tr, va, te), a.max_hops)
        del model
    over = {r: n for r, n in out["params"].items() if n > PARAM_BUDGET}
    if over:
        raise ConfigError(f"over the {PARAM_BUDGET:,} parameter budget: {over}")
    h = out["hops"]
    if not (h["only_global_heads_see_them"] and h["near_pairs_follow_the_layout"]):
        raise ConfigError(f"the K=3 hop layout does not do what it should: {h}")
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", required=True, help="pattern_pemb config.json (its EXP1).")
    p.add_argument("--out", required=True)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--no_check", action="store_true", help="For the tests.")
    a = p.parse_args()
    if os.path.exists(a.out):
        print(f"[skip] {a.out} exists", flush=True)
        return 0
    base = C.read_json(a.base)["EXP1"]
    try:
        runs = build_runs(base)
        cfg = {"base": os.path.relpath(os.path.abspath(a.base), C.EXP_DIR)
               .replace(os.sep, "/"), "runs": runs, "options": option_rows(base, runs)}
        if not a.no_check:
            print("[config] building R5..R1 on CPU: caches, parameters, class weights, "
                  "hop layout", flush=True)
            cfg["checks"] = checks(runs, a.num_workers)
            ch = cfg["checks"]
            print(f"[config] params {ch['params']} | class weights "
                  f"{[round(x, 4) for x in ch['class_weight']['weights']]} | K=3: graphs "
                  f"with farther pairs {ch['hops']['graphs']}, only the global head "
                  f"sees them: {ch['hops']['only_global_heads_see_them']}", flush=True)
    except ConfigError as e:
        print(f"CONFIG ERROR: {e}", flush=True)
        return 3
    for r in cfg["options"]:
        print(f"  {r['option']:18s} EXP1 {r['EXP1']!r:12} "
              + " ".join(f"{k} {r[k]!r}" for k in RUNS), flush=True)
    C.write_json(a.out, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
