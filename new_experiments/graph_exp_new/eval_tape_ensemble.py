"""Evaluate late-fusion probability & logit ensembles from saved best_preds.pt files.

Usage:
  python eval_tape_ensemble.py --ckpt_root cora_exp6_ckpt \
      --views bow diffused_bow teacher_pred --seeds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import os
import re
import numpy as np
import torch


def _acc(scores: torch.Tensor, y: torch.Tensor) -> float:
    mask = y >= 0
    return float((scores[mask].argmax(dim=-1) == y[mask]).float().mean().item())


def _search_val_weights(probs_list, y_val):
    """Simple coarse grid search over probability weights on validation nodes."""
    m = len(probs_list)
    mask = y_val >= 0
    best_acc = -1.0
    best_w = [1.0 / m] * m
    if m == 2:
        grid = [(a, 1.0 - a) for a in np.linspace(0.0, 1.0, 21)]
    elif m == 3:
        grid = []
        for a in np.linspace(0.0, 1.0, 11):
            for b in np.linspace(0.0, 1.0 - a, int(round((1.0 - a) * 10)) + 1):
                c = max(0.0, 1.0 - a - b)
                grid.append((a, b, c))
    else:
        rng = np.random.RandomState(0)
        grid = [tuple(w) for w in rng.dirichlet(np.ones(m), size=500)]
        grid.append(tuple([1.0 / m] * m))
    for w in grid:
        blend = sum(wi * p for wi, p in zip(w, probs_list))
        acc = float((blend[mask].argmax(dim=-1) == y_val[mask]).float().mean().item())
        if acc > best_acc:
            best_acc = acc
            best_w = list(w)
    return best_w


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt_root", required=True)
    p.add_argument("--views", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--label", default=None)
    args = p.parse_args()

    per_view_val = {v: [] for v in args.views}
    per_view_test = {v: [] for v in args.views}
    prob_val, prob_test = [], []
    logit_val, logit_test = [], []
    wprob_val, wprob_test = [], []
    weights_used = []

    for s in args.seeds:
        loaded = []
        for v in args.views:
            path = os.path.join(args.ckpt_root, f"{v}_s{s}", "best_preds.pt")
            if not os.path.exists(path):
                print(f"[skip seed {s}] missing {path}")
                loaded = None
                break
            loaded.append(torch.load(path, map_location="cpu"))
        if not loaded:
            continue

        y_va = loaded[0]["val_y"]
        y_te = loaded[0]["test_y"]
        for v, d in zip(args.views, loaded):
            assert torch.equal(d["val_y"], y_va), f"val_y mismatch for {v} seed {s}"
            assert torch.equal(d["test_y"], y_te), f"test_y mismatch for {v} seed {s}"
            per_view_val[v].append(_acc(d["val_probs"], y_va))
            per_view_test[v].append(_acc(d["test_probs"], y_te))

        vp_mean = sum(d["val_probs"] for d in loaded) / len(loaded)
        tp_mean = sum(d["test_probs"] for d in loaded) / len(loaded)
        prob_val.append(_acc(vp_mean, y_va))
        prob_test.append(_acc(tp_mean, y_te))

        vl_mean = sum(d["val_logits"] for d in loaded) / len(loaded)
        tl_mean = sum(d["test_logits"] for d in loaded) / len(loaded)
        logit_val.append(_acc(vl_mean, y_va))
        logit_test.append(_acc(tl_mean, y_te))

        w = _search_val_weights([d["val_probs"] for d in loaded], y_va)
        weights_used.append(w)
        v_blend = sum(wi * d["val_probs"] for wi, d in zip(w, loaded))
        t_blend = sum(wi * d["test_probs"] for wi, d in zip(w, loaded))
        wprob_val.append(_acc(v_blend, y_va))
        wprob_test.append(_acc(t_blend, y_te))

    if not prob_val:
        print("No complete seeds found.")
        return

    title = args.label or " + ".join(args.views)
    print(f"\n=== Ensemble: {title} ({len(prob_val)} seeds) ===")
    print(f"{'model / ensemble':<30} {'val Acc':>16} {'test Acc':>16}")
    for v in args.views:
        va, te = np.array(per_view_val[v]), np.array(per_view_test[v])
        print(f"  {v:<28} {va.mean():.4f}±{va.std():.4f}   {te.mean():.4f}±{te.std():.4f}")
    for name, va_l, te_l in [
        ("ENS prob-mean", prob_val, prob_test),
        ("ENS logit-mean", logit_val, logit_test),
        ("ENS val-weighted-prob", wprob_val, wprob_test),
    ]:
        va, te = np.array(va_l), np.array(te_l)
        print(f"  {name:<28} {va.mean():.4f}±{va.std():.4f}   {te.mean():.4f}±{te.std():.4f}")
    mean_w = np.mean(weights_used, axis=0)
    print("  mean val weights:", {v: round(float(w), 3) for v, w in zip(args.views, mean_w)})


if __name__ == "__main__":
    main()
