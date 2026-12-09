"""Exp 13 late-fusion evaluator: multi-root ensembles + validation-tuned Correct & Smooth.

Views are given as ROOT:VIEW pairs so Exp 13 models can be fused with Exp 11/12
checkpoints (all share the identical RandomState(seed) 60/20/20 split):

  python eval_exp13_ensemble.py --label best \
      --specs cora_exp13_ckpt:lamp_unimp cora_exp12_ckpt:appnp_orig cora_exp12_ckpt:lm_expl

Per seed it reports:
  prob-mean                 uniform average of view probabilities
  val-weighted              Dirichlet weight search on val (as eval_tape_ensemble.py)
  prob-mean + C&S           Correct & Smooth on the uniform average
  val-weighted + C&S        Correct & Smooth on the weighted average
C&S propagates TRAINING labels only and its hyper-parameters are chosen on val
accuracy (identity included in the grid). Training nodes are recovered as the
nodes that are neither val nor test (60/20/20 covers every node).

The extra line "val-weighted + C&S [+val lbl]" re-runs the val-selected C&S config
at test time with train+val labels propagated (standard transductive inference,
as in the C&S paper). It is reported separately and is NOT the headline number.
"""

from __future__ import annotations

import argparse
import os
import numpy as np
import torch
from torch_geometric.datasets import Planetoid

from correct_smooth import apply_cs, tune_cs


def _acc(probs, y, mask):
    return float((probs[mask].argmax(-1) == y[mask]).float().mean().item())


def _search_weights(probs_list, y, val_mask, n_samples: int, seed: int = 0):
    m = len(probs_list)
    cands = [np.full(m, 1.0 / m)] + list(np.random.RandomState(seed).dirichlet(np.ones(m), size=n_samples))
    best_acc, best_w = -1.0, cands[0]
    for w in cands:
        blend = sum(float(wi) * p for wi, p in zip(w, probs_list))
        a = _acc(blend, y, val_mask)
        if a > best_acc:
            best_acc, best_w = a, w
    return best_w


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--specs", nargs="+", required=True, help="ROOT:VIEW entries (ckpt dir ROOT/VIEW_s{seed}/best_preds.pt)")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--label", default=None)
    p.add_argument("--weight_samples", type=int, default=1000)
    args = p.parse_args()

    data = Planetoid(root="./data", name="Cora")[0]
    y_all = data.y.view(-1).long()
    edge_index = data.edge_index
    specs = [tuple(s.rsplit(":", 1)) for s in args.specs]
    names = [f"{os.path.basename(os.path.normpath(r))}:{v}" for r, v in specs]

    per_view = {nm: ([], []) for nm in names}
    rows = {k: ([], []) for k in ("prob-mean", "val-weighted", "prob-mean + C&S", "val-weighted + C&S",
                                   "val-weighted + C&S [+val lbl]")}
    weights_used, cs_cfgs = [], []

    for s in args.seeds:
        loaded = []
        for root, view in specs:
            path = os.path.join(root, f"{view}_s{s}", "best_preds.pt")
            if not os.path.exists(path):
                print(f"[skip seed {s}] missing {path}")
                loaded = None
                break
            loaded.append(torch.load(path, map_location="cpu", weights_only=False))
        if not loaded:
            continue
        val_y, test_y = loaded[0]["val_y"], loaded[0]["test_y"]
        for nm, d in zip(names, loaded):
            assert torch.equal(d["val_y"], val_y) and torch.equal(d["test_y"], test_y), f"split mismatch: {nm} seed {s}"
        m_va, m_te = val_y >= 0, test_y >= 0
        m_tr = ~(m_va | m_te)
        assert torch.equal(val_y[m_va], y_all[m_va]) and torch.equal(test_y[m_te], y_all[m_te]), "label order mismatch"

        probs_list = [d["val_probs"].float() for d in loaded]
        for nm, pr in zip(names, probs_list):
            per_view[nm][0].append(_acc(pr, y_all, m_va))
            per_view[nm][1].append(_acc(pr, y_all, m_te))

        mean_p = sum(probs_list) / len(probs_list)
        w = _search_weights(probs_list, y_all, m_va, args.weight_samples)
        weights_used.append(w)
        w_p = sum(float(wi) * pr for wi, pr in zip(w, probs_list))

        _, mean_cs = tune_cs(mean_p, y_all, m_tr, m_va, edge_index)
        cfg, w_cs = tune_cs(w_p, y_all, m_tr, m_va, edge_index)
        cs_cfgs.append(cfg)
        if cfg is not None:
            w_cs_tv = apply_cs(w_p, y_all, m_tr | m_va, edge_index, cfg["correct"], cfg["alpha1"], cfg["alpha2"], cfg["layers"])
        else:
            w_cs_tv = w_p

        for key, pr in (("prob-mean", mean_p), ("val-weighted", w_p), ("prob-mean + C&S", mean_cs),
                        ("val-weighted + C&S", w_cs)):
            rows[key][0].append(_acc(pr, y_all, m_va))
            rows[key][1].append(_acc(pr, y_all, m_te))
        rows["val-weighted + C&S [+val lbl]"][0].append(float("nan"))
        rows["val-weighted + C&S [+val lbl]"][1].append(_acc(w_cs_tv, y_all, m_te))

    n_done = len(rows["prob-mean"][0])
    if n_done == 0:
        print("No complete seeds found.")
        return
    print(f"\n=== Exp13 Ensemble: {args.label or ' + '.join(names)} ({n_done} seeds) ===")
    print(f"{'model / ensemble':<40} {'val Acc':>16} {'test Acc':>16}")
    for nm in names:
        va, te = map(np.array, per_view[nm])
        print(f"  {nm:<38} {va.mean():.4f}±{va.std():.4f}   {te.mean():.4f}±{te.std():.4f}")
    for key, (va, te) in rows.items():
        va, te = np.array(va), np.array(te)
        va_s = "      --       " if np.isnan(va).all() else f"{va.mean():.4f}±{va.std():.4f}"
        print(f"  ENS {key:<34} {va_s:>16}   {te.mean():.4f}±{te.std():.4f}")
    mw = np.mean(weights_used, axis=0)
    print("  mean val weights:", {nm: round(float(x), 3) for nm, x in zip(names, mw)})
    print("  C&S configs (per seed):", cs_cfgs)


if __name__ == "__main__":
    main()
