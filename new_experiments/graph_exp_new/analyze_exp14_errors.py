"""Exp 14 Phase A: where do the remaining ~10% Cora errors come from?

For a set of saved best_preds.pt views (ROOT:VIEW, as in eval_exp13_ensemble.py) it
reports per seed and averaged:
  * prob-mean ensemble test accuracy
  * ORACLE accuracy (a test node counts as solved if ANY model gets it right) --
    an upper bound for any re-weighting / stacking of these models
  * #test nodes that EVERY model gets wrong, and mean pairwise disagreement
  * accuracy bucketed by "train-neighbour agreement": the fraction of a test node's
    labelled (training) neighbours that share its true label. Nodes whose labelled
    neighbours mostly carry another class are where graph models cannot help.
  * whether the standalone LM views (names starting with lm_) solve the all-wrong nodes
  * most frequent (true -> predicted) confusions of the ensemble
"""

from __future__ import annotations

import argparse
import itertools
import os
from collections import Counter

import numpy as np
import torch
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import to_undirected

CLASSES = ["Theory", "Reinforcement", "Genetic_Alg", "Neural_Net", "Probabilistic", "Case_Based", "Rule_Learning"]  # PyG Planetoid order
BUCKETS = [("no labelled nbr", None), ("agree = 0", (0.0, 0.0)), ("0 < agree < .5", (1e-9, 0.5 - 1e-9)),
           (".5 <= agree < 1", (0.5, 1.0 - 1e-9)), ("agree = 1", (1.0, 1.0))]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--specs", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--label", default="")
    args = p.parse_args()

    data = Planetoid(root="./data", name="Cora")[0]
    y = data.y.view(-1).long()
    n = y.numel()
    ei = to_undirected(data.edge_index, num_nodes=n)
    nbrs = [[] for _ in range(n)]
    for u, v in ei.t().tolist():
        if u != v:
            nbrs[u].append(v)
    specs = [tuple(s.rsplit(":", 1)) for s in args.specs]
    names = [f"{os.path.basename(os.path.normpath(r))}:{v}" for r, v in specs]
    lm_idx = [i for i, (_, v) in enumerate(specs) if v.startswith("lm_")]

    agg = {k: [] for k in ("ens", "oracle", "all_wrong", "n_test", "disagree", "lm_solves")}
    b_cnt = Counter(); b_ens = Counter(); b_orc = Counter(); b_allw = Counter()
    conf = Counter()
    for s in args.seeds:
        try:
            loaded = [torch.load(os.path.join(r, f"{v}_s{s}", "best_preds.pt"), map_location="cpu", weights_only=False)
                      for r, v in specs]
        except FileNotFoundError as e:
            print(f"[skip seed {s}] {e}")
            continue
        val_y, test_y = loaded[0]["val_y"], loaded[0]["test_y"]
        for nm, d in zip(names, loaded):
            assert torch.equal(d["test_y"], test_y) and torch.equal(d["val_y"], val_y), f"split mismatch {nm} s{s}"
        m_te = test_y >= 0
        m_tr = ~((val_y >= 0) | m_te)
        te = m_te.nonzero(as_tuple=False).view(-1)
        P = torch.stack([d["val_probs"].float() for d in loaded])          # (M, N, C)
        pred = P.argmax(-1)[:, te]                                         # (M, T)
        correct = pred == y[te].unsqueeze(0)                               # (M, T)
        ens_pred = P.mean(0).argmax(-1)[te]
        ens_ok = ens_pred == y[te]
        orc_ok = correct.any(0)
        all_wrong = ~orc_ok
        dis = [float((pred[i] != pred[j]).float().mean()) for i, j in itertools.combinations(range(len(loaded)), 2)]

        agg["ens"].append(float(ens_ok.float().mean()))
        agg["oracle"].append(float(orc_ok.float().mean()))
        agg["all_wrong"].append(int(all_wrong.sum()))
        agg["n_test"].append(int(te.numel()))
        agg["disagree"].append(float(np.mean(dis)) if dis else 0.0)
        if lm_idx and int(all_wrong.sum()) > 0:
            agg["lm_solves"].append(int(correct[lm_idx][:, all_wrong].any(0).sum()))

        for k, node in enumerate(te.tolist()):
            lab = [v for v in nbrs[node] if m_tr[v]]
            if not lab:
                b = BUCKETS[0][0]
            else:
                a = float(np.mean([int(y[v] == y[node]) for v in lab]))
                b = next(nm for nm, rng in BUCKETS[1:] if rng[0] <= a <= rng[1])
            b_cnt[b] += 1
            b_ens[b] += int(ens_ok[k])
            b_orc[b] += int(orc_ok[k])
            b_allw[b] += int(all_wrong[k])
            if not ens_ok[k]:
                conf[(int(y[node]), int(ens_pred[k]))] += 1

    if not agg["ens"]:
        print("No complete seeds.")
        return
    k = len(agg["ens"])
    print(f"\n=== Exp 14 error analysis: {args.label} ({len(names)} models, {k} seeds) ===")
    print(f"  prob-mean ensemble test acc : {np.mean(agg['ens']):.4f} ± {np.std(agg['ens']):.4f}  per seed {[round(a, 4) for a in agg['ens']]}")
    print(f"  ORACLE (any model right)    : {np.mean(agg['oracle']):.4f} ± {np.std(agg['oracle']):.4f}")
    print(f"  test nodes ALL models wrong : {np.mean(agg['all_wrong']):.1f} / {np.mean(agg['n_test']):.0f} per seed "
          f"({np.mean(agg['all_wrong']) / np.mean(agg['n_test']):.2%})")
    print(f"  mean pairwise disagreement  : {np.mean(agg['disagree']):.4f}")
    if agg["lm_solves"]:
        print(f"  of those, solved by an LM-only view: {np.mean(agg['lm_solves']):.1f} per seed")
    print(f"\n  {'train-nbr agreement':<20} {'share':>7} {'ens acc':>8} {'oracle':>8} {'all-wrong':>10}")
    tot = sum(b_cnt.values())
    for b, _ in BUCKETS:
        c = b_cnt[b]
        if c:
            print(f"  {b:<20} {c / tot:7.2%} {b_ens[b] / c:8.4f} {b_orc[b] / c:8.4f} {b_allw[b] / k:10.1f}")
    print("\n  top ensemble confusions (true -> pred, total over seeds):")
    for (t, pr), c in conf.most_common(8):
        print(f"    {CLASSES[t]:>14} -> {CLASSES[pr]:<14} {c}")


if __name__ == "__main__":
    main()
