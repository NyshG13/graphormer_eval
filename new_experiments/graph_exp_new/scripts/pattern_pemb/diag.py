"""Diagnostics that do not depend on the model's own 0.5 cutoff.

- AUROC: how well the pattern probability ranks pattern nodes above the others
  (1 = perfectly, 0.5 = chance). It does not depend on any cutoff.
- Cutoff-tuned weighted accuracy (DIAGNOSTIC): the cutoff on the pattern
  probability that gives the highest weighted accuracy on VAL, applied
  unchanged to test. The model's own predictions (argmax = cutoff 0.5) stay the
  reported metric; this only shows how much of a weighted-accuracy difference is
  where the cutoff falls rather than how well the model separates the classes.

Both read the prediction files the runs save:
``{prefix}_{val,test}.npz`` with ``prob_pattern`` (float16) and ``label``.
"""

from __future__ import annotations

import os

import numpy as np


def auroc(prob, y) -> float:
    """Area under the ROC curve (Mann-Whitney U, ties counted as half)."""
    prob = np.asarray(prob, dtype=np.float64).reshape(-1)
    y = np.asarray(y).reshape(-1).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    _, inv, cnt = np.unique(prob, return_inverse=True, return_counts=True)
    # average rank (1-based) of every distinct value, then per node
    upper = np.cumsum(cnt)
    avg = upper - (cnt - 1) / 2.0
    ranks = avg[inv]
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def weighted_at(prob, y, cutoff: float) -> dict:
    """Weighted accuracy, recalls and predicted-pattern share at ``prob >= cutoff``."""
    prob = np.asarray(prob, dtype=np.float64).reshape(-1)
    y = np.asarray(y).reshape(-1).astype(bool)
    pred = prob >= cutoff
    rp, rn = float(pred[y].mean()), float((~pred[~y]).mean())
    return {"weighted_acc": 0.5 * (rp + rn), "acc": float((pred == y).mean()),
            "acc_pattern": rp, "acc_non_pattern": rn,
            "pred_pattern_share": float(pred.mean())}


def best_cutoff(prob, y) -> float:
    """The cutoff with the highest weighted accuracy on (prob, y), exactly.

    Every distinct probability is tried as "pattern iff prob >= value"; the cutoff
    returned is the midpoint between the best value and the next lower one, so a
    tiny rounding difference on another split does not flip whole groups of ties.
    Ties between cutoffs go to the one nearest 0.5."""
    prob = np.asarray(prob, dtype=np.float64).reshape(-1)
    y = np.asarray(y).reshape(-1).astype(bool)
    vals, inv = np.unique(prob, return_inverse=True)          # ascending
    pos = np.bincount(inv, weights=y, minlength=vals.size)
    neg = np.bincount(inv, weights=~y, minlength=vals.size)
    P, N = pos.sum(), neg.sum()
    # cutoff = vals[k]: pattern = values k.. ; TP = pos[k:], TN = neg[:k]
    tp = np.cumsum(pos[::-1])[::-1]
    tn = np.concatenate([[0.0], np.cumsum(neg)[:-1]])
    w = 0.5 * (tp / max(P, 1) + tn / max(N, 1))
    lower = np.concatenate([[vals[0] - 1e-3], vals[:-1]])
    cut = (vals + lower) / 2.0
    best = np.flatnonzero(w >= w.max() - 1e-12)
    k = best[np.argmin(np.abs(cut[best] - 0.5))]
    return float(cut[k])


def load_pred(prefix: str, split: str):
    path = f"{prefix}_{split}.npz"
    if not os.path.exists(path):
        return None
    d = np.load(path)
    return d["prob_pattern"].astype(np.float64), d["label"].astype(np.int64)


def diagnostics(prefix: str) -> dict:
    """AUROC (val, test) and the val-chosen cutoff's weighted accuracy (val, test).
    Empty dict if the prediction files are missing."""
    va, te = load_pred(prefix, "val"), load_pred(prefix, "test")
    if va is None or te is None:
        return {}
    cut = best_cutoff(*va)
    tv, tt = weighted_at(*va, cut), weighted_at(*te, cut)
    return {"auroc_val": auroc(*va), "auroc_test": auroc(*te), "cutoff": cut,
            "tuned_val_weighted_acc": tv["weighted_acc"],
            "tuned_test_weighted_acc": tt["weighted_acc"],
            "tuned_test_pred_pattern_share": tt["pred_pattern_share"],
            "tuned_test_acc_pattern": tt["acc_pattern"],
            "tuned_test_acc_non_pattern": tt["acc_non_pattern"]}


def abs_gates(gates):
    """|gate| per layer: a gate's sign carries no meaning (the weights it scales can
    flip sign with it), so means over seeds are taken of absolute values."""
    return None if gates is None else [abs(float(g)) for g in gates]
