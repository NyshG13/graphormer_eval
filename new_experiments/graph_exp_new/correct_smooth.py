"""Validation-tuned Correct & Smooth (Huang et al., 2021) post-processing for Cora Exp 13.

Wraps torch_geometric.nn.models.CorrectAndSmooth with a small grid search whose
hyper-parameters are selected ONLY on validation accuracy, while the propagated
ground-truth labels are ONLY the training labels (`known_mask`). The identity
(no post-processing) is always part of the grid, so C&S can never be selected
if it hurts validation accuracy.
"""

from __future__ import annotations

import itertools
import torch
import torch.nn.functional as F
from torch_geometric.nn.models import CorrectAndSmooth


def _acc(probs: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> float:
    if int(mask.sum()) == 0:
        return 0.0
    return float((probs[mask].argmax(-1) == y[mask]).float().mean().item())


def _nll(probs: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> float:
    p = probs[mask].clamp_min(1e-9)
    p = p / p.sum(-1, keepdim=True)
    return float(F.nll_loss(p.log(), y[mask]).item())


def apply_cs(
    probs: torch.Tensor,
    y: torch.Tensor,
    known_mask: torch.Tensor,
    edge_index: torch.Tensor,
    correct: str,
    alpha1: float,
    alpha2: float,
    layers: int = 50,
) -> torch.Tensor:
    """correct in {'none', 'auto', 'fixed'}; smoothing is always applied."""
    cs = CorrectAndSmooth(
        num_correction_layers=layers,
        correction_alpha=alpha1,
        num_smoothing_layers=layers,
        smoothing_alpha=alpha2,
        autoscale=(correct == "auto"),
        scale=1.0,
    )
    y_known = y[known_mask]
    out = probs.float().clone()
    if correct != "none":
        out = cs.correct(out, y_known, known_mask, edge_index)
    out = cs.smooth(out, y_known, known_mask, edge_index)
    return out


def tune_cs(
    probs: torch.Tensor,
    y: torch.Tensor,
    train_mask: torch.Tensor,
    val_mask: torch.Tensor,
    edge_index: torch.Tensor,
    alpha1_grid=(0.5, 0.8, 0.95),
    alpha2_grid=(0.5, 0.7, 0.8, 0.9),
    layers: int = 50,
):
    """Grid-search C&S on val accuracy (tie-break: val NLL). Returns (best_cfg, best_probs).

    best_cfg is None when the identity (no C&S) wins on validation.
    """
    probs = probs.float()
    best_cfg = None
    best_out = probs
    best_key = (_acc(probs, y, val_mask), -_nll(probs, y, val_mask))
    cfgs = [("none", 0.0, a2) for a2 in alpha2_grid]
    cfgs += [(c, a1, a2) for c, a1, a2 in itertools.product(("auto", "fixed"), alpha1_grid, alpha2_grid)]
    for correct, a1, a2 in cfgs:
        out = apply_cs(probs, y, train_mask, edge_index, correct, a1, a2, layers)
        key = (_acc(out, y, val_mask), -_nll(out, y, val_mask))
        if key > best_key:
            best_key = key
            best_cfg = {"correct": correct, "alpha1": a1, "alpha2": a2, "layers": layers}
            best_out = out
    return best_cfg, best_out
