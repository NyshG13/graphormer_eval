"""Shared Cora 60/20/20 split helpers (PyG node order).

- split_60_20_20(n, seed): the split used by Exp 8-13 (RandomState(seed).permutation
  over PyG node order). Identical to train_cora_tape._apply_split_60_20_20.
- load_split_file(path, n): split saved by make_tape_splits.py (e.g. TAPE's own
  seeds, re-indexed into PyG order). Returns boolean masks (train, val, test).
"""

from __future__ import annotations

import numpy as np
import torch


def _masks_from_idx(n: int, idx_tr, idx_va, idx_te):
    masks = []
    for idx in (idx_tr, idx_va, idx_te):
        m = torch.zeros(n, dtype=torch.bool)
        m[torch.as_tensor(idx, dtype=torch.long)] = True
        masks.append(m)
    assert not (masks[0] & masks[1]).any() and not (masks[0] & masks[2]).any() and not (masks[1] & masks[2]).any()
    return masks


def split_60_20_20(n: int, seed: int):
    rng = np.random.RandomState(seed)
    perm = torch.from_numpy(rng.permutation(n)).long()
    n_tr, n_va = int(0.6 * n), int(0.2 * n)
    return _masks_from_idx(n, perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:])


def load_split_file(path: str, n: int):
    d = torch.load(path, map_location="cpu", weights_only=False)
    if int(d["num_nodes"]) != n:
        raise RuntimeError(f"{path} is for {d['num_nodes']} nodes, expected {n}")
    return _masks_from_idx(n, d["idx_tr"], d["idx_va"], d["idx_te"])


def get_split(n: int, seed: int, split_file: str | None = None):
    """Boolean masks (train, val, test); split_file overrides the RandomState split."""
    if split_file:
        return load_split_file(split_file, n)
    return split_60_20_20(n, seed)
