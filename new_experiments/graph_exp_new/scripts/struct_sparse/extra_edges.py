"""Test-time perturbation: add random edges and recompute the hop masks.

Used by the optional robustness check — the trained checkpoints are evaluated
unchanged on test graphs that carry 5% / 10% extra random edges.  Hop masks are
recomputed from the perturbed adjacency (that is the point: an extra edge moves
far-apart nodes into nearer hop shells, so it changes which head sees whom).

The edge sampling is seeded per graph, so every variant and seed is evaluated
on exactly the same perturbed graphs.
"""

from __future__ import annotations

from functools import partial

import numpy as np
import torch
from scipy.sparse.csgraph import floyd_warshall
from torch.utils.data import DataLoader as TorchDataLoader, Dataset

from data import collate_with_dist_masks


def add_random_edges(data, frac: float, rng: np.random.RandomState):
    """Return a copy of ``data`` with ``frac`` extra undirected random edges.

    The count is ``round(frac * E_undirected)``; pairs are drawn uniformly from
    node pairs that are not already edges and not self-loops.  ``edge_attr``
    rows for the new edges are zeros (#103 uses no edge features, so this only
    keeps the tensor shapes consistent).
    """
    out = data.clone()
    n = int(data.num_nodes)
    ei = data.edge_index.numpy()
    existing = set(zip(ei[0].tolist(), ei[1].tolist()))
    n_und = len(existing) // 2
    n_new = int(round(frac * n_und))
    if n_new <= 0 or n < 3:
        return out

    new_pairs = []
    attempts = 0
    max_attempts = 200 * max(n_new, 1)
    while len(new_pairs) < n_new and attempts < max_attempts:
        attempts += 1
        i, j = int(rng.randint(n)), int(rng.randint(n))
        if i == j or (i, j) in existing:
            continue
        existing.add((i, j))
        existing.add((j, i))
        new_pairs.append((i, j))

    if not new_pairs:
        return out
    src = [p[0] for p in new_pairs] + [p[1] for p in new_pairs]
    dst = [p[1] for p in new_pairs] + [p[0] for p in new_pairs]
    add = torch.tensor([src, dst], dtype=data.edge_index.dtype)
    out.edge_index = torch.cat([data.edge_index, add], dim=1)
    if getattr(data, "edge_attr", None) is not None:
        ea = data.edge_attr
        pad = torch.zeros((add.shape[1],) + tuple(ea.shape[1:]), dtype=ea.dtype)
        out.edge_attr = torch.cat([ea, pad], dim=0)
    return out


def _dist_matrix(data, max_hops: int) -> np.ndarray:
    """Shortest-path matrix as int16, matching ``data.py``'s cache convention."""
    n = int(data.num_nodes)
    adj = np.zeros((n, n), dtype=np.float32)
    ei = data.edge_index.numpy()
    adj[ei[0], ei[1]] = 1.0
    dist = floyd_warshall(adj, directed=False, unweighted=True)
    dist = np.where(np.isfinite(dist) & (dist < max_hops), dist, -1)
    return dist.astype(np.int16)


class ExtraEdgeDataset(Dataset):
    """``(perturbed graph, recomputed distance matrix)`` pairs, computed lazily.

    Matches ``data.DistMaskDataset``'s item format so the standard
    ``collate_with_dist_masks`` applies unchanged.
    """

    def __init__(self, pyg_dataset, frac: float, seed: int, max_hops: int):
        self.pyg_dataset = pyg_dataset
        self.frac = float(frac)
        self.seed = int(seed)
        self.max_hops = int(max_hops)

    def __len__(self):
        return len(self.pyg_dataset)

    def __getitem__(self, idx):
        data = self.pyg_dataset[idx]
        # Per-graph seed: the same perturbation for every variant and seed.
        rng = np.random.RandomState((self.seed * 1_000_003 + idx) % (2 ** 31 - 1))
        pert = add_random_edges(data, self.frac, rng)
        return pert, _dist_matrix(pert, self.max_hops)


def extra_edge_test_loader(test_ds, frac: float, seed: int, max_hops: int,
                           batch_size: int, num_workers: int = 4):
    """DataLoader over the test split with ``frac`` extra random edges."""
    ds = ExtraEdgeDataset(test_ds, frac=frac, seed=seed, max_hops=max_hops)
    collate_fn = partial(collate_with_dist_masks, max_hops=max_hops)
    return TorchDataLoader(ds, batch_size=batch_size, shuffle=False,
                           num_workers=num_workers, collate_fn=collate_fn)
