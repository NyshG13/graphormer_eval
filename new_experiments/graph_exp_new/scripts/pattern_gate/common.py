"""Shared pieces of the PATTERN gate experiment: config, data, model, loss, metric.

Import this first from every entry point: it makes the repo importable from any
working directory and points TMPDIR at $REPO/external/tmp (never /tmp).
"""

from __future__ import annotations

import json
import os
import sys
from functools import partial

EXP_DIR = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

from scripts.struct_sparse import scratch as _scratch  # noqa: E402,F401  (TMPDIR)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader as TorchDataLoader, Subset  # noqa: E402

from data import collate_with_dist_masks  # noqa: E402
from model_hop_masked_transformer import HopMaskedTransformerModel  # noqa: E402

DATASET = "PATTERN"
NUM_CLASSES = 2

# No PATTERN run was ever recorded in this repo, so these are the defaults of
# train_hop_masked_transformer.py, with max_epochs 200 capped to 100.
# (That script also creates a ReduceLROnPlateau, but its LambdaLR rewrites the lr
# from the base value at every step, so the plateau scheduler has no effect there
# and is left out here.)
BASE_CONFIG = {
    "hidden_dim": 128, "num_heads": 8, "ffn_ratio": 4, "num_layers": 4,
    "dropout": 0.2, "hop_mode": "contiguous", "hop_window": 1,
    "num_global_heads": 0, "max_hops": 40, "hop_offset_aug_prob": 0.2,
    "lr": 1e-3, "lr_min": 1e-6, "weight_decay": 3e-4, "warmup_ratio": 0.05,
    "grad_clip": 1.0, "batch_size": 64, "max_epochs": 100, "patience": 40,
}


# --------------------------------------------------------------------- loss/metric
def sbm_weighted_ce(logits: torch.Tensor, y: torch.Tensor,
                    num_classes: int = NUM_CLASSES) -> torch.Tensor:
    """benchmarking-gnns PATTERN loss: CE with per-batch class weight
    (V - n_c) / V for the classes present in the batch."""
    V = y.numel()
    counts = torch.bincount(y, minlength=num_classes).float()
    w = (V - counts) / V * (counts > 0).float()
    return F.cross_entropy(logits, y, weight=w)


def weighted_accuracy(pred: np.ndarray, y: np.ndarray,
                      num_classes: int = NUM_CLASSES) -> float:
    """Mean per-class recall over the whole split (0.5 = chance for 2 classes)."""
    rec = [float((pred[y == c] == c).mean())
           for c in range(num_classes) if (y == c).any()]
    return float(np.mean(rec)) if rec else 0.0


# --------------------------------------------------------------------- data
def _synthetic_splits(sizes=(48, 16, 16), seed=0):
    """Tiny SBM graphs shaped like PATTERN, for CPU tests only."""
    from torch_geometric.data import Data

    from data import DistMaskDataset, _compute_dist_matrix_single

    rng = np.random.RandomState(seed)
    out = []
    for n_graphs in sizes:
        graphs, dists = [], []
        for _ in range(n_graphs):
            n = int(rng.randint(14, 24))
            y = (rng.rand(n) < 0.3).astype(np.int64)
            y[:2] = (0, 1)                              # both classes present
            same = y[:, None] == y[None]
            adj = np.triu(rng.rand(n, n) < np.where(same, 0.6, 0.2), 1)
            adj[np.arange(n - 1), np.arange(1, n)] = True          # connected
            ei = np.stack(np.nonzero(adj | adj.T)).astype(np.int64)
            graphs.append(Data(
                x=torch.eye(3)[torch.from_numpy(rng.randint(0, 3, n)).long()],
                y=torch.from_numpy(y), edge_index=torch.from_numpy(ei)))
            dists.append(_compute_dist_matrix_single((n, ei)))
        out.append(DistMaskDataset(graphs, dists))
    return out


def get_data(max_hops, batch_size, num_workers=4, train_fraction=1.0,
             eval_fraction=1.0, dist_mask_workers=8):
    """(train, val, test) loaders yielding (pyg_batch, int16 distances, node mask).

    The int16 distance matrix is expanded to hop masks on the GPU
    (:func:`hop_masks`), which gives the model the same input as the float32
    masks while moving 80x less data per batch, so that two jobs running side by
    side do not compete for CPU.
    """
    if os.environ.get("PATTERN_GATE_SYNTHETIC"):
        splits = _synthetic_splits()
        num_workers = 0
    else:
        from data import get_loaders
        loaders = get_loaders(
            batch_size=batch_size, num_workers=0, use_dist_masks=True,
            max_hops=max_hops, dist_mask_workers=dist_mask_workers,
            dataset_name=DATASET)
        splits = [ld.dataset for ld in loaders[:3]]

    collate = partial(collate_with_dist_masks, max_hops=max_hops,
                      dist_as_index=True)
    loaders = []
    for i, ds in enumerate(splits):
        frac = train_fraction if i == 0 else eval_fraction
        if frac < 1.0:
            k = max(1, int(round(len(ds) * frac)))
            ds = Subset(ds, np.random.RandomState(0).permutation(len(ds))[:k].tolist())
        loaders.append(TorchDataLoader(
            ds, batch_size=batch_size, shuffle=(i == 0),
            num_workers=num_workers, collate_fn=collate, pin_memory=
            torch.cuda.is_available()))
    return loaders


def hop_masks(dist: torch.Tensor, max_hops: int) -> torch.Tensor:
    """(B, N, N) distances -> (B, K, N, N) one-hot float masks (-1 -> all zero)."""
    k = torch.arange(max_hops, device=dist.device, dtype=dist.dtype)
    return (dist.unsqueeze(1) == k.view(1, -1, 1, 1)).float()


def to_device(batch, device, max_hops):
    b, dist, node_mask = batch[:3]
    b = b.to(device)
    return (b, hop_masks(dist.to(device, non_blocking=True), max_hops),
            node_mask.to(device, non_blocking=True))


# --------------------------------------------------------------------- model
def build_model(config: dict, sparse_cfg=None) -> HopMaskedTransformerModel:
    return HopMaskedTransformerModel(
        hidden_dim=config["hidden_dim"], num_heads=config["num_heads"],
        ffn_ratio=config["ffn_ratio"], num_layers=config["num_layers"],
        dropout=config["dropout"], max_hops=config["max_hops"],
        hop_mode=config["hop_mode"], hop_window=config["hop_window"],
        num_global_heads=config["num_global_heads"], output_dim=NUM_CLASSES,
        task_level="node", dataset_name=DATASET, node_feat_dim=3,
        hop_offset_aug_prob=config["hop_offset_aug_prob"],
        sparse_attn_cfg=sparse_cfg)


# --------------------------------------------------------------------- misc
def write_json(path: str, obj) -> None:
    """Atomic: a half-written file never counts as a finished job."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def physical_gpu() -> str:
    """The physical GPU this process was given (inside it is always cuda:0)."""
    return (os.environ.get("PATTERN_GATE_GPU")
            or os.environ.get("CUDA_VISIBLE_DEVICES") or "cpu")
