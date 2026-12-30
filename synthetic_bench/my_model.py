"""Official configuration of the hop-masked model for the synthetic benchmark.

The model is built by train_hop_v2.build_data_task_model itself; only the
dataset loader is replaced, so flags follow the same route as in real training.
"""
from __future__ import annotations

import os
import sys
from functools import partial

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from torch.utils.data import DataLoader

import data as data_mod
import train_hop_v2 as T

NAME = "Synthetic-Bench"
from synthetic_bench.tasks import LARGEST_K  # 20, T3 at k=20
MAX_HOPS = LARGEST_K + 1          # hop masks cover distances 0 .. max_hops-1

# single mode: one head per distance 1..max_hops-1, plus 1 global head.
OFFICIAL_FLAGS = [
    "--max_hops", str(MAX_HOPS), "--hop_mode", "single",
    "--num_heads", str(MAX_HOPS), "--num_global_heads", "1",
    "--hidden_dim", "84", "--num_layers", "4", "--dropout", "0.1",
    "--use_path_embeddings", "--path_ties", "single", "--path_pool", "sum",
    "--path_rebuild", "none", "--random_global_prob", "0",
    "--missing_shell", "self", "--random_mask", "off",
]


def make_args(extra=()):
    args = T.build_parser().parse_args([*OFFICIAL_FLAGS, *extra])
    args.dataset, args.device = NAME, args.device or "cpu"
    return args


def register(node_dim: int, edge_dim: int) -> dict:
    # One logit per node; the trainer reads it at target_idx only (BCE).
    info = dict(output_dim=1, task_type="multi_label", level="node",
                node_encoder="linear", node_feat_dim=node_dim, edge_feat_dim=edge_dim,
                metric_name="ap", source="synthetic")
    data_mod.GRAPH_DATASETS[NAME] = info
    return dict(info, name=NAME)


def dense_inputs(graph, max_hops):
    """Distance and predecessor matrices from the repo's own functions."""
    item = (int(graph.num_nodes), graph.edge_index.numpy())
    return (data_mod._compute_dist_matrix_single(item, max_hops),
            data_mod._compute_pred_matrix_single(item))


def make_loader(graphs, args, shuffle=False):
    items = [(g, *dense_inputs(g, args.max_hops)) for g in graphs]
    collate = partial(data_mod.collate_with_dist_masks, max_hops=args.max_hops,
                      use_path_embeddings=args.use_path_embeddings,
                      dist_as_index=True, path_ties=args.path_ties)
    return DataLoader(items, batch_size=args.batch_size, shuffle=shuffle, collate_fn=collate)


def build_model(args, node_dim, edge_dim):
    return _build(args, register(node_dim, edge_dim), None)


def build(args, graphs):
    """(loader, model) through the training script's own build function."""
    info = register(graphs[0].x.size(1), graphs[0].edge_attr.size(1))
    loader = make_loader(graphs, args)
    return loader, _build(args, info, loader)


def _build(args, info, loader):
    original = T.get_loaders
    T.get_loaders = lambda **kw: (loader, loader, loader, None, None, None, info)
    try:
        return T.build_data_task_model(args)[-1]
    finally:
        T.get_loaders = original


def target_index(batch, field="target_idx"):
    """Global index of each graph's target node in the batched node list."""
    return batch.ptr[:-1] + getattr(batch, field).view(-1).to(batch.ptr.device)


def forward(model, batch, device="cpu"):
    pyg, masks, nm, paths = T._move_batch_to_device(batch, device, model.max_hops)
    pyg.path_data = paths
    return model(pyg, masks, nm)[0], pyg, masks, nm
