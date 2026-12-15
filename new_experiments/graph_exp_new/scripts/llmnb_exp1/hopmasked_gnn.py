"""HopMasked behind LLMNodeBed's GNN interface: forward(x, edge_index) -> logits."""

from __future__ import annotations

import os
from types import SimpleNamespace

import torch
import torch.nn as nn

from model_cora_exp23 import HopMaskedTransformerModel

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HOP_FILE = os.path.join(ROOT, "cora_4hops_ego_biased_8heads.json")
MAX_HOPS = 4

_DIST_CACHE: list[tuple[torch.Tensor, int, int, torch.Tensor]] = []


def build_dist_masks(edge_index: torch.Tensor, num_nodes: int, max_hops: int = MAX_HOPS) -> torch.Tensor:
    """(1, K, N, N) one-hot shortest-path masks for hops 0..K-1 (all zero beyond K-1 hops)."""
    device = edge_index.device
    adj = torch.zeros(num_nodes, num_nodes, device=device)
    adj[edge_index[0], edge_index[1]] = 1.0
    frontier = torch.eye(num_nodes, device=device, dtype=torch.bool)
    seen = frontier.clone()
    masks = [frontier]
    for _ in range(1, max_hops):
        frontier = (frontier.float() @ adj > 0) & ~seen
        seen |= frontier
        masks.append(frontier)
    return torch.stack(masks).float().unsqueeze(0)


def cached_dist_masks(edge_index: torch.Tensor, num_nodes: int, max_hops: int = MAX_HOPS) -> torch.Tensor:
    for e, n, k, masks in _DIST_CACHE:
        if n == num_nodes and k == max_hops and e.device == edge_index.device and (
                e is edge_index or torch.equal(e, edge_index)):
            return masks
    masks = build_dist_masks(edge_index, num_nodes, max_hops)
    _DIST_CACHE.append((edge_index, num_nodes, max_hops, masks))
    return masks


class HopMaskedGNN(nn.Module):
    """Same architecture arguments as scripts/cora_llm_v2/runner_common.py:run_hopmasked."""

    def __init__(self, input_dim: int, output_dim: int, hp: dict, hop_file: str = HOP_FILE):
        super().__init__()
        self.net = HopMaskedTransformerModel(
            hidden_dim=128, num_heads=8, ffn_ratio=2.0, num_layers=2,
            dropout=float(hp["dropout"]),
            max_hops=MAX_HOPS, hop_mode="file", hop_file=hop_file, num_global_heads=0,
            output_dim=output_dim, graph_pool="sum", task_level="node", dataset_name="Cora",
            node_feat_dim=input_dim, norm_type="layer", mask_type="shortest_path",
            embed_dropout=float(hp["embed_dropout"]), no_random_global=True,
            init_residual_alpha=float(hp["init_residual_alpha"]),
            drop_mask_prob=float(hp["drop_mask_prob"]),
            in_dropout=float(hp["in_dropout"]), sgc_alpha=float(hp["sgc_alpha"]),
            missing_shell="self", linear_head=True,
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        n = x.size(0)
        batch = SimpleNamespace(
            x=x, edge_index=edge_index, edge_attr=None,
            batch=torch.zeros(n, dtype=torch.long, device=x.device),
        )
        node_mask = torch.ones(1, n, dtype=torch.bool, device=x.device)
        logits, _, _, _ = self.net(batch, cached_dist_masks(edge_index, n), node_mask)
        return logits.float()
