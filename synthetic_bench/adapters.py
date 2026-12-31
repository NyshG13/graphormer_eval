"""The five models behind one interface.

  prepare(graphs)  -> items      the model's OWN preprocessing (structure only)
  collate(items)   -> batch      the model's own collate
  build()          -> nn.Module  official model classes; forward(batch) -> (B,) logits
  to(batch, device)

Model code is imported from the official repositories in external/baselines
(unmodified). What is replaced, and nothing else:
  all          a target-node readout: the official node head, read at target_idx
  GPS, GRIT,
  GatedGCN     a Linear edge encoder (the official one is hard-wired to a few datasets)
  Graphormer   Linear node and edge encoders in place of its two embedding tables
               for categorical features; readout token = target node, not [graph]
GraphGym keeps its config in a global, so use one adapter per process.
"""
from __future__ import annotations

import hashlib
import os
import sys
from argparse import Namespace

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Batch, Data

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.environ.get("SB_BASELINES", os.path.join(ROOT, "external", "baselines"))


def _use(*parts):
    path = os.path.join(BASE, *parts)
    if not os.path.isdir(path):
        raise FileNotFoundError(f"{path} is missing: run synthetic_bench/setup_env.sh")
    if path not in sys.path:
        sys.path.insert(0, path)
    return path


def _slim(g, **extra):
    """Only what the models may see (no planted items, no score)."""
    return Data(x=g.x, edge_index=g.edge_index, edge_attr=g.edge_attr, y=g.y,
                target_idx=g.target_idx, num_nodes=g.num_nodes, **extra)


# --------------------------------------------------------------------- my model
class Ours:
    def __init__(self, cfg, node_dim, edge_dim):
        from synthetic_bench import my_model as M
        self.M, self.dims = M, (node_dim, edge_dim)
        given = cfg.get("flags", {})
        off = [k for k, v in given.items() if v is False]    # on/off flags of the official set
        flags = [str(v) for kv in given.items() if kv[0] not in off
                 for v in ((f"--{kv[0]}",) if kv[1] is True else (f"--{kv[0]}", kv[1]))]
        self.args = M.make_args(flags)
        for k in off:
            assert getattr(self.args, k) is True, k
            setattr(self.args, k, False)

    def prepare(self, graphs):
        return [(_slim(g), *self.M.dense_inputs(g, self.args.max_hops)) for g in graphs]

    def collate(self, items):
        return self.M.data_mod.collate_with_dist_masks(
            items, max_hops=self.args.max_hops, dist_as_index=True,
            use_path_embeddings=self.args.use_path_embeddings, path_ties=self.args.path_ties)

    def build(self):
        M, inner = self.M, self.M.build_model(self.args, *self.dims)

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = inner

            def forward(self, batch):
                pyg, masks, nm, paths = batch
                pyg.path_data = paths
                return self.model(pyg, masks, nm)[0][M.target_index(pyg), 0]
        return Net()

    def to(self, batch, device):
        return self.M.T._move_batch_to_device(batch, device, self.args.max_hops)


# ------------------------------------------- GraphGym models: GatedGCN, GPS, GRIT
def register_heads_and_encoders(package):
    """Target-node head (official inductive_node head, read at target_idx) and a
    linear encoder for continuous edge features."""
    from importlib import import_module
    import torch_geometric.graphgym.register as register
    from torch_geometric.graphgym.config import cfg
    Head = import_module(f"{package}.head.inductive_node").GNNInductiveNodeHead
    if "synth_target_node" in register.head_dict:
        return

    @register.register_head("synth_target_node")
    class TargetNodeHead(Head):
        def _apply_index(self, batch):
            return batch.x[batch.ptr[:-1] + batch.target_idx], batch.y

    @register.register_edge_encoder("SynthLinearEdge")
    class LinearEdge(nn.Module):
        def __init__(self, emb_dim):
            super().__init__()
            self.encoder = nn.Linear(cfg.synth_edge_dim, emb_dim)

        def forward(self, batch):
            batch.edge_attr = self.encoder(batch.edge_attr)
            return batch


class GraphGym:
    """cfg = {"yaml": official config file, "set": {key: value, ...}}"""

    def __init__(self, cfg, node_dim, edge_dim):
        repo, self.package = cfg["repo"], cfg["package"]
        path = _use(repo)
        from importlib import import_module
        import_module(self.package)                      # registers the official modules
        from torch_geometric.graphgym.config import cfg as G, set_cfg
        set_cfg(G)
        G.synth_edge_dim = edge_dim
        register_heads_and_encoders(self.package)
        # GRIT's own files hold a key its config no longer defines (unused); its main.py
        # allows new keys too. Here only for the official file, so typos in "set" fail.
        G.set_new_allowed(True)
        G.merge_from_file(os.path.join(path, cfg["yaml"]))
        G.set_new_allowed(False)
        flat = [v for kv in cfg.get("set", {}).items() for v in kv]
        G.merge_from_list(flat)
        G.share.dim_in, G.share.dim_out = node_dim, 1
        self.G = G
        self.stats = import_module(f"{self.package}.transform.posenc_stats").compute_posenc_stats
        self.pe = [k.split("_", 1)[1] for k, v in G.items()
                   if k.startswith("posenc_") and v.enable]
        if "RWSE" in self.pe:
            G.posenc_RWSE.kernel.times = list(range(1, cfg["rwse_steps"] + 1))
        # GRIT computes RRWP on access, as in its official ComputePosencStat transform
        # (n x n x steps numbers per graph); RWSE is computed once.
        self.lazy = "RRWP" in self.pe

    def _pe(self, g):
        return self.stats(g, pe_types=self.pe, is_undirected=True, cfg=self.G) if self.pe else g

    def prepare(self, graphs):
        items = [_slim(g) for g in graphs]
        return items if self.lazy else [self._pe(g) for g in items]

    def collate(self, items):
        if self.lazy:
            items = [self._pe(g.clone()) for g in items]
        return Batch.from_data_list(items)

    def build(self):
        import torch_geometric.graphgym.register as register
        net = register.network_dict[self.G.model.type](dim_in=self.G.share.dim_in, dim_out=1)

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = net

            def forward(self, batch):
                return self.model(batch.clone())[0].view(-1)   # official layers write to batch
        return Net()

    def to(self, batch, device):
        return batch.to(device)


# ------------------------------------------------------------- official Graphormer
PATH_CAP = 20                                    # largest multi_hop_max_dist in the search


class FeatureLookup(nn.Module):
    """Stands in for nn.Embedding(ids). An id is a row of the graph's own feature
    list, and the row is Linear(features). ids below `first` are padding -> zeros."""

    def __init__(self, in_dim, out_dim, first):
        super().__init__()
        self.linear, self.first, self.features = nn.Linear(in_dim, out_dim), first, None

    def forward(self, ids):
        table = self.linear(self.features)                       # (B, M, d)
        B, M, d = table.shape
        table = torch.cat([table.new_zeros(B, self.first, d), table], 1)
        offset = torch.arange(B, device=ids.device).view(B, *[1] * (ids.dim() - 1))
        return table.reshape(-1, d)[ids + offset * (M + self.first)]


class Graphormer:
    """cfg = {"args": {...}} overrides of the official graphormer_slim architecture."""

    def __init__(self, cfg, node_dim, edge_dim):
        _use("fairseq")
        _use("Graphormer")
        self.dims, self.cfg = (node_dim, edge_dim), cfg
        self.max_dist = cfg["args"].get("multi_hop_max_dist", 5)     # 5: official default
        if self.max_dist > PATH_CAP:
            raise ValueError(f"multi_hop_max_dist > {PATH_CAP} needs a larger PATH_CAP")

    def prepare(self, graphs):
        """Official preprocess_item, run on row numbers in place of categories."""
        key = hashlib.sha1(b"v1" + b"".join(g.edge_index.numpy().tobytes() for g in graphs))
        folder = os.path.join(os.environ.get("SB_CACHE", os.path.join(
            ROOT, "external", "synthetic_bench_cache")), "graphormer")
        path = os.path.join(folder, key.hexdigest()[:16])
        if not os.path.exists(path + ".ok"):
            from synthetic_bench import graphormer_pre
            os.makedirs(folder, exist_ok=True)
            graphormer_pre.write_cache(graphs, path)
        N = graphs[0].num_nodes
        spatial = np.load(path + ".spatial.npy", mmap_mode="r")
        edges = np.load(path + ".edges.npy", mmap_mode="r")
        assert all(g.num_nodes == N for g in graphs)
        return [(_slim(g), spatial[i], edges[i]) for i, g in enumerate(graphs)]

    def collate(self, items):
        from graphormer.data.collator import collator
        official = []
        for g, spatial, edges in items:
            n, m = g.num_nodes, g.edge_index.size(1)
            kind = torch.zeros(n, n, 1, dtype=torch.long)
            kind[g.edge_index[0], g.edge_index[1], 0] = torch.arange(m) + 2
            deg = torch.bincount(g.edge_index[0], minlength=n)
            official.append(Namespace(
                idx=0, attn_bias=torch.zeros(n + 1, n + 1), attn_edge_type=kind,
                spatial_pos=torch.from_numpy(spatial.astype(np.int64)),
                in_degree=deg, out_degree=deg, x=torch.arange(n)[:, None] + 1,
                edge_input=torch.from_numpy(
                    edges[:, :, :self.max_dist].astype(np.int64))[..., None] - 1,
                y=g.y))
        batch = collator(official, max_node=512, multi_hop_max_dist=self.max_dist,
                         spatial_pos_max=1024)                       # official task defaults
        batch["target"] = torch.cat([g.target_idx for g, _, _ in items])
        batch["node_features"] = torch.stack([g.x for g, _, _ in items])
        batch["edge_features"] = torch.stack([g.edge_attr for g, _, _ in items])
        return batch

    def build(self):
        from graphormer.models.graphormer import (GraphormerEncoder,
                                                  graphormer_slim_architecture)
        from graphormer.modules import init_graphormer_params
        # Tables sized for these graphs: features come from the Linear encoders, and
        # degrees in 100-node trees stay far below 64 (official table: 512). Path
        # positions stop at PATH_CAP (official table: 128, of which max_dist are used).
        args = Namespace(num_atoms=1, num_edges=1, num_in_degree=64, num_out_degree=64,
                         num_spatial=512, num_edge_dis=PATH_CAP, edge_type="multi_hop",
                         multi_hop_max_dist=self.max_dist, max_nodes=512, num_classes=1)
        for k, v in self.cfg["args"].items():
            setattr(args, k, v)
        graphormer_slim_architecture(args)
        enc = GraphormerEncoder(args)
        node, edge = self.dims
        ge = enc.graph_encoder
        # node ids: row + 1 (offset) + 1 (collate); edge ids: row + 2 (offsets) + 1 (collate)
        ge.graph_node_feature.atom_encoder = FeatureLookup(node, args.encoder_embed_dim, 2)
        ge.graph_attn_bias.edge_encoder = FeatureLookup(edge, args.encoder_attention_heads, 3)
        ge.graph_node_feature.atom_encoder.apply(init_graphormer_params)
        ge.graph_attn_bias.edge_encoder.apply(init_graphormer_params)
        enc.masked_lm_pooler = None                  # official code creates but never uses it

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = enc

            def forward(self, batch):
                ge.graph_node_feature.atom_encoder.features = batch["node_features"]
                ge.graph_attn_bias.edge_encoder.features = batch["edge_features"]
                out = self.model(batch)                              # (B, 1 + N, 1)
                rows = torch.arange(len(out), device=out.device)
                return out[rows, 1 + batch["target"], 0]
        return Net()

    def to(self, batch, device):
        return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


ADAPTERS = {"ours": Ours, "gatedgcn": GraphGym, "gps": GraphGym, "grit": GraphGym,
            "graphormer": Graphormer}


def make(model, cfg, node_dim, edge_dim):
    return ADAPTERS[model](cfg, node_dim, edge_dim)
