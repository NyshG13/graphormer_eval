"""Graphormer's official preprocess_item, cached on disk.

It needs the official Cython file (graphormer/data/algos.pyx, compiled by
setup_env.sh). Its `long` type is 32-bit on Windows, so there the tests use the
plain port below; on the VM test_models.py checks the port against the original.
"""
from __future__ import annotations

import os
import sys
import types
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch_geometric.data import Data

CAP = 20


def port_floyd_warshall(adj):
    n = len(adj)
    M = np.where(np.eye(n, dtype=bool), 0, np.where(adj, 1, 510)).astype(np.int64)
    path = -np.ones((n, n), dtype=np.int64)
    for k in range(n):
        cost = M[:, k:k + 1] + M[k:k + 1]
        better = M > cost
        M[better], path[better] = cost[better], k
    path[M >= 510] = 510
    return np.minimum(M, 510), path


def port_gen_edge_input(max_dist, path, feat):
    n = len(path)
    out = -np.ones((n, n, max_dist, feat.shape[-1]), dtype=np.int64)

    def middle(i, j):
        k = path[i][j]
        return [] if k == -1 else middle(i, k) + [k] + middle(k, j)
    for i in range(n):
        for j in range(n):
            if i != j and path[i][j] != 510:
                p = [i] + middle(i, j) + [j]
                for r in range(len(p) - 1):
                    out[i, j, r] = feat[p[r], p[r + 1]]
    return out


def official_preprocess():
    """graphormer.data.wrapper.preprocess_item; compiled algos where possible."""
    from synthetic_bench import adapters
    adapters._use("fairseq")
    adapters._use("Graphormer")
    if os.name == "nt":
        algos = types.ModuleType("graphormer.data.algos")
        algos.floyd_warshall, algos.gen_edge_input = port_floyd_warshall, port_gen_edge_input
        sys.modules["graphormer.data.algos"] = algos
        import graphormer.data
        graphormer.data.algos = algos
    from graphormer.data.wrapper import preprocess_item
    return preprocess_item


_pre = None


def one(edge_index_n):
    """(distances (N, N), edge row + 3 of the first CAP path edges (N, N, CAP); 0 = none)"""
    global _pre
    if _pre is None:
        torch.set_num_threads(1)
        _pre = official_preprocess()
    edge_index, n = edge_index_n
    m = edge_index.shape[1]
    item = _pre(Data(x=torch.arange(n)[:, None], edge_index=torch.from_numpy(edge_index),
                     edge_attr=torch.arange(m)[:, None]))
    e = item.edge_input[:, :, :CAP, 0].numpy() + 1
    out = np.zeros((n, n, CAP), dtype=np.uint8)
    assert e.max() < 256 and item.spatial_pos.max() < 510
    out[:, :, :e.shape[2]] = e
    return item.spatial_pos.numpy().astype(np.uint8), out


def write_cache(graphs, path):
    jobs = [(g.edge_index.numpy(), int(g.num_nodes)) for g in graphs]
    n = jobs[0][1]
    tag = f".tmp{os.getpid()}.npy"
    spatial = np.lib.format.open_memmap(path + ".spatial" + tag, "w+", np.uint8, (len(jobs), n, n))
    edges = np.lib.format.open_memmap(path + ".edges" + tag, "w+", np.uint8, (len(jobs), n, n, CAP))
    workers = int(os.environ.get("SB_PRE_WORKERS", "4"))
    if len(jobs) < 200 or workers < 2:
        results = map(one, jobs)
        for i, (s, e) in enumerate(results):
            spatial[i], edges[i] = s, e
    else:
        with ProcessPoolExecutor(workers) as pool:
            for i, (s, e) in enumerate(pool.map(one, jobs, chunksize=16)):
                spatial[i], edges[i] = s, e
    spatial.flush()
    edges.flush()
    del spatial, edges                                # Windows cannot rename open files
    for name in ("spatial", "edges"):
        os.replace(path + f".{name}" + tag, path + f".{name}.npy")
    open(path + ".ok", "w").close()
