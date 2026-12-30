"""Synthetic tasks with a planted signal, in one format for all five models.

Every graph is a uniformly random labelled tree with 100 nodes (one path per
pair), one flagged target t and one binary label at t.

  node features  x         8 random normals + [source flag, target flag]
  edge features  edge_attr 8 random normals, equal in both directions
  hidden vectors a, b (nodes), w (edges): unit length, fixed per task

  T1 exact-k    8 flagged sources at distances 1..8; score = a.x of the one at k
  T2 farthest   1 source at distance D + 4 nearer flagged ones; score = a.x of the farthest
  T3 path mean  1 source at distance k; score = mean of w.e over the s->t path
  C1 edge-only  1 source next to t; score = w.e of the edge s-t
  C2 node-only  1 source at distance k; score = a.x_s + b.x_t. Level C2 has k = 5 (a
                long-range test since the pilot); C2_k1, added after the pilot, is the control

label = 1 if score > 0. Scores are symmetric around 0, so classes are balanced
in expectation and no threshold is fitted to any split.

Each graph has its own random stream (task, k, split, index). Training sets of
different sizes are therefore nested and share validation and test graphs.

  python -m synthetic_bench.tasks --out external/synthetic_bench_data
"""
from __future__ import annotations

import argparse
import heapq
import json
import os
from collections import deque
from multiprocessing import Pool

import numpy as np

SEED, N_NODES, DIM = 20261230, 100, 8
SPLITS = {"train": 2000, "val": 1000, "test": 2000}
N_DISTRACT_T2 = 4
TASK_ID = {"T1": 1, "T2": 2, "T3": 3, "C1": 4, "C2": 5}

# level name -> (task, k, training graphs stored)
LEVELS = {
    **{f"T1_k{k}": ("T1", k, 2000) for k in (2, 4, 6, 8)},
    **{f"T2_k{k}": ("T2", k, 2000) for k in (4, 8, 16)},
    **{f"T3_k{k}": ("T3", k, 8000 if k == 10 else 2000) for k in (2, 5, 10, 20)},
    "C1": ("C1", 1, 2000), "C2": ("C2", 5, 8000), "C2_k1": ("C2", 1, 2000),
}
LARGEST_K = max(k for _, k, _ in LEVELS.values())


# --------------------------------------------------------------- graph helpers
def random_tree(n, rng):
    """Uniform labelled tree from a Pruefer sequence (no library version effects)."""
    seq = rng.integers(0, n, n - 2)
    degree = np.bincount(seq, minlength=n) + 1
    edges = []
    leaves = np.flatnonzero(degree == 1).tolist()          # sorted, so already a heap
    for v in seq.tolist():
        leaf = heapq.heappop(leaves)
        edges.append((leaf, v))
        degree[v] -= 1
        if degree[v] == 1:
            heapq.heappush(leaves, v)
    edges.append((heapq.heappop(leaves), heapq.heappop(leaves)))
    return np.array([(min(e), max(e)) for e in edges], dtype=np.int64)


def bfs(edges, n, root):
    """Distance from root, and each node's (parent, parent edge)."""
    nbr = [[] for _ in range(n)]
    for i, (u, v) in enumerate(edges.tolist()):
        nbr[u].append((v, i))
        nbr[v].append((u, i))
    dist, parent, pedge = np.full(n, -1), np.full(n, -1), np.full(n, -1)
    dist[root] = 0
    queue = deque([root])
    while queue:
        u = queue.popleft()
        for v, i in nbr[u]:
            if dist[v] < 0:
                dist[v], parent[v], pedge[v] = dist[u] + 1, u, i
                queue.append(v)
    return dist, parent, pedge


def path_to_root(node, parent, pedge):
    """Edge ids from node to the BFS root."""
    out = []
    while parent[node] >= 0:
        out.append(int(pedge[node]))
        node = parent[node]
    return out


def hidden_vectors(task):
    rng = np.random.default_rng([SEED, TASK_ID[task], 999])
    v = rng.normal(size=(3, DIM))
    return v / np.linalg.norm(v, axis=1, keepdims=True)              # a, b, w


# ------------------------------------------------------------------ one graph
def assemble(task, k, edges, target, sources, xr, ef, a, b, w):
    """Labelled graph from given parts (also used with hand-built trees).

    planted_src marks the source(s) that decide the label; path_edges are the
    undirected ids of the edges that decide it (id + E is the reverse direction).
    """
    n, E = len(xr), len(edges)
    dist, parent, pedge = bfs(edges, n, target)
    sources = np.asarray(sources, dtype=np.int64)
    d = dist[sources]
    planted, path = np.zeros(len(sources), dtype=bool), []
    if task == "T1":
        planted = d == k
    elif task == "T2":
        planted = d == d.max()
    else:
        planted[:] = True
    assert planted.sum() == 1, "exactly one planted source"
    s = int(sources[planted][0])
    if task in ("T1", "T2"):
        score = float(xr[s] @ a)
    elif task == "C2":
        score = float(xr[s] @ a + xr[target] @ b)
    else:                                                           # T3, C1
        path = path_to_root(s, parent, pedge)
        score = float((ef[path] @ w).mean())
    flags = np.zeros((n, 2), dtype=np.float32)
    flags[sources, 0], flags[target, 1] = 1, 1
    return dict(x=np.concatenate([xr, flags], 1).astype(np.float32),
                edges=edges, edge_attr=ef.astype(np.float32), target=int(target),
                y=int(score > 0), score=score, src=sources, src_dist=d.astype(np.int64),
                planted_src=planted, path_edges=np.asarray(path, dtype=np.int64))


def make_graph(task, k, split, i):
    rng = np.random.default_rng([SEED, TASK_ID[task], k, list(SPLITS).index(split), i])
    a, b, w = hidden_vectors(task)
    while True:
        edges = random_tree(N_NODES, rng)
        for target in rng.permutation(N_NODES)[:30]:
            dist, _, _ = bfs(edges, N_NODES, int(target))
            at = lambda r: np.flatnonzero(dist == r)
            if task == "T1":
                if dist.max() < 8:
                    continue
                src = [int(rng.choice(at(r))) for r in range(1, 9)]
            else:
                if dist.max() < k:
                    continue
                src = [int(rng.choice(at(k)))]
                if task == "T2":
                    near = np.flatnonzero((dist >= 1) & (dist < k))
                    if len(near) < N_DISTRACT_T2:
                        continue
                    src += rng.choice(near, N_DISTRACT_T2, replace=False).tolist()
            src = rng.permutation(src)               # stored order carries no information
            xr = rng.normal(size=(N_NODES, DIM)).astype(np.float32)
            ef = rng.normal(size=(len(edges), DIM)).astype(np.float32)
            return assemble(task, k, edges, int(target), src, xr, ef, a, b, w)


# -------------------------------------------------------------- shortcut scores
def _shells(g, z, radius):
    """Sum of edge values by distance from t and from s: knows both ends and all
    distances, but not which edges are on the path."""
    n, out = len(g["x"]), []
    for root in (g["target"], int(g["src"][g["planted_src"]][0])):
        dist, _, _ = bfs(g["edges"], n, root)
        near = dist[g["edges"]].min(1)
        out.append(np.bincount(near, weights=z, minlength=n)[:radius])
    return np.concatenate(out)


def shortcut_scores(task, k, train, test):
    """Test accuracy of rules that use the TRUE hidden vectors but not the planted
    structure. trivial = the best of them: a model must beat it to count."""
    a, b, w = hidden_vectors(task)
    y = np.array([g["y"] for g in test])
    acc = lambda s: float(((np.asarray(s) > 0) == y).mean())
    val = lambda g: g["x"][g["src"], :DIM] @ a
    if task == "T1":
        rules = {"mean of all 8 sources": acc([val(g).sum() for g in test])}
    elif task == "T2":
        rules = {"mean of all 5 sources": acc([val(g).sum() for g in test]),
                 "sources weighted by distance": acc([(val(g) * g["src_dist"]).sum() for g in test])}
    elif task == "C2":
        rules = {"target node only": acc([g["x"][g["target"], :DIM] @ b for g in test])}
    else:
        z = lambda g: g["edge_attr"] @ w
        at_t = lambda g: (g["edges"] == g["target"]).any(1)
        rules = {"mean of all edges": acc([z(g).sum() for g in test]),
                 "mean of the edges at t": acc([z(g)[at_t(g)].sum() for g in test])}
        if task == "T3":
            rules["the path edge at t"] = acc([z(g)[g["path_edges"][-1]] for g in test])
            from sklearn.linear_model import LogisticRegression
            feats = lambda gs: np.stack([_shells(g, z(g), k) for g in gs])
            lr = LogisticRegression(C=0.1, max_iter=2000).fit(
                feats(train), [g["y"] for g in train])
            rules["edges weighted by distance from s and t"] = float(lr.score(feats(test), y))
    return {"rules": rules, "trivial": max(rules.values())}


# -------------------------------------------------------------------- storage
def save(path, graphs):
    """Plain arrays (npz), so any PyG version can read them."""
    ptr = lambda key: np.cumsum([0] + [len(g[key]) for g in graphs])
    cat = lambda key: np.concatenate([g[key] for g in graphs])
    arrays = {k_: np.array([g[k_] for g in graphs]) for k_ in ("target", "y", "score")}
    for key, p in (("x", "node_ptr"), ("edges", "edge_ptr"), ("src", "src_ptr"),
                   ("path_edges", "path_ptr")):
        arrays[key], arrays[p] = cat(key), ptr(key)
    for key in ("edge_attr", "src_dist", "planted_src"):
        arrays[key] = cat(key)
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def load(root, level, split, limit=None):
    """List of PyG Data: x, edge_index (both directions), edge_attr, target_idx,
    y, src_idx, src_dist, planted_src, path_edge_idx."""
    import torch
    from torch_geometric.data import Data
    f = np.load(os.path.join(root, level, f"{split}.npz"))
    z = {k: f[k] for k in f.files}
    t = lambda v: torch.from_numpy(np.ascontiguousarray(v))
    out = []
    total = len(z["y"])
    if limit is not None and limit > total:
        raise ValueError(f"{level}/{split} has {total} graphs, {limit} requested")
    for i in range(total if limit is None else limit):
        n, e, s, p = (slice(z[q][i], z[q][i + 1])
                      for q in ("node_ptr", "edge_ptr", "src_ptr", "path_ptr"))
        ei, ea = z["edges"][e].T, z["edge_attr"][e]
        x = z["x"][n]
        # "target_idx" etc.: names without "index", so PyG does not shift them
        # when batching; they stay local to the graph.
        out.append(Data(
            x=t(x), edge_index=t(np.concatenate([ei, ei[::-1]], 1)),
            edge_attr=t(np.concatenate([ea, ea])), num_nodes=len(x),
            y=torch.tensor([int(z["y"][i])]), target_idx=torch.tensor([int(z["target"][i])]),
            score=torch.tensor([float(z["score"][i])]), graph_id=torch.tensor([i]),
            src_idx=t(z["src"][s]), src_dist=t(z["src_dist"][s]),
            planted_src=t(z["planted_src"][s]), path_edge_idx=t(z["path_edges"][p])))
    return out


def meta(root, level):
    with open(os.path.join(root, level, "meta.json")) as f:
        return json.load(f)


def _job(a):
    return make_graph(*a)


def generate(root, level, pool, sizes=None):
    task, k, n_train = LEVELS[level]
    sizes = sizes or dict(SPLITS, train=n_train)
    folder = os.path.join(root, level)
    done = os.path.join(folder, "meta.json")
    if os.path.exists(done) and meta(root, level)["sizes"] == sizes:
        return meta(root, level)
    os.makedirs(folder, exist_ok=True)
    data = {sp: pool.map(_job, [(task, k, sp, i) for i in range(m)], chunksize=32)
            for sp, m in sizes.items()}
    for sp, graphs in data.items():
        save(os.path.join(folder, f"{sp}.npz"), graphs)
    info = dict(level=level, task=task, k=k, sizes=sizes, seed=SEED, node_dim=DIM + 2,
                edge_dim=DIM, positives={sp: float(np.mean([g["y"] for g in gs]))
                                         for sp, gs in data.items()},
                **shortcut_scores(task, k, data["train"][:2000], data["test"]))
    with open(done + ".tmp", "w") as f:
        json.dump(info, f, indent=1)
    os.replace(done + ".tmp", done)
    return info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="external/synthetic_bench_data")
    p.add_argument("--levels", default=",".join(LEVELS))
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument("--quick", action="store_true", help="64 / 32 / 32 graphs per level")
    a = p.parse_args()
    sizes = {"train": 64, "val": 32, "test": 32} if a.quick else None
    with Pool(a.workers) as pool:
        for level in a.levels.split(","):
            m = generate(a.out, level, pool, sizes)
            print(f"{level:7s} trivial {m['trivial']:.3f}  " + "  ".join(
                f"{r}: {v:.3f}" for r, v in m["rules"].items()), flush=True)


if __name__ == "__main__":
    main()
