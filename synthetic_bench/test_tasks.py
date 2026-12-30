"""Phase 1 tests (CPU): labels and planted items on hand-built trees, then an
independent check of generated graphs. Run: python -m synthetic_bench.test_tasks"""
import os
import tempfile

import networkx as nx
import numpy as np

from synthetic_bench import tasks as S

E1 = np.eye(S.DIM)[0]                       # hidden vectors that read feature 0


def hand(task, k, edges, target, sources, node0=None, edge0=None):
    edges = np.array(edges)
    n = edges.max() + 1
    xr, ef = np.zeros((n, S.DIM)), np.zeros((len(edges), S.DIM))
    for i, v in (node0 or {}).items():
        xr[i, 0] = v
    for i, v in (edge0 or {}).items():
        ef[i, 0] = v
    return S.assemble(task, k, edges, target, sources, xr, ef, E1, E1, E1)


def test_hand_built():
    chain = [(i, i + 1) for i in range(8)]                       # 0-1-...-8
    val = {i: (1.0 if i == 6 else -1.0) for i in range(1, 9)}
    g = hand("T1", 6, chain, 0, range(1, 9), val)
    assert g["y"] == 1 and g["src"][g["planted_src"]].tolist() == [6]
    assert hand("T1", 5, chain, 0, range(1, 9), val)["y"] == 0
    g = hand("T2", 8, chain, 0, [3, 8, 1, 2, 5], {8: 2.0, 1: -9, 2: -9, 3: -9, 5: -9})
    assert g["y"] == 1 and g["src"][g["planted_src"]].tolist() == [8]
    #      3   4
    #      |   |        target 0, source 5; path 5-2-1-0 = edges 3, 1, 0
    #  0 - 1 - 2 - 5    (from s to t); edges 2 and 4 are decoys
    tree = [(0, 1), (1, 2), (1, 3), (2, 5), (2, 4)]
    g = hand("T3", 3, tree, 0, [5], edge0={0: 1.0, 1: 1.0, 3: -1.5, 2: -99, 4: -99})
    assert g["path_edges"].tolist() == [3, 1, 0]
    assert abs(g["score"] - 0.5 / 3) < 1e-6 and g["y"] == 1
    g = hand("T3", 3, tree, 5, [0], edge0={0: 1.0, 1: 1.0, 3: -2.5, 2: 99, 4: 99})
    assert g["path_edges"].tolist() == [0, 1, 3] and g["y"] == 0
    g = hand("C1", 1, tree, 1, [2], edge0={0: -9, 1: 0.1, 2: -9})
    assert g["path_edges"].tolist() == [1] and g["y"] == 1
    g = hand("C2", 3, tree, 0, [5], {0: -1.0, 5: 1.5, 1: -9, 2: -9})
    assert g["y"] == 1 and abs(g["score"] - 0.5) < 1e-6
    assert g["x"][:, S.DIM].tolist() == [0, 0, 0, 0, 0, 1]       # source flag
    assert g["x"][:, S.DIM + 1].tolist() == [1, 0, 0, 0, 0, 0]   # target flag


def test_generated():
    """Recompute everything from the saved arrays with networkx."""
    with tempfile.TemporaryDirectory() as root:
        for level, (task, k, _) in S.LEVELS.items():
            graphs = [S.make_graph(task, k, "train", i) for i in range(25)]
            os.makedirs(os.path.join(root, level))
            S.save(os.path.join(root, level, "train.npz"), graphs)
            a, b, w = S.hidden_vectors(task)
            for d in S.load(root, level, "train"):
                x, e, ea = d.x.numpy(), d.edge_index.numpy(), d.edge_attr.numpy()
                E = e.shape[1] // 2
                assert (e[:, :E] == e[::-1, E:]).all() and (ea[:E] == ea[E:]).all()
                G = nx.Graph(e.T.tolist())
                assert nx.is_tree(G) and len(G) == d.num_nodes == S.N_NODES
                t = int(d.target_idx)
                assert np.flatnonzero(x[:, -1]).tolist() == [t]
                flagged = np.flatnonzero(x[:, -2]).tolist()
                assert sorted(d.src_idx.tolist()) == flagged and t not in flagged
                dist = nx.single_source_shortest_path_length(G, t)
                assert [dist[s] for s in d.src_idx.tolist()] == d.src_dist.tolist()
                at_k = [s for s in flagged if dist[s] == k]
                s = at_k[0] if task != "T2" else max(flagged, key=dist.get)
                assert dist[s] == k and d.src_idx[d.planted_src].tolist() == [s]
                if task == "T1":
                    assert sorted(d.src_dist.tolist()) == list(range(1, 9))
                if task == "T2":
                    assert len(flagged) == 5 and sorted(d.src_dist.tolist())[-2] < k
                node = lambda i, v: x[i, :S.DIM] @ v
                if task in ("T1", "T2"):
                    score = node(s, a)
                    assert d.path_edge_idx.numel() == 0
                elif task == "C2":
                    score = node(s, a) + node(t, b)
                else:
                    p = nx.shortest_path(G, s, t)
                    ids = [int(np.flatnonzero((e[0] == u) & (e[1] == v))[0]) % E
                           for u, v in zip(p, p[1:])]
                    assert ids == d.path_edge_idx.tolist() and len(ids) == k
                    score = (ea[ids] @ w).mean()
                assert abs(score - float(d.score)) < 1e-5 and int(d.y) == int(score > 0)


def test_reproducible_and_nested():
    same = lambda g, h: all(np.array_equal(g[q], h[q]) for q in g)
    assert same(S.make_graph("T3", 10, "train", 7), S.make_graph("T3", 10, "train", 7))
    assert not np.array_equal(S.make_graph("T3", 10, "train", 7)["x"],
                              S.make_graph("T3", 10, "val", 7)["x"])
    from torch_geometric.data import Batch
    with tempfile.TemporaryDirectory() as root:
        os.makedirs(os.path.join(root, "C2"))
        S.save(os.path.join(root, "C2", "val.npz"),
               [S.make_graph("C2", 5, "val", i) for i in range(4)])
        gs = S.load(root, "C2", "val", limit=3)
        b = Batch.from_data_list(gs)
        idx = b.ptr[:-1] + b.target_idx
        assert b.x[idx, -1].tolist() == [1, 1, 1] and float(b.x[:, -1].sum()) == 3


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("PASS", name, flush=True)
