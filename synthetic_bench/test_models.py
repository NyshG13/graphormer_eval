"""Phase 2 tests (CPU), one model per process because GraphGym's config is global.
Run: python -m synthetic_bench.test_models --model gps      (or --all)"""
import argparse
import copy
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

from synthetic_bench import adapters, tasks as S
from synthetic_bench.configs import DEFAULT, MODELS, SEARCH


def graphs_of(level, n, split="train"):
    task, k, _ = S.LEVELS[level]
    with tempfile.TemporaryDirectory() as root:
        os.makedirs(os.path.join(root, level))
        S.save(os.path.join(root, level, f"{split}.npz"),
               [S.make_graph(task, k, split, i) for i in range(n)])
        return S.load(root, level, split)


def logits(ad, net, graphs):
    net.eval()
    with torch.no_grad():
        return net(ad.to(ad.collate(ad.prepare(graphs)), "cpu"))


def edit(g, node=None, edge=None):
    """Flip the sign of the random features of a node / of an edge (both directions)."""
    g = copy.copy(g)
    if node is not None:
        g.x = g.x.clone()
        g.x[node, :S.DIM] *= -1
    if edge is not None:
        E = g.edge_index.size(1) // 2
        g.edge_attr = g.edge_attr.clone()
        g.edge_attr[[edge, edge + E]] *= -1
    return g


def check(name):
    t0 = time.time()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    ad = adapters.make(name, DEFAULT[name], S.DIM + 2, S.DIM)
    net = ad.build()
    n_params = sum(p.numel() for p in net.parameters())
    assert 300_000 <= n_params <= 500_000, n_params
    if name == "ours":                                # the path gate starts at exactly 0
        for layer in net.model.layers:
            torch.nn.init.constant_(layer.attn.path_gate_scale, 0.3)

    # forward + backward on every task and level
    for level in S.LEVELS:
        gs = graphs_of(level, 2)
        net.train()
        out = net(ad.to(ad.collate(ad.prepare(gs)), "cpu"))
        assert out.shape == (2,) and torch.isfinite(out).all(), level
        loss = F.binary_cross_entropy_with_logits(out, torch.cat([g.y for g in gs]).float())
        net.zero_grad()
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    unused = [k for k, p in net.named_parameters() if p.grad is None]
    print(f"{name}: parameters {n_params:,}; without gradient: {unused or 'none'}")

    # one graph's output does not depend on the others in its batch
    gs = graphs_of("T3_k5", 4)
    all4, first = logits(ad, net, gs), logits(ad, net, gs[:1])
    assert torch.allclose(all4[:1], first, atol=1e-4), (all4[:1], first)
    # deterministic, and the input graphs are not modified by the model
    assert torch.allclose(all4, logits(ad, net, gs), atol=1e-6)
    # the label is not an input
    for g in gs:
        g.y = 1 - g.y
    assert torch.allclose(all4, logits(ad, net, gs), atol=1e-6)

    # the planted items reach the output: edges on the path, source, target
    # (evaluation is deterministic, so any change at all comes from the edit)
    flips = {"path edge at s": lambda g: dict(edge=int(g.path_edge_idx[0])),
             "path edge at t": lambda g: dict(edge=int(g.path_edge_idx[-1])),
             "source node": lambda g: dict(node=int(g.src_idx[0])),
             "target node": lambda g: dict(node=int(g.target_idx))}
    for what, f in flips.items():
        d = (logits(ad, net, [edit(g, **f(g)) for g in gs]) - all4).abs().max().item()
        print(f"{name}: flip {what}: |change| = {d:.2e}")
        assert d > 0, what
    PRE.get(name, lambda *a: None)(ad, gs)
    print(f"PASS {name} ({time.time() - t0:.0f} s)", flush=True)


# ------------------------------------------- each model's own preprocessing is right
def walk_matrix(g):
    n = g.num_nodes
    A = torch.zeros(n, n)
    A[g.edge_index[0], g.edge_index[1]] = 1
    return A / A.sum(1, keepdim=True)


def pre_rwse(ad, gs):
    P, item = walk_matrix(gs[0]), ad.prepare(gs)[0]
    want = torch.stack([torch.matrix_power(P, k).diagonal() for k in range(1, 21)], 1)
    assert torch.allclose(item.pestat_RWSE, want, atol=1e-5)


def pre_rrwp(ad, gs):
    P, item = walk_matrix(gs[0]), ad._pe(ad.prepare(gs)[0].clone())
    K, n = ad.G.posenc_RRWP.ksteps, gs[0].num_nodes
    dense = torch.zeros(n, n, K)
    dense[item.rrwp_index[1], item.rrwp_index[0]] = item.rrwp_val     # official: (col, row)
    want = torch.stack([torch.matrix_power(P, k) for k in range(K)], -1)
    assert torch.allclose(dense, want, atol=1e-5)


def pre_graphormer(ad, gs):
    from synthetic_bench import graphormer_pre as G
    for g in gs[:2]:
        n, E = g.num_nodes, g.edge_index.size(1)
        spatial, edges = G.one((g.edge_index.numpy(), n))
        t, s = int(g.target_idx), int(g.src_idx[0])
        rows = [int(v) - 3 for v in edges[s, t] if v]
        assert spatial[s, t] == len(rows) == len(g.path_edge_idx)
        assert [r % (E // 2) for r in rows] == g.path_edge_idx.tolist()
        assert all(g.edge_index[1, a] == g.edge_index[0, b] for a, b in zip(rows, rows[1:]))
    if os.name != "nt":                      # the compiled original against the port
        from graphormer.data import algos
        assert algos.__file__.endswith(".so"), algos.__file__
        A = walk_matrix(gs[0]).numpy() > 0
        M, path = algos.floyd_warshall(A)
        M2, path2 = G.port_floyd_warshall(A)
        assert (M == M2).all()
        f = np.arange(100 * 100).reshape(100, 100, 1)
        assert (algos.gen_edge_input(M.max(), path, f)
                == G.port_gen_edge_input(M.max(), path2, f)).all()
        print("graphormer: compiled algos agree with the port")


def path_bias(ad, net, gs):
    """The value target t adds to its attention on source s is the official sum over the
    path, Linear(e_r) @ W_r / min(L, max_dist), for path edges r < max_dist, and nothing else.
    (The official code divides by spatial_pos - 1, and its collator has added 1 to L.)"""
    bias_of = net.model.graph_encoder.graph_attn_bias

    def bias(g):
        batch = ad.collate(ad.prepare([g]))
        with torch.no_grad():
            net(batch)                                     # hands the features to the encoders
            return bias_of(batch)[0, :, 1 + int(g.target_idx), 1 + int(g.src_idx[0])]
    H = bias_of.num_heads
    W = bias_of.edge_dis_encoder.weight.detach().reshape(-1, H, H)
    A = bias_of.edge_encoder.linear.weight.detach()
    for g in gs:
        base, L = bias(g), len(g.path_edge_idx)
        E, denom = g.edge_index.size(1) // 2, min(L, ad.max_dist)
        for r, e in enumerate(reversed(g.path_edge_idx.tolist())):          # r-th edge from t
            got = bias(edit(g, edge=e)) - base
            want = -2 * (A @ g.edge_attr[e]) @ W[r] / denom if r < ad.max_dist else 0 * base
            assert torch.allclose(got, want, atol=1e-7), (L, r, got, want)
            assert r >= ad.max_dist or got.abs().max() > 1e-6
        off = [e for e in range(E) if e not in g.path_edge_idx.tolist()][:5]
        assert all(torch.equal(bias(edit(g, edge=e)), base) for e in off)


def check_search(name):
    """Every tuning configuration: 300-500k parameters, trains, gives finite numbers."""
    torch.set_num_threads(2)
    gs = graphs_of("T3_k20", 2) + graphs_of("C2_k1", 2)
    assert len(SEARCH[name]) == 8 and SEARCH[name][0] == DEFAULT[name]
    for i, cfg in enumerate(SEARCH[name]):
        torch.manual_seed(0)
        ad = adapters.make(name, cfg, S.DIM + 2, S.DIM)
        net = ad.build()
        n = sum(p.numel() for p in net.parameters())
        assert 300_000 <= n <= 500_000, (i, n)
        items = ad.prepare(gs)
        net(ad.to(ad.collate(items), "cpu")).sum().backward()
        assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
        extra = ""
        if name == "ours":
            from synthetic_bench.configs import layout
            sets = net.model.head_hop_sets if hasattr(net.model, "head_hop_sets") else None
            extra = f" {layout(cfg)} {sets or ''}"
        if name == "graphormer":
            path_bias(ad, net, graphs_of("T3_k10", 1) + graphs_of("T3_k20", 1))
            extra = f" path edges reach the bias up to {ad.max_dist}"
        if name == "gps":
            assert items[0].pestat_RWSE.shape[1] == cfg["rwse_steps"]
        if name == "grit":
            K = cfg["set"].get("posenc_RRWP.ksteps", 21)
            assert ad._pe(items[0].clone()).rrwp_val.shape[1] == K
        print(f"{name}: config {i}: {n:,} parameters{extra}", flush=True)


PRE = {"gps": pre_rwse, "grit": pre_rrwp, "graphormer": pre_graphormer}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--all", action="store_true")
    a = p.parse_args()
    if a.all:
        procs = {m: subprocess.Popen([sys.executable, "-m", "synthetic_bench.test_models",
                                      "--model", m], stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True) for m in MODELS}
        bad = []
        for m, q in procs.items():
            text = q.communicate()[0]
            lines = [l for l in text.splitlines() if l.startswith((m + ":", "PASS"))]
            print("\n".join(lines if q.returncode == 0 else text.splitlines()[-25:]), flush=True)
            bad += [m] if q.returncode else []
        sys.exit(f"FAILED: {bad}" if bad else 0)
    check(a.model)
    check_search(a.model)
    print(f"PASS {a.model} search")
