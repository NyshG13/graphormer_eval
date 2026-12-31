"""Does a trained model use the planted signal? One run of the final stage.

For each of 200 test graphs the sign of one item's 8 random features is flipped, one
item at a time, and the change of the target's output is measured.

  task     items                planted                     distractors
  T1       the 8 sources        the one at distance k       the other 7
  T3, C1   all 99 edges         the edges that decide       every other edge
  C2       all 100 nodes        source and target           every other node

  hit rate   share of the m planted items among the m items with the largest change
  AUROC      chance that a planted item changes the output more than a distractor
  near       the same, only against distractors that touch a planted item (not T1)

For our model also the switch-offs of the fingerprint tool (branch fingerprint-v2):
one channel at a time is replaced by its mean in the trained model, all layers at once.

  python -m synthetic_bench.attribution --run ours__T3_k5__s1 --train_stage final --out x.json
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from synthetic_bench import adapters, tasks
from synthetic_bench.train import evaluate, git_commit, write_json

N_GRAPHS = 200


# ------------------------------------------------------------- change of single items
def candidates(task, g):
    """(kind, items, planted, near): near = distractors that touch a planted item."""
    u, v = g.edge_index[:, :g.edge_index.size(1) // 2].numpy()
    if task == "T1":
        return "node", g.src_idx.numpy(), g.planted_src.numpy(), None
    if task == "C2":
        items = np.arange(g.num_nodes)
        planted = np.isin(items, [int(g.src_idx[0]), int(g.target_idx)])
        near = np.isin(items, np.concatenate([v[planted[u]], u[planted[v]]])) & ~planted
        return "node", items, planted, near
    if task in ("T3", "C1"):
        items = np.arange(len(u))
        planted = np.isin(items, g.path_edge_idx.numpy())
        ends = np.concatenate([u[planted], v[planted]])
        return "edge", items, planted, (np.isin(u, ends) | np.isin(v, ends)) & ~planted
    raise ValueError(task)


def flipped(g, kind, i):
    """The graph with the random features of one node or edge times -1. The two flags
    of a node stay; both directions of an edge change."""
    g = copy.copy(g)
    if kind == "node":
        g.x = g.x.clone()
        g.x[i, :tasks.DIM] *= -1
    else:
        g.edge_attr = g.edge_attr.clone()
        g.edge_attr[[i, i + g.edge_index.size(1) // 2]] *= -1
    return g


class Flips(Dataset):
    """Each graph as it is, then once per item. The structure never changes, so the
    model's own preprocessing is done once per graph."""

    def __init__(self, items, plans):
        self.items = items
        self.rows = [(n, kind, i) for n, (kind, todo, _, _) in enumerate(plans)
                     for i in [None, *todo.tolist()]]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, r):
        n, kind, i = self.rows[r]
        item = self.items[n]
        if i is None:
            return item
        if isinstance(item, tuple):
            return (flipped(item[0], kind, i), *item[1:])
        return flipped(item, kind, i)


def auroc(pos, neg):
    d = pos[:, None] - neg[None, :]
    return float((d > 0).mean() + 0.5 * (d == 0).mean())


def score(change, planted, near):
    """(hit rate, AUROC, AUROC against near distractors) in one graph."""
    m = int(planted.sum())
    top = np.argsort(-change, kind="stable")[:m]
    return (float(planted[top].mean()), auroc(change[planted], change[~planted]),
            auroc(change[planted], change[near]) if near is not None and near.any() else np.nan)


def item_changes(ad, net, graphs, items, task, device, batch, workers):
    plans = [candidates(task, g) for g in graphs]
    data = DataLoader(Flips(items, plans), batch_size=batch, collate_fn=ad.collate,
                      num_workers=workers)
    _, _, out = evaluate(ad, net, data, device)
    out, at, rows = out.double().numpy(), 0, []
    for _, todo, planted, near in plans:
        o = out[at:at + 1 + len(todo)]
        at += len(o)
        rows.append(score(np.abs(o[1:] - o[0]), planted, near))
    assert at == len(out)
    hit, auc, near = zip(*rows)
    near = [x for x in near if not np.isnan(x)]
    return dict(hit_rate=float(np.mean(hit)), auroc=float(np.mean(auc)),
                near_auroc=float(np.mean(near)) if near else None,
                chance_hit=float(np.mean([p[2].mean() for p in plans])), graphs=len(graphs))


# -------------------------------------------------------- switch-offs (our model only)
# As in fingerprint_v2.py, mode 'mean'. All graphs have 100 nodes, so there is no padding.
@contextlib.contextmanager
def head_off(model, h):
    def edit(D):
        def hook(mod, inputs):
            x = inputs[0].clone()
            s = slice(h * D, (h + 1) * D)
            x[..., s] = x[..., s].mean((0, 1), keepdim=True)
            return (x,)
        return hook
    assert all(type(l.attn.out_proj) is torch.nn.Linear
               and getattr(l.attn, "head_mixer", None) is None for l in model.layers)
    handles = [l.attn.out_proj.register_forward_pre_hook(edit(l.attn.head_dim))
               for l in model.layers]
    try:
        yield
    finally:
        [x.remove() for x in handles]


@contextlib.contextmanager
def path_off(model, what):
    """'whole': the path term. 'content': only what the edges on the path contribute; the
    embedding of the distance stays."""
    pe = model.path_embedder
    name = "forward" if what == "whole" else "_edge_pos_terms"
    inner = getattr(pe, name)

    def whole(*a, **k):
        P = inner(*a, **k)
        return P.mean((0, 1, 2), keepdim=True).expand_as(P)

    def content(Ein, Pin, k):
        T = inner(Ein, Pin, k)                               # last row = no edge
        out = T[:-1].mean(0, keepdim=True).expand_as(T).clone()
        out[-1] = 0
        return out
    setattr(pe, name, whole if what == "whole" else content)
    try:
        yield
    finally:
        delattr(pe, name)                                    # back to the class's method


@contextlib.contextmanager
def nodes_off(model, what):
    """'all': the encoded node features, source and target flags included.
    'values': only the 8 random features; the flags stay."""
    if what == "all":
        h = model.encoder.register_forward_hook(
            lambda mod, inputs, out: out.mean(0, keepdim=True).expand_as(out))
    else:
        def hook(mod, inputs):
            x = inputs[0].clone()
            x[:, :tasks.DIM] = 0                             # their mean
            return (x, *inputs[1:])
        h = model.encoder.register_forward_pre_hook(hook)
    try:
        yield
    finally:
        h.remove()


def head_label(hops):
    if hops is None:
        return "global head"
    k = [h for h in hops if h > 0]
    return f"head, distance {k[0]}" if len(k) == 1 else f"head, distances {k[0]}-{k[-1]}"


def switch_offs(ad, net, items, device, batch, workers):
    model = net.model
    data = DataLoader(items, batch_size=batch, collate_fn=ad.collate, num_workers=workers,
                      persistent_workers=workers > 0)
    todo = [(head_label(s), lambda h=h: head_off(model, h))
            for h, s in enumerate(model.head_hop_sets)]
    todo += [("path term", lambda: path_off(model, "whole")),
             ("path content only", lambda: path_off(model, "content")),
             ("node features and flags", lambda: nodes_off(model, "all")),
             ("node features only", lambda: nodes_off(model, "values"))]
    base = evaluate(ad, net, data, device)[0]
    out = {"none": base}
    for name, off in todo:
        with off():
            out[name] = evaluate(ad, net, data, device)[0]
    assert evaluate(ad, net, data, device)[0] == base, "a switch-off was not undone"
    return out


# ---------------------------------------------------------------------------- one run
def explain(run, train_stage, data, workers=4, quick=False, device=None, batch=64):
    from synthetic_bench import jobs as J
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    ck = torch.load(os.path.join(J.EXT, "synthetic_bench_ckpt", train_stage, run + ".pt"),
                    map_location="cpu")
    model, level = ck["model"], ck["level"]
    ad = adapters.make(model, ck["cfg"], tasks.DIM + 2, tasks.DIM)
    net = ad.build().to(device)
    net.load_state_dict(ck["state"])
    graphs = tasks.load(data, level, "test")
    items = ad.prepare(graphs)
    n = 2 if quick else N_GRAPHS
    batch = 8 if quick else batch
    out = dict(model=model, level=level, run=run, commit=git_commit(), **item_changes(
        ad, net, graphs[:n], items[:n], tasks.LEVELS[level][0], device, batch, workers))
    if model == "ours":
        out["switch_off"] = switch_offs(ad, net, items, device, batch, workers)
    out["summary"] = f"hit rate {out['hit_rate']:.3f}, AUROC {out['auroc']:.3f}"
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--train_stage", default="final")
    p.add_argument("--data", default=os.path.join("external", "synthetic_bench_data"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    row = explain(a.run, a.train_stage, a.data, a.workers, a.quick)
    write_json(a.out, row)
    print("RESULT", a.run, row["summary"], flush=True)
