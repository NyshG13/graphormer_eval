"""Does the gate find the noise? Runs on TEST graphs, from a saved checkpoint.

Every allowed (query i, key j) pair of every head, i != j, is labelled
"same-label" or "cross-label" from the node labels; cross-label = noise. Labels
are used here and nowhere else. The self pair is left out: the gate never
touches it, and it is same-label by definition.

Scores (AUROC > 0.5 means same-label pairs score higher):

    A    attention   a_ij, the free control
         logit       Q.K before softmax, see below
    B2   gate        keep-probability p_ij
         attention   a_ij after the gate

Two things make the comparison fair. The gate is p = sigmoid(scale_h * logit +
bias_h), a monotone function of the same Q.K logit the attention uses, while
a_ij is also divided by its row's sum. So pooled over queries, p can beat a_ij
only because it is not normalised. Therefore A's raw logit is scored too, and
every score also gets a *within-query* AUROC (ranking only the keys of one
query, averaged over queries), which row normalisation cannot change.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from scripts.pattern_gate import common as C  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from scripts.pattern_gate.train import load_trained  # noqa: E402
from torch_compat import version_banner  # noqa: E402

QUERY = ("non_pattern", "pattern")          # index = label of the query node


# ------------------------------------------------------------------------- AUROC
def auroc_from_counts(neg, pos) -> float:
    """AUROC from per-bin counts in ascending score order; ties count half."""
    neg, pos = np.asarray(neg, np.float64), np.asarray(pos, np.float64)
    if neg.sum() == 0 or pos.sum() == 0:
        return float("nan")
    below = np.cumsum(neg) - neg
    return float((pos * (below + 0.5 * neg)).sum() / (neg.sum() * pos.sum()))


def quantile_edges(sample: torch.Tensor, n_bins: int = 4096) -> torch.Tensor:
    """Sorted unique bin edges with about equal mass in ``sample``."""
    s = torch.sort(sample.reshape(-1))[0]
    idx = torch.linspace(0, s.numel() - 1, min(n_bins, s.numel()),
                         device=s.device, dtype=torch.float64).long()
    return torch.unique(s[idx])


class StreamingAUROC:
    """AUROC over a billion pairs without storing them.

    Scores go into bins whose edges are quantiles of a sample, so the error is of
    order 1 / n_bins wherever the scores concentrate. Equal scores always share a
    bin, so ties (a constant gate, say) give exactly 0.5.
    """

    def __init__(self, sample: torch.Tensor, n_bins: int = 4096):
        self.edges = quantile_edges(sample, n_bins)
        # [query label][same-label?][bin]
        self.counts = torch.zeros(2, 2, self.edges.numel() + 1, dtype=torch.int64,
                                  device=self.edges.device)

    def update(self, score, same, query):
        nb = self.counts.shape[-1]
        code = torch.searchsorted(self.edges, score.contiguous())
        code = code + nb * (same.long() + 2 * query.long())
        self.counts += torch.bincount(code, minlength=4 * nb).view(2, 2, nb)

    def result(self) -> dict:
        c = self.counts.cpu().numpy()
        out = {"all": auroc_from_counts(c[:, 0].sum(0), c[:, 1].sum(0))}
        for q, name in enumerate(QUERY):
            out[name] = auroc_from_counts(c[q, 0], c[q, 1])
        return out


def row_auroc(score, valid, same):
    """Exact AUROC inside each row of (..., N); ties count half.

    Returns (auroc, defined); a row is defined when it has both kinds of key.
    """
    inf = torch.full_like(score, float("inf"))
    s = torch.where(valid, score, inf)
    srt = torch.sort(s, dim=-1)[0].contiguous()
    s = s.contiguous()
    lo = torch.searchsorted(srt, s)
    hi = torch.searchsorted(srt, s, right=True)
    rank = (lo + hi + 1).double() / 2                  # average 1-based rank
    pos, neg = valid & same, valid & ~same
    n_pos, n_neg = pos.sum(-1).double(), neg.sum(-1).double()
    u = (rank * pos).sum(-1) - n_pos * (n_pos + 1) / 2
    ok = (n_pos > 0) & (n_neg > 0)
    return torch.where(ok, u / (n_pos * n_neg).clamp_min(1), torch.zeros_like(u)), ok


# ----------------------------------------------------------------------- recording
class Recorder(nn.Module):
    """Stands in for ``HopMaskedMHA.sparse`` and keeps what the layer computed.

    Around a gate it calls the gate unchanged. For A (no sparse module) it does
    the same masked softmax as the baseline branch.
    """

    def __init__(self, inner=None):
        super().__init__()
        self.inner = inner
        self.last = None

    def probs(self, scores, allowed):
        rec = {"logit": scores}
        if self.inner is None:
            attn = F.softmax(scores.masked_fill(~allowed, float("-inf")), dim=-1)
            attn = torch.nan_to_num(attn, nan=0.0)
        else:
            attn = self.inner.probs(scores, allowed)
            # The gate's logit orders pairs exactly like p but does not saturate.
            rec["gate"] = self.inner.gate_logits(scores, allowed)
        rec["attention"], self.last = attn, (rec, allowed)
        return attn


def attach_recorders(model) -> list:
    from model_hop_masked_transformer import HopMaskedMHA

    recs = []
    for m in [m for m in model.modules() if isinstance(m, HopMaskedMHA)]:
        inner = m.sparse
        if inner is None:
            del m.sparse                # plain attribute -> registered submodule
        m.sparse = Recorder(inner)
        recs.append(m.sparse)
    return recs


# ---------------------------------------------------------------------------- main
class Accumulator:
    """All detection statistics over (layer, head) cells."""

    def __init__(self, n_layers, n_heads, kinds, sample, n_bins=4096):
        """``sample[kind][layer][head]``: scores used to place the bin edges."""
        self.L, self.H, self.kinds = n_layers, n_heads, kinds
        self.cell = {k: [[StreamingAUROC(sample[k][l][h], n_bins)
                          for h in range(n_heads)] for l in range(n_layers)]
                     for k in kinds}
        self.pool = {k: StreamingAUROC(
            torch.cat([x for row in sample[k] for x in row]), 4 * n_bins)
            for k in kinds}
        # within-query: [layer, head, query label] sums and counts
        self.rows = {k: np.zeros((n_layers, n_heads, 2, 2)) for k in kinds}
        # gate p: [layer, head, query label, same?] -> count, sum p, p < 0.1
        self.p = np.zeros((n_layers, n_heads, 2, 2, 3))
        self.pairs = np.zeros((n_layers, n_heads, 2, 2))

    def update(self, layer, rec, allowed, same, query):
        """rec[kind]: (B, H, N, N); allowed excludes the diagonal; same: (B, N, N)
        bool; query: (B, N) labels."""
        B, H, N, _ = allowed.shape
        qrow = query.bool()
        qpair = qrow.unsqueeze(-1).expand(B, N, N)
        for h in range(H):
            a = allowed[:, h]
            s, q = same[a], qpair[a]
            code = s.long() + 2 * q.long()
            self.pairs[layer, h] += torch.bincount(
                code, minlength=4).view(2, 2).cpu().numpy()
            for k in self.kinds:
                v = rec[k][:, h]
                self.cell[k][layer][h].update(v[a], s, q)
                self.pool[k].update(v[a], s, q)
                r, ok = row_auroc(v, a, same)
                for c in (0, 1):
                    m = ok & (qrow == bool(c))
                    self.rows[k][layer, h, c] += (r[m].sum().item(),
                                                  m.sum().item())
            if "gate" in rec:
                p = torch.sigmoid(rec["gate"][:, h][a]).double()
                for i, w in enumerate((None, p, (p < 0.1).double())):
                    self.p[layer, h, :, :, i] += torch.bincount(
                        code, weights=w, minlength=4).view(2, 2).cpu().numpy()

    # ---- summaries ----
    @staticmethod
    def _rows(x) -> dict:
        """x: (2 query labels, [sum, count])."""
        f = lambda v: float(v[0] / v[1]) if v[1] else float("nan")  # noqa: E731
        return {"all": f(x.sum(0)), QUERY[0]: f(x[0]), QUERY[1]: f(x[1])}

    @staticmethod
    def _p(x) -> dict:
        """x: (2 query labels, 2 same?, [n, sum p, n p<0.1])."""
        out = {}
        for name, v in (("all", x.sum(0)), (QUERY[0], x[0]), (QUERY[1], x[1])):
            n = np.maximum(v[:, 0], 1)
            out[name] = {"mean_p_cross": v[0, 1] / n[0], "mean_p_same": v[1, 1] / n[1],
                         "frac_low_cross": v[0, 2] / n[0],
                         "frac_low_same": v[1, 2] / n[1]}
        return out

    def result(self) -> dict:
        gate = "gate" in self.kinds
        cells = []
        for l in range(self.L):
            for h in range(self.H):
                n = self.pairs[l, h]
                cells.append({
                    "layer": l, "head": h, "pairs": int(n.sum()),
                    "cross_share": float(n[:, 0].sum() / max(n.sum(), 1)),
                    "auroc": {k: self.cell[k][l][h].result() for k in self.kinds},
                    "within_query": {k: self._rows(self.rows[k][l, h])
                                     for k in self.kinds},
                    **({"p": self._p(self.p[l, h])} if gate else {})})
        n = self.pairs.sum((0, 1))
        return {
            "pairs": int(n.sum()), "cross_share": float(n[:, 0].sum() / max(n.sum(), 1)),
            "auroc": {k: self.pool[k].result() for k in self.kinds},
            "within_query": {k: self._rows(self.rows[k].sum((0, 1)))
                             for k in self.kinds},
            **({"p": self._p(self.p.sum((0, 1)))} if gate else {}),
            "cells": cells}


def _forward(model, recs, batch, device, max_hops):
    """Forward one batch; yields per-layer records with i != j pairs only."""
    from torch_geometric.utils import to_dense_batch

    b, masks, node_mask = C.to_device(batch, device, max_hops)
    logits = model(b, masks, node_mask)[0]
    y, _ = to_dense_batch(b.y.view(-1).long(), b.batch)
    same = y.unsqueeze(-1) == y.unsqueeze(-2)
    off = ~torch.eye(y.shape[1], dtype=torch.bool, device=y.device)
    out = []
    for r in recs:
        rec, allowed = r.last
        out.append((rec, allowed & off))
        r.last = None
    return logits, b.y.view(-1).long(), y, same, out


@torch.no_grad()
def detect(result: dict, device, num_workers=4, sample_batches=4) -> dict:
    cfg = result["config"]
    K = cfg["model"]["max_hops"]
    _, _, loader = C.get_data(K, cfg["model"]["batch_size"], num_workers,
                              1.0, cfg["eval_fraction"])
    model = load_trained(result, device)
    hop_sets = model.head_hop_sets
    recs = attach_recorders(model)
    L, H = len(recs), len(hop_sets)
    kinds = (["gate"] if cfg["ib"]["attn_ib"] == "on" else []) + ["attention", "logit"]

    # Pass 1 (a few batches): a score sample per head, to place the bin edges.
    g = torch.Generator().manual_seed(0)
    sample = {k: [[[] for _ in range(H)] for _ in range(L)] for k in kinds}
    for i, batch in enumerate(loader):
        if i >= sample_batches:
            break
        for l, (rec, allowed) in enumerate(_forward(model, recs, batch, device, K)[4]):
            for h in range(H):
                for k in kinds:
                    v = rec[k][:, h][allowed[:, h]]
                    pick = torch.randint(0, max(v.numel(), 1), (20000,), generator=g)
                    sample[k][l][h].append(v[pick.to(v.device)] if v.numel() else v)
    sample = {k: [[torch.cat(x) if sum(t.numel() for t in x) else
                   torch.zeros(1, device=device) for x in row] for row in rows]
              for k, rows in sample.items()}

    # Pass 2: everything.
    acc = Accumulator(L, H, kinds, sample)
    preds, labels = [], []
    active = np.zeros((H, 2))
    for batch in loader:
        logits, y_flat, y, same, layers = _forward(model, recs, batch, device, K)
        preds.append(logits.argmax(-1).cpu())
        labels.append(y_flat.cpu())
        for l, (rec, allowed) in enumerate(layers):
            acc.update(l, rec, allowed, same, y)
        n = torch.bincount(batch[0].batch).double()
        active += np.stack([layers[0][1].sum((0, 2, 3)).double().cpu().numpy(),
                            np.full(H, float((n * (n - 1)).sum()))], 1)

    out = acc.result()
    share = active[:, 0] / active[:, 1]
    out["heads"] = [{
        "head": h,
        "hops": "global" if s is None else f"{min(x for x in s if x)}-{max(s)}"
        if any(s) else "self",
        "share_of_pairs_seen": float(share[h])} for h, s in enumerate(hop_sets)]
    for c in out["cells"]:
        c["hops"] = out["heads"][c["head"]]["hops"]
        c["sees_all"] = bool(share[c["head"]] > 0.999)
    out["recheck_test_acc"] = C.weighted_accuracy(
        torch.cat(preds).numpy(), torch.cat(labels).numpy())
    if cfg["ib"]["attn_ib"] == "on":
        out["gate_params"] = [{"scale": r.inner.ib_scale.tolist(),
                               "bias": r.inner.ib_bias.tolist()} for r in recs]
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--result", required=True, help="Result JSON of a finished run.")
    p.add_argument("--out", required=True)
    p.add_argument("--num_workers", type=int, default=4)
    args = p.parse_args()
    print(f"[env] {version_banner()} | physical GPU {C.physical_gpu()}", flush=True)
    if os.path.exists(args.out):
        print(f"[skip] {args.out} exists", flush=True)
        return 0
    res = C.read_json(args.result)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    out = detect(res, device, args.num_workers)
    if res["test_acc"] is not None and abs(out["recheck_test_acc"]
                                           - res["test_acc"]) > 1e-3:
        raise RuntimeError(f"test accuracy while recording "
                           f"({out['recheck_test_acc']:.4f}) does not match the "
                           f"run's ({res['test_acc']:.4f})")
    out = {"name": res["name"], "variant": res["variant"], "seed": res["seed"],
           "seconds": round(time.time() - t0, 1), **out}
    C.write_json(args.out, out)
    print(f"[done] {args.out} in {out['seconds']}s | AUROC "
          + " ".join(f"{k} {v['all']:.3f}" for k, v in out["auroc"].items()),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
