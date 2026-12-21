"""Noise detection on TEST graphs, from saved checkpoints. No training here.

Every pair (query i, key j) a head may attend to, i != j, is "cross" if exactly one
of the two nodes is a pattern node and "same" otherwise. Labels are read here and
nowhere else. Scores: the gate's keep-probability p_ij and the final attention
weight. The control is EXP 3's own softmax attention, from its checkpoint.

The statistics (AUROC pooled, per layer and head, by query type, and within each
query's neighbour set) are those of scripts/pattern_gate/detect.py.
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

from scripts.pattern_gate.detect import Accumulator  # noqa: E402
from scripts.pattern_gate_merw import exp3 as X, train as T  # noqa: E402
from scripts.struct_sparse.train_struct_sparse import _torch_load  # noqa: E402
from torch_compat import version_banner  # noqa: E402

CONTROL_TOL = 0.005      # the control must reproduce the logged 0.9020 this closely


def hop_label(hops, multihop) -> str:
    if multihop:
        return "all"
    if hops is None:
        return "global"
    h = [x for x in hops if x]
    return f"{min(h)}-{max(h)}" if h else "none"


def records(model, taps, batch, args):
    """Forward one batch -> logits, flat labels, dense labels, same, [(rec, allowed)]."""
    from torch_geometric.utils import to_dense_batch

    b, logits, _ = T.forward(model, batch, args.device, False)
    y, _ = to_dense_batch(b.y.view(-1).long(), b.batch)
    same = y.unsqueeze(-1) == y.unsqueeze(-2)
    off = ~torch.eye(y.shape[1], dtype=torch.bool, device=y.device)
    out = [(t.last[0], t.last[1] & off) for t in taps]
    for t in taps:
        t.last = None
    return logits, b, y, same, out


@torch.no_grad()
def measure(model, taps, loader, args, kinds, sample_batches=4) -> dict:
    model.eval()
    L, H = len(taps), args.num_heads
    g = torch.Generator().manual_seed(0)
    sample = {k: [[[] for _ in range(H)] for _ in range(L)] for k in kinds}
    for i, batch in enumerate(loader):              # a sample, to place bin edges
        if i >= sample_batches:
            break
        for l, (rec, allowed) in enumerate(records(model, taps, batch, args)[4]):
            for h in range(H):
                for k in kinds:
                    v = rec[k][:, h][allowed[:, h]]
                    if v.numel():
                        pick = torch.randint(0, v.numel(), (20000,), generator=g)
                        sample[k][l][h].append(v[pick.to(v.device)])
    zero = torch.zeros(1, device=args.device)
    sample = {k: [[torch.cat(x) if x else zero for x in row] for row in rows]
              for k, rows in sample.items()}

    acc = Accumulator(L, H, kinds, sample)
    logits_all, y_all = [], []
    seen, total = np.zeros((L, H)), 0.0
    for batch in loader:
        logits, b, y, same, layers = records(model, taps, batch, args)
        logits_all.append(logits.cpu())
        y_all.append(b.y.view(-1).cpu())
        n = torch.bincount(b.batch).double()
        total += float((n * (n - 1)).sum())
        for l, (rec, allowed) in enumerate(layers):
            acc.update(l, rec, allowed, same, y)
            seen[l] += allowed.sum((2, 3)).sum(0).double().cpu().numpy()
    out = acc.result()
    for c in out["cells"]:
        l, h = c["layer"], c["head"]
        hops = None if model.multihop_attn else model.per_layer_hop_sets[l][h]
        c["hops"] = hop_label(hops, model.multihop_attn)
        c["share_of_pairs_seen"] = float(seen[l, h] / total)
    out["test"] = T.metrics(torch.cat(logits_all).numpy(), torch.cat(y_all).numpy())
    return out


def detect_gate(result: dict, device, num_workers=4) -> dict:
    cfg = result["config"]
    args, (_, _, te), _, model, taps = T.build(cfg, device, num_workers, record=True)
    blob = _torch_load(result["checkpoint"], device)
    if blob["config"] != cfg:
        raise RuntimeError(f"{result['checkpoint']} belongs to another configuration")
    model.load_state_dict(blob["model"])
    out = measure(model, taps, te, args, ["gate", "attention"])
    # Detection runs in float32; training may have used bf16.
    if abs(out["test"]["acc"] - result["test"]["acc"]) > 2e-3:
        raise RuntimeError(f"test accuracy while recording ({out['test']['acc']:.4f}) "
                           f"does not match the run's ({result['test']['acc']:.4f})")
    out["gate_params"] = [{"scale": t.sparse.ib_scale.tolist(),
                           "bias": t.sparse.ib_bias.tolist()} for t in taps]
    return out


def detect_control(exp3: dict, device, num_workers=4, eval_fraction=1.0) -> dict:
    cfg = {"exp3": exp3, "seed": exp3["seed"], "gate": {"attn_ib": "off"},
           "train_fraction": 1.0, "eval_fraction": eval_fraction}
    args, (_, _, te), _, model, taps = T.build(cfg, device, num_workers, record=True)
    model.load_state_dict(X.read_ckpt(exp3["ckpt"])["model"])
    out = measure(model, taps, te, args, ["attention"])
    out["reproduces_log"] = bool(abs(out["test"]["acc"] - X.TEST) <= CONTROL_TOL)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--result", help="Result JSON of a finished B2 run.")
    p.add_argument("--control", help="exp3 JSON: measure EXP 3's softmax attention.")
    p.add_argument("--out", required=True)
    p.add_argument("--eval_fraction", type=float, default=1.0, help="With --control.")
    p.add_argument("--num_workers", type=int, default=4)
    a = p.parse_args()
    print(f"[env] {version_banner()} | physical GPU {C.physical_gpu()}", flush=True)
    if os.path.exists(a.out):
        print(f"[skip] {a.out} exists", flush=True)
        return 0
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    if a.control:
        out = detect_control(C.read_json(a.control), device, a.num_workers,
                             a.eval_fraction)
        out["name"] = "EXP3_softmax"
    else:
        res = C.read_json(a.result)
        out = detect_gate(res, device, a.num_workers)
        out.update(name=res["name"], seed=res["seed"])
    out["seconds"] = round(time.time() - t0, 1)
    C.write_json(a.out, out)
    print(f"[done] {out['name']} in {out['seconds']}s | test acc {out['test']['acc']:.4f} "
          "| within-query AUROC " + " ".join(
              f"{k} {v['all']:.3f}" for k, v in out["within_query"].items()), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
