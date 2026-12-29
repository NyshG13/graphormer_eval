"""Fingerprint of one checkpoint: re-evaluate it unchanged, then with each channel off.

    FP_CODE=<exported code> python fp_evaluate.py --dataset struct --ckpt A_s0.pt --out R.json

Run from the folder that holds ./data (and ./features for Cora). Finished settings are
kept in <out>.partial, so a stopped run continues. Exit code 3: the unchanged model did
not give its recorded score.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.environ["FP_CODE"]
sys.path[:] = [CODE, HERE] + [p for p in sys.path if os.path.abspath(p or ".") not in (HERE, CODE)]

import numpy as np  # noqa: E402
import torch  # noqa: E402

if not hasattr(torch.serialization, "add_safe_globals"):      # torch 1.13; not needed there
    torch.serialization.add_safe_globals = lambda *_: None

import fp_adapters as A  # noqa: E402
from fp_engine import MSG, Engine  # noqa: E402

SHUFFLES = 3
NOT_REPRODUCED = 3
VERSION = 2                    # of the rows; the driver redoes older results


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


class Runner:
    def __init__(self, setup, device, limit=0):
        self.s, self.device = setup, device
        setup.model.eval()
        self.batches = []
        for i, b in enumerate(setup.loader):
            if limit and i >= limit:
                break
            b = list(b)
            if b[1].dim() == 4:                       # one-hot hop masks -> small index
                idx = b[1].argmax(1).to(torch.int16)
                idx[~b[1].bool().any(1)] = -1
                b[1] = idx
            self.batches.append(b)
        self.x = [b[0].x for b in self.batches]
        self.y = np.concatenate([b[0].y.numpy() for b in self.batches])

    @torch.no_grad()
    def logits(self, xs=None):
        out = []
        cuda = str(self.device).startswith("cuda")
        for i, b in enumerate(self.batches):
            g = copy.copy(b[0])                       # .to() changes a graph in place
            if xs is not None:
                g.x = xs[i]
            g, masks, nm, paths = self.s.move((g,) + tuple(b[1:]), self.device)
            if paths is not None:
                g.path_data = paths
            with (torch.autocast("cuda", dtype=torch.bfloat16) if self.s.amp and cuda
                  else contextlib.nullcontext()):
                out.append(self.s.model(g, masks, nm)[0])
        return torch.cat(out).float().cpu().numpy()

    def score(self, xs=None):
        return self.s.score(self.logits(xs), self.y)

    def shuffled(self, seed, cols=None):
        """Node features dealt out again over all nodes of the test graphs."""
        x = torch.cat(self.x)
        perm = torch.from_numpy(np.random.RandomState(seed).permutation(len(x))).long()
        new = x.clone()
        if cols is None:
            new = x[perm]
        else:
            new[:, cols] = x[perm][:, cols]
        return list(new.split([len(v) for v in self.x]))

    def text(self, cols, how):
        x = torch.cat(self.x).clone()
        x[:, cols] = 0 if how == "zero" else x[:, cols].mean(0, keepdim=True)
        return list(x.split([len(v) for v in self.x]))


def plan(engine, setup):
    """[(row name, channels)] of this model, in table order."""
    rows = [(f"heads: {g}", [f"head:{h}" for h in hs])
            for g, hs in engine.head_groups().items()]
    mass = engine.summary()["attention_mass"]
    glob = bool(engine.is_global.any())
    for b in MSG:
        if b == "global":
            if glob:
                rows.append(("messages: global head(s)", ["msg:global"]))
        elif sum(m for m, g in zip(mass[b], engine.is_global.tolist()) if not g) > 0:
            rows.append((f"messages: {b}", [f"msg:{b}"]))
    rows.append(("all messages between nodes",
                 [f"msg:{b}" for b in MSG if b != "self"] + sorted(engine.present & {"gcn"})))
    names = {"path": "path term, whole", "path_content": "path term, content only",
             "edge": "edge features (in the path term)", "edge_bias": "edge bias",
             "rwse": "RWSE", "rrwp": "RRWP", "gcn": "2-hop GCN branch",
             "node": "node features"}
    rows += [(t, [c]) for c, t in names.items() if c in engine.present]
    rows += [(f"head {h}", [f"head:{h}"]) for h in range(engine.H)]
    every = [f"head:{h}" for h in range(engine.H)] + sorted(engine.present - {
        "path_content", "edge"})
    rows.append(("everything off", every))
    return rows


def run(a) -> int:
    t0 = time.time()
    spec = A.DATASETS[a.dataset]
    setup = A.BUILD[a.dataset](a.ckpt, a.device, a.workers)
    r = Runner(setup, a.device, a.limit)
    open(a.out + ".ready", "w").close()              # the driver: data loaded, caches built
    base = r.score()
    diff = None if setup.recorded is None else base - setup.recorded
    ok = diff is not None and abs(diff) <= spec["tol"]
    print(f"unchanged model: {spec['metric']} {base:.5f} | recorded {setup.recorded} | "
          f"{'reproduced' if ok else 'NOT REPRODUCED'}", flush=True)
    if not ok and not a.limit:
        write_json(a.out + ".mismatch", {"score": base, "recorded": setup.recorded,
                                         "rev": a.rev, "ckpt": a.ckpt})
        return NOT_REPRODUCED

    eng = Engine(setup.model)
    if abs(r.score() - base) > 1e-6:
        raise RuntimeError("the switching code changes the model with nothing off")
    with eng.collect():
        r.logits()
    part = a.out + ".partial"
    done = {}
    if os.path.exists(part):
        with open(part) as f:
            p = json.load(f)
        done = p["scores"] if abs(p["base"] - base) <= 1e-6 and p["limit"] == a.limit else {}

    def record(row, how, fn):
        k = f"{row}|{how}"
        if k not in done:
            t = time.time()
            done[k] = fn()
            write_json(part, {"base": base, "limit": a.limit, "scores": done})
            print(f"  {row:<36} {how:<8} {done[k]:.5f}  ({done[k] - base:+.5f}, "
                  f"{time.time() - t:.1f}s)", flush=True)

    def off(channels, how):
        def f():
            with eng.switched_off({c: how for c in channels}):
                return r.score()
        return f

    rows = plan(eng, setup)
    for row, channels in rows:
        for how in ("zero", "mean"):
            record(row, how, off(channels, how))
    record("node features", "shuffle", lambda: float(np.mean(
        [r.score(r.shuffled(s)) for s in range(SHUFFLES)])))
    for name, cols in setup.text_parts.items():
        for how in ("zero", "mean"):
            record(name, how, lambda: r.score(r.text(cols, how)))
        record(name, "shuffle", lambda: float(np.mean(
            [r.score(r.shuffled(s, cols)) for s in range(SHUFFLES)])))
    summary = eng.summary()
    eng.close()
    if abs(r.score() - base) > 1e-6:
        raise RuntimeError("the model did not return to its unchanged state")
    write_json(a.out, {
        "version": VERSION, "dataset": a.dataset, "ckpt": os.path.basename(os.path.dirname(a.ckpt)) + "/"
        + os.path.basename(a.ckpt), "rev": a.rev, "seed": a.seed, "metric": spec["metric"],
        "higher": spec["higher"], "base": base, "recorded": setup.recorded,
        "trivial": setup.trivial(r.y), "scores": done, "summary": summary,
        "limit": a.limit, "device": str(a.device), "torch": torch.__version__,
        "seconds": round(time.time() - t0, 1)})
    os.remove(part)
    print(f"done in {time.time() - t0:.0f}s", flush=True)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=sorted(A.DATASETS))
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rev", default="")
    p.add_argument("--device", default="cpu")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=0, help="Test batches (0 = all; --quick).")
    return run(p.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
