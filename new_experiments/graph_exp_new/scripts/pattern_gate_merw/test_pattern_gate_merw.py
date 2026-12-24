"""CPU tests (tiny graphs, no download, no GPU).

    python scripts/pattern_gate_merw/test_pattern_gate_merw.py          all groups
    python scripts/pattern_gate_merw/test_pattern_gate_merw.py gate     one group
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"      # before torch: these are CPU tests
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from scripts.pattern_gate import common as C  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from scripts.pattern_gate_merw import (  # noqa: E402
    detect as D, exp3 as X, gate as G, report as R, train as T,
)
from scripts.struct_sparse.quiet import install_loader_filter  # noqa: E402
from scripts.struct_sparse.scratch import scratch_dir  # noqa: E402
from scripts.struct_sparse.sparse_attn import (  # noqa: E402
    SparseAttnConfig, ib_penalty, rate_at_epoch, set_ib_epoch,
)
from torch_compat import version_banner  # noqa: E402

FAILED, COUNT = [], [0]
IB = SparseAttnConfig(attn_ib="on", ib_r_final=0.3, ib_r_epochs=30)
SMALL = ["--dataset", "PATTERN", "--use_merw", "--merw_feature_type", "node",
         "--hidden_dim", "16", "--num_heads", "4", "--num_layers", "2", "--max_hops", "3",
         "--batch_size", "8", "--max_epochs", "3", "--merw_num_paths", "4",
         "--num_workers", "0", "--dist_mask_workers", "1"]


def check(name, ok, detail=""):
    COUNT[0] += 1
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""),
          flush=True)
    if not ok:
        FAILED.append(name)


def raises(fn, exc=Exception, text=""):
    try:
        fn()
    except exc as e:
        return text in str(e)
    return False


# ---------------------------------------------------------------------- fixtures
def write_dataset(work):
    """A tiny PATTERN_v2.pt, so the real loader, distance and MERW code runs."""
    d = os.path.join(work, "data", "PATTERN", "raw")
    os.makedirs(d, exist_ok=True)
    rng, out = np.random.RandomState(0), []
    for n_graphs in (40, 16, 16):
        gs = []
        for _ in range(n_graphs):
            n = int(rng.randint(14, 24))
            y = (rng.rand(n) < 0.3).astype(np.int64)
            y[:2] = (0, 1)
            adj = np.triu(rng.rand(n, n) < np.where(y[:, None] == y[None], .6, .2), 1)
            adj[np.arange(n - 1), np.arange(1, n)] = True
            ei = np.stack(np.nonzero(adj | adj.T)).astype(np.int64)
            gs.append({"x": torch.eye(3)[torch.from_numpy(rng.randint(0, 3, n)).long()],
                       "edge_index": torch.from_numpy(ei), "y": torch.from_numpy(y)})
        out.append(gs)
    torch.save(tuple(out), os.path.join(d, "PATTERN_v2.pt"))


def fake_exp3(work):
    """Run the real training script for 3 epochs, then give its log and checkpoint
    EXP 3's epoch and accuracies. Returns (log, checkpoint, original log text)."""
    write_dataset(work)
    env = dict(os.environ, PYTHONPATH=C.EXP_DIR, PYTHONIOENCODING="utf-8",
               OMP_NUM_THREADS="2")
    # torch 1.13 refuses the script's (disabled) bf16 autocast without a GPU.
    shim = ("import contextlib, sys, torch, train_hop_masked_light as t; "
            "torch.autocast = lambda *a, **k: contextlib.nullcontext(); t.main()")
    p = subprocess.run([sys.executable, "-c", shim,
                        *SMALL, "--save_dir", "ck"], cwd=work, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    text = p.stdout.decode("utf-8", "replace")
    if p.returncode:
        raise RuntimeError(text[-3000:])
    log = os.path.join(work, X.LOG_NAME)
    with open(log, "w", encoding="utf-8") as f:
        f.write(re.sub(r"BEST: val Acc \S+ \| test Acc \S+ \(epoch \d+\)",
                       "BEST: val Acc 0.9006 | test Acc 0.9020 (epoch 58)", text))
    ckpt = os.path.join(work, "ck", "best_PATTERN.pt")
    blob = X._torch_load(ckpt, "cpu")
    blob.update(best_epoch=58, best_val=0.90061, best_test=0.90197)
    torch.save(blob, ckpt)
    return log, ckpt, text


def batch_of(work, seed=0, n=3):
    from data import (_compute_dist_matrix_single, _compute_merw_single,
                      collate_with_dist_masks)
    from torch_geometric.data import Data

    raw = X._torch_load(os.path.join(work, "data", "PATTERN", "raw", "PATTERN_v2.pt"),
                        "cpu")[0]
    items = []
    for g in raw[seed:seed + n]:
        key = (g["x"].shape[0], g["edge_index"].numpy())
        items.append((Data(**g), _compute_dist_matrix_single(key),
                      _compute_merw_single(key, num_paths=4)))
    return collate_with_dist_masks(items, max_hops=40, dist_as_index=True, use_merw=True)


def model_for(rev="current", taps=False, cfg=None, record=False, **kw):
    mod = X.model_module(rev)
    torch.manual_seed(0)
    base = dict(hidden_dim=16, num_heads=4, num_layers=2, dropout=0.2, max_hops=3,
                output_dim=2, task_level="node", dataset_name="PATTERN", node_feat_dim=3,
                edge_feat_dim=1, use_merw=True, merw_num_paths=4)
    m = mod.HopMaskedTransformerModel(**dict(base, **kw))
    return (m, G.attach(m, mod, cfg, record)) if taps else m


def run(m, batch):
    b, dist, nm, mp, md = batch
    dm = (dist.unsqueeze(1) == torch.arange(m.max_hops).view(1, -1, 1, 1)).float()
    return m(b, dm, nm, merw_paths=mp, merw_dists=md)[0]


# ------------------------------------------------------------------------- groups
def test_gate(tmp):
    print("gate: attached to EXP 3's own model code")
    write_dataset(tmp)
    batch = batch_of(tmp)
    variants = [("current", {}), ("current", dict(dynamic_cross_hop=True)),
                ("current", dict(multihop_attn=True)), ("current", dict(max_hops=40)),
                ("current", dict(multihop_attn=True, mask_type="adj_power")),
                ("c9ac1ea", dict(dynamic_cross_hop=True)), ("9a663b3", {}),
                ("9a663b3", dict(multihop_attn=True))]
    ok, rows_ok = True, True
    for rev, kw in variants:
        plain = model_for(rev, **kw)
        m, taps = model_for(rev, taps=True, record=True, **kw)
        for train in (False, True):
            plain.train(train), m.train(train)
            torch.manual_seed(1)
            a = run(plain, batch)
            torch.manual_seed(1)
            ok &= torch.equal(a, run(m, batch))
        run(m.eval(), batch)
        if not kw.get("multihop_attn"):
            s = taps[0].last[0]["attention"].sum(-1)[batch[2].unsqueeze(1)
                                                     .expand(-1, 4, -1)]
            rows_ok &= bool(torch.allclose(s, torch.ones_like(s), atol=1e-5))
    check("without a gate the hook changes nothing, bitwise, train and eval", ok,
          f"{len(variants)} model variants, 3 code revisions")
    check("the recorded attention is the real one (rows sum to 1)", rows_ok)

    a, (b, taps) = model_for(), model_for(taps=True, cfg=IB)
    sa, sb = a.state_dict(), b.state_dict()
    check("the gate leaves EXP 3's initialisation untouched and is saved with the model",
          all(torch.equal(sa[k], sb[k]) for k in sa)
          and {k for k in sb if k not in sa} == {
              f"layers.{i}.attn.sparse.{n}" for i in range(2)
              for n in ("ib_scale", "ib_bias", "progress")})
    from optim_utils import split_parameter_groups
    nodecay = {id(p) for p in split_parameter_groups(list(b.named_parameters()))[1]}
    check("the gate's parameters get no weight decay",
          all(id(p) in nodecay for t in taps for p in t.sparse.parameters()))

    # Same numbers as the B2 implementation of the pattern-gate branch.
    F = torch.nn.functional
    s0 = taps[0].sparse
    with torch.no_grad():
        s0.ib_scale.normal_()
    scores = torch.randn(2, 4, 9, 9)
    allowed = torch.rand(2, 4, 9, 9) < 0.7
    allowed |= torch.eye(9, dtype=torch.bool)
    masked = scores.masked_fill(~allowed, float("-inf"))
    same = True
    for train in (False, True):
        s0.train(train)
        torch.manual_seed(3)
        want, pen = s0.probs(masked, allowed), s0.ib_penalty
        torch.manual_seed(3)
        taps[0].begin()
        got = taps[0].softmax(masked, F)
        taps[0].end()
        same &= torch.allclose(want, got, atol=1e-7) and torch.allclose(pen, s0.ib_penalty)
    check("single-hop attention: identical to the pattern-gate B2 formula", same)

    ok = True
    for kw in ({}, dict(multihop_attn=True)):
        m, taps = model_for(taps=True, cfg=IB, record=True, **kw)
        with torch.no_grad():
            for t in taps:
                t.sparse.ib_bias.fill_(-30.0)            # close every gate
        run(m.eval(), batch)
        att, allow = taps[0].last[0]["attention"], taps[0].last[1]
        eye = torch.eye(att.shape[-1], dtype=torch.bool)
        if not kw:
            ok &= bool((att.diagonal(dim1=-2, dim2=-1)[
                batch[2].unsqueeze(1).expand(-1, 4, -1)] > 0.99).all())
        ok &= bool((torch.sigmoid(taps[0].last[0]["gate"][allow & ~eye]) < 1e-6).all())
        ok &= bool(torch.isfinite(run(m, batch)).all())
    check("the self entry is never gated: with every gate closed a node keeps itself", ok)

    # Two code paths of multi-hop attention must sample one mask per pair.
    m, taps = model_for(taps=True, cfg=IB, multihop_attn=True, dropout=0.0)
    outs = []
    for grouped in (True, False):
        for layer in m.layers:
            layer.attn.grouped_softmax = grouped
        torch.manual_seed(5)
        outs.append((run(m.train(), batch), ib_penalty(m)))
    check("multi-hop attention shares one sampled mask per pair over all hop views",
          torch.allclose(outs[0][0], outs[1][0], atol=1e-5)
          and torch.allclose(outs[0][1], outs[1][1], atol=1e-6))

    m, taps = model_for(taps=True, cfg=IB)
    set_ib_epoch(m, 15)
    (run(m.train(), batch).sum() + ib_penalty(m)).backward()
    check("task loss and penalty both train the gate",
          all(t.sparse.ib_scale.grad.abs().sum() > 0
              and t.sparse.ib_bias.grad.abs().sum() > 0 for t in taps))
    m.eval()
    x, p = run(m, batch), ib_penalty(m).item()
    batch[0].y = 1 - batch[0].y
    check("labels never reach the model or the gate",
          torch.equal(x, run(m, batch)) and p == ib_penalty(m).item())
    r = [rate_at_epoch(IB, e) for e in range(100)]
    check("r falls from 0.9 to 0.3 by epoch 30 and stays",
          r[0] == 0.9 and abs(r[30] - 0.3) < 1e-12 and max(r[30:]) - min(r[30:]) < 1e-12)

    # What the older revisions do differently (why EXP 3's own code is used).
    new, old = model_for("current"), model_for("9a663b3")
    dm = (batch[1].unsqueeze(1) == torch.arange(3).view(1, -1, 1, 1)).float()
    check("a head without hops sees only itself now, but was global in the first MERW "
          "revision", not new._build_per_head_mask(dm)[:, 2].all()
          and bool(old._build_per_head_mask(dm)[:, 2].all()))


def test_exp3(tmp):
    print("exp3: recovering the configuration")
    log, ckpt, text = fake_exp3(tmp)
    for k in ("EXP3_LOG", "EXP3_CKPT", "EXP3_ARGS", "EXP3_REV"):
        os.environ.pop(k, None)
    e = X.resolve(X.locate([tmp]))
    want = ast.literal_eval(next(l for l in text.splitlines() if l.startswith("{'")))
    check("log and checkpoint are found and give every argument exactly",
          e["log"] == os.path.realpath(log) and e["ckpt"] == os.path.realpath(ckpt)
          and all(e["args"][k] == v for k, v in want.items() if k not in X.RUNTIME)
          and e["revision"] == "current")
    check("the checkpoint alone is enough",
          X.resolve({"log": None, "ckpt": ckpt})["args"] == e["args"])

    blob = X._torch_load(ckpt, "cpu")
    other = os.path.join(tmp, "other", "best_PATTERN.pt")
    os.makedirs(os.path.dirname(other))
    torch.save(dict(blob, best_test=0.85), other)
    check("another PATTERN run's best_PATTERN.pt is rejected", X.read_ckpt(other) is None)
    torch.save(dict(blob, args=dict(blob["args"], lr=0.5)), other)
    check("a log and a checkpoint that disagree are refused",
          raises(lambda: X.resolve({"log": log, "ckpt": other}), X.Exp3Missing, "lr"))
    empty = os.path.join(tmp, "empty")
    os.makedirs(empty)
    check("nothing found: it stops and says what to copy, it does not guess",
          raises(lambda: X.resolve(X.locate([empty])), X.Exp3Missing, "EXP3_LOG="))

    def log_with(drop=(), **add):
        a = {k: v for k, v in want.items() if k not in drop}
        p = os.path.join(tmp, "variant.log")
        with open(p, "w", encoding="utf-8") as f:
            f.write(f"{dict(a, **add)}\nBEST: val Acc 0.9006 | test Acc 0.9020 "
                    f"(epoch 58)\n")
        return {"log": p, "ckpt": None}
    revs = [(X._A, "c9ac1ea"), (X._B, "792aa6c"), (X._C, "9f94fd5"), (X._D, "9a663b3")]
    got = [X.resolve(log_with(drop)) for drop, _ in revs]
    check("the argument list identifies the code revision",
          [g["revision"] for g in got] == [r for _, r in revs])
    ok = True
    for drop, rev in revs:
        src = subprocess.run(["git", "show", f"{rev}:./train_hop_masked_light.py"],
                             cwd=C.EXP_DIR, stdout=subprocess.PIPE).stdout.decode()
        ok &= (set(re.findall(r'add_argument\("--(\w+)"', src))
               == set(want) - set(drop) - set(getattr(X, "_NEW", ())))
    check("and those lists match the scripts in git history", ok)
    check("older revisions keep their schedule: cosine over max_epochs",
          all(g["args"]["lr_scheduler"] == "cosine"
              and g["args"]["cosine_epochs"] == want["max_epochs"] for g in got))
    check("an argument this repository never had is refused",
          raises(lambda: X.resolve(log_with(secret_flag=1)), X.Exp3Missing, "secret_flag"))

    os.chdir(tmp)
    model = X.build(e, 0, "cpu", 0)[3]
    check("the rebuilt model loads EXP 3's checkpoint strictly",
          model.load_state_dict(blob["model"]).missing_keys == [])
    check("a different parameter count than the log's is refused",
          raises(lambda: X.build(dict(e, n_params="9.999M"), 0, "cpu", 0),
                 X.Exp3Missing, "not the same model"))
    old = X.build(dict(got[3], n_params=None), 0, "cpu", 0)[4]
    check("an old configuration builds with the old code", "9a663b3" in old.__name__)

    # EXP 3's own first epoch, reproduced through this trainer with the gate off.
    cfg = {"exp3": e, "seed": 0, "gate": {"attn_ib": "off"}, "train_fraction": 1.0,
           "eval_fraction": 1.0}
    args, (tr, va, _), task, model, _ = T.build(cfg, "cpu", 0)
    opt, sch, _ = T.TL.build_optimizer_and_schedulers(model, args, len(tr), True)
    iter(va)                    # the script's start-up diagnostics draw one loader seed
    loss, m = T.run_epoch(model, tr, task, args, 0.0, opt, sch)[:2]
    line = next(l for l in text.splitlines() if l.startswith("epoch 000"))
    logged = re.search(r"train loss (\S+) Acc (\S+)", line).groups()
    check("gate off: the first epoch reproduces train_hop_masked_light.py's log",
          (f"{loss:.4f}", f"{m['acc']:.4f}") == logged, f"loss {loss:.4f}, log {logged[0]}")


def test_detect(tmp):
    print("detect: AUROC and verdict")
    write_dataset(tmp)
    m, taps = model_for(taps=True, cfg=IB, record=True)
    batches = [batch_of(tmp, s) for s in (0, 3, 6, 9)]
    args = T.TL.build_parser().parse_args(["--num_heads", "4", "--device", "cpu"])
    original = D.records

    def with_gate(fn):
        def rec(*a):
            logits, b, y, same, out = original(*a)
            return logits, b, y, same, [(dict(r, gate=fn(r["gate"], same, y)), al)
                                        for r, al in out]
        D.records = rec
        try:
            return D.measure(m, taps, batches, args, ["gate", "attention"])
        finally:
            D.records = original
    sep = with_gate(lambda g, same, y: torch.where(same.unsqueeze(1), 3.0, -5.0)
                    .expand_as(g).contiguous())
    check("p that separates the pairs perfectly: AUROC 1 everywhere",
          all(v == 1.0 for v in sep["auroc"]["gate"].values())
          and all(abs(v - 1) < 1e-12 for v in sep["within_query"]["gate"].values())
          and sep["p"]["all"]["frac_low_cross"] == 1.0
          and sep["p"]["all"]["frac_low_same"] == 0.0)
    torch.manual_seed(0)
    rnd = with_gate(lambda g, same, y: torch.randn_like(g))
    check("random p: about 0.5", all(abs(v - .5) < .04 for d in ("auroc", "within_query")
                                     for v in rnd[d]["gate"].values()),
          f"{rnd['within_query']['gate']['all']:.3f}")
    # p depends on the query only: majority-label queries get a high p.
    q = with_gate(lambda g, same, y: (1.0 - y.float()).unsqueeze(1).unsqueeze(-1)
                  .expand_as(g).contiguous())
    check("a query-level effect inflates the pooled AUROC, not the within-query one",
          q["auroc"]["gate"]["all"] > 0.6
          and abs(q["within_query"]["gate"]["all"] - 0.5) < 1e-12,
          f"pooled {q['auroc']['gate']['all']:.3f}")
    n = sum(int(k * (k - 1)) for b in batches for k in torch.bincount(b[0].batch).tolist())
    cell = [c for c in sep["cells"] if c["layer"] == 0]
    check("pairs exclude self, and each head's hop range is reported",
          sum(c["pairs"] for c in cell if c["head"] < 2) <= n
          and [c["hops"] for c in cell] == ["1-1", "2-2", "none", "none"])

    def det(seed, w):
        return {"seed": seed, "within_query": {"gate": {"all": w}},
                "p": {"all": {"mean_p_cross": .2, "mean_p_same": .5}}}

    def runs(acc, weighted=.8):
        return [{"seed": s, "test": {"acc": acc, "weighted_acc": weighted}}
                for s in (0, 1)]

    def ctl(w, ok=True):
        return {"within_query": {"attention": {"all": w}}, "reproduces_log": ok,
                "test": {"acc": .902 if ok else .8}}

    def say(a, b, c=None, acc=.902):
        return " ".join(R.verdict(runs(acc), [det(0, a), det(1, b)], c))
    check("verdict: yes needs both seeds at 0.70 and to be above the control",
          "noise: yes" in say(.75, .70, ctl(.55)) and "partially" in say(.75, .69, ctl(.5))
          and "partially" in say(.75, .75, ctl(.72)))
    check("verdict: 0.55 to 0.70 is partial, below is no",
          "partially" in say(.60, .55) and "noise: no" in say(.80, .54))
    check("verdict: a missing or unfaithful control is stated and not used",
          "no softmax control" in say(.75, .75)
          and "not used as a control" in say(.75, .75, ctl(.9, False))
          and "noise: yes" in say(.75, .75, ctl(.9, False)))
    check("verdict: accuracy may drop by one point at most",
          "is kept" in say(.6, .6, acc=.8921) and "drops" in say(.6, .6, acc=.8915))
    check("verdict: a model that did not learn is flagged first",
          "did not learn" in R.verdict(runs(.82, .5), [det(0, .5), det(1, .5)], None)[0]
          and "did not learn" not in say(.5, .5))
    check("verdict: one seed is provisional",
          "provisional" in " ".join(R.verdict(runs(.9)[:1], [det(0, .8)], None)))


def test_train(tmp):
    print("train: schedule, stopping, budget, resume")
    write_dataset(tmp)
    os.chdir(tmp)
    ns = vars(T.TL.build_parser().parse_args(SMALL))
    e = {"args": {k: v for k, v in ns.items() if k not in X.RUNTIME}, "seed": 0,
         "revision": "current", "n_params": None, "source": "test", "log": None,
         "ckpt": None, "epoch_s": None, "epochs": None}
    C.write_json("exp3.json", e)

    def go(name, *extra, patience=None):
        if patience is not None:
            C.write_json("exp3.json", dict(e, args=dict(e["args"], patience=patience)))
        return T.train(T.build_parser().parse_args(
            ["--exp3", "exp3.json", "--name", name, "--out", f"o/{name}.json", "--ckpt",
             f"c/{name}.pt", "--pred", f"p/{name}", "--num_workers", "0", *extra]))
    d = T.build_parser().parse_args(["--exp3", "x", "--name", "x", "--out", "x",
                                     "--ckpt", "x", "--pred", "x"])
    check("defaults are the requested ones",
          (d.attn_ib, d.ib_beta, d.ib_r, d.ib_r_final, d.ib_r_epochs, d.min_epochs,
           d.select_from) == ("on", 1.0, 0.9, 0.3, 30, 40, 30))
    cfg = T.run_config(d, dict(e, args=dict(e["args"], max_epochs=500)))
    check("EXP 3's arguments go through unchanged",
          cfg["exp3"]["args"] == dict(e["args"], max_epochs=500)
          and (cfg["min_epochs"], cfg["select_from"]) == (40, 30))

    flags = ("--ib_r_epochs", "2", "--select_from", "2", "--min_epochs", "4")
    whole = go("whole", *flags, "--max_epochs", "5")
    part = go("split", *flags, "--max_epochs", "5", "--stop_after_epochs", "2")
    C.write_json("exp3.json", dict(e, source="found elsewhere", ckpt="/new/path"))
    again = go("split", *flags, "--max_epochs", "5")
    keys = ("val_loss", "val_acc", "train_loss", "r", "lr")
    check("an interrupted run resumes on the same trajectory", part is None and all(
        [x[k] for k in keys] == [y[k] for k in keys]
        for x, y in zip(whole["history"], again["history"])) and len(again["history"]) == 5)
    check("the target rate follows the epochs",
          [round(h["r"], 3) for h in whole["history"]] == [.9, .6, .3, .3, .3])
    z = np.load("p/whole_test.npz")
    check("val and test predictions are saved and match the reported accuracy",
          abs(((z["prob_pattern"] > .5) == z["label"]).mean() - whole["test"]["acc"]) < .01
          and z["graph_sizes"].sum() == len(z["label"])
          and os.path.exists("p/whole_val.npz"))

    real, T.metrics = T.metrics, lambda *_: {"acc": .5, "weighted_acc": .5}
    try:
        stuck = go("stuck", "--ib_r_epochs", "2", "--select_from", "2", "--min_epochs",
                   "6", "--max_epochs", "9", patience=1)
    finally:
        T.metrics = real
    check("early stopping waits for min_epochs, and the checkpoint is from after the "
          "schedule", (stuck["epochs_run"], stuck["stopped_by"], stuck["best_epoch"])
          == (6, "early_stopping", 2))
    cut = go("cut", "--max_epochs", "9", "--max_hours", "1e-7")
    check("the GPU-hour cap stops a run, which still saves and is flagged",
          cut["epochs_run"] == 1 and cut["stopped_by"] == "gpu_hour_budget"
          and not cut["schedule_finished"] and os.path.exists("c/cut.pt"))
    det = D.detect_gate(whole, "cpu", 0)
    check("detection reloads the checkpoint and reproduces the run's test accuracy",
          det["test"]["acc"] == whole["test"]["acc"] and len(det["cells"]) == 8)


def _run_sh(tmp):
    """sh(*args, **env) -> (exit code, output), on tiny graphs."""
    log, ckpt, _ = fake_exp3(tmp)
    env = dict(os.environ, PATTERN_GATE_CPU="1", PATTERN_GATE_NO_PUSH="1",
               PATTERN_GATE_ROOT=tmp + "/out", PATTERN_GATE_WORKDIR=tmp, EXP3_LOG=log,
               EXP3_CKPT=ckpt, PATTERN_GATE_PYTHON=sys.executable.replace(os.sep, "/"),
               PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="2")

    def sh(*args, **extra):
        p = subprocess.run(["bash", "scripts/pattern_gate_merw/run.sh", *args],
                           cwd=C.EXP_DIR, env=dict(env, **extra), stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT)
        return p.returncode, p.stdout.decode("utf-8", "replace")
    return sh


def test_quick(tmp):
    print("quick: run.sh --quick and the cases that must stop")
    sh = _run_sh(tmp)
    rc, out = sh("--quick")
    check("--quick runs, estimates the runtime and does not push",
          rc == 0 and "wall time" in out and "not pushed" in out)
    if rc:
        print(out[-3500:])
    rc, out = sh(GPUS="1 1")
    check("one GPU can never get two jobs", rc != 0 and "same GPU twice" in out)
    rc, out = sh(EXP3_LOG=tmp + "/nope.log")
    check("without EXP 3's log it stops before any training",
          rc != 0 and "does not exist" in out and "START  B2" not in out)


def test_one_gpu(tmp):
    print("one_gpu: the full run.sh on a single GPU")
    rc, out = _run_sh(tmp)(GPUS="3")
    check("the full run finishes on one GPU", rc == 0)
    if rc:
        print(out[-3500:])
        return
    steps = [l.split("] ")[1].split()[:2] for l in open(
        tmp + "/out/logs/pattern_gate_merw/progress.txt", encoding="utf-8")
        if re.search(r"(START|DONE) .*on physical GPU", l)]
    jobs = ["B2_s0", "detect_B2_s0", "B2_s1", "detect_B2_s1", "control_EXP3"]
    check("one job at a time, both seeds, then the control",
          steps == [[w, j] for j in jobs for w in ("START", "DONE")], str(steps))
    check("every job is on GPU 3", "physical GPU 1" not in out)


def test_pipeline(tmp):
    print("pipeline: the full run.sh end to end on tiny graphs")
    sh = _run_sh(tmp)
    rc, out = sh()
    base = tmp + "/out/results/pattern_gate_merw"
    check("the full run finishes", rc == 0)
    if rc:
        print(out[-3500:])
        return
    prog = open(tmp + "/out/logs/pattern_gate_merw/progress.txt", encoding="utf-8").read()
    check("seed 0 runs on GPU 1 and seed 1 on GPU 3, then the control",
          "START  B2_s0 on physical GPU 1" in prog and "START  B2_s1 on physical GPU 3" in prog
          and prog.find("START  control_EXP3") > prog.rfind("DONE   detect_B2"))
    md = open(base + "/REPORT.md", encoding="utf-8").read()
    check("the report states the rule before any number and has every section",
          md.index("## Decision rule") < md.index("## Verdict") < md.index("## Accuracy")
          and all(s in md for s in ("within-query", "Per layer and head", "GPU-hours",
                                    "s/epoch", "EXP 3 softmax attention", "0.9020"))
          and "nan" not in md and "0.000 | 0.000 | 0.0%" not in md)
    check("results.csv, predictions and checkpoints are written",
          os.path.getsize(base + "/results.csv") > 3000
          and len(os.listdir(base + "/pred")) == 4
          and os.path.exists(tmp + "/out/checkpoints_pattern_gate_merw/B2_s1.pt"))
    t = os.path.getmtime(base + "/train/B2_s0.json")
    rc, _ = sh()
    check("running it again skips everything that is finished",
          rc == 0 and os.path.getmtime(base + "/train/B2_s0.json") == t)
    check("the run lock is released", not os.path.exists(base + "/.run_lock"))


def test_hygiene(tmp):
    print("hygiene: repository rules")
    src = {f: open(os.path.join(HERE, f), encoding="utf-8").read()
           for f in os.listdir(HERE) if f.endswith((".py", ".sh"))
           and f != os.path.basename(__file__)}
    bad = [f"{f}: {l.strip()}" for f, s in src.items() for l in s.splitlines()
           if re.search(r"(?<!external)/tmp\b", l) and "never" not in l]
    check("no script uses /tmp, and TMPDIR is external/tmp", not bad and
          os.environ["TMPDIR"].replace("\\", "/").endswith("external/tmp"), "; ".join(bad))
    api = re.compile(r"\.(any|all)\(\s*(dim\s*=\s*)?\(|torch\.(compile|func|vmap)\b|"
                     r"scaled_dot_product|\.mT\b|cuda:[1-9]")
    check("no torch-2-only call and no hard-coded device",
          not [f for f, s in src.items() if api.search(s)])
    check("no GPU is visible to the tests", not torch.cuda.is_available())


GROUPS = {"gate": test_gate, "exp3": test_exp3, "detect": test_detect,
          "train": test_train, "quick": test_quick, "one_gpu": test_one_gpu, "pipeline": test_pipeline,
          "hygiene": test_hygiene}


def main() -> int:
    names = sys.argv[1:]
    if not names:                      # every group in its own process, side by side
        print(f"EXP 3 gate tests | {version_banner()}\n", flush=True)
        t0 = time.time()
        env = dict(os.environ, PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="2")
        ps = [subprocess.Popen([sys.executable, os.path.abspath(__file__), n], env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
              for n in GROUPS]
        bad = passed = 0
        for n, p in zip(GROUPS, ps):
            text = p.communicate()[0].decode("utf-8", "replace")
            passed += text.count("[PASS]")
            lines = text.splitlines()
            if p.returncode:
                bad += 1
                print("\n".join(lines[-60:]))
            else:
                print("\n".join(l for l in lines if l.startswith(f"{n}:")
                                or l.startswith("  [PASS]")))
        print(f"\n{passed} passed, {bad} group(s) failed, {time.time() - t0:.0f} s")
        return 1 if bad else 0
    install_loader_filter()
    torch.set_num_threads(2)
    for n in names:
        tmp = scratch_dir(f"pgm_{n}_").replace(os.sep, "/")
        try:
            GROUPS[n](tmp)
        finally:
            os.chdir(C.EXP_DIR)
            shutil.rmtree(tmp, ignore_errors=True)
    if FAILED:
        print("FAILED: " + "; ".join(FAILED))
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
