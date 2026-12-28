"""CPU tests of the synthetic rerun (about a minute).
Run: python scripts/synthetic_rerun/test_synthetic_rerun.py [name ...]
"""

import copy
import inspect
import os
import shutil
import subprocess
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import common as C                                                    # noqa: E402
import numpy as np                                                    # noqa: E402
import torch                                                          # noqa: E402

import run_synthetic as RS                                            # noqa: E402
from data import _path_levels                                         # noqa: E402
from jobs import Queue, find_old, global_fallback, old_rows           # noqa: E402
from model_hop_masked_light import (HopMaskedMHA, HopMaskedTransformerModel,  # noqa: E402
                                    PathEmbedder)
import report as R                                                    # noqa: E402

META = {"node_feat_dim": 10, "edge_feat_dim": 8}


def parse(extra=()):
    a = RS.make_parser().parse_args(["--data", "x", "--device", "cpu", "--hidden_dim", "16",
                                     "--num_heads", "8", "--max_hops", "9", *extra])
    return a


def build(extra=()):
    a = parse(extra)
    return RS.build_model(a, RS.register(META)), a


def scratch():
    base = os.environ.get("TMPDIR") or None
    return tempfile.mkdtemp(prefix="sr_test_", dir=base)


# ------------------------------------------------------------------ the flags
def test_flags_reach_the_model():
    pe = ["--use_path_embeddings"]
    m, _ = build(pe + ["--path_ties", "uniform", "--path_pool", "attn", "--path_attn_heads", "2",
                       "--random_global_prob", "0.3", "--attn_dropout", "0.25",
                       "--embed_dropout", "0.35", "--path_rebuild", "per_layer"])
    p = m.path_embedder
    assert p.path_ties == "uniform" and p.path_pool == "attn" and p.att_heads == 2
    assert hasattr(p, "att_mix")
    assert m.random_global_prob == 0.3 and m.use_random_global
    assert all(layer.attn.attn_drop.p == 0.25 for layer in m.layers)
    assert m.embed_drop.p == 0.35
    assert m.path_rebuild == "per_layer" and m.path_embedders_extra is not None
    m, _ = build(pe + ["--no_random_global"])
    assert m.use_random_global is False
    m, _ = build(pe + ["--random_global_prob", "0"])
    assert m.random_global_prob == 0.0                     # 0 must not become dropout / 2
    m, _ = build(pe)
    p = m.path_embedder
    assert p.path_ties == "single" and p.path_pool == "sum" and not hasattr(p, "att_mix")


def test_every_model_flag_is_forwarded():
    """Guards against the next forgotten flag: each constructor argument that has a
    command-line flag must change when the flag changes."""
    a = parse()
    info = RS.register(META)
    inverse = {"use_random_global": "no_random_global",
               "multihop_include_global": "multihop_no_global"}
    refused = {"use_merw", "merw_num_paths", "merw_path_len", "merw_merge", "merw_feature_type"}
    n = 0
    for name in inspect.signature(HopMaskedTransformerModel.__init__).parameters:
        flag = inverse.get(name, name)
        if flag in refused or not hasattr(a, flag):
            continue
        b = copy.copy(a)
        setattr(b, flag, "SENTINEL" if name not in inverse else not getattr(a, flag))
        got = RS.model_kwargs(b, info).get(name, "MISSING")
        want = "SENTINEL" if name not in inverse else not RS.model_kwargs(a, info)[name]
        assert got == want, f"--{flag} does not reach the model"
        n += 1
    assert n > 35, n
    for flag in ("--use_merw", "--use_pos_weight"):
        try:
            build([flag])
        except ValueError:
            continue
        raise AssertionError(f"{flag} was ignored silently")


def test_run_arguments():
    """The arguments of every job, parsed by run_synthetic.py, are the old path_only
    settings plus the listed option, with random global heads off."""
    old = old_rows()
    jobs = C.jobs()
    assert len(jobs) == 36 and len({j[0] for j in jobs}) == 36 and len(C.jobs(True)) == 6
    assert [j[1] for j in jobs[::6]] == list(C.PRIORITY)
    for _, ds, v, seed in jobs:
        a = RS.make_parser().parse_args(C.train_argv(ds, v, seed, "d", "r"))
        want = dict(old[os.path.basename(a.data)]["args"])
        for k in ("data", "results", "seeds", "random_global_prob", "auto_max_hops",
                  "dist_mask_workers", "num_workers", "diagnostics"):   # diagnostics only prints
            want.pop(k)
        diff = {k: (x, getattr(a, k)) for k, x in want.items() if getattr(a, k) != x}
        assert not diff, (ds, v, diff)
        assert a.seeds == str(seed) and a.random_global_prob == 0 and a.no_random_global
        assert (a.path_pool, a.path_ties) == {"plain": ("sum", "single"), "attn": (
            "attn", "single"), "ties": ("sum", "uniform")}[v]
        assert a.lr_scheduler == "cosine" and a.device == C.DEVICE


# ------------------------------------------------------------- what they do
def path_inputs(edges, n, d, seed=0):
    from data import _compute_dist_matrix_single as dist_fn, _compute_pred_matrix_single as pred_fn
    ei = np.array(edges + [(v, u) for u, v in edges]).T
    K = n
    dist = dist_fn((n, ei), max_hops=K)
    pred = pred_fn((n, ei))
    lev = _path_levels(dist[None], pred[None], K - 1, edge_lists=[(ei[0], ei[1])])
    masks = torch.stack([torch.from_numpy(dist == k) for k in range(K)])[None].float()
    em = torch.full((1, n, n), -1, dtype=torch.long)
    em[0, ei[0], ei[1]] = torch.arange(ei.shape[1])
    g = torch.Generator().manual_seed(seed)
    e = torch.randn(len(edges), 8, generator=g)
    return dict(x=torch.zeros(1, n, d), e=e, em=em, masks=masks, lev=lev, K=K,
                nm=torch.ones(1, n, dtype=torch.bool), pred=torch.from_numpy(pred[None]))


def path_p(pe, q, e):
    return pe(q["x"], torch.cat([e, e]), q["em"], q["masks"], q["pred"], q["nm"],
              levels=q["lev"])


def test_order_and_ties():
    RS.register(META)
    torch.manual_seed(0)
    kw = dict(hidden_dim=16, dataset_name=RS.SYN_NAME, edge_feat_dim=8)
    # A path 0-1-2: swapping its two edges must change P[0, 2] (it did not before 6e95f62).
    q = path_inputs([(0, 1), (1, 2)], 3, 16)
    pe = PathEmbedder(max_hops=q["K"], **kw).eval()
    a, b = path_p(pe, q, q["e"]), path_p(pe, q, q["e"].flip(0))
    assert (a[0, 0, 2] - b[0, 0, 2]).abs().max() > 1e-3
    # A square 0-1-3, 0-2-3: P[0, 3] uses one path (single) or both (uniform).
    q = path_inputs([(0, 1), (0, 2), (1, 3), (2, 3)], 4, 16)
    for ties, uses_both in (("single", False), ("uniform", True)):
        pe = PathEmbedder(max_hops=q["K"], path_ties=ties, **kw).eval()
        base, moved = path_p(pe, q, q["e"])[0, 0, 3], []
        for i in range(4):
            e = q["e"].clone()
            e[i] += 1.0
            moved.append(bool((path_p(pe, q, e)[0, 0, 3] - base).abs().max() > 1e-4))
        assert sum(moved) == (4 if uses_both else 2), (ties, moved)
    # path_pool attn starts as the plain model, and depends on the start node once trained.
    pe = PathEmbedder(max_hops=q["K"], path_pool="attn", **kw).eval()
    with torch.no_grad():
        x2 = dict(q, x=q["x"].clone())
        x2["x"][0, 0] = torch.randn(16)
        pe.W_s.weight.zero_()                      # leave only the query path to node 0
        pe.W_t.weight.zero_()
        assert torch.allclose(path_p(pe, q, q["e"]), path_p(pe, x2, q["e"]))
        torch.nn.init.normal_(pe.att_mix.weight)
        assert (path_p(pe, q, q["e"])[0, 0, 3] - path_p(pe, x2, q["e"])[0, 0, 3]).abs().max() > 1e-3


def test_masks_are_strict():
    """In training mode with probability 0 the attention masks are exactly the hop
    masks; with probability 1 every head is global (so the check can fail)."""
    from torch_geometric.data import Batch, Data
    n = 9
    ei = torch.tensor([list(range(n - 1)) + list(range(1, n)),
                       list(range(1, n)) + list(range(n - 1))])
    g = Data(x=torch.randn(n, 10), edge_index=ei, edge_attr=torch.randn(ei.shape[1], 8),
             num_nodes=n)
    dist = (torch.arange(n)[:, None] - torch.arange(n)[None]).abs()
    masks = torch.stack([dist == k for k in range(9)])[None].float()
    seen, fwd = [], HopMaskedMHA.forward
    HopMaskedMHA.forward = lambda self, x, m, *a, **k: (seen.append(m.clone()),
                                                       fwd(self, x, m, *a, **k))[1]
    try:
        for p, strict in (("0", True), ("1", False)):
            m, _ = build(["--random_global_prob", p])
            m.train()
            seen.clear()
            m(Batch.from_data_list([g]), masks, torch.ones(1, n, dtype=torch.bool))
            want = m._build_per_head_mask(masks, m.head_hop_sets)
            assert len(seen) == len(m.layers) and not bool(want.all())
            for got in seen:
                assert bool((got == want).all()) if strict else bool(got.all())
    finally:
        HopMaskedMHA.forward = fwd
    assert global_fallback([np.array([[8]]), np.array([[7]])], 9) == 0.5


# ------------------------------------------------------------------ the queue
def test_queue():
    d = scratch()
    try:
        jobs = [(f"j{i}",) for i in range(8)]
        ran, code = [], ("import json,sys,time; time.sleep(0.05); "
                         "open(sys.argv[1],'w').write(json.dumps({'test_mean':1.0})+'\\n')")
        qs = [Queue(d + "/r", d + "/l", 8, "A") for _ in range(3)]

        def work(q):
            while True:
                job, lock = q.take(jobs)
                if job is None:
                    return
                ran.append(job[0])
                tmp = os.path.join(q.dir, job[0] + ".tmp")
                q.run(job[0], [sys.executable, "-c", code if job[0] != "j3" else "exit(2)", tmp],
                      "0", tmp)
                lock.release()
        ts = [threading.Thread(target=work, args=(q,)) for q in qs]
        [t.start() for t in ts]
        [t.join() for t in ts]
        assert sorted(ran) == [j[0] for j in jobs], ran       # each once, the failure too
        assert not os.path.exists(qs[0].out("j3"))
        job, lock = Queue(d + "/r", d + "/l", 8, "B").take(jobs)
        assert job == ("j3",)                                 # a new call retries only j3
        assert Queue(d + "/r", d + "/l", 8, "B").take(jobs) == (None, None)     # it is locked
        lock.release()
        C.write_json(qs[0].dir + "/usage/x.json", {"start": 0, "last": 8 * 3600})
        assert Queue(d + "/r", d + "/l", 8, "B").take(jobs) == (None, None)     # budget
        with open(d + "/l/progress.txt") as f:
            assert "BUDGET" in f.read()
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_find_old():
    d = scratch()
    try:
        os.makedirs(d + "/h/x/synthetic_logs_binding")
        with open(d + "/h/x/synthetic_results_binding.jsonl", "w") as f:
            f.write("{}\n{}\n")
        with open(d + "/h/x/synthetic_logs_binding/a.log", "w") as f:
            f.write("RESULT ok\n")

        class A:
            home, results, seconds = d + "/h", d + "/r", 60
        find_old(A)
        f = C.read_json(d + "/r/older_binding_results.json")["found"]
        assert {"path": "~/x/synthetic_results_binding.jsonl", "rows": 2} in f
        assert {"path": "~/x/synthetic_logs_binding/", "logs": 1, "finished": 1} in f
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ----------------------------------------------------------------- the report
def fake(d, score, keep=lambda *j: True):
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d + "/r/runs")
    for name, ds, v, s in C.jobs():
        if keep(ds, v, s):
            t = score(ds, v) + (s - 1) * 0.01
            C.write_json(f"{d}/r/runs/{name}.json", {"seconds": 60, "runs": [dict(
                test=t, train=0.99, val=t, epoch=3, epochs_run=5, path_gates=[-.1, .2, .3, .4],
                epoch_seconds=[1, 2, 3])]})
    R.build(d + "/r", d + "/l", 8)
    with open(d + "/r/REPORT.md", encoding="utf-8") as f:
        return f.read()


def test_rules_and_report():
    assert [C.pass_line(d) for d in C.DATASETS] == [0.85, 0.79, 0.75, 0.85, 0.75, 0.75]
    assert [C.weak_line(d) for d in C.DATASETS] == [0.78, 0.72, 0.63, 0.78, 0.68, 0.68]
    assert (C.grade("4b_k2", 0.85), C.grade("4b_k2", 0.849), C.grade("4b_k2", 0.78),
            C.grade("4b_k2", 0.779)) == ("PASS", "WEAK", "WEAK", "FAIL")
    d = scratch()
    try:
        t = fake(d, lambda ds, v: 0.95)
        assert t.count("**fixed**") == 6 and "Official version: plain path embeddings.**" in t
        assert t.index("## Pass rules") < t.index("## Verdicts") < t.index("## Results")
        t = fake(d, lambda ds, v: 0.55 if v == "plain" else 0.95)
        assert t.count("**not fixed**") == 3 and t.count("**fixed**") == 3
        assert "`--path_pool attn` + `--path_ties uniform`.**" in t and "Memorising" in t
        # Order fixed at small k only; the option helps lookup but breaks order.
        t = fake(d, lambda ds, v: {"4b": 0.9 if v == "plain" else 0.6}.get(
            ds[:2], 0.6 if v == "plain" else 0.9))
        assert "it hurts one of them" in t and "`--path_pool attn` +" not in t
        t = fake(d, lambda ds, v: 0.95 if ds == "4b_k2" else 0.5)
        assert "**partly fixed**" in t
        t = fake(d, lambda ds, v: 0.95, lambda ds, v, s: ds != "5_k5" and s < 2)
        assert "Incomplete: 20 of 36" in t and "(2 of 3)" in t and "**incomplete**" in t
        assert "No recommendation yet" in t
        t = fake(d, lambda ds, v: 0, lambda *j: False)
        assert "None yet." in t and "PASS from" in t
    finally:
        shutil.rmtree(d, ignore_errors=True)


# -------------------------------------------------------------- the whole script
def test_run_sh_quick():
    """run.sh --quick with tiny graphs on the CPU: prep, queue with two workers, all
    three versions trained, estimate."""
    d = scratch()
    try:
        env = dict(os.environ, SR_TINY="1", SR_DEVICE="cpu", SR_ROOT=d.replace("\\", "/"),
                   SR_HOME=d.replace("\\", "/"), SR_PYTHON=sys.executable.replace("\\", "/"),
                   SR_WORKERS="0", GPUS="0,1", OMP_NUM_THREADS="2")
        r = subprocess.run([shutil.which("bash") or "bash", "scripts/synthetic_rerun/run.sh",
                            "--quick"], cwd=C.EXP_DIR, env=env, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        out = r.stdout + r.stderr
        assert r.returncode == 0 and "full run, 36 jobs" in out, out[-3000:]
        runs = os.listdir(d + "/results/synthetic_rerun_quick/runs")
        assert len(runs) == 6, (runs, out[-3000:])
        for f in runs:
            x = C.read_json(d + "/results/synthetic_rerun_quick/runs/" + f)
            assert x["args"]["random_global_prob"] == 0 and len(x["runs"][0]["path_gates"]) == 2
            assert x["runs"][0]["epochs_run"] == 2
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    names = sys.argv[1:] or [n for n in list(globals()) if n.startswith("test_")]
    for n in names:
        globals()[n]()
        print(f"ok  {n}", flush=True)
    print(f"{len(names)} tests passed")
