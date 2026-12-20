"""CPU tests for the PATTERN gate experiment (tiny tensors, no download, no GPU).

    python scripts/pattern_gate/test_pattern_gate.py
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"      # before torch: these are CPU tests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from scripts.pattern_gate import common as C  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from scripts.pattern_gate import detect as D, jobs as J, report as R, train as T  # noqa: E402
from scripts.struct_sparse.scratch import scratch_dir  # noqa: E402
from scripts.struct_sparse.sparse_attn import (  # noqa: E402
    SparseAttnConfig, _sparse_modules, rate_at_epoch, set_ib_epoch,
)
from scripts.struct_sparse.quiet import install_loader_filter  # noqa: E402
from torch_compat import version_banner  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FAILED, COUNT = [], [0]


def check(name, ok, detail=""):
    COUNT[0] += 1
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""),
          flush=True)
    if not ok:
        FAILED.append(name)


def targs(tmp, name, *extra):
    return T.build_parser().parse_args(
        ["--name", name, "--out", f"{tmp}/{name}.json", "--ckpt", f"{tmp}/{name}.pt",
         "--num_workers", "0", *extra])


# ---------------------------------------------------------------------- schedule
def test_schedule():
    print("1. B2 schedule")
    cfg = SparseAttnConfig(attn_ib="on", ib_r_final=0.3, ib_r_epochs=30)
    r = [rate_at_epoch(cfg, e) for e in range(100)]
    check("starts at 0.9, reaches 0.3 at epoch 30 and stays there",
          r[0] == 0.9 and abs(r[30] - 0.3) < 1e-12 and max(r[30:]) - min(r[30:]) < 1e-12
          and all(a > b for a, b in zip(r[:30], r[1:31])), f"r[15] = {r[15]:.2f}")
    model = C.build_model(C.BASE_CONFIG, cfg)
    set_ib_epoch(model, 12)
    got = {s.current_r() for s in _sparse_modules(model)}
    check("every layer's penalty uses the epoch's r", got == {r[12]}, str(got))
    old = SparseAttnConfig(attn_ib="on")
    gate = next(_sparse_modules(C.build_model(C.BASE_CONFIG, old)))
    gate.progress.fill_(0.25)
    check("without ib_r_epochs the old fraction-based schedule is unchanged",
          abs(gate.current_r() - 0.8) < 1e-9)


def test_min_epochs(tmp):
    print("2. minimum length, checkpoint rule, resume")
    check("should_stop waits for min_epochs",
          not T.should_stop(39, 99, 5, 40) and T.should_stop(40, 5, 5, 40)
          and not T.should_stop(40, 4, 5, 40))
    d = T.run_config(targs(tmp, "x", "--variant", "B2", "--attn_ib", "on"))
    a = T.run_config(targs(tmp, "x", "--variant", "A"))
    check("defaults: min_epochs 40, checkpoint from epoch 30, at most 100 epochs",
          (d["min_epochs"], d["select_from"], d["model"]["max_epochs"]) == (40, 30, 100))
    check("A and B2 configs differ in the attention only",
          {k for k in d if d[k] != a[k]} == {"ib"})

    real = C.weighted_accuracy
    try:
        C.weighted_accuracy = lambda *_: 0.5          # validation never improves
        res = T.train(targs(tmp, "stuck", "--variant", "A", "--ib_r_epochs", "3",
                            "--min_epochs", "6", "--patience", "1", "--max_epochs", "12"))
    finally:
        C.weighted_accuracy = real
    check("a run that stops improving still reaches min_epochs, then stops",
          res["epochs_run"] == 6 and res["stopped_early"], f"{res['epochs_run']} epochs")
    check("the checkpoint comes from after the schedule", res["best_epoch"] == 3,
          f"epoch {res['best_epoch']}")

    flags = ("--variant", "B2", "--attn_ib", "on", "--ib_r_epochs", "2",
             "--max_epochs", "4")
    whole = T.train(targs(tmp, "whole", *flags))
    part = T.train(targs(tmp, "split", *flags, "--stop_after_epochs", "2"))
    again = T.train(targs(tmp, "split", *flags))
    same = all(x["val_loss"] == y["val_loss"] and x["r"] == y["r"]
               for x, y in zip(whole["history"], again["history"]))
    check("an interrupted run resumes on the same trajectory",
          part is None and len(again["history"]) == 4 and same)
    check("tuning runs carry no test number", whole["test_acc"] is None)

    fin = T.reuse(targs(tmp, "final", *flags, "--eval_test", "--reuse",
                        f"{tmp}/whole.json"))
    check("the final run reuses the tuning run and adds test",
          fin["reused_from"] == "whole" and fin["test_acc"] is not None
          and fin["best_val_acc"] == whole["best_val_acc"])
    try:
        T.reuse(targs(tmp, "bad", *flags, "--ib_beta", "0.1", "--reuse",
                      f"{tmp}/whole.json"))
        ok = False
    except RuntimeError:
        ok = True
    check("reuse is refused when the configs differ", ok)
    return fin


# ------------------------------------------------------------------------- queue
def _claimer(results, logs, stage, gpu, start, budget=1e9):
    q = J.Queue(results, logs, budget)
    start.wait()
    while True:
        job = q.claim(stage, f"gpu {gpu}")
        if job is None:
            return
        with open(os.path.join(results, f"ran_{gpu}.txt"), "a") as f:
            f.write(job["name"] + "\n")
        time.sleep(0.002)
        q.set_status(job["name"], "done")


def test_queue(tmp):
    print("3. queue, barrier, budget")
    res, logs = f"{tmp}/q", f"{tmp}/qlogs"
    q = J.Queue(res, logs)
    names = [f"job{i:03d}" for i in range(60)]
    mk = lambda n, b=True, cmd=None: {  # noqa: E731
        "name": n, "out": f"{res}/{n}.json", "cmd": cmd or ["x"], "budgeted": b}
    J._write(q.stage_file(1), [mk(n) for n in names])
    J._write(q.stage_file(2), [mk("late")])
    start = mp.Event()
    ps = [mp.Process(target=_claimer, args=(res, logs, 1, g, start)) for g in range(4)]
    for p in ps:
        p.start()
    start.set()
    for p in ps:
        p.join()
    ran = [[l.strip() for l in open(f"{res}/ran_{g}.txt")]
           if os.path.exists(f"{res}/ran_{g}.txt") else [] for g in range(4)]
    check("4 competing workers run each of 60 jobs exactly once",
          sorted(sum(ran, [])) == names, "jobs per worker " + "/".join(
              str(len(r)) for r in ran))

    check("stage 2 opens once stage 1 is finished", q.claim(2, "t")["name"] == "late")
    os.remove(os.path.join(q.dir, "status", "job007.json"))
    os.remove(os.path.join(q.dir, "claims", "late.lock"))
    try:
        q.claim(2, "t")
        ok = False
    except RuntimeError:
        ok = True
    check("barrier: stage 2 is refused while one stage 1 job is open", ok)

    q = J.Queue(f"{tmp}/b", logs, budget_hours=12)
    now = time.time()
    J._write(f"{q.dir}/usage/x.1.json", {"start": now - 7 * 3600, "last": now})
    J._write(f"{q.dir}/usage/y.1.json", {"start": now - 5.1 * 3600, "last": now})
    J._write(q.stage_file(1), [mk("expensive"), mk("free", False)])
    got = q.claim(1, "t")
    check("over 12 GPU-hours no training starts, but evaluation still does",
          got["name"] == "free" and q.status("expensive") == "budget",
          f"{q.gpu_hours():.1f} GPU-hours")

    q = J.Queue(f"{tmp}/r", logs)
    out = f"{tmp}/r/ok.json"
    good = mk("ok", cmd=[sys.executable, "-c", f"open({out!r},'w').write('{{}}')"])
    good["out"] = out
    bad = mk("bad", cmd=[sys.executable, "-c", "raise SystemExit(3)"])
    J._write(q.stage_file(1), [good, bad])
    q.worker(1, "7")
    check("a failing job is recorded and does not stop the worker",
          (q.status("ok"), q.status("bad")) == ("done", "failed"))
    check("the job log names the physical GPU",
          "physical GPU 7" in open(f"{logs}/ok.log").read())

    sleeper = mk("sleeper", cmd=[sys.executable, "-c", "import time; time.sleep(60)"])
    J._write(q.stage_file(1), [sleeper])
    threading.Timer(2.0, signal.raise_signal, [signal.SIGTERM]).start()
    t0 = time.time()
    try:
        q.worker(1, "7")
        ok = False
    except SystemExit:
        ok = time.time() - t0 < 30 and q.status("sleeper") is None
    check("stopping a worker stops its training run and leaves the job open", ok)

    seen = f"{tmp}/r/env.json"
    J._write(q.stage_file(1), [dict(mk("env", cmd=[
        sys.executable, "-c", "import json, os; json.dump({k: os.environ[k] for k in "
        f"('PATTERN_GATE_GPU', 'CUDA_VISIBLE_DEVICES')}}, open({seen!r}, 'w'))"]), out=seen)])
    q.worker(1, "3")
    check("the tests never use a GPU, and neither do the jobs they start",
          list(J._read(seen).values()) == ["3", "-1"] and not torch.cuda.is_available())

    a = argparse.Namespace(results="r", ckpts="c", max_hops=40, quick=False)
    jobs = J.plan_stage1(a)
    check("stage 1 is A s0, both B2 tunings, then A s1",
          [j["name"] for j in jobs] == ["A_s0", "B2_tune_b0.1_s0", "B2_tune_b1.0_s0",
                                        "A_s1"])
    check("tuning jobs are never asked to read test",
          all(("--eval_test" in j["cmd"]) == j["name"].startswith("A") for j in jobs))


# ------------------------------------------------------------------------- AUROC
def test_auroc():
    print("4. detection statistics")
    from sklearn.metrics import roc_auc_score

    B, H, N = 6, 2, 30
    g = torch.Generator().manual_seed(0)
    y = (torch.rand(B, N, generator=g) < 0.3).long()
    same = y.unsqueeze(-1) == y.unsqueeze(-2)
    allowed = ~torch.eye(N, dtype=torch.bool).view(1, 1, N, N).repeat(B, H, 1, 1)
    perfect = torch.where(same, torch.tensor(2.0), torch.tensor(-4.0))
    noise = torch.randn(B, N, N, generator=g)

    def run(per_head, n_bins=4096):
        x = torch.stack(per_head, 1)
        sample = {"gate": [[x[:, h][allowed[:, h]] for h in range(H)]]}
        acc = D.Accumulator(1, H, ["gate"], sample, n_bins)
        for b in range(0, B, 2):
            acc.update(0, {"gate": x[b:b + 2]}, allowed[b:b + 2], same[b:b + 2],
                       y[b:b + 2])
        return acc.result()

    r = run([perfect, noise])
    sep, rnd = r["cells"]
    check("p that separates the pairs perfectly gives AUROC 1",
          all(v == 1.0 for v in sep["auroc"]["gate"].values())
          and all(abs(v - 1) < 1e-12 for v in sep["within_query"]["gate"].values()))
    check("random p gives about 0.5",
          all(abs(v - 0.5) < 0.04 for v in (*rnd["auroc"]["gate"].values(),
                                            *rnd["within_query"]["gate"].values())),
          f"{rnd['auroc']['gate']['all']:.3f}")
    p = sep["p"]["all"]
    check("mean p and the share below 0.1 are right",
          abs(p["mean_p_same"] - torch.sigmoid(torch.tensor(2.0)).item()) < 1e-6
          and abs(p["mean_p_cross"] - torch.sigmoid(torch.tensor(-4.0)).item()) < 1e-6
          and p["frac_low_cross"] == 1.0 and p["frac_low_same"] == 0.0)
    off = allowed[:, 0]
    check("cross-label share and pair count are right",
          abs(r["cross_share"] - (~same[off]).double().mean().item()) < 1e-12
          and r["pairs"] == H * B * N * (N - 1))
    check("the reversed score gives 0",
          run([-perfect, noise])["cells"][0]["auroc"]["gate"]["all"] == 0.0)

    const = run([torch.full_like(noise, 0.3), noise])["cells"][0]
    check("a constant gate gives exactly 0.5",
          const["auroc"]["gate"]["all"] == 0.5
          and abs(const["within_query"]["gate"]["all"] - 0.5) < 1e-12)

    weak = noise + 0.7 * same.float()
    rounded = (weak * 4).round() / 4                      # many ties
    ok = True
    for x in (weak, rounded, torch.softmax(8 * weak, -1)):
        c = run([x, noise])["cells"][0]
        ref = roc_auc_score(same[off].numpy(), x[off].numpy())
        q1 = off & (y == 1).unsqueeze(-1)
        ref1 = roc_auc_score(same[q1].numpy(), x[q1].numpy())
        rows = [roc_auc_score(same[b, i][off[b, i]].numpy(), x[b, i][off[b, i]].numpy())
                for b in range(B) for i in range(N)
                if 0 < same[b, i][off[b, i]].sum() < N - 1]
        ok &= abs(c["auroc"]["gate"]["all"] - ref) < 1e-3
        ok &= abs(c["auroc"]["gate"]["pattern"] - ref1) < 1e-3
        ok &= abs(c["within_query"]["gate"]["all"] - np.mean(rows)) < 1e-9
    check("overall, per-query-type and within-query AUROC match sklearn, ties included", ok)

    big = torch.randn(400000, generator=g) * 1e-4          # a nearly constant gate
    lab = torch.rand(400000, generator=g) < torch.sigmoid(big * 1e4)
    s = D.StreamingAUROC(big[:20000])
    for i in range(0, 400000, 50000):
        s.update(big[i:i + 50000], lab[i:i + 50000], torch.zeros(50000).long())
    check("the streamed AUROC is accurate when scores are tightly packed",
          abs(s.result()["all"] - roc_auc_score(lab.numpy(), big.numpy())) < 1e-3)


# ------------------------------------------------------------------- model and data
def test_model(tmp, fin):
    print("5. model input, recording, what K does")
    from data import collate_with_dist_masks

    splits = C._synthetic_splits()
    items = [splits[0][i] for i in range(5)]
    pb, full, nm = collate_with_dist_masks(items, max_hops=40)
    _, dist, _ = collate_with_dist_masks(items, max_hops=40, dist_as_index=True)
    check("hop masks built on the GPU side equal the loader's",
          torch.equal(full, C.hop_masks(dist, 40)))

    ok, probs_ok = True, True
    for sp in (None, SparseAttnConfig(attn_ib="on", ib_r_epochs=30)):
        torch.manual_seed(0)
        m = C.build_model(dict(C.BASE_CONFIG, max_hops=3), sp).eval()
        if sp is not None:                       # a gate that has learned something
            with torch.no_grad():
                for s in _sparse_modules(m):
                    s.ib_scale.normal_()
        masks = C.hop_masks(dist, 3)
        with torch.no_grad():
            before = m(pb, masks, nm)[0]
            recs = D.attach_recorders(m)
            after = m(pb, masks, nm)[0]
        ok &= torch.equal(before, after) and len(recs) == 4
        for r in recs:
            rec, allowed = r.last
            rows = rec["attention"].sum(-1)[nm.unsqueeze(1).expand(-1, 8, -1)]
            probs_ok &= bool(torch.allclose(rows, torch.ones_like(rows), atol=1e-5))
            probs_ok &= ("gate" in rec) == (sp is not None)
    check("recording leaves A's and B2's output bitwise unchanged", ok)
    check("the recorded attention is the real one (rows sum to 1)", probs_ok)

    from torch_geometric.data import Data
    def out(K, seed):
        torch.manual_seed(0)
        m = C.build_model(dict(C.BASE_CONFIG, max_hops=K)).eval()
        n, r = 40, np.random.RandomState(seed)
        adj = np.triu(r.rand(n, n) < 0.4, 1)
        ei = np.stack(np.nonzero(adj | adj.T)).astype(np.int64)
        from data import _compute_dist_matrix_single
        g = Data(x=torch.eye(3)[torch.arange(n) % 3], y=torch.zeros(n).long(),
                 edge_index=torch.from_numpy(ei))
        with torch.no_grad():
            return m(*collate_with_dist_masks(
                [(g, _compute_dist_matrix_single((n, ei)))], max_hops=K))[0]
    check("K=40 on PATTERN-like graphs: replacing every edge changes nothing",
          torch.equal(out(40, 1), out(40, 2)))
    check("K=3: the edges do reach the model", not torch.equal(out(3, 1), out(3, 2)))

    d = D.detect(fin, "cpu", 0)
    check("detect.py reproduces the run's test accuracy",
          abs(d["recheck_test_acc"] - fin["test_acc"]) < 1e-12)
    check("detect.py reports 4 x 8 cells with a hop range each",
          len(d["cells"]) == 32 and {c["hops"] for c in d["cells"]} >= {"1-5", "36-39"})


def test_report_rules():
    print("6. verdict wording")
    def mk(v, seed, acc, att, gate=None):
        s = lambda x: {"all": x, "pattern": x, "non_pattern": x}  # noqa: E731
        run = {"test_acc": acc, "seed": seed, "config": {"model": {"max_hops": 3}}}
        det = {"seed": seed, "auroc": {"attention": s(att[0])},
               "within_query": {"attention": s(att[1])}}
        if gate:
            det["auroc"]["gate"], det["within_query"]["gate"] = s(gate[0]), s(gate[1])
            det["p"] = {"all": dict(mean_p_same=.9, mean_p_cross=.2, frac_low_cross=.5,
                                    frac_low_same=.01)}
        return run, det
    def say(accA, accB, att, gate):
        runs, det = {}, {}
        for s in (0, 1):
            runs[f"A_s{s}"], det[f"A_s{s}"] = mk("A", s, accA, att)
            runs[f"B2_s{s}"], det[f"B2_s{s}"] = mk("B2", s, accB, att, gate)
        return " ".join(R.verdict(runs, det))
    t = say(.85, .85, (.6, .6), (.9, .9))
    check("strong gate: yes, better, accuracy kept",
          "noise: yes" in t and "does better than plain" in t and "is kept" in t)
    t = say(.85, .80, (.6, .7), (.7, .7))
    check("pooled-only gain: partly, not clearly better, accuracy drops",
          "noise: partly" in t and "not clearly" in t and "drops" in t)
    check("chance-level gate: no",
          "noise: no" in say(.85, .85, (.6, .6), (.5, .5)))
    check("a model that did not learn gives no verdict on the gate",
          "Not interpretable" in say(.50, .50, (.5, .5), (.9, .9)))


# ------------------------------------------------------------------------- run.sh
def test_run_sh(tmp):
    print("7. run.sh end to end on tiny synthetic graphs (2 workers)")
    root = os.path.relpath(tmp, C.EXP_DIR).replace(os.sep, "/") + "/e2e/"
    env = dict(os.environ, PATTERN_GATE_SYNTHETIC="1", PATTERN_GATE_ROOT=root,
               PATTERN_GATE_PYTHON=sys.executable.replace(os.sep, "/"),
               OMP_NUM_THREADS="2")
    cmd = ["bash", "scripts/pattern_gate/run.sh", "--quick"]
    run = lambda: subprocess.run(  # noqa: E731
        cmd, cwd=C.EXP_DIR, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    t0 = time.time()
    p = run()
    text = p.stdout.decode("utf-8", "replace")
    base = os.path.join(tmp, "e2e", "results", "pattern_gate_quick")
    prog = os.path.join(tmp, "e2e", "logs", "pattern_gate_quick", "progress.txt")
    check("--quick exits 0", p.returncode == 0, f"{time.time() - t0:.0f} s")
    if p.returncode:
        print(text[-4000:])
        return
    lines = open(prog, encoding="utf-8").read()
    marks = ["START  stage 1", "END    stage 1", "SELECT", "START  stage 2",
             "END    stage 2", "START  stage 3", "END    stage 3", "END    report"]
    at = [lines.find(m) for m in marks]
    check("stages, barrier and report come in order", -1 not in at
          and at[0] < at[1] < at[4] < at[5] < at[6] < at[7] and at[1] < at[3])
    check("both GPUs did work", "physical GPU 1" in lines and "physical GPU 3" in lines)
    check("each job started once",
          len(re.findall(r"START  (A_s0|B2\S+|detect\S+) on", lines)) == 6)
    check("seconds per epoch per GPU and a full-run estimate are printed",
          "s per full epoch" in text and "wall time" in text)
    md = open(os.path.join(base, "REPORT.md"), encoding="utf-8").read()
    check("the report has every section",
          all(s in md for s in ("## Verdict", "## Accuracy", "## Noise detection",
                                "Gate keep-probability", "Per layer and head", "## Cost",
                                "GPU-hours", "B2 gate p")) and "nan" not in md)
    check("results.csv is written", os.path.getsize(os.path.join(base, "results.csv")) > 5000)
    check("nothing is pushed in quick mode", "not pushed" in text)
    stamp = {f: os.path.getmtime(os.path.join(base, "train", f))
             for f in os.listdir(os.path.join(base, "train"))}
    p = run()
    check("running it again skips every finished job",
          p.returncode == 0 and p.stdout.count(b"(result exists)") == 6
          and all(os.path.getmtime(os.path.join(base, "train", f)) == t
                  for f, t in stamp.items()))
    check("the run lock is released", not os.path.exists(os.path.join(base, ".run_lock")))


# ------------------------------------------------------------------------- hygiene
def test_hygiene():
    print("8. repository rules")
    tmpdir = os.path.join("external", "tmp")
    import tempfile
    check("temporary files go to external/tmp",
          tempfile.gettempdir().replace("/", os.sep).endswith(tmpdir)
          and os.environ["TMPDIR"].replace("/", os.sep).endswith(tmpdir))
    src = {f: open(os.path.join(HERE, f), encoding="utf-8").read()
           for f in os.listdir(HERE) if f.endswith((".py", ".sh"))
           and f != os.path.basename(__file__)}
    bad = [f"{f}: {l.strip()}" for f, s in src.items() for l in s.splitlines()
           if re.search(r"(?<!external)/tmp\b", l) and "never" not in l]
    check("no script uses /tmp", not bad, "; ".join(bad))
    api = re.compile(r"\.(any|all)\(\s*(dim\s*=\s*)?\(|torch\.(compile|func|vmap)\b|"
                     r"scaled_dot_product|\.mT\b|weights_only")
    bad = [f for f, s in src.items() if api.search(s)]
    check("no torch-2-only API", not bad, ", ".join(bad))
    bad = [f for f, s in src.items() if re.search(r"cuda:[1-9]", s)]
    check("no hard-coded device id", not bad, ", ".join(bad))


def main() -> int:
    os.environ["PATTERN_GATE_SYNTHETIC"] = "1"
    install_loader_filter()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    print(f"PATTERN gate tests | {version_banner()}\n")
    tmp = scratch_dir("pattern_gate_").replace(os.sep, "/")
    try:
        test_schedule()
        fin = test_min_epochs(tmp)
        test_queue(tmp)
        test_auroc()
        test_model(tmp, fin)
        test_report_rules()
        test_run_sh(tmp)
        test_hygiene()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{COUNT[0] - len(FAILED)} passed, {len(FAILED)} failed"
          + (": " + "; ".join(FAILED) if FAILED else ""))
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
