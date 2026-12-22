"""CPU tests on tiny graphs (no download, no GPU).

    python scripts/pattern_eval/test_pattern_eval.py            all groups, side by side
    python scripts/pattern_eval/test_pattern_eval.py metrics    one group
"""

from __future__ import annotations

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

from scripts.pattern_eval import evaluate as E  # noqa: E402
from scripts.pattern_gate_merw import exp3 as X  # noqa: E402
from scripts.pattern_gate_merw.test_pattern_gate_merw import (  # noqa: E402
    SMALL, write_dataset,
)
from scripts.struct_sparse.quiet import install_loader_filter  # noqa: E402
from scripts.struct_sparse.scratch import scratch_dir  # noqa: E402
from torch_compat import version_banner  # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""),
          flush=True)
    if not ok:
        FAILED.append(name)


def raises(fn, text=""):
    try:
        fn()
    except E.RunMissing as e:
        return text in str(e)
    return False


def train_run(work, feature, epochs=2, extra=()):
    """Run the real training script; its output becomes the run's log."""
    args = [a if a != "node" else feature for a in SMALL]
    args = [a if a != "3" or args[i - 1] != "--max_epochs" else str(epochs)
            for i, a in enumerate(args)]
    run_dir = os.path.join(work, "runs", feature)
    os.makedirs(run_dir, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=C.EXP_DIR, PYTHONIOENCODING="utf-8",
               OMP_NUM_THREADS="2")
    shim = ("import contextlib, sys, torch, train_hop_masked_light as t; "
            "torch.autocast = lambda *a, **k: contextlib.nullcontext(); t.main()")
    p = subprocess.run([sys.executable, "-c", shim, *args, *extra,
                        "--save_dir", f"ck_{feature}"], cwd=work, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    text = p.stdout.decode("utf-8", "replace")
    if p.returncode:
        raise RuntimeError(text[-3000:])
    log = os.path.join(run_dir, f"log_pattern_merw_{feature}.log")
    with open(log, "w", encoding="utf-8") as f:
        f.write(text)
    return log, os.path.join(work, f"ck_{feature}", "best_PATTERN.pt")


def write_learnable(work):
    """write_dataset, but node features carry the label (80% of nodes), so the tiny
    models learn something and a wrong checkpoint cannot score the same by chance."""
    write_dataset(work)
    path = os.path.join(work, "data", "PATTERN", "raw", "PATTERN_v2.pt")
    splits = X._torch_load(path, "cpu")
    rng = np.random.RandomState(1)
    for graphs in splits:
        for g in graphs:
            y = g["y"].numpy()
            f = np.where(rng.rand(y.size) < 0.8, y, 2)
            g["x"] = torch.eye(3)[torch.from_numpy(f).long()]
    torch.save(splits, path)


def reference_accuracy_sbm(scores_argmax, targets, nb_classes=2):
    """benchmarking-gnns train/metrics.py accuracy_SBM, without sklearn."""
    CM = np.zeros((nb_classes, nb_classes))
    for t, p in zip(targets, scores_argmax):
        CM[t, p] += 1
    pr = np.zeros(nb_classes)
    for r in range(nb_classes):
        cluster = np.where(targets == r)[0]
        pr[r] = CM[r, r] / float(cluster.shape[0]) if cluster.shape[0] else 0.0
    return np.sum(pr) / float(nb_classes)


def bfs_max_distance(n, edge_index):
    adj = [[] for _ in range(n)]
    for a, b in edge_index.T:
        adj[a].append(b)
        adj[b].append(a)
    best = 0
    for s in range(n):
        dist, front = {s: 0}, [s]
        while front:
            nxt = []
            for u in front:
                for v in adj[u]:
                    if v not in dist:
                        dist[v] = dist[u] + 1
                        nxt.append(v)
            front = nxt
        best = max(best, max(dist.values()))
    return best


# ------------------------------------------------------------------------ groups
def test_metrics(tmp):
    print("metrics: plain and benchmarking-gnns accuracy, dataset statistics")
    rng = np.random.RandomState(0)
    y = (rng.rand(5000) < 0.17).astype(int)
    pred = np.where(rng.rand(5000) < 0.8, y, 1 - y)
    m = E.sbm_metrics(pred, y)
    check("weighted accuracy is benchmarking-gnns' accuracy_SBM",
          abs(m["weighted_acc"] - reference_accuracy_sbm(pred, y)) < 1e-12)
    check("plain accuracy is the logs' metric (metrics.compute_accuracy)",
          abs(m["acc"] - TL_metrics().compute_accuracy(pred, y)) < 1e-12)
    allneg = E.sbm_metrics(np.zeros_like(y), y)
    check("always 'non-pattern': plain = majority share, weighted = 0.5",
          abs(allneg["acc"] - (1 - y.mean())) < 1e-12 and allneg["weighted_acc"] == 0.5
          and allneg["acc_pattern"] == 0.0 and allneg["pred_pattern_share"] == 0.0)
    check("per-class accuracy and shares",
          abs(m["acc_pattern"] - (pred[y == 1] == 1).mean()) < 1e-12
          and abs(m["true_pattern_share"] - y.mean()) < 1e-12)

    write_dataset(tmp)
    root = os.path.join(tmp, "data")
    stats = E.dataset_stats(root)
    raw = X._torch_load(os.path.join(root, "PATTERN", "raw", "PATTERN_v2.pt"), "cpu")
    ok, ok_share = True, True
    for split, graphs in zip(E.SPLITS, raw):
        want = {}
        for g in graphs:
            d = bfs_max_distance(g["x"].shape[0], g["edge_index"].numpy())
            want[d] = want.get(d, 0) + 1
        ok &= stats[split]["max_distance"] == dict(sorted(want.items()))
        ys = torch.cat([g["y"] for g in graphs]).numpy()
        ok_share &= abs(stats[split]["pattern_share"] - ys.mean()) < 1e-12
    check("largest shortest-path distance per graph matches a plain BFS", ok,
          str(stats["train"]["max_distance"]))
    check("class balance per split", ok_share)


def TL_metrics():
    import metrics
    return metrics


def _two_runs(tmp):
    write_learnable(tmp)
    return {f: train_run(tmp, f, epochs=4, extra=("--lr", "0.01"))
            for f in ("node", "edge")}


def test_locate(tmp):
    print("locate: the right log and checkpoint, never a lookalike")
    runs = _two_runs(tmp)
    (node_log, node_ck), (edge_log, edge_ck) = runs["node"], runs["edge"]
    spec3, spec4 = E.RUNS
    # A truncated copy with the same name (no BEST line) must be ignored.
    os.makedirs(os.path.join(tmp, "old"))
    text = open(node_log, encoding="utf-8").read()
    with open(os.path.join(tmp, "old", spec3["log"]), "w", encoding="utf-8") as f:
        f.write(text.split("BEST:")[0])
    check("each log is found, and an unfinished copy is ignored",
          os.path.samefile(E.pick_log(spec3, [tmp]), node_log)
          and os.path.samefile(E.pick_log(spec4, [tmp]), edge_log))
    log = X.parse_log(node_log)
    path, why, _, rejected = E.pick_ckpt(spec3, node_log, log, [tmp])
    check("the checkpoint is the one the log saved; the other run's is rejected",
          os.path.samefile(path, node_ck) and "match" in why
          and all("other arguments" in r for r in rejected), "; ".join(rejected))
    os.environ["EXP3_CKPT"] = edge_ck
    try:
        check("a wrong checkpoint given by hand is refused",
              raises(lambda: E.pick_ckpt(spec3, node_log, log, [tmp]), "not this run's"))
    finally:
        del os.environ["EXP3_CKPT"]
    blob = X._torch_load(node_ck, "cpu")
    other = os.path.join(tmp, "other", "best_PATTERN.pt")
    os.makedirs(os.path.dirname(other))
    torch.save(dict(blob, best_epoch=blob["best_epoch"] + 1), other)
    check("a checkpoint of the same configuration but another epoch is rejected",
          not E.ckpt_match(other, log)[0])
    second = os.path.join(tmp, "second")
    os.makedirs(second)
    with open(os.path.join(second, spec3["log"]), "w", encoding="utf-8") as f:
        f.write(re.sub(r"BEST: (.*)\(epoch \d+\)", r"BEST: \1(epoch 99)", text))
    check("two different finished logs with the same name: it asks which",
          raises(lambda: E.pick_log(spec3, [tmp]), "different logs"))
    check("nothing found: it says what to set",
          raises(lambda: E.pick_log(spec3, [os.path.join(tmp, "data")]), "EXP3_LOG"))


def test_evaluate(tmp):
    print("evaluate: the checkpoints reproduce their logs")
    _two_runs(tmp)
    os.chdir(tmp)
    out = {}
    for spec in E.RUNS:
        r = E.evaluate_run(spec, [tmp], "cpu", 0)
        out[spec["name"]] = r
        check(f"{spec['name']} ({spec['feature']} features): evaluated test and val "
              f"accuracy equal the log's",
              r["reproduces"] == "exactly",
              f"test {r['eval']['test']['acc']:.4f} vs log {r['best_logged'][2]:.4f}")
    r = out["EXP 3"]
    stats = E.dataset_stats(os.path.join(tmp, "data"))
    check("the tiny models learned, so reproducing the log is a real check",
          all(x["eval"]["test"]["weighted_acc"] > 0.6 for x in out.values()),
          ", ".join(f"{x['eval']['test']['weighted_acc']:.3f}" for x in out.values()))
    blob = X._torch_load(r["checkpoint"], "cpu")
    blob["model"] = {k: v.flip(0) if v.dim() and v.is_floating_point() else v
                     for k, v in blob["model"].items()}
    bad = os.path.join(tmp, "bad", "best_PATTERN.pt")
    os.makedirs(os.path.dirname(bad))
    torch.save(blob, bad)
    os.environ["EXP3_CKPT"] = bad
    try:
        wrong = E.evaluate_run(E.RUNS[0], [tmp], "cpu", 0)
    finally:
        del os.environ["EXP3_CKPT"]
        shutil.rmtree(os.path.join(tmp, "bad"))   # same metadata: the search would find it
    check("a checkpoint with the right labels but other weights does not reproduce",
          wrong["reproduces"] == "no", f"{wrong['eval']['test']['acc']:.4f}")
    check("all three splits are evaluated, each node exactly once",
          all(r["eval"][s]["nodes"] == stats[s]["nodes"] for s in E.SPLITS))
    check("the configuration is read from the log",
          r["args"]["max_hops"] == 3 and r["args"]["merw_feature_type"] == "node"
          and out["EXP 4"]["args"]["merw_feature_type"] == "edge"
          and r["log_facts"]["metric"] == "accuracy" and r["max_hops_default"] == 40)
    check("model code: this branch's file, which loads strictly",
          r["model_revision"] == "current" and not r["model_code_tried"])
    check("hop sets per head are recorded", len(r["hop_sets"]) == 2
          and len(r["hop_sets"][0]) == 4)
    # A model file that loads the same weights strictly but computes something else
    # (as 418556e does for self-only heads) must be passed over for the one that
    # reproduces the log, whichever is tried first.
    wrong_file = os.path.join(tmp, "wrong_model.py")
    with open(os.path.join(C.EXP_DIR, "model_hop_masked_light.py"), encoding="utf-8") as f:
        src = f.read()
    with open(wrong_file, "w", encoding="utf-8") as f:
        f.write(src + "\n\n_fwd = HopMaskedTransformerModel.forward\n"
                "def _other(self, *a, **k):\n"
                "    out = _fwd(self, *a, **k)\n"
                "    return (out[0].flip(-1),) + tuple(out[1:])\n"
                "HopMaskedTransformerModel.forward = _other\n")
    real = E.model_candidates
    E.model_candidates = lambda d, a, t: (
        [("a later file", "run folder", lambda: E.load_path(wrong_file, "w"))]
        + real(d, a, t))
    try:
        r2 = E.evaluate_run(E.RUNS[0], [tmp], "cpu", 0)
    finally:
        E.model_candidates = real
    check("a model file that loads but does not reproduce the log is passed over",
          r2["model_revision"] == "current" and r2["reproduces"] == "exactly"
          and len(r2["model_code_tried"]) == 1
          and "a later file: loads the checkpoint, but val accuracy"
          in r2["model_code_tried"][0], r2["model_code_tried"])
    E.model_candidates = lambda d, a, t: [
        ("a later file", "run folder", lambda: E.load_path(wrong_file, "w2"))]
    try:
        r3 = E.evaluate_run(E.RUNS[0], [tmp], "cpu", 0)
    finally:
        E.model_candidates = real
    check("with no reproducing code, the closest is used and marked as not reproducing",
          r3["reproduces"] == "no" and r3["model_revision"] == "run folder")
    md = E.build_report(list(out.values()), stats, "test")
    heads = ["## Results", "## Why plain and weighted accuracy differ",
             "## Against published results", "## Configuration of each run",
             "## Where each number comes from", "## The PATTERN dataset"]
    check("the report has every section, in order, and the requested table",
          all(h in md for h in heads)
          and [md.index(h) for h in heads] == sorted(md.index(h) for h in heads)
          and "| run | K | loss | selection metric | plain acc (val / test) | "
              "weighted acc (val / test) |" in md)
    check("published values are the papers' (GPS 86.685, GRIT 87.196)",
          "86.685 ± 0.059" in md and "87.196 ± 0.076" in md)
    check("no missing values leak into the report",
          not re.search(r"\bnan\b|\bNone\b", md), re.findall(r".*(?:nan|None).*", md)[:2])
    check("plain CE and plain-accuracy selection are stated",
          "plain CE" in md and "plain accuracy" in md)


def test_provenance(tmp):
    print("provenance: which code and command produced a run")
    d = os.path.join(tmp, "clone")
    os.makedirs(d)
    shutil.copy(os.path.join(C.EXP_DIR, "model_hop_masked_light.py"), d)
    src = open(os.path.join(C.EXP_DIR, "train_hop_masked_light.py"),
               encoding="utf-8").read()
    with open(os.path.join(d, "train_hop_masked_light.py"), "w", encoding="utf-8") as f:
        f.write(src.replace('"--max_hops", type=int, default=40',
                            '"--max_hops", type=int, default=12') + "\n# local edit\n")
    log = os.path.join(d, "x.log")
    open(log, "w").close()
    p = E.provenance(d, log)
    m, t = p["files"]["model_hop_masked_light.py"], p["files"]["train_hop_masked_light.py"]
    check("a model file identical to a committed one is recognised",
          m and m["in_this_repo"] is not None)
    check("an edited file is not, and a missing file is reported",
          t["in_this_repo"] is None and p["files"]["metrics.py"] is None)
    check("the K default is read from the run's own training script",
          E.k_default(d, "current") == 12 and E.k_default(tmp, "current") == 40
          and E.k_default(tmp, "9a663b3") == 40)
    cands = [c[1] for c in E.model_candidates(d, {"dataset": "PATTERN"}, "t")]
    check("an unknown argument list: the run folder's file, then this branch's",
          cands == ["run folder", "current"], cands)
    known = set(vars(E.TL.build_parser().parse_args([])))
    old = {k: None for k in known - set(X._D)}
    cands = [c[1] for c in E.model_candidates(d, old, "t")]
    check("the revision the arguments identify is tried before the run folder's file "
          "(which may have been updated after training)",
          cands == ["9a663b3", "run folder", "current"], cands)
    cands = [c[1] for c in E.model_candidates(d, {k: None for k in known}, "t")]
    check("arguments of this branch: this branch's file first, no duplicate",
          cands == ["current", "run folder"], cands)
    spec = E.RUNS[0]
    with open(os.path.join(tmp, "job.sbatch"), "w", encoding="utf-8") as f:
        f.write("#!/bin/bash\n#SBATCH --gres=gpu:1\n"
                "python train_hop_masked_light.py --dataset PATTERN --use_merw "
                "--merw_feature_type node --max_hops 8 > log_pattern_merw_node.log\n"
                "python train_hop_masked_light.py --dataset PATTERN --use_merw "
                "--merw_feature_type edge > log_pattern_merw_edge.log\n")
    found = [c for c in E.commands(spec, [tmp]) if c["file"].endswith("job.sbatch")]
    check("the command that launched the run is found in a job script",
          len(found) == 1 and "--max_hops 8" in found[0]["line"])
    r = {"args": {"max_hops": 8}, "max_hops_default": 40, "commands": found}
    r2 = {"args": {"max_hops": 40}, "max_hops_default": 40, "commands": [
        {"file": "j", "line": "python train_hop_masked_light.py --dataset PATTERN"}]}
    r3 = {"args": {"max_hops": 40}, "max_hops_default": 40, "commands": []}
    check("K: explicit, default, or unknown",
          "explicitly in the command" in E.k_text(r) and "so the default" in E.k_text(r2)
          and "not known" in E.k_text(r3))


def test_pipeline(tmp):
    print("pipeline: run.sh end to end")
    _two_runs(tmp)
    env = dict(os.environ, CPU="1", PATTERN_EVAL_NO_PUSH="1", PATTERN_EVAL_ROOT=tmp + "/o",
               PATTERN_EVAL_WORKDIR=tmp, PATTERN_EVAL_ROOTS=tmp, PATTERN_EVAL_WORKERS="0",
               PATTERN_EVAL_PYTHON=sys.executable.replace(os.sep, "/"),
               PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="2")
    p = subprocess.run(["bash", "scripts/pattern_eval/run.sh"], cwd=C.EXP_DIR, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out = p.stdout.decode("utf-8", "replace")
    base = tmp + "/o/results/pattern_eval"
    check("run.sh finishes and writes the report, results.json and results.csv",
          p.returncode == 0 and all(os.path.exists(f"{base}/{f}") for f in
                                    ("REPORT.md", "results.json", "results.csv")),
          out[-1500:] if p.returncode else "")
    check("both runs reproduce their logs", out.count("reproduces exactly") == 2)
    shutil.rmtree(tmp + "/runs/edge")
    p = subprocess.run(["bash", "scripts/pattern_eval/run.sh"], cwd=C.EXP_DIR, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out = p.stdout.decode("utf-8", "replace")
    check("a missing run is reported and the exit code says so, the other is still "
          "evaluated", p.returncode != 0 and "not evaluated: EXP 4" in out
          and "[done] EXP 3" in out)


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
    check("nothing here trains: no optimizer and no backward pass",
          not [f for f, s in src.items() if re.search(r"\.backward\(|optim\.", s)])
    check("GPU 3 by default", 'CUDA_VISIBLE_DEVICES="${GPU:-3}"' in src["run.sh"])


GROUPS = {"metrics": test_metrics, "locate": test_locate, "evaluate": test_evaluate,
          "provenance": test_provenance, "pipeline": test_pipeline,
          "hygiene": test_hygiene}


def main() -> int:
    names = sys.argv[1:]
    if not names:                      # every group in its own process, side by side
        print(f"PATTERN evaluation tests | {version_banner()}\n", flush=True)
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
        tmp = scratch_dir(f"pev_{n}_").replace(os.sep, "/")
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
