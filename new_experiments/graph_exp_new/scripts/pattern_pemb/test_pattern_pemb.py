"""CPU tests on tiny graphs (no download, no GPU).

The old runs here are trained with the real old code (``git archive`` of the
revision), as vanilla_pemb was, and evaluated with this branch's data pipeline.

    python scripts/pattern_pemb/test_pattern_pemb.py           all groups, 2 at a time
    python scripts/pattern_pemb/test_pattern_pemb.py old47     one group
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"      # before torch: these are CPU tests
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from scripts.pattern_gate import common as C  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from scripts.pattern_eval import evaluate as E  # noqa: E402
from scripts.pattern_eval.test_pattern_eval import write_learnable  # noqa: E402
from scripts.pattern_gate_merw import exp3 as X  # noqa: E402
from scripts.pattern_pemb import config as CF, old_run as O, report as R  # noqa: E402
from scripts.struct_sparse.quiet import install_loader_filter  # noqa: E402
from scripts.struct_sparse.scratch import scratch_dir  # noqa: E402
from torch_compat import version_banner  # noqa: E402

FAILED = []
TINY = ["--dataset", "PATTERN", "--hidden_dim", "16", "--num_heads", "4",
        "--num_layers", "2", "--max_hops", "3", "--batch_size", "8", "--max_epochs", "3",
        "--num_workers", "0", "--dist_mask_workers", "1", "--use_path_embeddings",
        "--lr", "0.01", "--patience", "30"]
EXP3_RESULTS = os.path.join(C.EXP_DIR, "results", "pattern_eval", "results.json")
ENV = dict(os.environ, PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="2")


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""),
          flush=True)
    if not ok:
        FAILED.append(name)


def old_code(rev, dest):
    """The revision's top-level .py files (what its training script imports)."""
    names = subprocess.run(["git", "ls-tree", "--name-only", rev], cwd=C.EXP_DIR,
                           stdout=subprocess.PIPE, check=True).stdout.decode().split()
    tar = subprocess.run(["git", "archive", rev, *[n for n in names if n.endswith(".py")]],
                         cwd=C.EXP_DIR, stdout=subprocess.PIPE, check=True).stdout
    os.makedirs(dest, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(dest)
    return dest


def old_run(work, rev):
    """vanilla_pemb in miniature: the old training script of ``rev`` with path
    embeddings, its output saved as log_pattern_vanilla_pemb.log. Returns the log."""
    if not os.path.exists(os.path.join(work, "data", "PATTERN", "raw", "PATTERN_v2.pt")):
        write_learnable(work)
    code = old_code(rev, os.path.join(work, f"code_{rev}"))
    run_dir = os.path.join(work, "runs", f"pemb_{rev}")
    os.makedirs(run_dir, exist_ok=True)
    shim = ("import contextlib, sys, torch; "
            "torch.autocast = lambda *a, **k: contextlib.nullcontext(); "
            "import train_hop_masked_light as t; t.main()")
    p = subprocess.run([sys.executable, "-c", shim, *TINY, "--save_dir",
                        f"runs/pemb_{rev}/ck"], cwd=work,
                       env=dict(ENV, PYTHONPATH=code), stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT)
    text = p.stdout.decode("utf-8", "replace")
    if p.returncode:
        raise RuntimeError(text[-3000:])
    log = os.path.join(run_dir, O.SPEC["log"])
    with open(log, "w", encoding="utf-8") as f:
        f.write(text)
    return log


def py(script, *args, cwd):
    p = subprocess.run([sys.executable, os.path.join(HERE, script), *args], cwd=cwd,
                       env=dict(ENV, PYTHONPATH=C.EXP_DIR), stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT)
    return p.returncode, p.stdout.decode("utf-8", "replace")


def free_check(tmp, rev):
    out = os.path.join(tmp, "out")
    rc, text = py("old_run.py", "--out", out, "--roots", tmp, "--num_workers", "0",
                  cwd=tmp)
    v = C.read_json(os.path.join(out, "vanilla_pemb.json")) if rc == 0 else None
    check(f"free check ({rev}): the old checkpoint reproduces its log exactly, with "
          f"the old code", rc == 0 and v["reproduces"] == "exactly"
          and v["model_revision"] == rev, text[-2000:] if rc else
          f"{v['model_code']}; tried {v['model_code_tried']}")
    return out, v


# ------------------------------------------------------------------------ groups
def test_old47(tmp):
    print("old47: free check, configuration, training and report on a 47c00b4 run")
    log = old_run(tmp, "47c00b4")
    out, v = free_check(tmp, "47c00b4")
    if v is None:
        return
    e = v["eval"]
    check("train, val and test are evaluated, with weighted accuracy and recall",
          all(e[s]["nodes"] > 0 and 0 <= e[s]["weighted_acc"] <= 1
              and e[s]["acc_pattern"] is not None for s in ("train", "val", "test")))
    check("the tiny model learned, so reproducing the log is a real check",
          e["test"]["weighted_acc"] > 0.6, f"{e['test']['weighted_acc']:.3f}")
    blob = X._torch_load(v["checkpoint"], "cpu")
    want = [float(blob["model"][f"layers.{i}.attn.path_gate_scale"]) for i in range(2)]
    check("the learned path gates are read from the checkpoint, one per layer",
          v["gates"]["path"] == want and all(g != 0 for g in want)
          and v["gates"]["merw"] is None and v["has_path_embedder"], v["gates"])
    check("seconds per epoch come from the log",
          v["sec_per_epoch"] == X.parse_log(log)["epoch_s"] and v["sec_per_epoch"] > 0)

    cfg_path = os.path.join(out, "config.json")
    rc, text = py("config.py", "--vanilla", os.path.join(out, "vanilla_pemb.json"),
                  "--exp3", EXP3_RESULTS, "--out", cfg_path, "--num_workers", "0",
                  cwd=tmp)
    check("config.py runs, and EXP 1 computes what vanilla_pemb's code did (same "
          "weights, gates at 0: identical outputs in eval and train mode)", rc == 0,
          text[-2000:])
    if rc:
        return
    cfg = C.read_json(cfg_path)
    ch = cfg["check"]
    check("largest logit difference is 0 (or rounding)",
          max(ch["max_logit_diff"].values()) <= 1e-5, ch["max_logit_diff"])
    enc = "path_embedder.edge_enc.proj.weight"     # 1 wide now; unused (no edge_attr)
    check("the only differing weights are the path embedder's per-edge term (and its "
          "unused edge encoder's width)",
          ch["path_embedder_old_only"] == ["path_embedder.W_e.weight", enc]
          and set(ch["path_embedder_new_only"]) == {
              "path_embedder.edge_pos_in_e.weight", "path_embedder.edge_pos_in_p.weight",
              "path_embedder.edge_pos_out.weight", "path_embedder.edge_pos_out.bias", enc},
          f"{ch['path_embedder_old_only']} / {ch['path_embedder_new_only']}")
    check("6e95f62's weight-decay change is listed: pos_emb and hop_emb",
          ch["weight_decay_changed"] == ["path_embedder.hop_emb.weight",
                                         "path_embedder.pos_emb.weight"],
          ch["weight_decay_changed"])
    a1, a2 = cfg["EXP1"], cfg["EXP2"]
    van = v["args"]
    check("EXP 1 = vanilla_pemb's options, except the schedule and the self-only heads",
          sorted(k for k in van if van[k] != a1[k]) == ["num_global_heads"]
          and a1["num_global_heads"] == 2 and a1["lr_scheduler"] == "cosine"
          and a1["cosine_epochs"] == van["max_epochs"] == 3,
          sorted(k for k in van if van[k] != a1[k]))
    check("the heads: vanilla_pemb's code made the two self-only heads global, EXP 1 "
          "has two global heads",
          cfg["heads"]["vanilla_pemb"] == [[0, 1], [0, 2], None, None]
          == cfg["heads"]["EXP1"], cfg["heads"])
    defaults = CF.defaults()
    check("path sub-options added later are at their defaults",
          all(a1[k] == defaults[k] for k in CF.PATH_OPTIONS))
    e3 = {r["name"]: r for r in C.read_json(EXP3_RESULTS)["runs"]}["EXP 3"]["args"]
    check("EXP 2 = EXP 1 + MERW node features with EXP 3's walks, nothing else",
          {k for k in a1 if a1[k] != a2[k]} <= set(CF.MERW) and a2["use_merw"] and a2["merw_feature_type"] == "node"
          and all(a2[k] == e3[k] for k in CF.MERW[2:])
          and (a2["merw_num_paths"], a2["merw_path_len"], a2["merw_merge"])
          == (20, 3, "concat"))
    check("every option is listed with its value and why",
          {r["option"] for r in cfg["options"]} == set(defaults)
          and all(r["source"] for r in cfg["options"]))
    os.chdir(tmp)                       # ./data is the tiny dataset
    try:
        CF.check(v, dict(a1, num_global_heads=0))
        caught = False
    except CF.ConfigError as err:
        caught = "does not compute" in str(err)
    check("the check has teeth: without the head fix EXP 1 differs from vanilla_pemb",
          caught)
    check("a run that is not vanilla_pemb's kind is refused",
          _raises(lambda: CF.exp_args(dict(v, args=dict(van, use_merw=True)), e3)))

    # Training: both experiments, 2 seeds, 2 epochs; and resume = no interruption.
    tr = os.path.join(out, "train")

    def train(e, s, tag="", extra=()):
        return py("train.py", "--config", cfg_path, "--exp", e, "--seed", str(s),
                  "--out", f"{tr}/{e}_s{s}{tag}.json", "--ckpt", f"{tmp}/ck/{e}_s{s}{tag}.pt",
                  "--pred", f"{out}/pred/{e}_s{s}{tag}", "--max_epochs", "2",
                  "--num_workers", "0", *extra, cwd=tmp)
    res = {}
    for e in CF.EXPS:
        for s in R.SEEDS:
            rc, text = train(e, s)
            res[e, s] = C.read_json(f"{tr}/{e}_s{s}.json") if rc == 0 else None
            if rc:
                check(f"{e} seed {s} trains", False, text[-2000:])
                return
    r1 = res["EXP1", 0]
    check("EXP 1 and EXP 2 train 2 epochs and record val and test metrics and gates",
          all(r["epochs_run"] == 2 and r["test"]["nodes"] > 0
              and len(r["gates"]["path"]) == 2 for r in res.values()))
    check("EXP 2 has a MERW gate, EXP 1 none",
          res["EXP2", 0]["gates"]["merw"] is not None and r1["gates"]["merw"] is None)
    check("the seeds differ", r1["history"][-1]["val_acc"] != res["EXP1", 1][
        "history"][-1]["val_acc"] or r1["test"] != res["EXP1", 1]["test"])
    check("the best epoch is the highest plain val accuracy",
          r1["best_epoch"] == int(np.argmax([h["val_acc"] for h in r1["history"]]))
          and abs(r1["val"]["acc"] - r1["best_val_logged"]) < 1e-9)
    check("parameters: EXP 1 matches the check's count, EXP 2 has more",
          r1["n_params"] == ch["params"]["EXP1"] < res["EXP2", 0]["n_params"])
    rc, _ = train("EXP1", 0, "_r", ("--stop_after_epochs", "1"))
    rc2, text = train("EXP1", 0, "_r")
    rr = C.read_json(f"{tr}/EXP1_s0_r.json") if rc == rc2 == 0 else None
    strip = lambda h: [{k: x[k] for k in x if not k.endswith("_s")} for x in h]  # noqa
    check("a run stopped after epoch 1 and resumed ends exactly where an uninterrupted "
          "one does", rr is not None and strip(rr["history"]) == strip(r1["history"])
          and rr["test"] == r1["test"], text[-1500:] if rr is None else "")
    os.remove(f"{tr}/EXP1_s0_r.json")
    rc, text = py("train.py", "--config", cfg_path, "--exp", "EXP1", "--seed", "0",
                  "--out", f"{tr}/EXP1_s0.json", "--ckpt", "x", "--pred", "x", cwd=tmp)
    check("a finished run is skipped", rc == 0 and "[skip]" in text)
    pred = np.load(f"{out}/pred/EXP1_s0_test.npz")
    check("test predictions are saved per node",
          pred["prob_pattern"].shape[0] == r1["test"]["nodes"])

    # Diagnostics: probabilities of the earlier runs, re-evaluated on CPU. The stand-in
    # for EXP 3 is vanilla_pemb's own record (the mechanism is the same).
    fake3 = os.path.join(tmp, "exp3_standin.json")
    C.write_json(fake3, {"runs": [dict(v, name="EXP 3", args=dict(v["args"]))]})
    rc, text = py("reeval.py", "--out", out, "--exp3", fake3, "--num_workers", "0",
                  cwd=tmp)
    re_ = C.read_json(os.path.join(out, "pred", "reeval.json")) if rc == 0 else {}
    check("reeval.py saves val/test probabilities of vanilla_pemb and EXP 3, and the "
          "recomputed accuracy equals the recorded one",
          rc == 0 and all(re_[t]["matches_recorded"] for t in ("vanilla_pemb", "EXP3"))
          and all(os.path.exists(f"{out}/pred/{t}_{s}.npz") for t in ("vanilla_pemb", "EXP3")
                  for s in ("val", "test")), text[-2000:])
    vp = np.load(f"{out}/pred/vanilla_pemb_test.npz")
    check("their probabilities give the recorded predictions",
          vp["prob_pattern"].shape[0] == v["eval"]["test"]["nodes"]
          and abs(float(((vp["prob_pattern"] > 0.5) == vp["label"]).mean())
                  - v["eval"]["test"]["acc"]) < 2e-3)
    rc, text = py("reeval.py", "--out", out, "--exp3", fake3, cwd=tmp)
    check("rerunning reeval.py skips what is saved", rc == 0 and text.count("[skip]") == 2,
          text[-800:])

    rc, text = py("report.py", "--out", out, "--exp3", fake3, cwd=tmp)
    md = open(os.path.join(out, "REPORT.md"), encoding="utf-8").read() if rc == 0 else ""
    check("report.py writes REPORT.md", rc == 0, text[-1500:])
    head = ("| run | seed(s) | plain acc (val / test) | weighted acc (val / test) | "
            "AUROC (val / test) | cutoff-tuned weighted acc, diagnostic (val / test) | "
            "pattern recall | non-pattern recall | predicted pattern | "
            "path gates (layer 1…4) | MERW gate | params | sec/epoch |")
    table_rows = [l for l in md.split("## Results")[1].split("\n\n")[1].splitlines()[2:]]
    check("every row has AUROC and the cutoff-tuned diagnostic", len(table_rows) == 8
          and all(l.split("|")[5].strip() != "n/a / n/a" and "n/a / n/a" not in
                  l.split("|")[6] for l in table_rows), table_rows[:2])
    means = [l for l in table_rows if ", mean" in l]
    check("mean rows show the mean |gate|, per seed rows the signed gates",
          len(means) == 2 and all("\\|g\\| " in l for l in means)
          and not any("\\|g\\|" in l for l in table_rows if l not in means))
    g1 = [abs(x) for x in res["EXP1", 0]["gates"]["path"]]
    g2 = [abs(x) for x in res["EXP1", 1]["gates"]["path"]]
    want = " / ".join(f"{(a + b) / 2:.3f}" for a, b in zip(g1, g2))
    check("the mean |gate| is the mean of the absolute values", want in means[0],
          f"{want} not in {means[0][:200]}")
    check("the sec/epoch caveat is in the report",
          "Compare it only between EXP 1 and EXP 2" in md
          and "does not show that the current code is faster" in md)
    check("conclusions (a)-(c) carry the diagnostics",
          md.count("Diagnostics (test): AUROC") == 3)
    rows = list(__import__("csv").DictReader(open(os.path.join(out, "results.csv"),
                                                  encoding="utf-8")))
    check("results.csv has AUROC, the cutoff, the tuned accuracy and |gates|",
          all(r["auroc_test"] and r["tuned_test_weighted_acc"] for r in rows)
          and all(r["path_gates_abs"] for r in rows if not r["run"].startswith("EXP 3"))
          and all(r["cutoff"] for r in rows if "mean" not in r["run"]))
    rc, text = py("report.py", "--out", out, "--exp3", EXP3_RESULTS, cwd=tmp)
    md = open(os.path.join(out, "REPORT.md"), encoding="utf-8").read() if rc == 0 else ""
    check("one table with the requested columns and every run (EXP 3, vanilla_pemb, "
          "2 seeds + mean for EXP 1 and EXP 2)", head in md and all(
              n in md for n in ("EXP 3 (MERW only", "vanilla_pemb (old path",
                                "EXP 1: corrected path embeddings, seed 1",
                                "EXP 1: corrected path embeddings, mean",
                                "EXP 2: corrected path embeddings + MERW, mean")))
    check("conclusions (a) to (d) are written",
          all(f"**({c})" in md for c in "abcd"))
    check("EXP 3's row is pattern_eval's numbers",
          f"{C.read_json(EXP3_RESULTS)['runs'][0]['eval']['test']['weighted_acc']:.4f}"
          in md)
    check("every option is in the report", all(f"`{k}`" in md for k in defaults))
    check("no missing values leak into the report",
          not re.search(r"\bnan\b|\bNone\b(?!\])", md.split("Heads (hop sets")[0]),
          re.findall(r".*(?:nan|None).*", md)[:2])
    rows = list(__import__("csv").reader(open(os.path.join(out, "results.csv"),
                                              encoding="utf-8")))
    check("results.csv has a header and one line per table row", len(rows) == 1 + 8,
          len(rows))


def _raises(fn):
    try:
        fn()
    except CF.ConfigError:
        return True
    return False


def test_old74(tmp):
    print("old74: a run of 7431735 (no --amp yet) is matched to its own code")
    old_run(tmp, "7431735")
    out, v = free_check(tmp, "7431735")
    if v is None:
        return
    check("its candidates are the old revisions with the same options",
          E.revisions_by_args(X.parse_log(v["log"])["args"])
          == ["7431735", "18959ba", "56e95ae", "6ed649d"])
    rc, text = py("config.py", "--vanilla", os.path.join(out, "vanilla_pemb.json"),
                  "--exp3", EXP3_RESULTS, "--out", os.path.join(out, "config.json"),
                  "--num_workers", "0", cwd=tmp)
    check("EXP 1 also computes what 7431735's model did", rc == 0, text[-2000:])
    found = E.pick_log(O.SPEC, [tmp])
    check("pick_log finds the path-embedding run and not a MERW one",
          os.path.samefile(found, v["log"])
          and not E.spec_matches(E.RUNS[0], X.parse_log(found)["args"]))


def test_pipeline(tmp):
    print("pipeline: run.sh --quick end to end")
    old_run(tmp, "47c00b4")
    env = dict(ENV, GPUS="0", PEMB_WORKDIR=tmp, PEMB_ROOT=tmp + "/o", PEMB_WORKERS="0",
               PEMB_PYTHON=sys.executable.replace(os.sep, "/"))
    p = subprocess.run(["bash", "scripts/pattern_pemb/run.sh", "--quick"], cwd=C.EXP_DIR,
                       env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    text = p.stdout.decode("utf-8", "replace")
    base = tmp + "/o/results/pattern_pemb_quick"
    check("run.sh --quick finishes and writes REPORT.md and results.csv",
          p.returncode == 0 and all(os.path.exists(f"{base}/{f}") for f in
                                    ("REPORT.md", "results.csv", "config.json")),
          text[-2500:] if p.returncode else "")
    runs = sorted(os.listdir(f"{base}/train")) if os.path.isdir(f"{base}/train") else []
    check("quick: seed 0 only, EXP 1 then EXP 2, 2 epochs each",
          runs == ["EXP1_s0.json", "EXP2_s0.json"]
          and all(C.read_json(f"{base}/train/{r}")["epochs_run"] == 2 for r in runs)
          and text.index("start EXP1 seed 0") < text.index("start EXP2 seed 0"), runs)
    check("the report says it is a quick run, and nothing was pushed",
          "QUICK RUN" in open(f"{base}/REPORT.md", encoding="utf-8").read()
          and "quick run done (not pushed)" in text and "pushed to" not in
          text.replace("not pushed", ""))
    t0 = time.time()
    p = subprocess.run(["bash", "scripts/pattern_pemb/run.sh", "--quick"], cwd=C.EXP_DIR,
                       env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    text = p.stdout.decode("utf-8", "replace")
    check("rerunning resumes: every finished step is skipped",
          p.returncode == 0 and text.count("[skip]") == 4, f"{time.time() - t0:.0f} s")

    # diag.sh on the finished results; EXP 3's checkpoint is missing here on purpose.
    shutil.copytree(base, tmp + "/o/results/pattern_pemb")
    v = C.read_json(f"{base}/vanilla_pemb.json")
    fake3 = tmp + "/exp3_missing.json"
    C.write_json(fake3, {"runs": [dict(v, name="EXP 3", checkpoint=tmp + "/nowhere.pt")]})
    p = subprocess.run(["bash", "scripts/pattern_pemb/diag.sh"], cwd=C.EXP_DIR,
                       env=dict(env, PEMB_EXP3=fake3), stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT)
    text = p.stdout.decode("utf-8", "replace")
    md = open(tmp + "/o/results/pattern_pemb/REPORT.md", encoding="utf-8").read()
    rows = {l.split("|")[1].strip(): l for l in md.splitlines() if l.startswith("| ")}
    van = [l for k, l in rows.items() if k.startswith("vanilla_pemb")]
    e3 = [l for k, l in rows.items() if k.startswith("EXP 3")]
    check("diag.sh: vanilla_pemb gets diagnostics, a missing EXP 3 checkpoint is "
          "reported and leaves n/a, and nothing is pushed",
          p.returncode == 0 and "CANNOT RE-EVALUATE" in text and "not pushed" in text
          and van and "n/a / n/a" not in van[0].split("|")[5]
          and e3 and e3[0].split("|")[5].strip() == "n/a / n/a", text[-2000:])


def test_diag(tmp):
    print("diag: AUROC and the val-chosen cutoff against brute force")
    from scripts.pattern_pemb import diag as D
    rng = np.random.default_rng(0)
    for trial in range(3):
        y = rng.random(400) < 0.2
        p = np.round(np.clip(0.3 * y + rng.random(400) * 0.8, 0, 1), 2)   # many ties
        pos, neg = p[y], p[~y]
        brute = ((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()
                 ) / (pos.size * neg.size)
        check(f"AUROC = pair counting with ties as half (trial {trial})",
              abs(D.auroc(p, y) - brute) < 1e-12, f"{D.auroc(p, y)} vs {brute}")
        cands = np.concatenate([np.unique(p), [p.max() + 1]])
        best = max(D.weighted_at(p, y, c)["weighted_acc"] for c in cands)
        cut = D.best_cutoff(p, y)
        check(f"the cutoff reaches the best weighted accuracy over every cutoff "
              f"(trial {trial})", abs(D.weighted_at(p, y, cut)["weighted_acc"] - best)
              < 1e-12 and not np.isin(cut, p))
    check("a perfect ranking has AUROC 1 and a cutoff between the classes",
          D.auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
          and 0.2 < D.best_cutoff([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) < 0.8)
    pre = os.path.join(tmp, "r")
    for s, (pp, yy) in {"val": ([0.1, 0.4, 0.6], [0, 1, 1]),
                        "test": ([0.2, 0.35, 0.1], [0, 1, 0])}.items():
        np.savez(f"{pre}_{s}.npz", prob_pattern=np.array(pp, np.float16),
                 label=np.array(yy, np.uint8))
    d = D.diagnostics(pre)
    check("the cutoff is chosen on val and applied unchanged to test",
          0.1 < d["cutoff"] < 0.4 and d["tuned_test_weighted_acc"] == 1.0
          and d["auroc_test"] == 1.0, d)
    check("missing prediction files give no diagnostics",
          D.diagnostics(os.path.join(tmp, "none")) == {})
    check("gates: absolute values", D.abs_gates([-0.3, 0.2]) == [0.3, 0.2]
          and D.abs_gates(None) is None)


def test_hygiene(tmp):
    print("hygiene: repository rules")
    src = {f: open(os.path.join(HERE, f), encoding="utf-8").read()
           for f in os.listdir(HERE) if f.endswith((".py", ".sh"))
           and f != os.path.basename(__file__)}
    bad = [f"{f}: {l.strip()}" for f, s in src.items() for l in s.splitlines()
           if re.search(r"(?<!external)/tmp\b", l) and "never" not in l]
    check("no script uses /tmp, and TMPDIR is external/tmp",
          not bad and 'export TMPDIR="$REPO/external/tmp"' in src["run.sh"]
          and os.environ["TMPDIR"].replace("\\", "/").endswith("external/tmp"),
          "; ".join(bad))
    api = re.compile(r"\.(any|all)\(\s*(dim\s*=\s*)?\(|torch\.(compile|func|vmap)\b|"
                     r"scaled_dot_product|\.mT\b|cuda:[1-9]")
    check("no torch-2-only call and no hard-coded device",
          not [f for f, s in src.items() if api.search(s)])
    sh = src["run.sh"]
    check("each worker gets its own GPU, from GPUS (default 1 3), in the command",
          'read -r -a GPU_LIST <<< "${GPUS:-1 3}"' in sh
          and 'CUDA_VISIBLE_DEVICES="$gpu"' in sh and "CUDA_DEVICE_ORDER=PCI_BUS_ID" in sh)
    check("8 GPU-hours: 2 h per run by default, 4 runs",
          'MAX_HOURS="${PEMB_MAX_HOURS:-2}"' in sh and "SEEDS=(0 1)" in sh)
    check("the full run pushes to pattern-pemb, the quick one does not",
          "BRANCH=pattern-pemb" in sh and 'git push origin "$BRANCH"' in sh
          and sh.index("quick run done (not pushed)") < sh.index("git push"))
    check("nothing about the pattern-improve plan",
          not [f for f, s in src.items() if re.search(
              r"sbm_weighted_ce|rwse|rrwp|degree_scaler|select_metric", s)])


GROUPS = {"old47": test_old47, "old74": test_old74, "pipeline": test_pipeline,
          "hygiene": test_hygiene, "diag": test_diag}
LANES = [["old47", "diag"], ["old74", "pipeline", "hygiene"]]   # 2 at a time (2 cores)


def main() -> int:
    names = sys.argv[1:]
    if not names:
        print(f"pattern_pemb tests | {version_banner()}\n", flush=True)
        t0 = time.time()
        env = dict(ENV, OMP_NUM_THREADS="1")
        ps = [subprocess.Popen([sys.executable, os.path.abspath(__file__), *lane], env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
              for lane in LANES]
        bad = passed = 0
        for lane, p in zip(LANES, ps):
            text = p.communicate()[0].decode("utf-8", "replace")
            passed += text.count("[PASS]")
            if p.returncode:
                bad += 1
                print("\n".join(text.splitlines()[-80:]))
            else:
                print("\n".join(l for l in text.splitlines()
                                if l.split(":")[0] in GROUPS or l.startswith("  [PASS]")))
        print(f"\n{passed} passed, {bad} lane(s) failed, {time.time() - t0:.0f} s")
        return 1 if bad else 0
    install_loader_filter()
    torch.set_num_threads(1)
    for n in names:
        tmp = scratch_dir(f"pemb_{n}_").replace(os.sep, "/")
        try:
            GROUPS[n](tmp)
        except Exception as e:          # report, then go on with the next group
            import traceback
            traceback.print_exc()
            check(f"{n} ran to the end", False, f"{type(e).__name__}: {e}")
        finally:
            os.chdir(C.EXP_DIR)
            shutil.rmtree(tmp, ignore_errors=True)
    if FAILED:
        print("FAILED: " + "; ".join(FAILED))
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
