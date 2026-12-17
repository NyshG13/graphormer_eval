"""Orchestration + report tests: run.sh's stage logic and REPORT.md, no GPU.

A stub trainer stands in for the real one (via STRUCT_SPARSE_TRAIN_CMD), so
this exercises run.sh itself — stage order, resumability, the validation-only
tuning selection, the robustness loop and the report — in seconds.

    python -m scripts.struct_sparse.test_pipeline
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys

# Make this repo importable however the file is invoked: as a module
# (``python -m scripts.struct_sparse.<name>``) or as a script
# (``python scripts/struct_sparse/<name>.py``), from any working directory.
import os as _os
import sys as _sys

_EXP_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(
    _os.path.abspath(__file__))))
if _EXP_DIR not in _sys.path:
    _sys.path.insert(0, _EXP_DIR)

# Scratch space under $REPO/external/tmp, never the shared /tmp,
# which this VM sweeps while jobs are still running. Importing it
# also redirects TMPDIR for this process and its subprocesses.
from scripts.struct_sparse.scratch import scratch_dir
# The dataset loader prints debug banners on every call; drop them so the
# pass/fail lines stay readable (STRUCT_SPARSE_VERBOSE=1 shows them).
from scripts.struct_sparse.quiet import install_loader_filter


HERE = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))

_FAILURES = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        _FAILURES.append(name)


# --------------------------------------------------------------------------
STUB = r'''
"""Stub trainer: writes a deterministic result JSON and a dummy checkpoint."""
import hashlib, json, os, sys

def num(seed_text, lo, hi):
    h = int(hashlib.sha256(seed_text.encode()).hexdigest()[:8], 16)
    return lo + (hi - lo) * (h % 1000) / 1000.0

a = sys.argv[1:]
def get(flag, default=None):
    return a[a.index(flag) + 1] if flag in a else default

out = get("--out")
variant = get("--variant", "A")
seed = int(get("--seed", "0"))
ckpt = get("--ckpt")
robust_from = get("--robust_from")
attn = {"attn_activation": get("--attn_activation", "softmax"),
        "entmax_alpha_mode": get("--entmax_alpha_mode", "fixed"),
        "entmax_alpha": float(get("--entmax_alpha", 1.5)),
        "entmax_warmup_frac": float(get("--entmax_warmup_frac", 0.2)),
        "entmax_n_iter": 25,
        "attn_ib": get("--attn_ib", "off"), "ib_temp": 1.0,
        "ib_beta": float(get("--ib_beta", 1.0)), "ib_r": 0.9,
        "ib_r_final": float(get("--ib_r_final", 0.7))}
os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)

if robust_from:
    res = {"variant": variant, "seed": seed, "checkpoint": robust_from,
           "edge_seed": 12345, "attention": attn,
           "by_extra_edge_frac": {
               "0.0": num(f"{variant}{seed}t", 0.24, 0.26),
               "0.05": num(f"{variant}{seed}a", 0.25, 0.27),
               "0.1": num(f"{variant}{seed}b", 0.26, 0.29)}}
else:
    key = f"{variant}|{seed}|{json.dumps(attn, sort_keys=True)}"
    # B1/B3 land slightly better than A, B2 slightly worse, so the decision
    # rule has something to chew on.
    shift = {"A": 0.0, "B1": -0.004, "B2": 0.003, "B3": -0.002}[variant]
    val = num(key + "v", 0.243, 0.250) + shift
    layers = [{"alpha": [1.4 + 0.01 * h for h in range(16)],
               "zero_frac": [0.1 + 0.02 * h for h in range(16)],
               "entropy": [3.0 - 0.05 * h for h in range(16)],
               "p_mean": [0.8 - 0.01 * h for h in range(16)],
               "p_low_frac": [0.01 * h for h in range(16)],
               "ib_penalty": 0.012} for _ in range(4)]
    res = {"variant": variant, "seed": seed, "dataset": "Peptides-struct",
           "config_103": {}, "attention": attn,
           "n_params": 850059, "n_params_vs_103": 0,
           "best_val_mae": val, "best_epoch": 55, "epochs_run": 66,
           "train_time_s": 6000.0, "reference_val_mae_103": 0.244492,
           "max_epochs": 200, "patience": 10, "batch_size": 32,
           "train_fraction": 1.0,
           "test_mae": (val + 0.01) if "--eval_test" in a else None,
           "val_diagnostics_at_best": layers,
           "test_diagnostics": layers if "--eval_test" in a else [],
           "history": [], "checkpoint": ckpt}
    if ckpt:
        os.makedirs(os.path.dirname(os.path.abspath(ckpt)) or ".", exist_ok=True)
        open(ckpt, "wb").write(b"stub")

with open(out, "w") as f:
    json.dump(res, f, indent=2)
print(f"[stub] wrote {out}")
'''


def run_pipeline(workdir: str, extra_env: dict,
                 extra_args=()) -> subprocess.CompletedProcess:
    stub_path = os.path.join(workdir, "stub_train.py")
    with open(stub_path, "w") as f:
        f.write(STUB)
    env = dict(os.environ)
    env.update({
        "STRUCT_SPARSE_TRAIN_CMD": f"{sys.executable} {stub_path}",
        # run.sh must use the interpreter under test, not whatever `python`
        # resolves to on PATH: these tests also run in a torch-1.13 venv.
        "STRUCT_SPARSE_PYTHON": sys.executable,
        "CUDA_VISIBLE_DEVICES": "3",
        **extra_env,
    })
    return subprocess.run(
        ["bash", os.path.join("scripts", "struct_sparse", "run.sh"), "--quick",
         *extra_args],
        cwd=EXP_DIR, env=env, capture_output=True, text=True, timeout=900)


def test_run_sh(workdir):
    print("1. run.sh --quick with a stub trainer")
    res = run_pipeline(workdir, {})
    ok = res.returncode == 0
    check("run.sh exits 0", ok, f"rc={res.returncode}")
    if not ok:
        print(res.stdout[-3000:])
        print(res.stderr[-3000:])

    base = os.path.join(EXP_DIR, "results", "struct_sparse_quick")
    logs = os.path.join(EXP_DIR, "logs", "struct_sparse_quick")
    check("quick mode writes to results/struct_sparse_quick",
          os.path.isdir(base))
    partA = sorted(os.listdir(os.path.join(base, "partA")))
    check("PART A ran for 1 seed, named as the report and robustness expect",
          partA == ["A_s0.json"], ", ".join(partA) or "(empty)")
    tune = sorted(os.listdir(os.path.join(base, "tune")))
    check("one tuning config per variant, plus B3",
          len(tune) == 3 and any(t.startswith("B3") for t in tune),
          ", ".join(tune))
    final = sorted(os.listdir(os.path.join(base, "final")))
    check("final runs for B1, B2, B3", len(final) == 3, ", ".join(final))
    robust = sorted(os.listdir(os.path.join(base, "robust")))
    check("robustness ran for A, B1, B2, B3",
          robust == ["A_s0.json", "B1_s0.json", "B2_s0.json", "B3_s0.json"],
          ", ".join(robust) or "(empty)")
    check("REPORT.md and results.csv exist",
          os.path.exists(os.path.join(base, "REPORT.md"))
          and os.path.exists(os.path.join(base, "results.csv")))

    prog = open(os.path.join(logs, "progress.txt"), encoding="utf-8").read()
    stages = [l.split("START  ")[1] for l in prog.splitlines() if "START  " in l]
    expected = ["PART A", "PART B tuning", "PART B finals", "Robustness",
                "Report"]
    check("progress.txt records the stages in exactly the required order",
          len(stages) == len(expected)
          and all(s.startswith(e) for s, e in zip(stages, expected)),
          " -> ".join(s[:24] for s in stages) or "(no stages)")
    check("progress.txt records elapsed time per stage",
          prog.count("elapsed") == len(expected),
          f"{prog.count('elapsed')} END lines")
    check("the chosen tuning configs are recorded in progress.txt",
          "SELECT B1:" in prog and "SELECT B2:" in prog)
    check("quick mode does not push", "not pushing" in res.stdout,
          "run.sh reported quick mode")

    # Tuning must not pass --eval_test; final runs must.
    with open(os.path.join(base, "tune", tune[0]), encoding="utf-8") as f:
        check("tuning runs never read test", json.load(f)["test_mae"] is None)
    with open(os.path.join(base, "final", final[0]), encoding="utf-8") as f:
        check("final runs read test", json.load(f)["test_mae"] is not None)

    # Second call must be a no-op (resumability).
    before = {p: os.path.getmtime(os.path.join(dp, p))
              for dp, _, fs in os.walk(base) for p in fs if p.endswith(".json")}
    res2 = run_pipeline(workdir, {})
    after = {p: os.path.getmtime(os.path.join(dp, p))
             for dp, _, fs in os.walk(base) for p in fs if p.endswith(".json")}
    # PART A -> push -> PART B tuning: in quick mode the push is a no-op that
    # still announces itself, so stdout shows where it sits in the sequence.
    try:
        a_end = res.stdout.index("=== END PART A")
        pushed = res.stdout.index("quick mode: not pushing")
        b_start = res.stdout.index("=== START PART B tuning")
        order_ok = a_end < pushed < b_start
    except ValueError:
        order_ok = False
    check("the baseline is pushed before PART B starts", order_ok,
          "PART A -> push -> PART B tuning")
    check("the environment banner reaches progress.txt",
          "ENV    python" in prog and "torch" in prog,
          next((l for l in prog.splitlines() if "ENV" in l), "(none)")[:90])
    check("re-running skips completed runs",
          res2.returncode == 0 and before == after
          and res2.stdout.count("skip") >= 10,
          f"{res2.stdout.count('skip')} skips, no JSON rewritten")
    return base


def test_multi_gpu(workdir):
    print("2. --gpus spreads the pending runs over several GPUs")
    for d in ("results/struct_sparse_quick", "logs/struct_sparse_quick",
              "checkpoints_struct_sparse_quick"):
        shutil.rmtree(os.path.join(EXP_DIR, d), ignore_errors=True)
    res = run_pipeline(workdir, {}, extra_args=["--gpus", "0 1"])
    check("run.sh exits 0 with --gpus", res.returncode == 0,
          f"rc={res.returncode}")
    check("both GPUs are used", "on GPU 0" in res.stdout and "on GPU 1" in res.stdout,
          f"{res.stdout.count('on GPU 0')} run(s) on 0, "
          f"{res.stdout.count('on GPU 1')} run(s) on 1")
    base = os.path.join(EXP_DIR, "results", "struct_sparse_quick")
    n = sum(len(fs) for _, _, fs in os.walk(base))
    check("every run still produced a result", n >= 9, f"{n} files under {base}")
    check("comma-separated --gpus is accepted too",
          run_pipeline(workdir, {}, extra_args=["--gpus", "0,1"]).returncode == 0)
    return base


def test_report(base):
    print("3. the generated report")
    md = open(os.path.join(base, "REPORT.md"), encoding="utf-8").read()
    for heading in ("PART A vs Optuna trial #103", "Decision rule",
                    "Final results", "Tuning (validation MAE only",
                    "Sparsity diagnostics", "Robustness", "Verdict"):
        check(f"section present: {heading}", heading in md)
    rule_at = md.index("Decision rule")
    table_at = md.index("| variant | test MAE")
    check("the decision rule comes before the results table", rule_at < table_at)
    check("the report names the far-hop head rows",
          "| 3 | 15 | 0,38–39 |" in md,
          "last layer / last head row with its hop set")
    check("verdict uses plain English",
          any(w in md for w in ("**helps**", "**does not help**", "**hurts**")))

    with open(os.path.join(base, "results.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    stages = {r["stage"] for r in rows}
    check("CSV covers final, tuning and robustness rows",
          {"final", "tune"} <= stages
          and any(s.startswith("robust_extra_edges") for s in stages),
          ", ".join(sorted(stages)))
    check("CSV records the attention flags per row",
          all("attn_attn_activation" in r for r in rows if r["stage"] == "final"))


def test_report_without_part_a(base, workdir):
    print("4. the interim report, before PART A has run")
    stash = os.path.join(workdir, "partA_stash")
    shutil.move(os.path.join(base, "partA"), stash)
    os.makedirs(os.path.join(base, "partA"), exist_ok=True)
    try:
        out = subprocess.run(
            [sys.executable, "-m", "scripts.struct_sparse.report",
             "--dir", os.path.relpath(base, EXP_DIR)],
            cwd=EXP_DIR, capture_output=True, text=True)
        check("the report still builds with no baseline", out.returncode == 0,
              out.stderr.strip()[-300:])
        md = open(os.path.join(base, "REPORT.md"), encoding="utf-8").read()
        check("it says the baseline is pending",
              "PART B only (baseline pending)" in md
              and "has not run yet" in md)
        check("it still shows PART B's own numbers",
              "| B1 — entmax |" in md and "test MAE (mean ± std)" in md)
        verdict = md[md.index("## 7. Verdict"):]
        check("it gives no verdict yet",
              "no verdict can be given" in verdict
              and "**helps**" not in verdict and "**hurts**" not in verdict,
              "the rule's own wording in section 2 is not a verdict")
        check("it still shows the tuning table and the diagnostics",
              "Tuning (validation MAE only" in md
              and "Sparsity diagnostics" in md)
    finally:
        shutil.rmtree(os.path.join(base, "partA"), ignore_errors=True)
        shutil.move(stash, os.path.join(base, "partA"))


def test_select_best(workdir):
    print("5. select_best picks the lowest validation MAE")
    d = os.path.join(workdir, "tune")
    os.makedirs(d, exist_ok=True)
    specs = [("B1_fixed_a1.5_w0.1", 0.250, {"entmax_warmup_frac": 0.1}),
             ("B1_fixed_a1.5_w0.3", 0.246, {"entmax_warmup_frac": 0.3}),
             ("B1_learnable_a1.5_w0.1", 0.248,
              {"entmax_alpha_mode": "learnable", "entmax_warmup_frac": 0.1})]
    for name, val, over in specs:
        attn = {"attn_activation": "entmax", "entmax_alpha_mode": "fixed",
                "entmax_alpha": 1.5, "entmax_warmup_frac": 0.2,
                "entmax_n_iter": 25, "attn_ib": "off", "ib_temp": 1.0,
                "ib_beta": 1.0, "ib_r": 0.9, "ib_r_final": 0.7}
        attn.update(over)
        with open(os.path.join(d, f"{name}.json"), "w") as f:
            json.dump({"best_val_mae": val, "attention": attn}, f)
    out = subprocess.run(
        [sys.executable, "-m", "scripts.struct_sparse.select_best",
         "--dir", d, "--prefix", "B1"],
        cwd=EXP_DIR, capture_output=True, text=True)
    flags = out.stdout.strip()
    check("emits the flags of the best config",
          flags == "--attn_activation entmax --entmax_alpha_mode fixed "
                   "--entmax_alpha 1.5 --entmax_warmup_frac 0.3",
          flags)


def main() -> int:
    install_loader_filter()
    workdir = scratch_dir("struct_sparse_pipeline_")
    # Keep the quick-mode outputs out of the working tree.
    for d in ("results/struct_sparse_quick", "logs/struct_sparse_quick",
              "checkpoints_struct_sparse_quick"):
        shutil.rmtree(os.path.join(EXP_DIR, d), ignore_errors=True)
    print(f"Pipeline tests (scratch {workdir})\n")
    try:
        base = test_run_sh(workdir)
        print()
        base = test_multi_gpu(workdir)
        print()
        test_report(base)
        print()
        test_report_without_part_a(base, workdir)
        print()
        test_select_best(workdir)
        print()
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
        for d in ("results/struct_sparse_quick", "logs/struct_sparse_quick",
                  "checkpoints_struct_sparse_quick"):
            shutil.rmtree(os.path.join(EXP_DIR, d), ignore_errors=True)
    if _FAILURES:
        print(f"{len(_FAILURES)} FAILED: {', '.join(_FAILURES)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
