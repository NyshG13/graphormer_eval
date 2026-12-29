"""Find the checkpoints, export the code they were trained with, and evaluate each one.

    python fp_run.py --out results/fingerprints --src <folder with checkpoints_*/ and data/>
Finished checkpoints are skipped. With --device cuda, one checkpoint per GPU at a time.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import queue
import re
import subprocess
import sys
import tarfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fp_adapters import DATASETS  # noqa: E402

VERSION = 2                    # as in fp_evaluate.py
SUB = "new_experiments/graph_exp_new"
FIXED = {
    "pattern": "checkpoints_pattern_improve_followup/R7_s*.pt",
    "struct": "checkpoints_struct_sparse/A_s*.pt",
    "cora_pub": "checkpoints_cora_llm/runs/planetoid/ta_e_e5/s*/best_Cora.pt",
    "cora_602020": "checkpoints_cora_llm/runs/random_602020/ta_e5/s*/best_Cora.pt",
}
# Trained by the mentor: looked for under --src and --extra, by folder name.
NAMED = {"func": ("G16a*", "best_Peptides-func.pt"), "zinc": ("combined_s*", "best_ZINC12k.pt")}


def find(src, extra):
    out, taken = [], set()
    for d, pat in FIXED.items():
        out += [(d, p) for p in glob.glob(os.path.join(src, pat)) if "_resume" not in p]
    for d, (folder, name) in NAMED.items():
        hits = glob.glob(os.path.join(src, "*", folder, name))
        for e in filter(None, [extra]):
            hits += glob.glob(os.path.join(e, "**", folder, name), recursive=True)
        out += [(d, p) for p in hits]
    jobs = []
    for d, p in sorted(out):
        m = re.search(r"_s(\d+)\.pt$", p) or re.search(r"s(\d+)$", os.path.dirname(p))
        seed = int(m.group(1)) if m else 0
        while (d, seed) in taken:                 # two files with one seed: keep both apart
            seed += 100
        taken.add((d, seed))
        jobs.append((d, seed, os.path.abspath(p)))
    return jobs


def export_code(repo, rev, root):
    """Python and JSON files of one revision; returns its graph_exp_new folder."""
    dst = os.path.join(root, rev)
    mark = os.path.join(dst, ".complete")
    if not os.path.exists(mark):
        os.makedirs(dst, exist_ok=True)
        tar = os.path.join(dst, "code.tar")
        names = subprocess.run(["git", "-C", repo, "ls-tree", "-r", "--name-only",
                                "--full-tree", rev, SUB], check=True,
                               stdout=subprocess.PIPE).stdout.decode()
        kinds = [k for k in ("py", "json") if f".{k}\n" in names]    # git fails on no match
        subprocess.run(["git", "-C", repo, "archive", "-o", tar, rev, "--"]
                       + [f":(glob){SUB}/**/*.{k}" for k in kinds], check=True)
        with tarfile.open(tar) as t:
            t.extractall(dst)
        os.remove(tar)
        open(mark, "w").close()
    return os.path.join(dst, *SUB.split("/"))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--logs", required=True)
    p.add_argument("--src", required=True)
    p.add_argument("--extra", default="")
    p.add_argument("--repo", required=True)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--gpus", default="")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--quick", action="store_true", help="One seed, 2 test batches.")
    p.add_argument("--only", default="", help="Comma list of dataset keys.")
    a = p.parse_args()
    a.out, a.logs = os.path.abspath(a.out), os.path.abspath(a.logs)
    os.makedirs(os.path.join(a.out, "runs"), exist_ok=True)
    os.makedirs(a.logs, exist_ok=True)

    jobs = find(a.src, a.extra)
    only = set(filter(None, a.only.split(",")))
    if only:
        jobs = [j for j in jobs if j[0] in only]
    if a.quick:
        first = {}
        for j in jobs:
            first.setdefault(j[0], j)
        jobs = list(first.values())
    for d in DATASETS:
        n = [s for k, s, _ in jobs if k == d]
        print(f"   {DATASETS[d]['title']:<18} {DATASETS[d]['model']:<36} "
              + (f"{len(n)} checkpoint(s), seeds {n}" if n else "NO CHECKPOINT FOUND: skipped"),
              flush=True)
    if not jobs:
        print("no checkpoints found; check FP_SRC")
        return 1
    root = os.path.join(a.repo, "external", "fp_code")
    code = {r: export_code(a.repo, r, root)
            for r in sorted({r for d, _, _ in jobs for r in DATASETS[d]["revs"]})}

    todo, failed, lock = queue.Queue(), [], threading.Lock()
    loading = {d: threading.Lock() for d in DATASETS}
    for j in jobs:
        todo.put(j)

    def note(msg):
        line = f"[{time.strftime('%F %T')}] {msg}"
        with lock:
            print(line, flush=True)
            with open(os.path.join(a.logs, "progress.txt"), "a") as f:
                f.write(line + "\n")

    def one(d, seed, ckpt, gpu):
        name = f"{d}_s{seed}"
        out = os.path.join(a.out, "runs", name + ".json")
        if os.path.exists(out):
            with open(out) as f:
                if json.load(f).get("version", 1) >= VERSION:
                    return note(f"skip   {name} (finished)")
        where = f"GPU {gpu}" if gpu is not None else "CPU"
        t0, codes = time.time(), []
        for rev in DATASETS[d]["revs"]:
            note(f"START  {name} on {where}, code {rev}")
            env = dict(os.environ, FP_CODE=code[rev], PYTHONUNBUFFERED="1")
            env.pop("PYTHONPATH", None)
            env["CUDA_VISIBLE_DEVICES"] = "-1" if gpu is None else gpu
            cmd = [sys.executable, os.path.join(HERE, "fp_evaluate.py"), "--dataset", d,
                   "--ckpt", ckpt, "--out", out, "--seed", str(seed), "--rev", rev,
                   "--device", "cpu" if gpu is None else "cuda:0", "--workers", str(a.workers),
                   "--limit", "2" if a.quick else "0"]
            with open(os.path.join(a.logs, name + ".log"), "a") as log:
                # One loader per dataset at a time: it may have to build the data cache.
                with loading[d]:
                    if os.path.exists(out + ".ready"):
                        os.remove(out + ".ready")
                    q = subprocess.Popen(cmd, cwd=a.src, env=env, stdout=log,
                                         stderr=subprocess.STDOUT)
                    while q.poll() is None and not os.path.exists(out + ".ready"):
                        time.sleep(1)
                rc = q.wait()
                codes.append(rc)
            if os.path.exists(out + ".ready"):
                os.remove(out + ".ready")
            if rc == 0:
                if os.path.exists(out + ".mismatch"):
                    os.remove(out + ".mismatch")
                return note(f"DONE   {name} in {(time.time() - t0) / 60:.1f} min")
        why = "recorded score not reproduced" if 3 in codes else f"exit codes {codes}"
        with lock:
            failed.append(name)
        note(f"FAILED {name}: {why}; see {os.path.join(a.logs, name + '.log')}")

    def worker(gpu):
        while True:
            try:
                j = todo.get_nowait()
            except queue.Empty:
                return
            try:
                one(*j, gpu)
            except Exception as e:                     # keep the other checkpoints going
                failed.append(j[0])
                note(f"FAILED {j[0]}_s{j[1]}: {e!r}")

    gpus = [g for g in re.split(r"[,\s]+", a.gpus) if g] if a.device == "cuda" else [None]
    threads = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    [t.start() for t in threads]
    [t.join() for t in threads]
    with open(os.path.join(a.out, "status.json"), "w") as f:
        json.dump({"checkpoints": {d: [s for k, s, _ in jobs if k == d] for d in DATASETS},
                   "failed": failed}, f, indent=1)
    if a.quick:
        n = {d: sum(k == d for k, _, _ in find(a.src, a.extra)) for d in DATASETS}
        print("quick run finished; full run has", sum(n.values()), "checkpoints:", n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
