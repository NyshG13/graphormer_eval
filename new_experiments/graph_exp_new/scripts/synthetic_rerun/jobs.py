"""Synthetic rerun: datasets, job queue and time estimate.

    jobs.py prep      generate the datasets and their distance caches (CPU)
    jobs.py find_old  list older binding-test results under $HOME
    jobs.py worker    take jobs from the queue and run them on one GPU
    jobs.py estimate  after --quick: time per run and the expected total

Queue (<logs>/queue/): a job is taken by locking locks/<job>.lock for as long as it
runs, so two workers (or two run.sh) never run the same job, and a killed run frees
it. usage/ holds the start and last-seen time of every attempt, for the GPU budget.
A finished run is a file <results>/runs/<job>.json; it is never run again.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time

import common as C

HEARTBEAT_S = 10.0


class Queue:
    def __init__(self, results, logs, budget_h=C.BUDGET_H, run_id="0"):
        self.results, self.logs, self.budget, self.run_id = results, logs, budget_h, run_id
        self.dir = os.path.join(logs, "queue")
        for d in ("locks", "usage", "failed"):
            os.makedirs(os.path.join(self.dir, d), exist_ok=True)
        os.makedirs(os.path.join(results, "runs"), exist_ok=True)

    def note(self, text):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text}"
        print(line, flush=True)
        with open(os.path.join(self.logs, "progress.txt"), "a", encoding="utf-8",
                  newline="\n") as f:
            f.write(line + "\n")

    def out(self, name):
        return os.path.join(self.results, "runs", name + ".json")

    def failed(self, name):
        """Failed in THIS call of run.sh (a new call tries again)."""
        p = os.path.join(self.dir, "failed", name + ".json")
        return os.path.exists(p) and C.read_json(p)["run_id"] == self.run_id

    def gpu_hours(self):
        """Finished, failed, killed and running attempts, summed over GPUs."""
        d, total = os.path.join(self.dir, "usage"), 0.0
        for f in os.listdir(d):
            if f.endswith(".json"):
                u = C.read_json(os.path.join(d, f))
                total += u["last"] - u["start"]
        return total / 3600.0

    def take(self, jobs):
        """(job, its lock) for the first job nobody has, or (None, None)."""
        with C.FileLock(os.path.join(self.dir, "take.lock")):
            for job in jobs:
                name = job[0]
                if os.path.exists(self.out(name)) or self.failed(name):
                    continue
                lock = C.FileLock(os.path.join(self.dir, "locks", name + ".lock"))
                if not lock.acquire(blocking=False):
                    continue                        # running on another GPU
                if self.gpu_hours() >= self.budget:
                    lock.release()
                    self.note(f"BUDGET {self.gpu_hours():.2f} of {self.budget:g} GPU-hours "
                              f"used: {name} and later jobs are not started")
                    return None, None
                return job, lock
        return None, None

    def run(self, name, cmd, gpu, tmp_out, extra=None):
        """Run one command; its JSON line (tmp_out) becomes runs/<job>.json."""
        log = os.path.join(self.logs, name + ".log")
        usage = os.path.join(self.dir, "usage", f"{name}.{time.time_ns()}.json")
        if os.path.exists(tmp_out):
            os.remove(tmp_out)
        start = time.time()

        def beat():
            try:
                C.write_json(usage, {"job": name, "gpu": gpu, "start": start,
                                     "last": time.time()})
            except OSError as e:                    # bookkeeping never stops a run
                print(f"usage not written: {e}", flush=True)
        self.note(f"START  {name} on GPU {gpu}")
        beat()
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"\n=== {name} | GPU {gpu} | {time.ctime()}\n{' '.join(cmd)}\n")
            f.flush()
            child = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=C.EXP_DIR,
                                     env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu))
            last = time.time()
            try:
                while True:
                    try:
                        child.wait(timeout=1.0)
                        break
                    except subprocess.TimeoutExpired:
                        if time.time() - last >= HEARTBEAT_S:
                            beat()
                            last = time.time()
            except BaseException:                   # never leave a training run behind
                child.terminate()
                child.wait()
                raise
            finally:
                beat()
        sec, ok = time.time() - start, False
        if child.returncode == 0 and os.path.exists(tmp_out):
            with open(tmp_out, encoding="utf-8") as f:
                row = json.loads(f.readlines()[-1])
            C.write_json(self.out(name), dict(row, job=name, gpu=gpu, seconds=round(sec, 1),
                                              **(extra or {})))
            os.remove(tmp_out)
            ok = True
        else:
            C.write_json(os.path.join(self.dir, "failed", name + ".json"),
                         {"run_id": self.run_id, "exit": child.returncode})
        self.note(f"{'DONE  ' if ok else 'FAILED'} {name} on GPU {gpu} in {sec / 60:.1f} min"
                  + (f", test acc {row['test_mean']:.3f}" if ok
                     else f" (exit {child.returncode}), see {log}")
                  + f" | total {self.gpu_hours():.2f} GPU-hours")
        return ok


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=C.EXP_DIR,
                              capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def worker(a):
    def stop(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, stop)
    q = Queue(a.results, a.logs, a.budget_h, a.run_id)
    commit = git_commit()
    while True:
        job, lock = q.take(C.jobs(a.quick))
        if job is None:
            return
        name, ds, version, seed = job
        tmp = os.path.join(q.dir, name + ".jsonl")
        try:
            q.run(name, [sys.executable, "-u", os.path.join(C.EXP_DIR, "run_synthetic.py")]
                  + C.train_argv(ds, version, seed, a.data, tmp, a.quick, a.num_workers),
                  a.gpu, tmp, dict(ds=ds, version=version, seed=seed, commit=commit))
        finally:
            lock.release()


# ------------------------------------------------------------------- datasets
def _generate(job):
    cfg, data = job
    from synthetic_suite import generate
    return generate(cfg, data)


def global_fallback(dist_store, K, heads=8):
    """Share of graphs in which at least one hop head is global even with
    random_global_prob 0: the model lets a head attend everywhere in a graph that
    has no pair at the head's distances (_build_per_head_mask)."""
    from model_hop_masked_light import build_head_hop_sets
    first = max(min(k for k in s if k > 0) if any(k > 0 for k in s) else 0
                for s in build_head_hop_sets(K, heads))
    n = len(dist_store)
    return sum(int(dist_store[i].max()) < first for i in range(n)) / n


def prep(a):
    from multiprocessing import get_context
    from data import precompute_distance_matrices, precompute_predecessors
    from synthetic_suite import GEN_VERSION, SyntheticPathDataset
    os.makedirs(a.data, exist_ok=True)
    with open(os.path.join(a.data, ".gitignore"), "w") as f:
        f.write("*\n")
    todo = C.QUICK if a.quick else C.PRIORITY
    with C.FileLock(os.path.join(a.data, "prep.lock")):
        # meta.json is written last, so its presence means a complete dataset.
        miss = []
        for ds in todo:
            m = os.path.join(a.data, C.data_name(ds), "meta.json")
            if not (os.path.exists(m) and C.read_json(m).get("gen_version") == GEN_VERSION):
                miss.append((C.gen_cfg(ds), a.data))
        if C.TINY:                                  # tests: no worker processes
            a.cpu_workers = 1
            miss = [_generate(m) for m in miss] and []
        if miss:
            with get_context("spawn").Pool(min(len(miss), 4)) as pool:
                pool.map(_generate, miss, chunksize=1)
        info = {}
        old = old_rows()
        for ds in todo:
            root = os.path.join(a.data, C.data_name(ds))
            K = C.max_hops(ds)
            cache = os.path.join(root, f"dist_cache_h{K}")
            ready = os.path.join(cache, "READY")
            if os.path.isdir(cache) and not os.path.exists(ready):
                shutil.rmtree(cache)                # half-written by a killed run
            stores = {}
            for sp in ("train", "val", "test"):
                d = SyntheticPathDataset(root, sp)
                stores[sp] = precompute_distance_matrices(d, cache, sp, K, a.cpu_workers)
                precompute_predecessors(d, stores[sp], cache, sp, a.cpu_workers)
            open(ready, "w").close()
            meta = C.read_json(os.path.join(root, "meta.json"))
            o = old.get(C.data_name(ds))
            same = None if o is None else (
                abs(o["meta"]["threshold"] - meta["threshold"]) < 1e-9
                and o["meta"]["stats"] == meta["stats"])
            info[ds] = dict(name=C.data_name(ds), stats=meta["stats"], max_hops=K,
                            threshold=meta["threshold"], same_as_old=same,
                            global_fallback=round(global_fallback(stores["train"], K), 4))
            print(f"   {ds}: {C.data_name(ds)} | same graphs as the old suite: {same} | "
                  f"graphs with a head that falls back to global: "
                  f"{info[ds]['global_fallback']:.0%}", flush=True)
    C.write_json(os.path.join(a.results, "datasets.json"), info)


def old_rows():
    """dataset -> the old path_only row (synthetic_results_v2.jsonl)."""
    p, rows = os.path.join(C.EXP_DIR, "synthetic_results_v2.jsonl"), {}
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["args"]["use_path_embeddings"] and not r["args"]["use_edge_features"]:
                    rows[r["dataset"]] = r
    return rows


# ------------------------------------------------------------- older results
def find_old(a):
    """Older binding-test results under $HOME. Never fails the run."""
    home, found, t0 = os.path.realpath(a.home), [], time.time()
    skip = {".cache", ".conda", ".git", "site-packages", "node_modules", "miniconda3",
            "anaconda3", "envs", "pkgs"}
    complete = True
    for d, dirs, files in os.walk(home):
        if time.time() - t0 > a.seconds:
            complete = False
            break
        short = "~" + d[len(home):].replace(os.sep, "/")
        for f in files:
            if f == "synthetic_results_binding.jsonl":
                try:
                    with open(os.path.join(d, f), encoding="utf-8") as fh:
                        n = sum(1 for line in fh if line.strip())
                except (OSError, UnicodeError):
                    n = None
                found.append({"path": f"{short}/{f}", "rows": n})
        if "synthetic_logs_binding" in dirs:
            p, n, done = os.path.join(d, "synthetic_logs_binding"), 0, 0
            for f in (os.listdir(p) if os.access(p, os.R_OK) else []):
                if f.endswith(".log"):
                    n += 1
                    with open(os.path.join(p, f), encoding="utf-8", errors="replace") as fh:
                        done += any(line.startswith("RESULT") for line in fh)
            found.append({"path": f"{short}/synthetic_logs_binding/", "logs": n,
                          "finished": done})
        dirs[:] = [x for x in dirs if x not in skip]
    for r in found:
        print("   FOUND " + ", ".join(f"{k} {v}" for k, v in r.items()))
    if not found:
        print("   no older binding results" + ("" if complete else
              f" in the first {a.seconds} s of searching (search not complete)"))
    C.write_json(os.path.join(a.results, "older_binding_results.json"),
                 {"complete": complete, "found": found})


# ------------------------------------------------------------------- estimate
def estimate(a):
    sec, over = {}, {}
    print("\n   run                     sec/epoch  start-up  peak GPU memory")
    for name, ds, v, _ in C.jobs(quick=True):
        p = os.path.join(a.results, "runs", name + ".json")
        if not os.path.exists(p):
            print(f"   {name:<24} no result")
            continue
        r = C.read_json(p)
        b = r["runs"][0]
        s = b["epoch_seconds"][-1]
        sec[ds[:2], v], over[ds[:2], v] = s, max(r["seconds"] - sum(b["epoch_seconds"]), 0)
        print(f"   {name:<24} {s:8.1f} {over[ds[:2], v]:8.0f} s  {b.get('peak_mem_gb', 0):6.1f} GB")
    if len(sec) < len(C.QUICK) * 2:
        print("   no estimate: a quick run is missing")
        return
    likely = worst = 0.0
    fit = 0
    for _, ds, v, _ in C.jobs():
        s, o = sec[ds[:2], v], over[ds[:2], v]
        likely += (o + s * C.DATASETS[ds]["epochs_guess"]) / 3600
        worst += (o + s * C.BASE_ARGS["max_epochs"]) / 3600
        fit += likely <= a.budget_h
    print(f"\n   full run, 36 jobs: likely {likely:.1f} GPU-hours (epochs as in the old runs), "
          f"at most {worst:.1f}")
    print(f"   budget {a.budget_h:g} GPU-hours: about {fit} of 36 jobs fit in the likely case")
    print(f"   wall time with {a.n_gpus} GPU(s): about {min(likely, a.budget_h) / a.n_gpus:.1f} h")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prep", "find_old", "worker", "estimate"])
    p.add_argument("--results", required=True)
    p.add_argument("--logs")
    p.add_argument("--data")
    p.add_argument("--gpu", default="0")
    p.add_argument("--n_gpus", type=int, default=1)
    p.add_argument("--run_id", default="0")
    p.add_argument("--budget_h", type=float, default=C.BUDGET_H)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--cpu_workers", type=int, default=8)
    p.add_argument("--home", default=os.path.expanduser("~"))
    p.add_argument("--seconds", type=int, default=120)
    a = p.parse_args()
    globals()[a.cmd](a)


if __name__ == "__main__":
    main()
