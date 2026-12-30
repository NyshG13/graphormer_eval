"""Job queue for the GPU stages: one worker per GPU, one job per GPU at a time.

A job is taken by locking <logs>/<stage>/locks/<job>.lock while it runs; the system
frees the lock however the process ends, so a killed run is simply taken again. A
finished run is results/synthetic_bench/runs/<stage>/<job>.json and never repeats.
usage/ holds start and last-seen time of every attempt (failed ones too): GPU-hours.

  python -m synthetic_bench.jobs prep   --stage pilot          CPU: Graphormer's cache
  python -m synthetic_bench.jobs worker --stage pilot --gpu 1
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time

from synthetic_bench import tasks
from synthetic_bench.configs import MODELS, SEARCH
from synthetic_bench.train import write_json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results", "synthetic_bench")
EXT = os.path.join(ROOT, "external")
PILOT_LEVELS = ["C1", "C2", "T1_k2", "T1_k6", "T3_k5", "T3_k10"]
TUNE_LEVELS = ["C1", "C2", "T1_k6", "T3_k10"]           # one level per task, all in the pilot
C2_MORE_DATA = ["grit", "gps", "gatedgcn"]              # failed C2 in the pilot; longest first


def _train(model, level, config=0, n_train=None):
    name = f"{model}__{level}" + (f"_n{n_train}" if n_train else "") + (
        f"__c{config}" if config else "") + "__s0"
    args = ["--model", model, "--level", level, "--seed", "0", "--config", str(config)]
    return name, "synthetic_bench.train", args + (["--n_train", str(n_train)] if n_train else [])


def jobs(stage):
    """[(name, module, arguments)]; controls first, so a broken adapter shows early."""
    if stage in ("pilot", "quick"):
        out = [_train(m, lv) for lv in PILOT_LEVELS for m in MODELS]
        out.insert(5, ("gps_official_script__C2__s0", "synthetic_bench.official_gps",
                       ["--level", "C2", "--seed", "0"]))
        return out
    if stage == "c2check":                              # added after the pilot
        return [_train(m, "C2", n_train=8000) for m in C2_MORE_DATA] + [
            _train(m, "C2_k1") for m in MODELS]
    if stage == "tune":                                 # number 0 is the pilot's run
        return [_train(m, lv, c) for lv in TUNE_LEVELS
                for m in MODELS for c in range(1, len(SEARCH[m]))]
    if stage == "quick2":                               # the code paths of the two above
        return [_train(m, "C2_k1") for m in MODELS] + [
            _train(m, "T3_k10", c) for m in MODELS for c in range(1, len(SEARCH[m]))]
    raise ValueError(f"stage {stage!r} is not defined yet (waiting for the go-ahead)")


def data_dir(stage):
    return os.path.join(EXT, "synthetic_bench_data" + ("_quick" if stage.startswith("quick") else ""))


def runs_dir(stage):
    return os.path.join(RESULTS, "runs", stage)


def logs_dir(stage):
    return os.path.join(EXT, "synthetic_bench_logs", stage)


class FileLock:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path, self.f = path, None

    def acquire(self, blocking=True):
        while True:
            f = open(self.path, "a+")
            try:
                if os.name == "nt":
                    import msvcrt
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.f = f
                return True
            except OSError:
                f.close()
                if not blocking:
                    return False
                time.sleep(0.1)

    def release(self):
        if self.f is not None:
            self.f.close()                           # closing frees the lock
            self.f = None


def gpu_hours(stage):
    d, total = os.path.join(logs_dir(stage), "usage"), 0.0
    for f in os.listdir(d) if os.path.isdir(d) else []:
        if f.endswith(".json"):
            with open(os.path.join(d, f)) as h:
                u = json.load(h)
            total += u["last"] - u["start"]
    return total / 3600


def note(stage, text):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text}"
    print(line, flush=True)
    with open(os.path.join(logs_dir(stage), "progress.txt"), "a") as f:
        f.write(line + "\n")


def take(stage, run_id):
    logs, gate = logs_dir(stage), FileLock(os.path.join(logs_dir(stage), "locks", "take.lock"))
    gate.acquire()
    try:
        for job in jobs(stage):
            name = job[0]
            failed = os.path.join(logs, "failed", f"{name}.{run_id}")
            if os.path.exists(os.path.join(runs_dir(stage), name + ".json")) \
                    or os.path.exists(failed):
                continue
            lock = FileLock(os.path.join(logs, "locks", name + ".lock"))
            if lock.acquire(blocking=False):
                return job, lock
        return None, None
    finally:
        gate.release()


def die_with_parent():
    """Linux: the run is terminated if its worker is killed outright (PR_SET_PDEATHSIG)."""
    import ctypes
    ctypes.CDLL(None).prctl(1, signal.SIGTERM)


def run_job(stage, job, gpu, run_id, workers):
    name, module, args = job
    logs, out = logs_dir(stage), os.path.join(runs_dir(stage), name + ".json")
    attempt = time.time_ns()
    usage = os.path.join(logs, "usage", f"{name}.{attempt}.json")
    # Only the worker turns a run's output into a finished result.
    part = os.path.join(logs, "parts", f"{name}.{attempt}.json")
    cmd = [sys.executable, "-u", "-m", module, *args, "--data", data_dir(stage), "--out", part]
    if module.endswith(".train"):
        cmd += ["--workers", str(workers), "--ckpt",
                os.path.join(EXT, "synthetic_bench_ckpt", stage, name + ".pt")]
    if stage.startswith("quick"):
        cmd.append("--quick")
    start = time.time()
    beat = lambda: write_json(usage, dict(job=name, gpu=gpu, start=start, last=time.time()))
    note(stage, f"START  {name} on GPU {gpu}")
    beat()
    with open(os.path.join(logs, name + ".log"), "a") as f:
        f.write(f"\n=== GPU {gpu} | {time.ctime()}\n{' '.join(cmd)}\n")
        f.flush()
        child = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT,
                                 env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                                 preexec_fn=die_with_parent if sys.platform == "linux" else None)
        try:
            while True:
                try:
                    child.wait(timeout=10)
                    break
                except subprocess.TimeoutExpired:
                    beat()
        except BaseException:                        # never leave a training run behind
            child.terminate()
            child.wait()
            raise
        finally:
            beat()
    ok = child.returncode == 0 and os.path.exists(part)
    if ok:
        with open(part) as f:
            row = json.load(f)
        write_json(out, dict(row, job=name, gpu=gpu, job_seconds=round(time.time() - start, 1)))
        os.remove(part)
        # tuning is judged on validation only, so test accuracy is not shown there
        shown = "val" if stage == "tune" else "test"
        end = f"{shown} acc {row[shown + '_acc']:.3f}"
    else:
        os.makedirs(os.path.join(logs, "failed"), exist_ok=True)
        open(os.path.join(logs, "failed", f"{name}.{run_id}"), "w").close()
        end = f"exit {child.returncode}, see {os.path.join(logs, name + '.log')}"
    note(stage, f"{'DONE  ' if ok else 'FAILED'} {name} on GPU {gpu} in "
                f"{(time.time() - start) / 60:.1f} min, {end} | {gpu_hours(stage):.2f} GPU-hours")


def worker(a):
    def stop(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, stop)
    while True:
        job, lock = take(a.stage, a.run_id)
        if job is None:
            return
        try:
            run_job(a.stage, job, a.gpu, a.run_id, a.workers)
        finally:
            lock.release()


def prep(a):
    """Graphormer's shortest-path preprocessing, once per level, before GPUs are used."""
    from synthetic_bench import adapters
    from synthetic_bench.configs import DEFAULT
    ad = adapters.make("graphormer", DEFAULT["graphormer"], tasks.DIM + 2, tasks.DIM)
    levels = sorted({j[2][j[2].index("--level") + 1] for j in jobs(a.stage)
                     if j[0].startswith("graphormer")})
    for level in levels:
        t = time.time()
        for sp in tasks.SPLITS:
            limit = 2000 if sp == "train" and not a.stage.startswith("quick") else None
            ad.prepare(tasks.load(data_dir(a.stage), level, sp, limit))
        print(f"   {level}: {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["prep", "worker"])
    p.add_argument("--stage", required=True)
    p.add_argument("--gpu", default="")
    p.add_argument("--run_id", default="0")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    os.makedirs(logs_dir(a.stage), exist_ok=True)
    {"prep": prep, "worker": worker}[a.command](a)
