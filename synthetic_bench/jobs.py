"""Job queue for the GPU stages: one worker per GPU, one job per GPU at a time.

A job is taken by locking <logs>/<stage>/locks/<job>.lock while it runs; the system
frees the lock however the process ends, so a killed run is simply taken again. A
finished run is results/synthetic_bench/runs/<stage>/<job>.json and never repeats.
usage/ holds start and last-seen time of every attempt (failed ones too): GPU-hours.

  python -m synthetic_bench.jobs prep   --stage pilot          CPU: Graphormer's cache
  python -m synthetic_bench.jobs worker --stage pilot --gpu 1
  python -m synthetic_bench.jobs check  --stage pilot          lists missing runs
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
from synthetic_bench.configs import MODELS, SEARCH, SEEDS
from synthetic_bench.train import write_json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results", "synthetic_bench")
EXT = os.path.join(ROOT, "external")
PILOT_LEVELS = ["C1", "C2", "T1_k2", "T1_k6", "T3_k5", "T3_k10"]
TUNE_LEVELS = ["C1", "C2", "T1_k6", "T3_k10"]           # one level per task, all in the pilot
C2_MORE_DATA = ["grit", "gps", "gatedgcn"]              # failed C2 in the pilot; longest first


RETUNE = {"T1_k4": ["gatedgcn", "gps", "grit"],          # models that failed at the middle level
          "T3_k2": ["gatedgcn", "gps", "grit", "graphormer"]}
FULL_RUNS = [("grit", "T1_k6", 5), ("grit", "T1_k6", 7)]   # no early stopping
FINAL_LEVELS = [f"T3_k{k}" for k in (2, 5, 10, 20)] + [f"T1_k{k}" for k in (2, 4, 6, 8)] + [
    "C2", "C2_k1", "C1"]
FINAL_SIZES = [500, 8000]                               # T3_k10; 2,000 is the normal run
ABLATED = {"nopath": [lv for lv in FINAL_LEVELS if lv[:2] in ("T3", "C1")],
           "nomask": [lv for lv in FINAL_LEVELS if lv[:2] in ("T1", "T3")]}
NO_STOP = 1000                                          # patience longer than any run
# Baselines train for all epochs here (decided after the fix stage: some took off late).
FULL_LENGTH = ["T3_k5", "T3_k10", "T3_k20", "T1_k6", "T1_k8"]
FINAL_CONFIGS = os.path.join(RESULTS, "final_configs.json")


def _train(model, level, config=0, n_train=None, seed=0, ablate=None, full=False, show=True):
    name = model + (f"-{ablate}" if ablate else "") + f"__{level}" + (
        f"_n{n_train}" if n_train else "") + (f"__c{config}" if config and show else "") + (
        "__full" if full and show else "") + f"__s{seed}"
    args = ["--model", model, "--level", level, "--seed", str(seed), "--config", str(config)]
    for flag, v in (("--n_train", n_train), ("--ablate", ablate),
                    ("--patience", NO_STOP if full else None)):
        args += [flag, str(v)] if v else []
    return name, "synthetic_bench.train", args


def full_length(cfg, model, level, n_train=None):
    """No early stopping in phase 5? Not at 8,000 graphs: four times the steps per epoch."""
    return [model, level] in cfg["no_early_stopping"] or (
        model != "ours" and level in FULL_LENGTH and n_train != 8000)


def _final():
    with open(FINAL_CONFIGS) as f:
        cfg = json.load(f)
    run = lambda m, lv, s, n=None, ab=None: _train(
        m, lv, cfg["configs"][lv][m], n, s, ab, full=full_length(cfg, m, lv, n), show=False)
    slow = ["grit", "graphormer", "ours", "gps", "gatedgcn"]
    out = [run(m, "T3_k10", s, 8000) for m in slow for s in SEEDS]
    out += [run(m, lv, s) for lv in FINAL_LEVELS for m in slow for s in SEEDS]
    out += [run("ours", lv, s, None, ab) for ab in ABLATED for lv in ABLATED[ab] for s in SEEDS]
    return out + [run(m, "T3_k10", s, 500) for m in slow for s in SEEDS]


def _official(model, level, seed=1, n_train=None, recipe="official"):
    """A baseline with its authors' settings (configs.OFFICIAL)."""
    return (f"{model}-{recipe}__{level}" + (f"_n{n_train}" if n_train else "") + f"__s{seed}",
            "synthetic_bench.train", ["--model", model, "--level", level, "--seed", str(seed),
                                      "--recipe", recipe]
            + (["--n_train", str(n_train)] if n_train else []))


OFFICIAL_MODELS = ["graphormer", "grit", "gatedgcn", "gps"]          # longest first
OFFICIAL_PILOT = ["T3_k10", "T1_k6", "C1", "C2_k1"]


def parse(name):
    """'ours-nomask__T3_k10_n500__s1' -> ('ours', 'nomask', 'T3_k10', 500, 1)"""
    who, where, seed = name.split("__")
    model, _, ab = who.partition("-")
    level, _, n = where.partition("_n")
    return model, ab or None, level, int(n) if n else None, int(seed[1:])


def _attribution(train_stage, everything=False):
    """Trained models to explain: those whose median test accuracy over the seeds beats the
    best shortcut by 0.05. Ablations are not explained."""
    groups = {}
    for name, _, _ in jobs(train_stage):
        if name.count("__") == 2 and "-" not in name.split("__")[0]:
            groups.setdefault(name.rsplit("__", 1)[0], []).append(name)
    out = []
    for names in groups.values():
        paths = [os.path.join(runs_dir(train_stage), n + ".json") for n in names]
        if not all(map(os.path.exists, paths)):
            continue
        acc = []
        for path in paths:
            with open(path) as f:
                acc.append(json.load(f)["test_acc"])
        trivial = tasks.meta(data_dir(train_stage), parse(names[0])[2])["trivial"]
        if everything or sorted(acc)[len(acc) // 2] >= trivial + 0.05:
            out += [(n, "synthetic_bench.attribution", ["--run", n, "--train_stage", train_stage])
                    for n in names]
    return out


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
    if stage == "fix":                                  # after the tuning, before phase 5
        return [_train(m, lv, c, full=True) for m, lv, c in FULL_RUNS] + [
            _train(m, lv, c) for lv in RETUNE for m in RETUNE[lv] for c in range(len(SEARCH[m]))]
    if stage == "final":
        return _final()
    if stage == "attribution":
        return _attribution("final")
    if stage == "envcheck":                             # one tuned run again, before the pilot
        return [j for j in _final() if j[0] == "grit__T3_k10__s1"]
    if stage == "official_long":                        # the official 400,000 steps
        return [_official("graphormer", "T3_k10", recipe="official400k")]
    if stage == "official":                             # only the pilot until the go-ahead
        return [_official(m, lv) for lv in OFFICIAL_PILOT for m in OFFICIAL_MODELS]
    if stage == "quick4":                               # the code paths of the three above
        return [_official(m, lv) for lv in ("T3_k10", "C2_k1") for m in OFFICIAL_MODELS] + [
            *jobs("official_long")]
    if stage == "quick3":                               # the code paths of fix and final
        return [_train(m, lv, 4) for lv in ("T1_k2", "T3_k5", "C2_k1") for m in MODELS] + [
            _train("ours", lv, 1, ablate=ab) for ab, lv in (
                ("nopath", "C1"), ("nopath", "T3_k5"), ("nomask", "T1_k2"), ("nomask", "T3_k5"))
            ] + [_train("grit", "T1_k4", 5, full=True)]
    if stage == "quick3attr":
        return [(n.replace("__c4", ""), m, a) for n, m, a in (
            (n, "synthetic_bench.attribution", ["--run", n, "--train_stage", "quick3"])
            for n, _, _ in jobs("quick3")[:15])]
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
    if module.endswith((".train", ".attribution")):
        cmd += ["--workers", str(workers)]
    if module.endswith(".train"):
        cmd += ["--ckpt", os.path.join(EXT, "synthetic_bench_ckpt", stage, name + ".pt")]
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
        shown = "val" if stage in ("tune", "fix") else "test"
        end = row.get("summary") or f"{shown} acc {row[shown + '_acc']:.3f}"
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
    arg = lambda j, k, default: j[2][j[2].index(k) + 1] if k in j[2] else default
    levels = sorted({(arg(j, "--level", None), int(arg(j, "--n_train", 2000)))
                     for j in jobs(a.stage) if j[0].startswith("graphormer")})
    for level, n in levels:
        t = time.time()
        for sp in tasks.SPLITS:
            limit = n if sp == "train" and not a.stage.startswith("quick") else None
            ad.prepare(tasks.load(data_dir(a.stage), level, sp, limit))
        print(f"   {level}, {n} training graphs: {time.time() - t:.0f} s", flush=True)


def check(a):
    names = [j[0] for j in jobs(a.stage)]
    missing = [n for n in names if not os.path.exists(os.path.join(runs_dir(a.stage), n + ".json"))]
    print(f"{a.stage}: {len(names) - len(missing)} of {len(names)} runs finished"
          + "".join(f"\n   missing: {n}" for n in missing))
    sys.exit(bool(missing))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["prep", "worker", "check"])
    p.add_argument("--stage", required=True)
    p.add_argument("--gpu", default="")
    p.add_argument("--run_id", default="0")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    os.makedirs(logs_dir(a.stage), exist_ok=True)
    {"prep": prep, "worker": worker, "check": check}[a.command](a)
