"""File-based job queue for two single-GPU workers, with a GPU-hour budget.

    jobs.py plan    --stage N       write stage N's job list
    jobs.py worker  --stage N       run jobs of stage N until none is left
    jobs.py summary                 print GPU-hours and the --quick estimate

Layout under <results>/queue/:
    stage<N>.json        ordered job list (order = priority)
    claims/<job>.lock    created with O_CREAT|O_EXCL, so exactly one worker wins
    status/<job>.json    done | failed | budget
    usage/<job>.<id>.json  start / last-seen time of every attempt, for the budget

Stage 1 trains A (seeds 0, 1) and tunes B2; stage 2 finalises B2 with the best
beta on validation; stage 3 runs detect.py. A stage can neither be planned nor
started before every job of the previous one has a status.

The training entry point is a subprocess, one at a time per worker, and each
worker owns one physical GPU through CUDA_VISIBLE_DEVICES.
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

HERE = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.dirname(os.path.dirname(HERE))
BETAS = ("0.1", "1.0")
HEARTBEAT_S = 10.0


def _retry(fn):
    """Windows refuses to replace a file another process is reading; try again."""
    for _ in range(50):
        try:
            return fn()
        except PermissionError:
            time.sleep(0.02)
    return fn()


def _write(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    _retry(lambda: os.replace(tmp, path))


def _read(path):
    def load():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return _retry(load)


class Queue:
    def __init__(self, results: str, logs: str, budget_hours: float = 12.0):
        self.results, self.logs, self.budget = results, logs, budget_hours
        self.dir = os.path.join(results, "queue")
        for d in ("claims", "status", "usage"):
            os.makedirs(os.path.join(self.dir, d), exist_ok=True)
        os.makedirs(logs, exist_ok=True)

    # ------------------------------------------------------------ bookkeeping
    def note(self, text: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text}"
        print(line, flush=True)
        with open(os.path.join(self.logs, "progress.txt"), "a",
                  encoding="utf-8") as f:
            f.write(line + "\n")

    def stage_file(self, stage):
        return os.path.join(self.dir, f"stage{stage}.json")

    def jobs(self, stage):
        return _read(self.stage_file(stage))

    def status(self, name):
        p = os.path.join(self.dir, "status", name + ".json")
        return _read(p)["state"] if os.path.exists(p) else None

    def set_status(self, name, state, **extra):
        _write(os.path.join(self.dir, "status", name + ".json"),
               {"state": state, **extra})

    def reset(self):
        """Forget claims and statuses of an earlier run.sh (results and GPU-hours
        stay). Only run.sh calls this, while it holds the run lock."""
        for d in ("claims", "status"):
            shutil.rmtree(os.path.join(self.dir, d), ignore_errors=True)
            os.makedirs(os.path.join(self.dir, d))
        for s in (1, 2, 3):
            if os.path.exists(self.stage_file(s)):
                os.remove(self.stage_file(s))

    def stage_finished(self, stage) -> bool:
        return (os.path.exists(self.stage_file(stage))
                and all(self.status(j["name"]) for j in self.jobs(stage)))

    def require_previous(self, stage):
        if stage > 1 and not self.stage_finished(stage - 1):
            raise RuntimeError(f"barrier: stage {stage} cannot start, stage "
                               f"{stage - 1} is not finished")

    def gpu_hours(self) -> float:
        """Hours over both GPUs, finished, killed and running attempts alike."""
        d = os.path.join(self.dir, "usage")
        total = 0.0
        for f in os.listdir(d):
            if f.endswith(".json"):
                u = _read(os.path.join(d, f))
                total += u["last"] - u["start"]
        return total / 3600.0

    # ---------------------------------------------------------------- claiming
    def claim(self, stage: int, who: str):
        """The next job for this worker, or None. Safe against a second worker:
        O_EXCL lets exactly one process create a job's lock file."""
        self.require_previous(stage)
        for job in self.jobs(stage):
            name = job["name"]
            if self.status(name):
                continue
            try:
                fd = os.open(os.path.join(self.dir, "claims", name + ".lock"),
                             os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except (FileExistsError, PermissionError):
                continue
            with os.fdopen(fd, "w") as f:
                f.write(f"{who} pid {os.getpid()}\n")
            if os.path.exists(job["out"]):
                self.set_status(name, "done", note="result existed")
                self.note(f"SKIP   {name} (result exists)")
                continue
            if job["budgeted"] and self.gpu_hours() >= self.budget:
                self.set_status(name, "budget")
                self.note(f"BUDGET {name} not started: {self.gpu_hours():.2f} of "
                          f"{self.budget:g} GPU-hours used")
                continue
            return job
        return None

    def run_job(self, job, gpu: str) -> bool:
        name = job["name"]
        log = os.path.join(self.logs, name + ".log")
        usage = os.path.join(self.dir, "usage",
                             f"{name}.{int(time.time() * 1000)}.json")
        start = time.time()

        def beat():
            try:
                _write(usage, {"job": name, "gpu": gpu, "start": start,
                               "last": time.time()})
            except OSError as e:           # bookkeeping must never stop a job
                print(f"usage file not written: {e}", flush=True)
        self.note(f"START  {name} on physical GPU {gpu}")
        beat()
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"\n=== {name} | physical GPU {gpu} | "
                    f"{time.strftime('%Y-%m-%d %H:%M:%S')}\n{' '.join(job['cmd'])}\n")
            f.flush()
            env = dict(os.environ, PATTERN_GATE_GPU=gpu)
            if env.get("PATTERN_GATE_SYNTHETIC"):      # CPU tests: hide the GPUs
                env["CUDA_VISIBLE_DEVICES"] = "-1"
            child = subprocess.Popen(job["cmd"], stdout=f, stderr=subprocess.STDOUT,
                                     cwd=EXP_DIR, env=env)

            def stop(signum, frame):
                raise SystemExit(128 + signum)
            old = signal.signal(signal.SIGTERM, stop)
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
            except BaseException:          # never leave a training run behind
                child.terminate()
                child.wait()
                raise
            finally:
                signal.signal(signal.SIGTERM, old)
                beat()
        ok = child.returncode == 0 and os.path.exists(job["out"])
        self.set_status(name, "done" if ok else "failed", rc=child.returncode)
        extra = ""
        if ok:
            r = _read(job["out"])
            if r.get("sec_per_epoch") and not r.get("reused_from"):
                extra = f" | {r['epochs_run']} epochs, {r['sec_per_epoch']:.1f} s/epoch"
        self.note(f"{'DONE  ' if ok else 'FAILED'} {name} on physical GPU {gpu} in "
                  f"{(time.time() - start) / 60:.1f} min{extra} | total "
                  f"{self.gpu_hours():.2f} GPU-hours" + ("" if ok else f" | see {log}"))
        return ok

    def worker(self, stage: int, gpu: str) -> None:
        while True:
            job = self.claim(stage, f"gpu {gpu}")
            if job is None:
                return
            self.run_job(job, gpu)


# ------------------------------------------------------------------------- plans
def _paths(results, ckpts, name):
    return (os.path.join(results, "train", name + ".json"),
            os.path.join(ckpts, name + ".pt"))


def train_job(a, name, variant, seed, beta=None, test=False, reuse=None):
    out, ckpt = _paths(a.results, a.ckpts, name)
    cmd = [sys.executable, os.path.join(HERE, "train.py"), "--name", name,
           "--variant", variant, "--seed", str(seed), "--out", out, "--ckpt", ckpt,
           "--max_hops", str(a.max_hops)]
    if variant == "B2":
        cmd += ["--attn_ib", "on", "--ib_beta", beta]
    if a.quick:
        cmd += ["--max_epochs", "2", "--ib_r_epochs", "1", "--min_epochs", "2",
                "--train_fraction", "0.05", "--eval_fraction", "0.1"]
    if test:
        cmd += ["--eval_test"]
    if reuse:
        cmd += ["--reuse", reuse]
    return {"name": name, "out": out, "cmd": cmd, "budgeted": reuse is None}


def plan_stage1(a):
    # Priority order: under a tight budget A seed 1 is the first to go.
    jobs = [train_job(a, "A_s0", "A", 0, test=True)]
    jobs += [train_job(a, f"B2_tune_b{b}_s0", "B2", 0, beta=b) for b in BETAS]
    if not a.quick:
        jobs.append(train_job(a, "A_s1", "A", 1, test=True))
    return jobs


def best_beta(results):
    """(beta, {beta: val acc}) by VALIDATION weighted accuracy. Refuses to choose
    from tuning runs that contain a test number."""
    val = {}
    for b in BETAS:
        p = os.path.join(results, "train", f"B2_tune_b{b}_s0.json")
        if os.path.exists(p):
            r = _read(p)
            if r["test_acc"] is not None:
                raise RuntimeError(f"{p} contains a test result")
            val[b] = r["best_val_acc"]
    return (max(val, key=val.get) if val else None), val


def plan_stage2(a):
    beta, val = best_beta(a.results)
    if beta is None:
        return [], "no B2 tuning run finished, so there is no final B2"
    _write(os.path.join(a.results, "best_beta.json"),
           {"beta": beta, "val_acc": val, "incomplete": len(val) < len(BETAS)})
    # A tuning run that failed earlier and finished now can change the winner:
    # final results made with the other beta no longer count.
    for name in ("B2_s0", "B2_s1"):
        out, _ = _paths(a.results, a.ckpts, name)
        if (os.path.exists(out)
                and _read(out)["config"]["ib"]["ib_beta"] != float(beta)):
            os.replace(out, out + ".other_beta")
            det = os.path.join(a.results, "detect", name + ".json")
            if os.path.exists(det):
                os.replace(det, det + ".other_beta")
    tuned, _ = _paths(a.results, a.ckpts, f"B2_tune_b{beta}_s0")
    # The seed-0 tuning run has exactly the final config, so only its test
    # evaluation is missing. train.py refuses the reuse if the configs differ.
    jobs = [train_job(a, "B2_s0", "B2", 0, beta=beta, test=True, reuse=tuned)]
    if not a.quick:
        jobs.append(train_job(a, "B2_s1", "B2", 1, beta=beta, test=True))
    return jobs, (f"best beta {beta} by validation weighted accuracy "
                  + ", ".join(f"{b}: {v:.4f}" for b, v in val.items())
                  + ("" if len(val) == len(BETAS) else
                     "  WARNING: a tuning run is missing"))


def plan_stage3(a):
    jobs = []
    for name in ("A_s0", "B2_s0", "A_s1", "B2_s1"):
        src, _ = _paths(a.results, a.ckpts, name)
        if os.path.exists(src):
            out = os.path.join(a.results, "detect", name + ".json")
            jobs.append({"name": "detect_" + name, "out": out, "budgeted": False,
                         "cmd": [sys.executable, os.path.join(HERE, "detect.py"),
                                 "--result", src, "--out", out]})
    return jobs


def summary(q, a):
    print(f"GPU-hours used: {q.gpu_hours():.2f}")
    if not a.quick:
        return
    # Scale the quick runs' last epoch to full epochs, by number of batches.
    full = {"train": 157, "val": 32}            # 10000 / 2000 graphs, batch 64
    est = {}
    d = os.path.join(a.results, "train")
    for f in sorted(os.listdir(d)):
        r = _read(os.path.join(d, f))
        if r.get("reused_from"):
            continue
        h, b = r["history"][-1], r["batches"]
        # The first batches pay for worker start-up, so this overestimates a bit.
        s = h["train_s"] / b["train"] * full["train"] + h["val_s"] / b["val"] * full["val"]
        est.setdefault(r["variant"], []).append(s)
        print(f"  physical GPU {r['physical_gpu']}: {r['name']:<16} "
              f"{h['train_s'] + h['val_s']:.1f} s/epoch on the quick subset -> "
              f"about {s:.0f} s per full epoch")
    if set(est) != {"A", "B2"}:
        print("  (no estimate: a quick run is missing)")
        return
    A, B = max(est["A"]), max(est["B2"])
    for label, e in (("shortest possible, 71 epochs per run", 71),
                     ("longest possible, 100 epochs per run", 100)):
        gpu_h = e * (2 * A + 3 * B) / 3600
        wall = e * (max(A, B) + 2 * B) / 3600
        print(f"  full run, {label}: about {wall:.1f} h wall time, "
              f"{gpu_h:.1f} GPU-hours (budget {q.budget:g})")
    print("  (upper estimates, plus a few minutes for detect.py)")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["reset", "plan", "worker", "summary"])
    p.add_argument("--stage", type=int, default=1)
    p.add_argument("--results", required=True)
    p.add_argument("--logs", required=True)
    p.add_argument("--ckpts", required=True)
    p.add_argument("--budget_hours", type=float, default=12.0)
    p.add_argument("--max_hops", type=int, default=40)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    q = Queue(a.results, a.logs, a.budget_hours)
    if a.action == "reset":
        q.reset()
    elif a.action == "plan":
        q.require_previous(a.stage)
        if a.stage == 1:
            jobs = plan_stage1(a)
        elif a.stage == 2:
            jobs, msg = plan_stage2(a)
            q.note(f"SELECT {msg}")
        else:
            jobs = plan_stage3(a)
        _write(q.stage_file(a.stage), jobs)
    elif a.action == "worker":
        q.worker(a.stage, os.environ.get("CUDA_VISIBLE_DEVICES") or "cpu")
    else:
        summary(q, a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
