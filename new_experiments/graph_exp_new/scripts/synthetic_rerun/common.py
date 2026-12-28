"""Synthetic rerun: what is run, with which settings, and the pass rules.

Everything the queue, the report and the tests must agree on lives here.
"""

from __future__ import annotations

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.dirname(os.path.dirname(HERE))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

TINY = os.environ.get("SR_TINY") == "1"          # CPU tests: tiny graphs and model
DEVICE = os.environ.get("SR_DEVICE", "cuda:0")   # one visible GPU per worker
SEEDS = (0, 1, 2)
BUDGET_H = 8.0

# Datasets, in the names of the old suite. max_hops is the value the old run used
# (it was derived from the dataset's diameter); epochs_guess = old best epoch + 1
# + patience, used only for the time estimate.
DATASETS = {
    "4b_k2": dict(task=4, family="tree", k=2, max_hops=42, trivial=0.75, epochs_guess=67),
    "4b_k5": dict(task=4, family="tree", k=5, max_hops=40, trivial=0.69, epochs_guess=38),
    "4b_k10": dict(task=4, family="tree", k=10, max_hops=40, trivial=0.60, epochs_guess=34),
    "5_k2": dict(task=5, family="tree", k=2, max_hops=43, trivial=0.75, epochs_guess=40),
    "5_k5": dict(task=5, family="tree", k=5, max_hops=43, trivial=0.65, epochs_guess=47),
    "7inv_k5": dict(task=7, family="grid", k=5, max_hops=26, trivial=0.65, epochs_guess=55),
}
WEAKNESS = {
    "4b": ("Edge order (task 4b)", ["4b_k2", "4b_k5", "4b_k10"], ("plain", "attn")),
    "5": ("Position lookup (task 5)", ["5_k2", "5_k5"], ("plain", "attn")),
    "7inv": ("Tied shortest paths (task 7 invariant)", ["7inv_k5"], ("plain", "ties")),
}
VERSIONS = {
    "plain": ("plain path embeddings", []),
    "attn": ("+ --path_pool attn", ["--path_pool", "attn"]),
    "ties": ("+ --path_ties uniform", ["--path_ties", "uniform"]),
}
PRIORITY = ("4b_k2", "4b_k5", "5_k2", "7inv_k5", "4b_k10", "5_k5")
QUICK = ("4b_k2", "5_k2", "7inv_k5")

# The old `path_only` configuration, as stored in synthetic_results_v2.jsonl.
# random_global_prob is the one deliberate difference (old: dropout / 2 = 0.05).
BASE_ARGS = {
    "hidden_dim": 64, "num_heads": 8, "num_layers": 4, "ffn_ratio": 4.0,
    "dropout": 0.1, "hop_mode": "contiguous", "num_global_heads": 0,
    "lr": 1e-3, "lr_min": 1e-6, "weight_decay": 3e-4, "warmup_ratio": 0.01,
    "lr_scheduler": "cosine", "grad_clip": 5.0, "batch_size": 128,
    "max_epochs": 100, "patience": 20, "random_global_prob": 0.0,
}
BASE_FLAGS = ["--use_path_embeddings", "--no_random_global", "--amp"]


def versions_of(ds: str):
    return next(v for _, dss, v in WEAKNESS.values() if ds in dss)


def jobs(quick: bool = False):
    """(name, dataset, version, seed) in priority order. Within a dataset the seeds
    come first, so both versions stay comparable if the budget ends the run."""
    return [(f"{ds}_{v}_s{s}", ds, v, s)
            for ds in (QUICK if quick else PRIORITY)
            for s in (SEEDS[:1] if quick else SEEDS)
            for v in versions_of(ds)]


def gen_cfg(ds: str) -> dict:
    """Generator settings: the defaults of synthetic_suite.py, as in the old suite."""
    d = DATASETS[ds]
    cfg = dict(task=d["task"], family=d["family"], n=200, deg=4, k=d["k"], k_range=None,
               edge_dim=8, node_dim=8, noise=0.0, decoys="auto",
               path_mode="invariant" if d["task"] == 7 else "canonical",
               mode="single", m=1, id_dim=8, gamma=0.7,
               num_train=2000, num_val=500, num_test=500, seed=0)
    if TINY:
        cfg.update(n=40, num_train=16, num_val=8, num_test=8)
    return cfg


def data_name(ds: str) -> str:
    from synthetic_suite import dataset_name
    return dataset_name(gen_cfg(ds))


def max_hops(ds: str) -> int:
    return min(DATASETS[ds]["max_hops"], 14) if TINY else DATASETS[ds]["max_hops"]


def train_argv(ds: str, version: str, seed: int, data_root: str, results: str,
               quick: bool = False, num_workers: int = 4) -> list:
    """Arguments of run_synthetic.py for one run."""
    base = dict(BASE_ARGS, max_hops=max_hops(ds), num_workers=num_workers)
    if quick:
        base["max_epochs"] = 2
    if TINY:
        base.update(hidden_dim=16, num_layers=2, batch_size=8, max_epochs=2)
    argv = ["--data", os.path.join(data_root, data_name(ds)), "--seeds", str(seed),
            "--results", results, "--device", DEVICE]
    for k, v in base.items():
        argv += [f"--{k}", str(v)]
    return argv + BASE_FLAGS + VERSIONS[version][1]


# ---------------------------------------------------------------- pass rules
def pass_line(ds):
    return max(round(DATASETS[ds]["trivial"] + 0.10, 4), 0.75)


def weak_line(ds):
    return round(DATASETS[ds]["trivial"] + 0.03, 4)


def grade(ds, median) -> str:
    if median is None:
        return "no result"
    m = round(median, 6)
    return "PASS" if m >= pass_line(ds) else "WEAK" if m >= weak_line(ds) else "FAIL"


# --------------------------------------------------------------------- files
def _retry(fn):
    """Windows refuses to replace a file another process has open; try again."""
    for _ in range(50):
        try:
            return fn()
        except PermissionError:
            time.sleep(0.02)
    return fn()


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1)
    _retry(lambda: os.replace(tmp, path))


def read_json(path):
    def load():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return _retry(load)


class FileLock:
    """Exclusive lock held by an open file. The system releases it when the process
    ends, however it ends, so a killed run never leaves a stale lock behind."""

    def __init__(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path, self.f = path, None

    def acquire(self, blocking=True) -> bool:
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
            if os.name == "nt":
                import msvcrt
                self.f.seek(0)
                msvcrt.locking(self.f.fileno(), msvcrt.LK_UNLCK, 1)
            self.f.close()
            self.f = None

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()
