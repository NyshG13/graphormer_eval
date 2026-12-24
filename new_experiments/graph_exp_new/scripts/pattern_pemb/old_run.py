"""The free check: vanilla_pemb's own checkpoint on train / val / test. No training.

vanilla_pemb (log_pattern_vanilla_pemb.log, 2026-10-20) is the only PATTERN run
with path embeddings; its code predates the 6e95f62 edge-position correction.
Its log, its checkpoint and the model code it was trained with are found the way
pattern_eval found EXP 3's: the code is the old revision whose training script
has exactly the options the log prints, and it must reproduce the logged val
accuracy. Also read here, for the report: EXP 3's learned gate and timing.

    python scripts/pattern_pemb/old_run.py --out results/pattern_pemb [--roots DIR ...]

    PEMB_LOG, PEMB_CKPT    where vanilla_pemb's files are, if the search fails
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from scripts.pattern_gate import common as C  # noqa: E402  (sys.path, TMPDIR)

import torch  # noqa: E402

from scripts.pattern_eval import evaluate as E  # noqa: E402
from scripts.pattern_gate_merw import exp3 as X  # noqa: E402
from torch_compat import version_banner  # noqa: E402

SPEC = {"name": "vanilla_pemb", "env": "PEMB", "job": "vanilla_pemb", "feature": None,
        "kind": "pemb", "log": "log_pattern_vanilla_pemb.log"}


def gates(state: dict) -> dict:
    """Learned gates in a state dict: path gate per layer, MERW gate."""
    path = [float(v) for k, v in state.items() if k.endswith("path_gate_scale")]
    merw = [float(v) for k, v in state.items()
            if k.endswith("merw_path_encoder.path_gate")]
    return {"path": path, "merw": merw[0] if merw else None}


def exp3_facts(roots) -> dict:
    """EXP 3's learned MERW gate, seconds per epoch and parameters, from its files."""
    spec = E.RUNS[0]
    log_path = E.pick_log(spec, roots)
    log = X.parse_log(log_path)
    ckpt, _, blob, _ = E.pick_ckpt(spec, log_path, log, roots)
    return {"log": log_path, "checkpoint": ckpt, "gates": gates(blob["model"]),
            "sec_per_epoch": log["epoch_s"], "n_params": log["n_params"],
            "epochs": log["epochs"]}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--roots", nargs="*", default=None,
                   help="Folders to search (default: here and the home folder).")
    p.add_argument("--num_workers", type=int, default=4)
    a = p.parse_args()
    roots = [os.path.abspath(os.path.expanduser(r)) for r in
             (a.roots or [os.getcwd(), C.EXP_DIR, "~"])]
    roots = list(dict.fromkeys(roots))
    os.makedirs(a.out, exist_ok=True)
    dest = os.path.join(a.out, "vanilla_pemb.json")
    if os.path.exists(dest):
        print(f"[skip] {dest} exists", flush=True)
        return 0
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[env] {version_banner()} | device {device} | physical GPU "
          f"{C.physical_gpu()} | roots {roots}", flush=True)
    try:
        r = E.evaluate_run(SPEC, roots, device, a.num_workers)
    except E.RunMissing as e:
        print(f"VANILLA_PEMB NOT FOUND: {e}", flush=True)
        return 3
    log = X.parse_log(r["log"])
    blob = X._torch_load(r["checkpoint"], "cpu")
    r.update(seed=log["args"].get("seed", 0), sec_per_epoch=log["epoch_s"],
             gates=gates(blob["model"]),
             has_path_embedder=any(k.startswith("path_embedder.") for k in blob["model"]),
             env=version_banner())
    try:
        r["exp3"] = exp3_facts(roots)
    except E.RunMissing as e:
        print(f"  EXP 3's files not found ({e}); its gate is left out", flush=True)
        r["exp3"] = None
    C.write_json(dest, r)
    e = r["eval"]
    print(f"[vanilla_pemb] code {r['model_revision']} | reproduces the log: "
          f"{r['reproduces']} | test acc {e['test']['acc']:.4f} weighted "
          f"{e['test']['weighted_acc']:.4f} | path gates "
          + " ".join(f"{g:+.3f}" for g in r["gates"]["path"]), flush=True)
    return 0 if r["reproduces"] != "no" else 4


if __name__ == "__main__":
    raise SystemExit(main())
