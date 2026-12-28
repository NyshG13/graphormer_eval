"""Train one run of config.py (R1..R5), one seed, on the current code. Resumable.

As pattern_pemb's driver (EXP 1), plus two training options from the config:
  select_metric  'acc' (pattern_pemb) or 'weighted_acc': the best epoch is the one
                 with the highest val value of it (strictly higher than every
                 earlier one); patience counts epochs without such an epoch.
  min_epochs     early stopping may not end the run before this many epochs.
Test is evaluated once, at the end, on the best epoch's weights; the val/test
pattern probabilities are saved and give the diagnostics (AUROC, cutoff-tuned
weighted accuracy).

    python scripts/pattern_improve/train.py --config C.json --run R1 --seed 0 \
        --out R.json --ckpt K.pt --pred P [--max_hours 1.5]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from scripts.pattern_gate import common as C  # noqa: E402  (sys.path, TMPDIR)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import train_hop_masked_light as TL  # noqa: E402
from scripts.pattern_improve import config as PC  # noqa: E402
from scripts.pattern_pemb import config as CF  # noqa: E402
from scripts.pattern_pemb.diag import diagnostics  # noqa: E402
from scripts.pattern_pemb.old_run import gates  # noqa: E402
from scripts.pattern_pemb.train import run_epoch  # noqa: E402
from scripts.struct_sparse.train_struct_sparse import (  # noqa: E402
    _load_resume, _save_resume, _torch_load,
)
from torch_compat import version_banner  # noqa: E402

SELECT = ("acc", "weighted_acc")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="JSON written by config.py.")
    p.add_argument("--run", required=True,
                   help="A run of the config: R1..R5, R6/R7 (followup.py, final.py), "
                        "R8/R9 (adjblend.py).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True, help="Result JSON; exists -> no-op.")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--pred", required=True, help="Prefix of the prediction files.")
    p.add_argument("--max_epochs", type=int, default=0, help="0 = the config's (--quick).")
    p.add_argument("--max_hours", type=float, default=0.0,
                   help="Stop after the last epoch that fits in this many hours of "
                        "training, resumed time included. 0 = no limit.")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--stop_after_epochs", type=int, default=0, help="For the tests.")
    return p


def structure_stats(state: dict) -> dict:
    """Learned values of the new parts, per layer: degree-scaler theta2 (mean |.|),
    theta1 (mean), RRWP bias weight norm, the adjacency-blend gamma (one per head);
    and the RWSE projection's weight norm."""
    def per(suffix, fn):
        v = [fn(t) for k, t in sorted(state.items()) if k.endswith(suffix)]
        return v or None
    rw = [float(t.norm()) for k, t in state.items() if k == "rwse_proj.weight"]
    return {"deg_theta2_abs": per("deg_scale_2", lambda t: float(t.abs().mean())),
            "deg_theta1_mean": per("deg_scale_1", lambda t: float(t.mean())),
            "rrwp_weight_norm": per("rrwp_bias.weight", lambda t: float(t.norm())),
            "rwse_weight_norm": rw[0] if rw else None,
            "adj_blend_gamma": per("adj_blend_gamma", lambda t: [float(x) for x in t])}


def train(a) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg_all = C.read_json(a.config)
    if a.run not in cfg_all["runs"]:
        raise PC.ConfigError(f"{a.run} is not in {a.config}: {sorted(cfg_all['runs'])}")
    run = cfg_all["runs"][a.run]
    cfg = {"run": a.run, "seed": a.seed, "args": dict(run["args"]),
           "train": dict(run["train"])}
    if a.max_epochs:                                     # --quick only
        cfg["args"]["max_epochs"] = a.max_epochs
    sel, min_epochs = cfg["train"]["select_metric"], int(cfg["train"]["min_epochs"])
    if sel not in SELECT:
        raise PC.ConfigError(f"select_metric must be one of {SELECT}, got {sel!r}")
    args, (tr, va, te), task, model = CF.build_current(PC.resolved(cfg["args"]), a.seed,
                                                       device, a.num_workers)
    optimizer, scheduler, plateau = TL.build_optimizer_and_schedulers(
        model, args, len(tr), task.higher_is_better)
    if plateau is not None:
        raise PC.ConfigError("the config must use the cosine schedule")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    w = task.loss_fn.weight
    class_weight = None if w is None else [float(x) for x in w.cpu()]
    print(f"[{a.run} s{a.seed}] {n_params:,} params | batches {len(tr)}/{len(va)}/"
          f"{len(te)} | {args.max_epochs} epochs (early stopping from {min_epochs}), "
          f"patience {args.patience}, best epoch by val {sel} | class weights "
          f"{class_weight} | K={args.max_hops} {args.hop_mode} | rwse {args.rwse_steps} "
          f"rrwp {args.rrwp_steps} degree scaler {args.degree_scaler}", flush=True)

    for p in (a.ckpt, a.pred, a.out):
        os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    key = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
    resume = os.path.splitext(a.ckpt)[0] + "_resume.pt"
    st = _load_resume(resume, model, optimizer, scheduler, device, key) or {
        "fingerprint": key, "next_epoch": 0, "best_val": -1.0, "best_epoch": -1,
        "since_improve": 0, "history": [], "elapsed_s": 0.0}
    if st["next_epoch"]:
        print(f"  [resume] continuing from epoch {st['next_epoch']}", flush=True)

    def save(epoch, val):
        tmp = a.ckpt + ".tmp"
        torch.save({"model": model.state_dict(), "epoch": epoch, "config": cfg,
                    "val": val}, tmp)
        os.replace(tmp, a.ckpt)

    why = "max_epochs"
    for epoch in range(st["next_epoch"], args.max_epochs):
        if st["since_improve"] >= args.patience and epoch >= min_epochs:
            why = "early_stopping"
            break
        if a.max_hours and epoch and st["elapsed_s"] * (1 + 1 / epoch) > 3600 * a.max_hours:
            why = "gpu_hour_budget"
            print(f"  [{a.run} s{a.seed}] budget: {st['elapsed_s'] / 3600:.2f} h used, "
                  f"stopping before epoch {epoch}", flush=True)
            break
        t0 = time.time()
        tr_loss, tr_m = run_epoch(model, tr, task, args, optimizer, scheduler)[:2]
        t1 = time.time()
        va_loss, va_m = run_epoch(model, va, task, args)[:2]
        t2 = time.time()
        mark = ""
        if va_m[sel] > st["best_val"]:
            st.update(best_val=va_m[sel], best_epoch=epoch, since_improve=0)
            save(epoch, va_m)
            mark = " *"
        else:
            st["since_improve"] += 1
        g = gates(model.state_dict())
        st["history"].append({
            "epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
            "train_loss": tr_loss, "val_loss": va_loss,
            "train_acc": tr_m["acc"], "train_weighted_acc": tr_m["weighted_acc"],
            "val_acc": va_m["acc"], "val_weighted_acc": va_m["weighted_acc"],
            "val_pred_pattern_share": va_m["pred_pattern_share"],
            "gates": g, "train_s": round(t1 - t0, 2), "val_s": round(t2 - t1, 2)})
        st["next_epoch"] = epoch + 1
        st["elapsed_s"] += time.time() - t0
        gtxt = " ".join(f"{x:+.2f}" for x in g["path"])
        print(f"  [{a.run} s{a.seed}] epoch {epoch:03d} {t2 - t0:6.1f}s | train loss "
              f"{tr_loss:.4f} | val acc {va_m['acc']:.4f} weighted "
              f"{va_m['weighted_acc']:.4f} pattern share "
              f"{va_m['pred_pattern_share']:.3f}{mark} | gates {gtxt}", flush=True)
        _save_resume(resume, model, optimizer, scheduler, st)
        if a.stop_after_epochs and st["next_epoch"] >= a.stop_after_epochs:
            return None

    blob = _torch_load(a.ckpt, device)
    model.load_state_dict(blob["model"])
    final, eval_s = {}, {}
    for split, loader in (("val", va), ("test", te)):
        t0 = time.time()
        _, final[split], prob, y, sizes = run_epoch(model, loader, task, args)
        eval_s[split] = time.time() - t0
        np.savez_compressed(f"{a.pred}_{split}.npz", prob_pattern=prob.astype(np.float16),
                            label=y.astype(np.uint8), graph_sizes=sizes.astype(np.int16))
    hist = st["history"]
    sec = float(np.median([h["train_s"] + h["val_s"] for h in hist])) + eval_s["test"]
    res = {"name": a.run, "seed": a.seed, "config": cfg, "n_params": n_params,
           "class_weight": class_weight, "select_metric": sel, "min_epochs": min_epochs,
           "checkpoint": os.path.abspath(a.ckpt), "best_epoch": st["best_epoch"],
           "best_val_logged": st["best_val"], "val": final["val"], "test": final["test"],
           "diag": diagnostics(a.pred), "gates": gates(blob["model"]),
           "structure": structure_stats(blob["model"]),
           "epochs_run": len(hist), "stopped_by": why,
           "train_time_s": round(st["elapsed_s"] + sum(eval_s.values()), 1),
           "sec_per_epoch": round(sec, 2),
           "batches": {"train": len(tr), "val": len(va), "test": len(te)},
           "physical_gpu": C.physical_gpu(), "env": version_banner(), "history": hist}
    C.write_json(a.out, res)
    if os.path.exists(resume):
        os.remove(resume)
    return res


def main() -> int:
    a = build_parser().parse_args()
    print(f"[env] {version_banner()} | physical GPU {C.physical_gpu()}", flush=True)
    if os.path.exists(a.out):
        print(f"[skip] {a.out} exists", flush=True)
        return 0
    r = train(a)
    if r:
        d = r["diag"]
        print(f"[done] {a.run} s{a.seed}: test weighted {r['test']['weighted_acc']:.4f} "
              f"(acc {r['test']['acc']:.4f}) | AUROC {d.get('auroc_test', float('nan')):.4f}"
              f" | best epoch {r['best_epoch']} | {r['epochs_run']} epochs "
              f"({r['stopped_by']}), {r['sec_per_epoch']:.1f} s/epoch", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
