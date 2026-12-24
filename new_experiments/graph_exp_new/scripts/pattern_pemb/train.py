"""Train EXP 1 or EXP 2 (config.py), one seed, on the current code. Resumable.

Training is vanilla_pemb's: its loss (the task loss of train_hop_masked_light),
AdamW with the grouped weight decay, per-step warmup + cosine over max_epochs,
gradient clipping, its batch size and epochs. The best epoch is the one with the
highest plain val accuracy (strictly higher than every earlier one), and training
stops after ``patience`` epochs without one, as in the old script. Test is
evaluated once, at the end, on the best epoch's weights. Every epoch also records
the weighted val accuracy and the learned gates.

    python scripts/pattern_pemb/train.py --config C.json --exp EXP1 --seed 0 \
        --out R.json --ckpt K.pt --pred P [--max_hours 2]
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
from scripts.pattern_eval.evaluate import sbm_metrics  # noqa: E402
from scripts.pattern_gate_merw import train as T  # noqa: E402
from scripts.pattern_pemb import config as CF  # noqa: E402
from scripts.pattern_pemb.old_run import gates  # noqa: E402
from scripts.struct_sparse.train_struct_sparse import (  # noqa: E402
    _load_resume, _save_resume, _torch_load,
)
from torch_compat import version_banner  # noqa: E402


def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="JSON written by config.py.")
    p.add_argument("--exp", required=True, choices=CF.EXPS)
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


def run_epoch(model, loader, task, args, optimizer=None, scheduler=None):
    """(mean task loss, metrics, pattern probability, labels, graph sizes)."""
    train = optimizer is not None
    model.train(train)
    losses, out, ys, sizes = [], [], [], []
    for batch in loader:
        if train:
            optimizer.zero_grad()
        with torch.set_grad_enabled(train):
            b, logits, aux = T.forward(model, batch, args.device, args.amp)
            task_loss = task.loss(logits, b.y)
            loss = task_loss + aux
        if train:
            loss.backward()
            if args.grad_clip is not None and args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(),
                                               max_norm=args.grad_clip)
            optimizer.step()
            scheduler.step()
        losses.append(task_loss.detach())
        out.append(logits.detach())
        ys.append(b.y.detach().view(-1))
        sizes.append(torch.bincount(b.batch))
    logits, y = torch.cat(out), torch.cat(ys).cpu().numpy()
    prob = torch.softmax(logits.float(), -1)[:, 1].cpu().numpy()
    return (float(torch.stack(losses).mean()), sbm_metrics(logits.argmax(-1).cpu().numpy(), y),
            prob, y, torch.cat(sizes).cpu().numpy())


def train(a) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg_all = C.read_json(a.config)
    cfg = {"exp": a.exp, "seed": a.seed, "args": dict(cfg_all[a.exp])}
    if a.max_epochs:                                     # --quick only
        cfg["args"]["max_epochs"] = a.max_epochs
    args, (tr, va, te), task, model = CF.build_current(cfg["args"], a.seed, device,
                                                       a.num_workers)
    optimizer, scheduler, plateau = TL.build_optimizer_and_schedulers(
        model, args, len(tr), task.higher_is_better)
    if plateau is not None:
        raise CF.ConfigError("the config must use the cosine schedule")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{a.exp} s{a.seed}] {n_params:,} params | batches {len(tr)}/{len(va)}/"
          f"{len(te)} | {args.max_epochs} epochs, patience {args.patience} | path "
          f"embeddings {args.use_path_embeddings} | MERW {args.use_merw}", flush=True)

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
        if st["since_improve"] >= args.patience:
            why = "early_stopping"
            break
        if a.max_hours and epoch and st["elapsed_s"] * (1 + 1 / epoch) > 3600 * a.max_hours:
            why = "gpu_hour_budget"
            print(f"  [{a.exp} s{a.seed}] budget: {st['elapsed_s'] / 3600:.2f} h used, "
                  f"stopping before epoch {epoch}", flush=True)
            break
        t0 = time.time()
        tr_loss, tr_m = run_epoch(model, tr, task, args, optimizer, scheduler)[:2]
        t1 = time.time()
        va_loss, va_m = run_epoch(model, va, task, args)[:2]
        t2 = time.time()
        mark = ""
        if va_m["acc"] > st["best_val"]:
            st.update(best_val=va_m["acc"], best_epoch=epoch, since_improve=0)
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
            "gates": g, "train_s": round(t1 - t0, 2), "val_s": round(t2 - t1, 2)})
        st["next_epoch"] = epoch + 1
        st["elapsed_s"] += time.time() - t0
        gtxt = " ".join(f"{x:+.2f}" for x in g["path"])
        if g["merw"] is not None:
            gtxt += f" | merw {g['merw']:+.2f}"
        print(f"  [{a.exp} s{a.seed}] epoch {epoch:03d} {t2 - t0:6.1f}s | train loss "
              f"{tr_loss:.4f} acc {tr_m['acc']:.4f} | val acc {va_m['acc']:.4f} "
              f"weighted {va_m['weighted_acc']:.4f}{mark} | gates {gtxt}", flush=True)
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
    # The logs' seconds per epoch cover train + val + test; test runs once here.
    sec = float(np.median([h["train_s"] + h["val_s"] for h in hist])) + eval_s["test"]
    res = {"name": a.exp, "seed": a.seed, "config": cfg, "n_params": n_params,
           "checkpoint": os.path.abspath(a.ckpt), "best_epoch": st["best_epoch"],
           "best_val_logged": st["best_val"], "val": final["val"], "test": final["test"],
           "gates": gates(blob["model"]), "epochs_run": len(hist), "stopped_by": why,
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
        print(f"[done] {a.exp} s{a.seed}: test acc {r['test']['acc']:.4f} weighted "
              f"{r['test']['weighted_acc']:.4f} | best epoch {r['best_epoch']} | "
              f"{r['epochs_run']} epochs ({r['stopped_by']}), {r['sec_per_epoch']:.1f} "
              f"s/epoch", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
