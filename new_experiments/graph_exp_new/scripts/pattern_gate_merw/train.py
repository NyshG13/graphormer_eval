"""Train EXP 3's model with the IB gate, one seed. Resumable after every epoch.

Everything comes from EXP 3 (see exp3.py) except: beta * KL is added to the loss,
the gate's target rate follows a fixed epoch schedule, a run cannot stop before
``--min_epochs``, and the checkpoint is the best validation epoch from
``--select_from`` on, so that it always has a finished schedule. Selection and
early stopping use EXP 3's own metric, plain validation accuracy. Labels reach the
model through EXP 3's task loss only. Test is evaluated once, at the end.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import inspect
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from scripts.pattern_gate import common as C  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

import train_hop_masked_light as TL  # noqa: E402
from scripts.pattern_gate_merw import exp3 as X, gate as G  # noqa: E402
from scripts.struct_sparse.sparse_attn import (  # noqa: E402
    SparseAttnConfig, collect_stats, ib_penalty, rate_at_epoch, set_diagnostics,
    set_ib_epoch,
)
from scripts.struct_sparse.train_struct_sparse import (  # noqa: E402
    _compact_stats, _load_resume, _save_resume, _torch_load, seed_everything,
)
from torch_compat import version_banner  # noqa: E402


def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exp3", required=True, help="JSON written by exp3.py.")
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True, help="Result JSON; exists -> no-op.")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--pred", required=True, help="Prefix of the prediction files.")
    p.add_argument("--attn_ib", choices=["on", "off"], default="on")
    p.add_argument("--ib_beta", type=float, default=1.0)
    p.add_argument("--ib_r", type=float, default=0.9)
    p.add_argument("--ib_r_final", type=float, default=0.3)
    p.add_argument("--ib_r_epochs", type=int, default=30)
    p.add_argument("--min_epochs", type=int, default=40)
    p.add_argument("--select_from", type=int, default=30)
    p.add_argument("--max_epochs", type=int, default=0, help="0 = EXP 3's value.")
    p.add_argument("--max_hours", type=float, default=0.0,
                   help="Stop after the last epoch that fits in this many hours of "
                        "training, resumed time included. 0 = no limit.")
    p.add_argument("--train_fraction", type=float, default=1.0)
    p.add_argument("--eval_fraction", type=float, default=1.0)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--stop_after_epochs", type=int, default=0, help="For the tests.")
    return p


def gate_config(cfg) -> SparseAttnConfig:
    return SparseAttnConfig(**cfg["gate"])


def subset(loader, fraction, shuffle):
    if fraction >= 1.0:
        return loader
    ds = loader.dataset
    k = max(1, int(round(len(ds) * fraction)))
    idx = np.random.RandomState(0).permutation(len(ds))[:k].tolist()
    return DataLoader(Subset(ds, idx), batch_size=loader.batch_size, shuffle=shuffle,
                      num_workers=loader.num_workers, collate_fn=loader.collate_fn)


def build(cfg, device, num_workers, record=False):
    """(args, loaders, task, model, taps) for a run config."""
    args, loaders, task, model, mod = X.build(cfg["exp3"], cfg["seed"], device,
                                              num_workers)
    taps = G.attach(model, mod, gate_config(cfg), record)
    tr, va, te = loaders
    return args, (subset(tr, cfg["train_fraction"], True),
                  subset(va, cfg["eval_fraction"], False),
                  subset(te, cfg["eval_fraction"], False)), task, model, taps


def takes_merw(model) -> bool:
    """Model code from before 9a663b3 has forward(batch, dist_masks, node_masks)."""
    ps = inspect.signature(model.forward).parameters
    return "merw_paths" in ps or any(p.kind is p.VAR_KEYWORD for p in ps.values())


def forward(model, batch, device, amp):
    b, dist, nm, path, merw, merw_d = TL._move_batch_to_device(batch, device,
                                                               model.max_hops)
    if path is not None:
        b.path_data = path
    if takes_merw(model):
        kw = {"merw_paths": merw, "merw_dists": merw_d}
    elif merw is None:
        kw = {}
    else:
        raise ValueError("MERW walks given to a model without MERW support")
    # torch 1.13 refuses a (disabled) bf16 autocast when no GPU is visible.
    amp = amp and str(device).startswith("cuda")
    with (torch.autocast(device_type="cuda", dtype=torch.bfloat16) if amp
          else contextlib.nullcontext()):
        logits, _, aux, _ = model(b, dist, nm, **kw)
    return b, logits.float(), aux.float()


def metrics(logits, y) -> dict:
    pred = logits.argmax(-1)
    return {"acc": float((pred == y).mean()),
            "weighted_acc": C.weighted_accuracy(pred, y)}


def run_epoch(model, loader, task, args, beta=0.0, optimizer=None, scheduler=None):
    """(mean task loss, metrics, logits, labels, graph sizes)."""
    train = optimizer is not None
    model.train(train)
    losses, out, ys, sizes = [], [], [], []
    for batch in loader:
        if train:
            optimizer.zero_grad()
        with torch.set_grad_enabled(train):
            b, logits, aux = forward(model, batch, args.device, args.amp)
            task_loss = task.loss(logits, b.y)
            loss = task_loss + aux
            pen = ib_penalty(model)
            if pen is not None:
                loss = loss + beta * pen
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
    logits, y = torch.cat(out).cpu().numpy(), torch.cat(ys).cpu().numpy()
    return (float(torch.stack(losses).mean()), metrics(logits, y), logits, y,
            torch.cat(sizes).cpu().numpy())


def run_config(a, exp3: dict) -> dict:
    # Only what defines the run: where the log was found must not matter to a resume.
    exp3 = {"args": dict(exp3["args"]), "revision": exp3["revision"],
            "n_params": exp3["n_params"]}
    if a.max_epochs:                    # --quick only
        exp3["args"]["max_epochs"] = a.max_epochs
    n = exp3["args"]["max_epochs"]
    gate = {"attn_ib": a.attn_ib}
    if a.attn_ib == "on":
        gate.update(ib_beta=a.ib_beta, ib_r=a.ib_r, ib_r_final=a.ib_r_final,
                    ib_r_epochs=a.ib_r_epochs)
    return {"exp3": exp3, "seed": a.seed, "gate": gate,
            "min_epochs": min(a.min_epochs, n), "select_from": min(a.select_from, n - 1),
            "train_fraction": a.train_fraction, "eval_fraction": a.eval_fraction}


def train(a) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = run_config(a, C.read_json(a.exp3))
    seed_everything(a.seed)
    args, (tr, va, te), task, model, _ = build(cfg, device, a.num_workers)
    gc = gate_config(cfg)
    optimizer, scheduler, plateau = TL.build_optimizer_and_schedulers(
        model, args, len(tr), task.higher_is_better)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{a.name}] {n_params:,} params | batches {len(tr)}/{len(va)}/{len(te)} | "
          f"min_epochs {cfg['min_epochs']} | checkpoint from epoch "
          f"{cfg['select_from']} | patience {args.patience} | {cfg['gate']}", flush=True)

    for p in (a.ckpt, a.pred, a.out):
        os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    key = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
    resume = os.path.splitext(a.ckpt)[0] + "_resume.pt"

    class Sched:                        # the step scheduler and the plateau one
        def state_dict(self):
            return [scheduler.state_dict(), plateau and plateau.state_dict()]

        def load_state_dict(self, sd):
            scheduler.load_state_dict(sd[0])
            if plateau is not None:
                plateau.load_state_dict(sd[1])

    st = _load_resume(resume, model, optimizer, Sched(), device, key) or {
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
        if epoch >= cfg["min_epochs"] and st["since_improve"] >= args.patience:
            why = "early_stopping"
            break
        if a.max_hours and epoch and st["elapsed_s"] * (1 + 1 / epoch) > 3600 * a.max_hours:
            why = "gpu_hour_budget"
            print(f"  [{a.name}] budget: {st['elapsed_s'] / 3600:.2f} h used, stopping "
                  f"before epoch {epoch}", flush=True)
            break
        t0 = time.time()
        set_ib_epoch(model, epoch)
        r = rate_at_epoch(gc, epoch) if gc.use_ib else None
        tr_loss, tr_m = run_epoch(model, tr, task, args, gc.ib_beta, optimizer,
                                  scheduler)[:2]
        t1 = time.time()
        set_diagnostics(model, True)
        va_loss, va_m = run_epoch(model, va, task, args)[:2]
        stats = _compact_stats(collect_stats(model))
        set_diagnostics(model, False)
        if plateau is not None:
            plateau.step(va_m["acc"])
        t2 = time.time()
        mark = ""
        if epoch >= cfg["select_from"]:
            if va_m["acc"] > st["best_val"]:
                st.update(best_val=va_m["acc"], best_epoch=epoch, since_improve=0)
                save(epoch, va_m)
                mark = " *"
            else:
                st["since_improve"] += 1
        st["history"].append({
            "epoch": epoch, "r": r, "lr": optimizer.param_groups[0]["lr"],
            "train_loss": tr_loss, "val_loss": va_loss,
            **{f"train_{k}": v for k, v in tr_m.items()},
            **{f"val_{k}": v for k, v in va_m.items()}, "gate": stats,
            "train_s": round(t1 - t0, 2), "val_s": round(t2 - t1, 2)})
        st["next_epoch"] = epoch + 1
        st["elapsed_s"] += time.time() - t0
        gtxt = "" if r is None else (f" | r {r:.2f} p " + "/".join(
            f"{g['p_mean']:.2f}" for g in stats))
        print(f"  [{a.name}] epoch {epoch:03d} {t2 - t0:6.1f}s | train loss {tr_loss:.4f} "
              f"acc {tr_m['acc']:.4f} | val acc {va_m['acc']:.4f} weighted "
              f"{va_m['weighted_acc']:.4f}{mark}{gtxt}", flush=True)
        _save_resume(resume, model, optimizer, Sched(), st)
        if a.stop_after_epochs and st["next_epoch"] >= a.stop_after_epochs:
            return None

    finished = st["best_epoch"] >= 0
    if not finished:                    # out of budget before any epoch qualified
        st["best_epoch"] = st["next_epoch"] - 1
        st["best_val"] = st["history"][-1]["val_acc"]
        save(st["best_epoch"], None)
    blob = _torch_load(a.ckpt, device)
    model.load_state_dict(blob["model"])
    set_ib_epoch(model, blob["epoch"])
    final = {}
    for split, loader in (("val", va), ("test", te)):
        _, final[split], logits, y, sizes = run_epoch(model, loader, task, args)
        prob = torch.softmax(torch.from_numpy(logits), -1)[:, 1].numpy()
        np.savez_compressed(f"{a.pred}_{split}.npz", prob_pattern=prob.astype(np.float16),
                            label=y.astype(np.uint8), graph_sizes=sizes.astype(np.int16))
    hist = st["history"]
    res = {"name": a.name, "seed": a.seed, "config": cfg, "n_params": n_params,
           "checkpoint": os.path.abspath(a.ckpt), "best_epoch": st["best_epoch"],
           "schedule_finished": finished, "val": final["val"], "test": final["test"],
           "epochs_run": len(hist), "stopped_by": why,
           "train_time_s": round(st["elapsed_s"], 1),
           "sec_per_epoch": round(float(np.median(
               [h["train_s"] + h["val_s"] for h in hist])), 2),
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
        print(f"[done] {a.name}: test acc {r['test']['acc']:.4f} weighted "
              f"{r['test']['weighted_acc']:.4f} | {r['epochs_run']} epochs "
              f"({r['stopped_by']}), {r['sec_per_epoch']:.1f} s/epoch", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
