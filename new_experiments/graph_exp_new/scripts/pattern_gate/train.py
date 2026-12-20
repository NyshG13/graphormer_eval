"""One PATTERN run: softmax attention (A) or the IB gate (B2). Same code path.

Only ``--attn_ib`` / ``--ib_*`` differ between A and B2. In particular both use
the same minimum length and the same checkpoint rule:

* r goes 0.9 -> ib_r_final over the first ``ib_r_epochs`` epochs, then is fixed;
* early stopping cannot end a run before ``min_epochs`` (ib_r_epochs + 10);
* the checkpoint is the best validation epoch among epochs >= ``select_from``
  (= ib_r_epochs), so a B2 checkpoint always has a finished schedule. Without
  this the best epoch could fall inside the schedule, which is what happened on
  Peptides-struct. A follows the same rule.

Labels are used for the task loss only, never for the gate.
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

from scripts.pattern_gate import common as C  # noqa: E402  (TMPDIR, sys.path)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from optim_utils import build_grouped_optimizer_and_scheduler  # noqa: E402
from scripts.struct_sparse.sparse_attn import (  # noqa: E402
    SparseAttnConfig, collect_stats, ib_penalty, rate_at_epoch, set_diagnostics,
    set_ib_epoch,
)
from scripts.struct_sparse.train_struct_sparse import (  # noqa: E402
    _compact_stats, _load_resume, _save_resume, _torch_load, seed_everything,
)
from torch_compat import version_banner  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    b = C.BASE_CONFIG
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="Job name, for logs.")
    p.add_argument("--variant", required=True, choices=["A", "B2"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True, help="Result JSON; exists -> no-op.")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--eval_test", action="store_true",
                   help="Evaluate test once, from the selected checkpoint.")
    p.add_argument("--reuse", default=None, metavar="RESULT_JSON",
                   help="Do not train: take this finished run and its checkpoint, "
                        "add the test evaluation and write --out.")

    p.add_argument("--attn_ib", default="off", choices=["off", "on"])
    p.add_argument("--ib_beta", type=float, default=1.0)
    p.add_argument("--ib_r", type=float, default=0.9)
    p.add_argument("--ib_r_final", type=float, default=0.3)
    p.add_argument("--ib_r_epochs", type=int, default=30)
    p.add_argument("--ib_temp", type=float, default=1.0)

    p.add_argument("--min_epochs", type=int, default=None,
                   help="Early stopping cannot end the run before this many "
                        "epochs (default ib_r_epochs + 10).")
    p.add_argument("--select_from", type=int, default=None,
                   help="First epoch eligible as the checkpoint (default "
                        "ib_r_epochs).")
    p.add_argument("--max_epochs", type=int, default=b["max_epochs"])
    p.add_argument("--patience", type=int, default=b["patience"])
    p.add_argument("--max_hops", type=int, default=b["max_hops"])
    p.add_argument("--train_fraction", type=float, default=1.0)
    p.add_argument("--eval_fraction", type=float, default=1.0)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--stop_after_epochs", type=int, default=0,
                   help="Stop after N epochs of this call, keeping the resume "
                        "state and writing no result (used by the tests).")
    return p


def run_config(args) -> dict:
    """Everything that defines the run. Two runs are equal iff these match."""
    model = dict(C.BASE_CONFIG)
    model.update(max_hops=args.max_hops, max_epochs=args.max_epochs,
                 patience=args.patience)
    ib = {"attn_ib": args.attn_ib}
    if args.attn_ib == "on":
        ib.update(ib_beta=args.ib_beta, ib_r=args.ib_r,
                  ib_r_final=args.ib_r_final, ib_temp=args.ib_temp)
    min_epochs = (args.min_epochs if args.min_epochs is not None
                  else args.ib_r_epochs + 10)
    select_from = (args.select_from if args.select_from is not None
                   else args.ib_r_epochs)
    return {
        "dataset": C.DATASET, "seed": args.seed, "model": model, "ib": ib,
        "ib_r_epochs": args.ib_r_epochs,
        "min_epochs": min(min_epochs, args.max_epochs),
        "select_from": min(select_from, args.max_epochs - 1),
        "train_fraction": args.train_fraction,
        "eval_fraction": args.eval_fraction,
    }


def sparse_config(cfg: dict) -> SparseAttnConfig:
    if cfg["ib"]["attn_ib"] == "off":
        return SparseAttnConfig()
    return SparseAttnConfig(ib_r_epochs=cfg["ib_r_epochs"], **cfg["ib"])


def should_stop(epochs_done: int, since_improve: int, patience: int,
                min_epochs: int) -> bool:
    """Early stopping, blocked until ``min_epochs`` epochs have run."""
    return epochs_done >= min_epochs and since_improve >= patience


def run_epoch(model, loader, device, cfg, sparse_cfg, optimizer=None,
              scheduler=None):
    """One pass. Returns (task loss, weighted accuracy)."""
    train = optimizer is not None
    model.train(train)
    losses, preds, labels = [], [], []
    for batch in loader:
        b, masks, node_mask = C.to_device(batch, device, cfg["model"]["max_hops"])
        y = b.y.view(-1).long()
        with torch.set_grad_enabled(train):
            logits, _, aux = model(b, masks, node_mask)
            task = C.sbm_weighted_ce(logits, y)
            loss = task + aux
            if sparse_cfg.use_ib:
                loss = loss + sparse_cfg.ib_beta * ib_penalty(model)
        if train:
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),
                                           cfg["model"]["grad_clip"])
            optimizer.step()
            scheduler.step()
        losses.append(task.detach())
        preds.append(logits.detach().argmax(-1).cpu())
        labels.append(y.cpu())
    return (float(torch.stack(losses).mean()),
            C.weighted_accuracy(torch.cat(preds).numpy(), torch.cat(labels).numpy()))


def train(args) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = run_config(args)
    sparse_cfg = sparse_config(cfg)
    m = cfg["model"]
    seed_everything(args.seed)
    tr, va, te = C.get_data(m["max_hops"], m["batch_size"], args.num_workers,
                            args.train_fraction, args.eval_fraction)
    model = C.build_model(m, sparse_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{args.name}] {n_params:,} params | K={m['max_hops']} | batches "
          f"{len(tr)}/{len(va)}/{len(te)} | min_epochs {cfg['min_epochs']} | "
          f"checkpoint from epoch {cfg['select_from']} | {cfg['ib']}", flush=True)

    optimizer, scheduler = build_grouped_optimizer_and_scheduler(
        named_parameters=list(model.named_parameters()), lr_max=m["lr"],
        lr_min=m["lr_min"], weight_decay=m["weight_decay"],
        total_steps=max(1, m["max_epochs"] * len(tr)),
        warmup_ratio=m["warmup_ratio"])

    fingerprint = hashlib.sha256(
        json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
    os.makedirs(os.path.dirname(os.path.abspath(args.ckpt)), exist_ok=True)
    resume_path = os.path.splitext(args.ckpt)[0] + "_resume.pt"
    st = _load_resume(resume_path, model, optimizer, scheduler, device,
                      fingerprint) or {
        "fingerprint": fingerprint, "next_epoch": 0, "best_val": -1.0,
        "best_epoch": -1, "since_improve": 0, "history": [], "elapsed_s": 0.0}
    if st["next_epoch"]:
        print(f"  [resume] continuing from epoch {st['next_epoch']}", flush=True)

    stopped_early = False
    for epoch in range(st["next_epoch"], m["max_epochs"]):
        # A finished run killed just before writing its JSON lands here again.
        if should_stop(epoch, st["since_improve"], m["patience"],
                       cfg["min_epochs"]):
            stopped_early = True
            break
        t0 = time.time()
        set_ib_epoch(model, epoch)
        r = rate_at_epoch(sparse_cfg, epoch) if sparse_cfg.use_ib else None
        tr_loss, tr_acc = run_epoch(model, tr, device, cfg, sparse_cfg,
                                    optimizer, scheduler)
        t1 = time.time()
        set_diagnostics(model, True)
        va_loss, va_acc = run_epoch(model, va, device, cfg, sparse_cfg)
        gate = _compact_stats(collect_stats(model))
        set_diagnostics(model, False)
        t2 = time.time()

        mark = ""
        if epoch >= cfg["select_from"]:
            if va_acc > st["best_val"]:
                st.update(best_val=va_acc, best_epoch=epoch, since_improve=0)
                tmp = args.ckpt + ".tmp"
                torch.save({"model": model.state_dict(), "epoch": epoch,
                            "config": cfg, "val_acc": va_acc}, tmp)
                os.replace(tmp, args.ckpt)
                mark = " *"
            else:
                st["since_improve"] += 1
        st["history"].append({
            "epoch": epoch, "r": r, "train_loss": tr_loss, "train_acc": tr_acc,
            "val_loss": va_loss, "val_acc": va_acc, "gate": gate,
            "train_s": round(t1 - t0, 2), "val_s": round(t2 - t1, 2)})
        st["next_epoch"] = epoch + 1
        st["elapsed_s"] += time.time() - t0
        gate_txt = "" if r is None else (
            f" | r {r:.2f} p " + "/".join(f"{g['p_mean']:.2f}" for g in gate))
        print(f"  [{args.name}] epoch {epoch:03d} {t2 - t0:6.1f}s | train loss "
              f"{tr_loss:.4f} acc {tr_acc:.4f} | val acc {va_acc:.4f}{mark}"
              f"{gate_txt}", flush=True)
        _save_resume(resume_path, model, optimizer, scheduler, st)
        args.stop_after_epochs -= 1
        if args.stop_after_epochs == 0:
            return None

    if not stopped_early:
        stopped_early = len(st["history"]) < m["max_epochs"]
    hist = st["history"]
    secs = [h["train_s"] + h["val_s"] for h in hist]
    result = {
        "name": args.name, "variant": args.variant, "seed": args.seed,
        "config": cfg, "n_params": n_params, "checkpoint": args.ckpt,
        "best_val_acc": st["best_val"], "best_epoch": st["best_epoch"],
        "best_val_acc_any_epoch": max(h["val_acc"] for h in hist),
        "epochs_run": len(hist), "stopped_early": stopped_early,
        "train_time_s": round(st["elapsed_s"], 1),
        "sec_per_epoch": round(float(np.median(secs)), 2),
        "batches": {"train": len(tr), "val": len(va), "test": len(te)},
        "physical_gpu": C.physical_gpu(), "env": version_banner(),
        "test_acc": None, "reused_from": None, "history": hist,
    }
    if args.eval_test:
        result["test_acc"] = test_accuracy(result, te, device)
    C.write_json(args.out, result)
    if os.path.exists(resume_path):
        os.remove(resume_path)
    return result


def load_trained(result: dict, device):
    """Rebuild the model of a finished run from its checkpoint."""
    blob = _torch_load(result["checkpoint"], device)
    if blob["config"] != result["config"]:
        raise RuntimeError(f"{result['checkpoint']} belongs to a different "
                           f"configuration than {result['name']}")
    model = C.build_model(result["config"]["model"],
                          sparse_config(result["config"])).to(device)
    model.load_state_dict(blob["model"])
    return model.eval()


def test_accuracy(result, loader, device) -> float:
    model = load_trained(result, device)
    _, acc = run_epoch(model, loader, device, result["config"],
                       sparse_config(result["config"]))
    print(f"  [{result['name']}] TEST weighted accuracy {acc:.4f} (checkpoint "
          f"epoch {result['best_epoch']})", flush=True)
    return acc


def reuse(args) -> dict:
    """Final run == finished tuning run: only the test evaluation is missing."""
    src = C.read_json(args.reuse)
    if src["config"] != run_config(args):
        raise RuntimeError(f"cannot reuse {args.reuse}: its config differs from "
                           f"the final run's")
    cfg = src["config"]
    _, _, te = C.get_data(cfg["model"]["max_hops"], cfg["model"]["batch_size"],
                          args.num_workers, args.train_fraction, args.eval_fraction)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    result = dict(src, name=args.name, reused_from=src["name"])
    result["test_acc"] = test_accuracy(result, te, device)
    C.write_json(args.out, result)
    return result


def main() -> int:
    args = build_parser().parse_args()
    print(f"[env] {version_banner()} | physical GPU {C.physical_gpu()}", flush=True)
    if os.path.exists(args.out):
        print(f"[skip] {args.out} exists", flush=True)
        return 0
    res = reuse(args) if args.reuse else train(args)
    if res is not None:
        print(f"[done] {args.out} | physical GPU {res['physical_gpu']} | "
              f"{res['sec_per_epoch']:.1f} s/epoch", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
