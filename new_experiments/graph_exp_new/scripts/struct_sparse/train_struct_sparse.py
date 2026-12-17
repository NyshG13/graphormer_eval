"""EXP 1 — Peptides-struct: Optuna trial #103 with softmax (A) or sparse (B) attention.

One code path for every variant: seeds, epochs, optimizer, LR schedule, batch
size, data, splits, evaluation and the checkpoint rule are identical, and only
``--attn_activation`` / ``--attn_ib`` differ.  The defaults reproduce #103.

PART A reference (optuna_hop_mask_struct.log, trial #103, 2026-05-31):
    hidden_dim 128, num_heads 16, ffn_ratio 4, num_layers 4, dropout 0.05,
    hop_mode contiguous, hop_window 1, num_global_heads 0, graph_pool sum,
    lr 4.334229665743819e-4, weight_decay 3.434054497411511e-3,
    max_hops 40, batch 32, AdamW (no decay on norm/bias/embedding),
    warmup+cosine warmup_ratio 0.05, lr_min 1e-6, grad_clip 1.0,
    max_epochs 200, patience 10 (on val MAE), 850,059 parameters,
    recorded best val MAE 0.244492 (epoch 61, early stop at 71).
    No test MAE and no checkpoint were kept by the search, so PART A re-runs it.

Usage (from new_experiments/graph_exp_new):
    python -m scripts.struct_sparse.train_struct_sparse --variant A --seed 0 \
        --out results/struct_sparse/A_seed0.json --eval_test
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Optional

import numpy as np
import torch

# Make this repo importable however the file is invoked: as a module
# (``python -m scripts.struct_sparse.<name>``) or as a script
# (``python scripts/struct_sparse/<name>.py``), from any working directory.
import os as _os
import sys as _sys

_EXP_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(
    _os.path.abspath(__file__))))
if _EXP_DIR not in _sys.path:
    _sys.path.insert(0, _EXP_DIR)

# Keep every temporary file under $REPO/external/tmp: this VM's /tmp is
# swept while jobs are still running.
from scripts.struct_sparse import scratch as _scratch  # noqa: F401  (sets TMPDIR)


from data import get_loaders
from metrics import build_task
from model_hop_masked_transformer import HopMaskedTransformerModel
from optim_utils import build_grouped_optimizer_and_scheduler
from torch_compat import version_banner
from scripts.struct_sparse.sparse_attn import (
    SparseAttnConfig, collect_stats, ib_penalty, set_diagnostics, set_progress,
)

DATASET = "Peptides-struct"

# Optuna trial #103 — the frozen PART A configuration.
CONFIG_103 = {
    "hidden_dim": 128,
    "num_heads": 16,
    "ffn_ratio": 4,
    "num_layers": 4,
    "dropout": 0.05,
    "hop_mode": "contiguous",
    "hop_window": 1,
    "num_global_heads": 0,
    "graph_pool": "sum",
    "lr": 0.0004334229665743819,
    "weight_decay": 0.003434054497411511,
    "max_hops": 40,
    "batch_size": 32,
    "warmup_ratio": 0.05,
    "lr_min": 1e-6,
    "grad_clip": 1.0,
    "max_epochs": 200,
    "patience": 10,
}
REFERENCE_VAL_MAE = 0.244492
REFERENCE_PARAMS = 850_059


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", default="A", choices=["A", "B1", "B2", "B3"],
                   help="Label recorded in the result JSON. It sets no flags; "
                        "pass the attention flags explicitly.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, required=True,
                   help="Result JSON path. An existing file makes the run a no-op "
                        "(resumability).")
    p.add_argument("--ckpt", type=str, default=None,
                   help="Checkpoint path (default: alongside --out, .pt).")
    p.add_argument("--eval_test", action="store_true",
                   help="Evaluate the test split once, from the best-val "
                        "checkpoint, after training. Off for tuning runs.")

    # --- attention variants (defaults = PART A) ---
    p.add_argument("--attn_activation", default="softmax",
                   choices=["softmax", "entmax"])
    p.add_argument("--entmax_alpha_mode", default="fixed",
                   choices=["fixed", "learnable"])
    p.add_argument("--entmax_alpha", type=float, default=1.5)
    p.add_argument("--entmax_warmup_frac", type=float, default=0.2)
    p.add_argument("--entmax_n_iter", type=int, default=15)
    p.add_argument("--attn_ib", default="off", choices=["off", "on"])
    p.add_argument("--ib_temp", type=float, default=1.0)
    p.add_argument("--ib_beta", type=float, default=1.0)
    p.add_argument("--ib_r", type=float, default=0.9)
    p.add_argument("--ib_r_final", type=float, default=0.7)

    # --- run-length overrides (the smoke test uses these; A and B always
    #     receive the same values) ---
    p.add_argument("--max_epochs", type=int, default=CONFIG_103["max_epochs"])
    p.add_argument("--patience", type=int, default=CONFIG_103["patience"])
    p.add_argument("--batch_size", type=int, default=CONFIG_103["batch_size"])
    p.add_argument("--train_fraction", type=float, default=1.0,
                   help="<1 subsamples the train split (smoke test only).")

    p.add_argument("--stop_after_epochs", type=int, default=0,
                   help="Stop cleanly after this many epochs of THIS invocation, "
                        "keeping the resume state, and write no result JSON. 0 "
                        "means run to completion. Used by the resume test and "
                        "for a planned interruption.")
    p.add_argument("--device", default=None)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--dist_mask_workers", type=int, default=8)

    # --- robustness: extra random edges on the test split, no retraining ---
    p.add_argument("--robust_from", type=str, default=None,
                   help="Checkpoint to evaluate instead of training.")
    p.add_argument("--extra_edge_frac", type=float, nargs="*", default=[0.05, 0.10],
                   help="Fractions of extra random edges for --robust_from.")
    p.add_argument("--edge_seed", type=int, default=12345)
    return p


def config_from_args(args) -> SparseAttnConfig:
    return SparseAttnConfig(
        attn_activation=args.attn_activation,
        entmax_alpha_mode=args.entmax_alpha_mode,
        entmax_alpha=args.entmax_alpha,
        entmax_warmup_frac=args.entmax_warmup_frac,
        entmax_n_iter=args.entmax_n_iter,
        attn_ib=args.attn_ib,
        ib_temp=args.ib_temp,
        ib_beta=args.ib_beta,
        ib_r=args.ib_r,
        ib_r_final=args.ib_r_final,
    )


# ---------------------------------------------------------------------------
# Model / data
# ---------------------------------------------------------------------------
def build_model(cfg: SparseAttnConfig, task, device) -> HopMaskedTransformerModel:
    """#103's model. ``hop_offset_aug_prob=0`` restores the May-2026 behaviour:
    the hop-shift augmentation was added after the search and defaults to 0.2."""
    return HopMaskedTransformerModel(
        hidden_dim=CONFIG_103["hidden_dim"],
        num_heads=CONFIG_103["num_heads"],
        ffn_ratio=CONFIG_103["ffn_ratio"],
        num_layers=CONFIG_103["num_layers"],
        dropout=CONFIG_103["dropout"],
        max_hops=CONFIG_103["max_hops"],
        hop_mode=CONFIG_103["hop_mode"],
        hop_window=CONFIG_103["hop_window"],
        num_global_heads=CONFIG_103["num_global_heads"],
        output_dim=task.output_dim,
        graph_pool=CONFIG_103["graph_pool"],
        task_level=task.level,
        dataset_name=DATASET,
        node_feat_dim=task.node_feat_dim,
        hop_offset_aug_prob=0.0,
        sparse_attn_cfg=cfg,
    ).to(device)


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _subset_loader(loader, fraction, seed=0):
    """Train-split subsample, used only by the smoke test."""
    from functools import partial

    from torch.utils.data import DataLoader as TorchDataLoader, Subset

    from data import collate_with_dist_masks

    ds = loader.dataset
    n_sub = max(1, int(len(ds) * fraction))
    idx = np.random.RandomState(seed).permutation(len(ds))[:n_sub]
    collate_fn = partial(collate_with_dist_masks,
                         max_hops=CONFIG_103["max_hops"])
    return TorchDataLoader(Subset(ds, idx), batch_size=loader.batch_size,
                           shuffle=True, num_workers=loader.num_workers,
                           collate_fn=collate_fn)


def _fingerprint(args, cfg: SparseAttnConfig) -> str:
    """Identifies the run, so a resume state is never applied to another one."""
    import hashlib

    payload = json.dumps({"cfg": cfg.to_dict(), "seed": args.seed,
                          "variant": args.variant,
                          "max_epochs": args.max_epochs,
                          "patience": args.patience,
                          "batch_size": args.batch_size,
                          "train_fraction": args.train_fraction,
                          "config_103": CONFIG_103}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _save_resume(path, model, optimizer, scheduler, state: dict) -> None:
    """Per-epoch resume state: weights, optimizer, scheduler, counters, RNG.

    The RNG states are included so that resuming reproduces the uninterrupted
    trajectory exactly — otherwise the shuffling and dropout draws would differ
    and a resumed B run would not be comparable to an uninterrupted A run.
    """
    blob = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "state": state,
        "rng_torch": torch.get_rng_state(),
        "rng_numpy": np.random.get_state(),
        "rng_cuda": (torch.cuda.get_rng_state_all()
                     if torch.cuda.is_available() else None),
    }
    tmp = path + ".tmp"
    torch.save(blob, tmp)
    os.replace(tmp, path)


def _torch_load(path, device):
    """``torch.load`` that works on both torch 1.13 (the VM) and torch 2.6+.

    ``weights_only`` does not exist before torch 1.13's successors, and its
    default flipped to ``True`` in torch 2.6 — which would reject the plain
    python objects (ints, dicts, numpy RNG tuples) our resume blobs carry.
    Pass it when supported, omit it when not.  These files are written by this
    script itself, so full unpickling is safe here.
    """
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        # torch < 2.0: no such keyword, and the old default already unpickles.
        return torch.load(path, map_location=device)


def _load_resume(path, model, optimizer, scheduler, device, fingerprint):
    """Restore a resume state. Returns the counters dict, or None."""
    if not os.path.exists(path):
        return None
    blob = _torch_load(path, device)
    st = blob["state"]
    if st.get("fingerprint") != fingerprint:
        print(f"  [resume] ignoring {path}: it belongs to a different "
              f"configuration", flush=True)
        return None
    model.load_state_dict(blob["model"])
    optimizer.load_state_dict(blob["optimizer"])
    scheduler.load_state_dict(blob["scheduler"])
    torch.set_rng_state(blob["rng_torch"].cpu().to(torch.uint8))
    np.random.set_state(blob["rng_numpy"])
    if blob.get("rng_cuda") is not None and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all([t.cpu().to(torch.uint8)
                                          for t in blob["rng_cuda"]])
        except Exception as e:      # different device count after a GPU change
            print(f"  [resume] CUDA RNG not restored ({e})", flush=True)
    return st


def _move(batch, device):
    pyg_batch, dist_masks, node_masks = batch[:3]
    return pyg_batch.to(device), dist_masks.to(device), node_masks.to(device)


# ---------------------------------------------------------------------------
# One epoch
# ---------------------------------------------------------------------------
def run_epoch(model, loader, task, device, cfg, optimizer=None, scheduler=None,
              grad_clip=1.0, progress_fn=None):
    """Train (optimizer given) or evaluate one pass. Returns (loss, metric)."""
    is_train = optimizer is not None
    model.train(is_train)

    losses, preds, labels = [], [], []
    for batch in loader:
        pyg_batch, dist_masks, node_masks = _move(batch, device)
        if is_train:
            optimizer.zero_grad()
            if progress_fn is not None:
                set_progress(model, progress_fn())
        with torch.set_grad_enabled(is_train):
            logits, _, aux_loss = model(pyg_batch, dist_masks, node_masks)
            task_loss = task.loss(logits, pyg_batch.y)
            loss = task_loss + aux_loss
            if cfg.use_ib:
                pen = ib_penalty(model)
                if pen is not None:
                    loss = loss + cfg.ib_beta * pen

        if is_train:
            loss.backward()
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(),
                                               max_norm=grad_clip)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

        losses.append(task_loss.item())
        preds.append(task.predict(logits))
        labels.append(task.labels_to_numpy(pyg_batch.y))

    metric = task.compute_metric(np.concatenate(preds, axis=0),
                                 np.concatenate(labels, axis=0))
    return float(np.mean(losses)), float(metric)


def evaluate(model, loader, task, device, cfg, diagnostics=False):
    """Eval pass; with ``diagnostics`` also returns per-layer sparsity stats."""
    if diagnostics:
        set_diagnostics(model, True)
    loss, metric = run_epoch(model, loader, task, device, cfg)
    stats = collect_stats(model) if diagnostics else []
    if diagnostics:
        set_diagnostics(model, False)
    return loss, metric, stats


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------
def train(args, cfg: SparseAttnConfig) -> dict:
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed)

    train_loader, val_loader, test_loader, _, _, _, info = get_loaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_dist_masks=True,
        max_hops=CONFIG_103["max_hops"],
        dist_mask_workers=args.dist_mask_workers,
        dataset_name=DATASET,
        return_info=True,
    )
    if args.train_fraction < 1.0:
        train_loader = _subset_loader(train_loader, args.train_fraction,
                                      seed=args.seed)
    task = build_task(DATASET, dataset_info=info)

    model = build_model(cfg, task, device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{args.variant} seed {args.seed}] {n_params:,} params "
          f"({n_params - REFERENCE_PARAMS:+d} vs #103) | "
          f"train batches {len(train_loader)} val {len(val_loader)} "
          f"test {len(test_loader)} | device {device}", flush=True)
    print(f"  attention: {cfg.to_dict()}", flush=True)

    total_steps = max(args.max_epochs * len(train_loader), 1)
    optimizer, scheduler = build_grouped_optimizer_and_scheduler(
        named_parameters=list(model.named_parameters()),
        lr_max=CONFIG_103["lr"],
        lr_min=CONFIG_103["lr_min"],
        weight_decay=CONFIG_103["weight_decay"],
        total_steps=total_steps,
        warmup_ratio=CONFIG_103["warmup_ratio"],
    )

    ckpt_path = args.ckpt or os.path.splitext(args.out)[0] + ".pt"
    os.makedirs(os.path.dirname(os.path.abspath(ckpt_path)) or ".", exist_ok=True)
    # "_resume.pt" so the repo's *.pt ignore rule covers it too.
    resume_path = os.path.splitext(ckpt_path)[0] + "_resume.pt"
    fingerprint = _fingerprint(args, cfg)

    best_val = float("inf")          # MAE: lower is better
    best_epoch = -1
    best_stats: list = []
    epochs_since_improve = 0
    history = []
    step = {"n": 0}
    start_epoch = 0

    st = _load_resume(resume_path, model, optimizer, scheduler, device,
                      fingerprint)
    if st is not None:
        best_val = st["best_val"]
        best_epoch = st["best_epoch"]
        best_stats = st["best_stats"]
        epochs_since_improve = st["epochs_since_improve"]
        history = st["history"]
        step["n"] = st["step"]
        start_epoch = st["next_epoch"]
        print(f"  [resume] continuing from epoch {start_epoch} "
              f"(best val {best_val:.4f} at epoch {best_epoch})", flush=True)

    def progress_fn():
        step["n"] += 1
        return min(1.0, step["n"] / total_steps)

    t_start = time.time()
    prior_time = (st or {}).get("elapsed_s", 0.0)
    stop_after = args.stop_after_epochs or 0
    epochs_this_call = 0
    interrupted = False
    for epoch in range(start_epoch, args.max_epochs):
        t0 = time.time()
        tr_loss, tr_mae = run_epoch(
            model, train_loader, task, device, cfg, optimizer=optimizer,
            scheduler=scheduler, grad_clip=CONFIG_103["grad_clip"],
            progress_fn=progress_fn)
        va_loss, va_mae, stats = evaluate(model, val_loader, task, device, cfg,
                                          diagnostics=cfg.enabled)
        dt = time.time() - t0

        improved = va_mae < best_val
        if improved:
            best_val, best_epoch, best_stats = va_mae, epoch, stats
            epochs_since_improve = 0
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "best_val": best_val, "variant": args.variant,
                        "seed": args.seed, "sparse_attn_cfg": cfg.to_dict()},
                       ckpt_path)
        else:
            epochs_since_improve += 1

        history.append({"epoch": epoch, "train_mae": tr_mae, "val_mae": va_mae,
                        "train_loss": tr_loss, "val_loss": va_loss,
                        "seconds": round(dt, 1),
                        "diagnostics": _compact_stats(stats)})
        print(f"  [{args.variant} s{args.seed}] epoch {epoch:03d} {dt:5.1f}s | "
              f"train MAE {tr_mae:.4f} | val MAE {va_mae:.4f} | "
              f"best {best_val:.4f} (ep {best_epoch})"
              + _stats_line(stats), flush=True)

        _save_resume(resume_path, model, optimizer, scheduler, {
            "fingerprint": fingerprint, "next_epoch": epoch + 1,
            "best_val": best_val, "best_epoch": best_epoch,
            "best_stats": best_stats,
            "epochs_since_improve": epochs_since_improve,
            "history": history, "step": step["n"],
            "elapsed_s": prior_time + (time.time() - t_start),
        })

        if epochs_since_improve >= args.patience:
            print(f"  [{args.variant} s{args.seed}] early stop at epoch {epoch}",
                  flush=True)
            break

        epochs_this_call += 1
        if stop_after and epochs_this_call >= stop_after:
            print(f"  [{args.variant} s{args.seed}] stopping after "
                  f"{epochs_this_call} epochs of this run as asked; resume "
                  f"state kept at {resume_path}", flush=True)
            interrupted = True
            break
    train_time = prior_time + (time.time() - t_start)

    if interrupted:
        return None

    # The run finished: the best-val checkpoint stays, the resume state goes.
    if os.path.exists(resume_path):
        os.remove(resume_path)

    result = {
        "variant": args.variant,
        "seed": args.seed,
        "dataset": DATASET,
        "config_103": CONFIG_103,
        "attention": cfg.to_dict(),
        "n_params": n_params,
        "n_params_vs_103": n_params - REFERENCE_PARAMS,
        "best_val_mae": best_val,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "train_time_s": round(train_time, 1),
        "reference_val_mae_103": REFERENCE_VAL_MAE,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "train_fraction": args.train_fraction,
        "test_mae": None,
        "val_diagnostics_at_best": best_stats,
        "history": history,
        "checkpoint": ckpt_path,
    }

    if args.eval_test:
        # Test is read once, from the best-val checkpoint — never during tuning.
        state = _torch_load(ckpt_path, device)
        model.load_state_dict(state["model"])
        te_loss, te_mae, te_stats = evaluate(model, test_loader, task, device,
                                             cfg, diagnostics=cfg.enabled)
        result["test_mae"] = te_mae
        result["test_loss"] = te_loss
        result["test_diagnostics"] = te_stats
        print(f"  [{args.variant} s{args.seed}] TEST MAE {te_mae:.4f} "
              f"(best-val checkpoint, epoch {best_epoch})", flush=True)

    return result


# ---------------------------------------------------------------------------
# Robustness: extra random edges on the test split (no retraining)
# ---------------------------------------------------------------------------
def robustness(args, cfg: SparseAttnConfig) -> dict:
    from scripts.struct_sparse.extra_edges import extra_edge_test_loader

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed)

    _, _, test_loader, _, _, test_ds, info = get_loaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_dist_masks=True,
        max_hops=CONFIG_103["max_hops"],
        dist_mask_workers=args.dist_mask_workers,
        dataset_name=DATASET,
        return_info=True,
    )
    task = build_task(DATASET, dataset_info=info)
    model = build_model(cfg, task, device)
    state = _torch_load(args.robust_from, device)
    model.load_state_dict(state["model"])

    out = {"variant": args.variant, "seed": args.seed,
           "checkpoint": args.robust_from, "edge_seed": args.edge_seed,
           "attention": cfg.to_dict(), "by_extra_edge_frac": {}}

    _, mae0, _ = evaluate(model, test_loader, task, device, cfg)
    out["by_extra_edge_frac"]["0.0"] = mae0
    print(f"  [{args.variant} s{args.seed}] extra edges 0%: test MAE {mae0:.4f}",
          flush=True)

    for frac in args.extra_edge_frac:
        loader = extra_edge_test_loader(
            test_ds, frac=frac, seed=args.edge_seed,
            max_hops=CONFIG_103["max_hops"], batch_size=args.batch_size,
            num_workers=args.num_workers)
        _, mae, _ = evaluate(model, loader, task, device, cfg)
        out["by_extra_edge_frac"][f"{frac}"] = mae
        print(f"  [{args.variant} s{args.seed}] extra edges {frac:.0%}: "
              f"test MAE {mae:.4f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Diagnostics formatting
# ---------------------------------------------------------------------------
def _compact_stats(stats: list) -> list:
    """Per-layer means over heads — the full per-head vectors go in the report."""
    out = []
    for s in stats:
        if not s:
            continue
        row = {}
        for key in ("alpha", "zero_frac", "entropy", "p_mean", "p_low_frac"):
            if key in s:
                row[key] = round(float(np.mean(s[key])), 4)
        if "ib_penalty" in s:
            row["ib_penalty"] = round(float(s["ib_penalty"]), 5)
        out.append(row)
    return out


def _stats_line(stats: list) -> str:
    rows = _compact_stats(stats)
    if not rows:
        return ""
    parts = []
    if "alpha" in rows[0]:
        parts.append("alpha " + "/".join(f"{r['alpha']:.2f}" for r in rows))
        parts.append("zeros " + "/".join(f"{r['zero_frac']:.2f}" for r in rows))
    if "p_mean" in rows[0]:
        parts.append("p " + "/".join(f"{r['p_mean']:.2f}" for r in rows))
    return " | " + " | ".join(parts) if parts else ""


# ---------------------------------------------------------------------------
def _progress_note(args, line: str) -> None:
    """Append one line to the run's progress file, if run.sh gave us one.

    run.sh exports STRUCT_SPARSE_PROGRESS so a run started by hand, or by a
    different orchestrator, simply writes nothing.
    """
    path = os.environ.get("STRUCT_SPARSE_PROGRESS")
    if not path:
        return
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%F %T')}] {line}  "
                    f"({args.variant} seed {args.seed})\n")
    except OSError:
        pass            # a progress note must never take a training run down


def main() -> int:
    args = build_parser().parse_args()
    cfg = config_from_args(args)

    # Record the interpreter this run actually got. The VM targets torch
    # 1.13.1 / python 3.10.12 / CUDA 11.7; anything else is worth noticing in
    # the log before a 10-hour run rather than after it.
    print(f"[env] {version_banner()}", flush=True)
    _progress_note(args, f"ENV    {version_banner()}")

    if os.path.exists(args.out):
        print(f"[skip] {args.out} exists", flush=True)
        return 0

    result = (robustness(args, cfg) if args.robust_from else train(args, cfg))
    if result is None:          # stopped early on purpose; resume state kept
        return 0

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(result, f, indent=2)
    os.replace(tmp, args.out)       # atomic: a half-written JSON never "exists"
    print(f"[done] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
