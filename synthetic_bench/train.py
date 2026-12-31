"""The shared training loop: one run of one model on one level.

Same for every model: BCE on the target's logit, AdamW (no decay on vectors and
biases), linear warmup then cosine to 0 per step, gradient clipping, batch size,
epochs, and early stopping on validation accuracy (ties: lower validation loss).
The test set is read once, at the end, with the best validation weights.

  python -m synthetic_bench.train --model gps --level T3_k5 --seed 0 --out run.json
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from synthetic_bench import adapters, tasks
from synthetic_bench.configs import ABLATIONS, DEFAULT, MODELS, SEARCH, TRAIN, ablate


def loader(ad, items, batch, shuffle, workers, seed):
    g = torch.Generator().manual_seed(seed)
    return DataLoader(items, batch_size=batch, shuffle=shuffle, collate_fn=ad.collate,
                      num_workers=workers, persistent_workers=workers > 0, generator=g)


def labels(batch):
    if isinstance(batch, dict):
        return batch["y"].view(-1).float()
    return (batch[0] if isinstance(batch, tuple) else batch).y.view(-1).float()


@torch.no_grad()
def evaluate(ad, net, data, device):
    net.eval()
    out, ys = [], []
    for batch in data:
        batch = ad.to(batch, device)
        y = labels(batch)
        out.append(net(batch).float())
        ys.append(y)
    out, y = torch.cat(out), torch.cat(ys)
    return (((out > 0) == (y > 0.5)).float().mean().item(),
            F.binary_cross_entropy_with_logits(out, y).item(), out.cpu())


def run(model, level, seed, data, cfg=None, n_train=None, workers=4, ckpt=None,
        device=None, quick=False, **over):
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = copy.deepcopy(cfg or DEFAULT[model])
    hp = dict(TRAIN, **over)
    if quick:
        hp["max_epochs"] = 1
        if not device.startswith("cuda"):
            hp["batch_size"] = 4                             # CPU pipeline test only
    cuda = device.startswith("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True              # as in GraphGPS's main.py
    ad = adapters.make(model, cfg, tasks.DIM + 2, tasks.DIM)
    t0 = time.time()
    n_train = None if quick else n_train or 2000
    graphs = {sp: tasks.load(data, level, sp, n_train if sp == "train" else None)
              for sp in ("train", "val", "test")}
    items = {sp: ad.prepare(gs) for sp, gs in graphs.items()}
    prep_s = time.time() - t0
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = ad.build().to(device)
    B = hp["batch_size"]
    train = loader(ad, items["train"], B, True, workers, seed)
    val = loader(ad, items["val"], B, False, workers, seed)

    decay = [p for p in net.parameters() if p.dim() > 1]
    rest = [p for p in net.parameters() if p.dim() <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["wd"]},
                             {"params": rest, "weight_decay": 0.0}], lr=cfg["lr"])
    total = hp["max_epochs"] * len(train)
    warm = max(1, int(hp["warmup"] * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * (s - warm)
                                                                  / max(1, total - warm))))
    best, best_state, since, history = (-1.0, 0.0), None, 0, []
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(hp["max_epochs"]):
        t = time.time()
        net.train()
        loss_sum, hits, seen = 0.0, 0, 0
        for batch in train:
            batch = ad.to(batch, device)
            y = labels(batch)
            out = net(batch).float()
            loss = F.binary_cross_entropy_with_logits(out, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), hp["clip"])
            opt.step()
            sched.step()
            loss_sum = loss_sum + loss.detach() * len(y)
            hits = hits + ((out.detach() > 0) == (y > 0.5)).sum()
            seen += len(y)
        tl, ta = float(loss_sum) / seen, float(hits) / seen
        if not math.isfinite(tl):
            raise RuntimeError(f"training loss is {tl} in epoch {epoch}")
        train_s = time.time() - t
        va, vl, _ = evaluate(ad, net, val, device)
        history.append(dict(epoch=epoch, train_loss=tl, train_acc=ta, val_acc=va, val_loss=vl,
                            train_s=round(train_s, 2), epoch_s=round(time.time() - t, 2)))
        if (va, -vl) > best:
            best, since, best_epoch = (va, -vl), 0, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            since += 1
        print(f"epoch {epoch:03d} {history[-1]['epoch_s']:6.1f}s train {tl:.4f}/{ta:.4f} "
              f"val {vl:.4f}/{va:.4f} best {best[0]:.4f} (ep {best_epoch})", flush=True)
        if since >= hp["patience"]:
            break
    peak = torch.cuda.max_memory_allocated() / 2**30 if cuda else None
    net.load_state_dict(best_state)
    test_acc, test_loss, test_logits = evaluate(
        ad, net, loader(ad, items["test"], B, False, workers, seed), device)
    fit_acc, _, _ = evaluate(ad, net, loader(ad, items["train"], B, False, workers, seed), device)
    if ckpt:
        os.makedirs(os.path.dirname(ckpt), exist_ok=True)
        torch.save({"state": best_state, "cfg": cfg, "model": model, "level": level}, ckpt)
    skip = 1 if len(history) > 1 else 0                      # the first epoch warms up
    return dict(model=model, level=level, seed=seed, n_train=len(items["train"]), cfg=cfg, hp=hp,
                test_acc=test_acc, test_loss=test_loss, val_acc=best[0], train_acc=fit_acc,
                best_epoch=best_epoch, epochs=len(history),
                params=sum(p.numel() for p in net.parameters()),
                sec_per_epoch=float(np.median([h["epoch_s"] for h in history[skip:]])),
                peak_mem_gb=peak, prep_s=round(prep_s, 1), history=history,
                device=torch.cuda.get_device_name(0) if cuda else "cpu",
                torch=torch.__version__, commit=git_commit())


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=adapters.ROOT,
                              capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w", newline="\n") as f:
        json.dump(obj, f, indent=1)
    for wait in (0.1, 0.5, 2, None):
        try:
            return os.replace(path + ".tmp", path)
        except PermissionError:                    # Windows: another process is reading it
            if wait is None:
                raise
            time.sleep(wait)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--level", required=True, choices=list(tasks.LEVELS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_train", type=int)
    p.add_argument("--config", type=int, default=0, help="number in configs.SEARCH; 0 = default")
    p.add_argument("--ablate", choices=list(ABLATIONS), help="our model only")
    p.add_argument("--patience", type=int, default=TRAIN["patience"])
    p.add_argument("--data", default=os.path.join("external", "synthetic_bench_data"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--ckpt")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    cfg = SEARCH[a.model][a.config]
    if a.ablate:
        if a.model != "ours":
            p.error("--ablate is for our model")
        cfg = ablate(cfg, a.ablate)
    row = run(a.model, a.level, a.seed, a.data, cfg, a.n_train, a.workers, a.ckpt, quick=a.quick,
              patience=a.patience)
    row.update(config=a.config, ablation=a.ablate)
    write_json(a.out, row)
    print(f"RESULT {a.model} {a.level} seed {a.seed}: test {row['test_acc']:.4f} val "
          f"{row['val_acc']:.4f} train {row['train_acc']:.4f}", flush=True)
