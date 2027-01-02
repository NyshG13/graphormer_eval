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
from synthetic_bench.configs import (ABLATIONS, DEFAULT, LONG, MODELS, OFFICIAL, SEARCH, TRAIN,
                                     ablate)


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


def schedule(opt, hp, lr, total):
    """Learning rate per step. 'plateau' instead steps once per epoch, on validation loss."""
    kind = hp.get("schedule", "cosine")
    if kind == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=hp["factor"], patience=hp["plateau_patience"],
            min_lr=hp["end_lr"])
    warm = max(1, int(hp["warmup"] * total))
    left = lambda s: (s - warm) / max(1, total - warm)
    if kind == "linear":                                     # fairseq polynomial_decay, power 1
        end = hp["end_lr"] / lr
        shape = lambda s: end + (1 - end) * max(0.0, 1 - left(s))
    else:
        assert kind == "cosine", kind
        shape = lambda s: 0.5 * (1 + math.cos(math.pi * left(s)))
    return torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else shape(s))


def save_atomic(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def run(model, level, seed, data, cfg=None, n_train=None, workers=4, ckpt=None,
        device=None, quick=False, resume=None, save_every=600, **over):
    """resume: a file that holds the whole training state, written every save_every seconds.
    If it exists, training continues from it."""
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = copy.deepcopy(cfg or DEFAULT[model])
    hp = dict(TRAIN, **over)
    if quick:
        hp["max_epochs"] = 1
        if not device.startswith("cuda"):
            hp["batch_size"] = 4                             # CPU pipeline test only
        if hp.pop("total_steps", None):
            hp["milestones"] = [1]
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
    if hp.get("decay_all"):
        decay, rest = decay + rest, []
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["wd"]},
                             {"params": rest, "weight_decay": 0.0}], lr=cfg["lr"])
    if hp.get("total_steps"):
        hp["max_epochs"] = math.ceil(hp["total_steps"] / len(train))
    total = hp.get("total_steps") or hp["max_epochs"] * len(train)
    sched = schedule(opt, hp, cfg["lr"], total)
    per_epoch = hp.get("schedule") == "plateau"
    best, best_state, since, history, first, marks = (-1.0, 0.0), None, 0, [], 0, []
    same = dict(model=model, level=level, seed=seed, n_train=len(items["train"]), cfg=cfg, hp=hp)
    if resume and os.path.exists(resume):
        st = torch.load(resume, map_location="cpu", weights_only=False)
        assert st["same"] == same, f"{resume} belongs to another run"
        net.load_state_dict(st["net"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        best, best_state, since, best_epoch = st["best"]
        history, marks, first = st["history"], st["marks"], len(st["history"])
        train.generator.set_state(st["order"])
        torch.set_rng_state(st["rng"])
        if cuda:
            torch.cuda.set_rng_state(st["cuda_rng"])
        print(f"continues after epoch {first - 1}", flush=True)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    saved = time.time()
    for epoch in range(first, hp["max_epochs"]):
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
            if hp["clip"]:
                torch.nn.utils.clip_grad_norm_(net.parameters(), hp["clip"])
            opt.step()
            if not per_epoch:
                sched.step()
            loss_sum = loss_sum + loss.detach() * len(y)
            hits = hits + ((out.detach() > 0) == (y > 0.5)).sum()
            seen += len(y)
        tl, ta = float(loss_sum) / seen, float(hits) / seen
        if not math.isfinite(tl):
            raise RuntimeError(f"training loss is {tl} in epoch {epoch}")
        train_s = time.time() - t
        va, vl, _ = evaluate(ad, net, val, device)
        if per_epoch:
            sched.step(vl)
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
        done = (epoch + 1) * len(train)
        for m in hp.get("milestones", []):                   # the last whole epoch up to step m
            if m not in [x["milestone"] for x in marks] and (
                    done + len(train) > m or epoch + 1 == hp["max_epochs"]):
                now = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                net.load_state_dict(best_state)
                acc, _, _ = evaluate(ad, net, loader(ad, items["test"], B, False, workers, seed),
                                     device)
                net.load_state_dict(now)
                marks.append(dict(milestone=m, steps=done, epoch=epoch, test_acc=acc,
                                  val_acc=best[0], best_epoch=best_epoch))
                if ckpt:
                    save_atomic({"state": best_state, "last": now, "cfg": cfg, "model": model,
                                 "level": level, **marks[-1]}, ckpt[:-3] + f".step{m}.pt")
                print(f"step {done}: test {acc:.4f} with the best validation weights so far "
                      f"(epoch {best_epoch})", flush=True)
        if resume and time.time() - saved >= save_every:
            save_atomic(dict(
                same=same, net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                best=(best, best_state, since, best_epoch), history=history, marks=marks,
                order=train.generator.get_state(), rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state() if cuda else None), resume)
            saved = time.time()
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
                peak_mem_gb=peak, prep_s=round(prep_s, 1), history=history, milestones=marks,
                steps=len(history) * len(train),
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
    p.add_argument("--recipe", choices=["official", "official400k"],
                   help="the authors' settings (configs.OFFICIAL) in place of --config")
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
    over, state = dict(patience=a.patience), None
    if a.recipe:
        if a.recipe == "official400k" and a.model != "graphormer":
            p.error("official400k is for graphormer")
        r = LONG if a.recipe == "official400k" else OFFICIAL[a.model]
        cfg, over = r["cfg"], r["hp"]
        state = a.ckpt and a.ckpt[:-3] + ".resume.pt"
    row = run(a.model, a.level, a.seed, a.data, cfg, a.n_train, a.workers, a.ckpt, quick=a.quick,
              resume=state, **over)
    row.update(config=None if a.recipe else a.config, ablation=a.ablate, recipe=a.recipe)
    write_json(a.out, row)
    if state and os.path.exists(state):
        os.remove(state)
    print(f"RESULT {a.model} {a.level} seed {a.seed}: test {row['test_acc']:.4f} val "
          f"{row['val_acc']:.4f} train {row['train_acc']:.4f}", flush=True)
