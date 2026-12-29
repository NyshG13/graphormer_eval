#!/usr/bin/env python
"""Signal fingerprint of a train_hop_v2.py model: switch one channel off at test time.

Nothing is trained and no file of the trained model's repository is written.
The model code is imported from a snapshot folder (--code_dirs, tried in order);
the first snapshot that reproduces the recorded val/test score is used. A
snapshot can be a copy of a working tree or a `git archive` of a commit: the
tool only imports it, so it does not care which.

    python fingerprint_v2.py --code_dirs DIR[,DIR...] --ckpt best_ZINC12k.pt \
        --data_root ~/graphormer_eval/data/ZINC12k --out ~/fingerprint_zinc_v2 \
        --device cuda

The dataset, the metric, the trivial predictor, the heads and which channels
exist all come from the checkpoint's own args, so one run works for a ZINC
regression model and for a Peptides-func multi-label model alike.

Each run writes fingerprint.csv, REPORT.md and figures/<figure> under --out.
The gate is the checkpoint's own best_val / best_test unless --recorded_val and
--recorded_test say otherwise: a line copied from a training log can come from an
earlier epoch than the saved file.
Temporary files go to --out/tmp. A child process is used per snapshot, so a
failed import cannot pollute the one that works.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import os
import subprocess
import sys
import time

VERSION = 2
GATE_TOL = 1e-4
# Head groups for a model with many heads: the largest hop a head sees decides
# its group. Only groups that hold at least two heads are reported.
HOP_BINS = ((1, 2), (3, 5), (6, 10), (11, 20), (21, 29), (30, 10 ** 6))
METRIC_NAMES = {"mae": "MAE", "macro_ap": "macro AP", "rocauc": "ROC-AUC",
                "accuracy": "accuracy", "node_f1_macro": "macro F1"}


# ---------------------------------------------------------------- environment
def _link(src, dst):
    if os.path.lexists(dst):
        return
    try:
        os.symlink(src, dst, target_is_directory=os.path.isdir(src))
    except (OSError, NotImplementedError) as e:          # Windows without rights
        size = 0
        if os.path.isdir(src):
            for root, _, files in os.walk(src):
                size += sum(os.path.getsize(os.path.join(root, f)) for f in files)
        if size > 2e9:
            raise RuntimeError(
                "cannot link %s (%s) and it is %.1f GB, too big to copy. Run "
                "where symbolic links are allowed."
                % (src, str(e).splitlines()[0], size / 1e9))
        print("  cannot link %s -> %s (%s); copying instead"
              % (dst, src, str(e).splitlines()[0]), flush=True)
        import shutil
        (shutil.copytree if os.path.isdir(src) else shutil.copy2)(src, dst)


def relink_raw_only(out, raw_root):
    """Link the raw dataset but not its processed files, so this environment's
    PyG rebuilds them under --out. Needed when the processed files were written
    by a different PyG version from the one running now."""
    import shutil
    zinc_root = raw_root
    dst_root = os.path.join(out, "work", "data", os.path.basename(zinc_root))
    if os.path.islink(dst_root):
        os.unlink(dst_root)
    elif os.path.isdir(dst_root):
        shutil.rmtree(dst_root)
    for here, dirs, files in os.walk(zinc_root):
        rel = os.path.relpath(here, zinc_root)
        mine = dst_root if rel == "." else os.path.join(dst_root, rel)
        os.makedirs(mine, exist_ok=True)
        if os.path.basename(here) == "processed":
            dirs[:] = []
            continue                       # an empty folder of ours: PyG fills it
        for f in files:
            _link(os.path.join(here, f), os.path.join(mine, f))
    print("  the processed dataset will be rebuilt under %s" % dst_root, flush=True)


def clear_dist_cache(out, dataset):
    """Drop the links to the distance/predecessor cache, so this environment
    rebuilds it under --out. Needed when those files were written by another
    version of numpy or python."""
    import shutil
    root = os.path.join(out, "work", "data", dataset)
    for sub in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        d = os.path.join(root, sub)
        if not os.path.isdir(d) or os.path.islink(d):
            continue
        for f in sorted(os.listdir(d)):
            path = os.path.join(d, f)
            (os.unlink if os.path.islink(path) or os.path.isfile(path)
             else shutil.rmtree)(path)
        print("  %s will be rebuilt (it is recomputed from the graphs)" % d,
              flush=True)


def _plain(name):
    return "".join(c for c in name.lower() if c.isalnum())


def find_raw_roots(data_root, dataset):
    """The PyG dataset folders that belong to this dataset, next to --data_root.

    The trainer calls e.g. LRGBDataset(root="./data", name="Peptides-func"),
    which keeps its files in data/peptides-func, while the distance cache lives
    in data/Peptides-func. Both have to be visible in the work folder.
    """
    parent = os.path.dirname(data_root)
    want = {_plain(dataset), "zinc" if _plain(dataset).startswith("zinc") else None}
    out = []
    for name in sorted(os.listdir(parent)) if os.path.isdir(parent) else []:
        p = os.path.join(parent, name)
        if not os.path.isdir(p) or os.path.realpath(p) == os.path.realpath(data_root):
            continue
        if _plain(name) in want:
            out.append(p)
    return out


def prepare_workdir(out, data_root, raw_roots, dataset):
    """A work folder with a data/ tree of symlinks, so nothing is written to the
    model's own folders. Returns its path; the process chdirs there.

    data/<dataset>/dist_cache holds one symlink per cached file, inside a folder
    of ours: anything that has to be recomputed lands here, not in data_root.
    """
    work = os.path.join(out, "work")
    data = os.path.join(work, "data")
    os.makedirs(data, exist_ok=True)
    link = _link

    for raw in raw_roots:
        link(os.path.realpath(raw), os.path.join(data, os.path.basename(raw)))
    ds_dir = os.path.join(data, dataset)
    os.makedirs(ds_dir, exist_ok=True)
    for sub in sorted(os.listdir(data_root)) if os.path.isdir(data_root) else []:
        src = os.path.join(data_root, sub)
        if os.path.isdir(src):                      # dist_cache: our folder, their files
            mine = os.path.join(ds_dir, sub)
            os.makedirs(mine, exist_ok=True)
            for f in sorted(os.listdir(src)):
                link(os.path.join(src, f), os.path.join(mine, f))
        else:
            link(src, os.path.join(ds_dir, sub))
    return work


def load_snapshot(code_dir):
    """Import the model/data code of one snapshot folder."""
    code_dir = os.path.abspath(code_dir)
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    import torch
    if not hasattr(torch.serialization, "add_safe_globals"):
        # Before torch 2.4. The snapshot's data.py calls it so that torch >= 2.6
        # will unpickle PyG's processed files; older torch loads them anyway.
        torch.serialization.add_safe_globals = lambda *_a, **_k: None
    import importlib
    ns = {}
    for name in ("data", "metrics_hop_v2", "model_hop_masked_light_v2", "train_hop_v2"):
        ns[name] = importlib.import_module(name)
    ns["code_dir"] = code_dir
    return ns


def is_oom(e):
    """True for a CUDA out-of-memory error, whatever torch version raised it."""
    return (type(e).__name__ == "OutOfMemoryError"
            or "out of memory" in str(e).lower())


def torch_load(path):
    import torch
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:                                 # torch without weights_only
        return torch.load(path, map_location="cpu")


# ------------------------------------------------------------------- the model
def build(ns, ckpt, device, num_workers, batch_size=0):
    """Loaders, task and model exactly as training built them, with the
    checkpoint's own saved args.

    batch_size overrides the one the model was trained with. Nothing in the
    model depends on how graphs are grouped into batches - every graph is
    masked to itself and pooled on its own - so this only changes how much
    memory one forward pass needs. The gate checks it: the recorded val and
    test scores still have to come out.
    """
    tr = ns["train_hop_v2"]
    args = tr.build_parser().parse_args([])
    saved = dict(ckpt.get("args") or {})
    unknown = sorted(k for k in saved if not hasattr(args, k))
    for k, v in saved.items():
        setattr(args, k, v)
    args.device = device
    if batch_size:
        print("batch size %d instead of the trained %s (memory only; the gate "
              "checks the scores are the same)" % (batch_size, args.batch_size),
              flush=True)
        args.batch_size = batch_size
    args.num_workers = num_workers
    args.dist_mask_workers = max(1, num_workers)
    args.checkpoint = None
    out = tr.build_data_task_model(args)
    train_loader, val_loader, test_loader, info, task, model = out
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return args, unknown, train_loader, val_loader, test_loader, info, task, model


# --------------------------------------------------------------- interventions
# The node mask of the batch being evaluated: means are taken over real nodes.
STATE = {"nm": None}


def _mean_over_nodes(x):
    """Mean of (B, N, d) over real nodes -> (1, 1, d)."""
    nm = STATE["nm"]
    flat = x[nm] if nm is not None else x.reshape(-1, x.shape[-1])
    return flat.mean(dim=0).view(1, 1, -1)


@contextlib.contextmanager
def heads_off(model, head, mode, layers=None):
    """Zero (or flatten to its mean) the output of one head, or of several.

    With no cross-hop mixer the input of out_proj is the per-head outputs side
    by side, so head h is the slice [h*Dh : (h+1)*Dh].

    With --block_diag_out the projection is block-diagonal (BlockDiagLinear):
    head h writes only block h of the output, so the head is switched off on
    the output side instead. That also drops its own bias, which a shared
    nn.Linear would keep; with a block-diagonal projection the bias belongs to
    the head, so switching the head off has to take it with it.
    """
    heads = [head] if isinstance(head, int) else sorted(set(head))
    handles = []
    idx = range(len(model.layers)) if layers is None else layers

    def edit(x, D):
        x = x.clone()
        for h in heads:
            sl = slice(h * D, (h + 1) * D)
            x[..., sl] = 0 if mode == "zero" else _mean_over_nodes(x[..., sl])
        return x

    for li in idx:
        attn = model.layers[li].attn
        if getattr(attn, "head_mixer", None) is not None:
            raise RuntimeError("head ablation assumes no --dynamic_cross_hop")
        proj = attn.out_proj
        if type(proj).__name__ == "BlockDiagLinear":
            handles.append(proj.register_forward_hook(
                lambda mod, inputs, output, D=proj.out_dim: edit(output, D)))
        else:
            handles.append(proj.register_forward_pre_hook(
                lambda mod, inputs, D=attn.head_dim: (edit(inputs[0], D),)))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def head_label(hop_set):
    """'hops 1-2' / 'hop 5' / 'global', from a head's own hop set."""
    if hop_set is None:
        return "global"
    k = sorted(h for h in hop_set if h > 0)
    if not k:
        return "self only"
    return "hop %d" % k[0] if len(k) == 1 else "hops %d-%d" % (min(k), max(k))


def head_max_hop(hop_set):
    k = [h for h in (hop_set or []) if h > 0]
    return max(k) if k else 0


def heads_note(hop_sets):
    """One sentence saying what each head attends to."""
    lab = [head_label(s) for s in hop_sets]

    def one(h):
        return ("head %d is the global head" % h if lab[h] == "global"
                else "head %d covers %s" % (h, lab[h]))
    if len(lab) <= 8:
        return ", ".join(one(h) for h in range(len(lab)))
    res = [h for h in range(len(lab)) if lab[h] != "global"]
    glob = [h for h in range(len(lab)) if lab[h] == "global"]
    s = "%s, %s, ..., %s" % (one(res[0]), one(res[1]), one(res[-1]))
    return s + ("; " + ", ".join(one(h) for h in glob) if glob else "")


def head_groups(hop_sets, bins=HOP_BINS, min_heads=9):
    """[(name, [heads])] by the largest hop each head sees, plus the global
    heads. Groups with a single head are left out, and so are all groups for a
    model with fewer than min_heads heads: there the per-head rows already say
    what the groups would say."""
    if len(hop_sets) < min_heads:
        return []
    groups, globals_ = [], [h for h, s in enumerate(hop_sets) if s is None]
    for lo, hi in bins:
        hs = [h for h, s in enumerate(hop_sets)
              if s is not None and lo <= head_max_hop(s) <= hi]
        if len(hs) > 1:
            top = max(head_max_hop(hop_sets[h]) for h in hs)
            groups.append(("heads: hops %d-%d" % (lo, min(hi, top)), hs))
    if len(globals_) > 1:
        groups.append(("heads: global heads", globals_))
    return groups


@contextlib.contextmanager
def path_off(model, what, mode):
    """Switch off part of the path embeddings.

    what='whole'   the whole path term P (both the K and the V channel)
    what='content' the per-edge sum only; the hop-distance embedding stays
    what='bond'    the bond content inside the per-edge term only
    """
    import torch
    pe = model.path_embedder
    if pe is None:
        raise RuntimeError("the model has no path embeddings")
    saved = {}
    try:
        if what == "whole":
            fwd = pe.forward

            def forward(*a, **k):
                P = fwd(*a, **k)
                if isinstance(P, tuple):
                    P = P[0]
                if mode == "zero":
                    return P * 0
                nm = STATE["nm"]
                pair = (nm[:, :, None] & nm[:, None, :]) if nm is not None else None
                m = P.mean(dim=(0, 1, 2), keepdim=True) if pair is None else \
                    P[pair].mean(dim=0).view(1, 1, 1, -1)
                return torch.where(P.abs().sum(-1, keepdim=True) > 0,
                                   m.to(P.dtype).expand_as(P), P * 0)
            saved["forward"] = (pe, "forward", fwd)
            pe.forward = forward
        elif what == "content":
            inner = pe._edge_pos_terms

            def terms(Ein, Pin, k):
                T = inner(Ein, Pin, k)              # (E+1, d), last row = no edge
                if mode == "zero":
                    return T * 0
                out = T.clone()
                out[:-1] = T[:-1].mean(dim=0, keepdim=True)
                out[-1] = 0
                return out
            saved["terms"] = (pe, "_edge_pos_terms", inner)
            pe._edge_pos_terms = terms
        elif what == "bond":
            enc = pe.edge_enc
            inner = enc.forward

            def forward(e, *a, **k):
                out = inner(e, *a, **k)
                return out * 0 if mode == "zero" else \
                    out.mean(dim=0, keepdim=True).expand_as(out)
            saved["bond"] = (enc, "forward", inner)
            enc.forward = forward
        else:
            raise ValueError(what)
        yield
    finally:
        for obj, name, orig in saved.values():
            setattr(obj, name, orig)


@contextlib.contextmanager
def adj_blend_off(model, mode):
    """Switch off the adjacency-power blend added to the attention scores.

    The hop masks themselves still come from powers of the adjacency matrix
    (--mask_type adj_power); only the score term is removed. In 'mean' mode the
    bias becomes one constant per head, which cancels inside the softmax, so it
    is the same model as 'zero'.
    """
    inner = model._build_adj_blend_bias_from_power

    def build_bias(adj_power, hop_sets):
        bias = inner(adj_power, hop_sets)
        if mode == "zero":
            return bias * 0
        return bias * 0 + bias.mean(dim=(0, 2, 3), keepdim=True)

    model._build_adj_blend_bias_from_power = build_bias
    try:
        yield
    finally:
        model._build_adj_blend_bias_from_power = inner


@contextlib.contextmanager
def node_features_off(model, mode):
    """Replace the node (atom) embeddings by zero or by their mean."""
    def hook(mod, inputs, output):
        return output * 0 if mode == "zero" else \
            output.mean(dim=0, keepdim=True).expand_as(output)

    h = model.encoder.register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()


def shuffle_atoms(seed):
    """Permute atom types over all test nodes: one fixed permutation, applied
    batch by batch in the loader's (unshuffled) order."""
    import torch
    state = {"pool": None, "pos": 0}

    def setup(all_x):
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(all_x.shape[0], generator=g)
        state["pool"] = all_x[perm]
        state["pos"] = 0

    def apply(pyg):
        n = pyg.x.shape[0]
        take = state["pool"][state["pos"]:state["pos"] + n]
        state["pos"] += n
        pyg.x = take.to(pyg.x.device).view(pyg.x.shape).to(pyg.x.dtype)

    return setup, apply


# ------------------------------------------------------------------ evaluation
def evaluate(model, loader, task, device, tr, before=None, limit=0):
    """Metric over a whole split, in eval mode."""
    import torch
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if limit and i >= limit:
                break
            pyg, dm, nm, pdata = tr._move_batch_to_device(batch, device, model.max_hops)
            if pdata is not None:
                pyg.path_data = pdata
            if before is not None:
                before(pyg)
            STATE["nm"] = nm
            logits = model(pyg, dm, nm)[0]
            STATE["nm"] = None
            preds.append(logits.detach().float().cpu())
            labels.append(pyg.y.detach().float().cpu().reshape(logits.shape[0], -1))
    # task.predict puts the logits in the form the metric wants (a sigmoid for
    # multi-label, the value itself for regression).
    return float(task.compute_metric(task.predict(torch.cat(preds)),
                                     torch.cat(labels).numpy()))


def trivial_score(task, train_loader, test_loader):
    """The score of the best constant answer, and how to say what it is.

    Regression: the training mean of each target. Multi-label: each label's
    frequency in the training split. Both are one constant row repeated for
    every test graph, scored with the dataset's own metric.
    """
    import numpy as np
    y_train = split_targets(train_loader).numpy()
    y_test = split_targets(test_loader).numpy()
    const = np.nanmean(y_train, axis=0, keepdims=True)
    preds = np.repeat(const.astype(np.float64), len(y_test), axis=0)
    how = ("each label's frequency in the training split"
           if task.task_type == "multi_label" else "the training mean")
    return float(task.compute_metric(preds, y_test)), how


def split_targets(loader):
    """All targets of a split, in order."""
    import torch
    ds = getattr(loader.dataset, "pyg_dataset", loader.dataset)
    return torch.cat([torch.as_tensor(ds[i].y).reshape(1, -1).float()
                      for i in range(len(ds))])


def split_atom_types(loader):
    import torch
    ds = getattr(loader.dataset, "pyg_dataset", loader.dataset)
    return torch.cat([torch.as_tensor(ds[i].x).reshape(-1, 1) if ds[i].x.dim() == 1
                      else torch.as_tensor(ds[i].x) for i in range(len(ds))])


# ----------------------------------------------------------------- diagnostics
def diagnostics(model, loader, device, tr, max_batches=10):
    """Per layer: the learned path gate. Per head: |k|, |P|, |gP|/|k|, the share
    of the attention output's norm, and the share carried by the path term."""
    import torch
    mods = [layer.attn for layer in model.layers]
    for m in mods:
        m.collect_stats, m.stats = True, {}
    model.eval()
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= max_batches:
                break
            pyg, dm, nm, pdata = tr._move_batch_to_device(batch, device, model.max_hops)
            if pdata is not None:
                pyg.path_data = pdata
            STATE["nm"] = nm
            model(pyg, dm, nm)
            STATE["nm"] = None
    rows = []
    for li, m in enumerate(mods):
        st = m.stats
        n = max(st.get("n_nodes", 1.0), 1.0)
        k_norm = st["k_norm"] / n
        out_norm = st["out_norm"] / n
        share = out_norm / out_norm.sum().clamp_min(1e-12)
        g = float(m.path_gate_scale.item()) if hasattr(m, "path_gate_scale") else None
        gv = float(m.path_v_scale.item()) if hasattr(m, "path_v_scale") else g
        hop_sets = model.per_layer_hop_sets[li]
        for h in range(len(k_norm)):
            p_norm = pv = None
            if "p_norm" in st:
                p_norm = float(st["p_norm"][h] / st["p_cnt"][h].clamp_min(1.0))
                pv = float(st["pv_norm"][h] / n / out_norm[h].clamp_min(1e-12))
            hs = hop_sets[h]
            rows.append(dict(layer=li, head=h,
                             hops="GLOBAL" if hs is None else str(hs),
                             gate=g, v_gate=gv, k_norm=float(k_norm[h]),
                             p_norm=p_norm,
                             gp_over_k=(None if p_norm is None else
                                        abs(g) * p_norm / max(float(k_norm[h]), 1e-12)),
                             out_share=float(share[h]), pv_over_out=pv))
    for m in mods:
        m.collect_stats, m.stats = False, {}
    return rows


# ----------------------------------------------------------------------- report
def normalised(mae, base, trivial):
    """Share of the gap between the model and a trivial predictor that is lost."""
    gap = trivial - base
    return None if abs(gap) < 1e-12 else 100.0 * (mae - base) / gap


def write_outputs(out, meta, rows, diag, base, trivial, val):
    os.makedirs(out, exist_ok=True)
    fig_dir = os.path.join(out, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    m = meta.get("metric", "MAE").lower().replace(" ", "_")

    with open(os.path.join(out, "fingerprint.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["channel", "group", "mode", "test_" + m, "test_%s_std" % m,
                    "delta_" + m, "normalised_loss_pct", "runs", "note"])
        for r in rows:
            w.writerow([r["channel"], r.get("group", ""), r["mode"],
                        "%.4f" % r["mae"],
                        "" if r.get("std") is None else "%.4f" % r["std"],
                        "%.4f" % (r["mae"] - base),
                        "" if r["pct"] is None else "%.1f" % r["pct"],
                        r.get("runs", 1), r.get("note", "")])

    with open(os.path.join(out, "diagnostics.csv"), "w", newline="") as f:
        keys = ["layer", "head", "hops", "gate", "v_gate", "k_norm", "p_norm",
                "gp_over_k", "out_share", "pv_over_out"]
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in diag:
            w.writerow({k: ("" if r[k] is None else
                            (r[k] if isinstance(r[k], str) else round(r[k], 4)))
                        for k in keys})

    chart = plot(fig_dir, rows, meta)
    with open(os.path.join(out, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write(report_text(meta, rows, diag, base, trivial, val, chart))
    with open(os.path.join(out, "fingerprint.json"), "w") as f:
        json.dump(dict(meta=meta, base_test=base, base_val=val, trivial=trivial,
                       rows=rows, diagnostics=diag), f, indent=1)


def plot(fig_dir, rows, meta):
    main = [r for r in rows if r["mode"] == "zero" and r.get("group") == "main"]
    if not main:
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print("no chart: %s" % str(e).splitlines()[0], flush=True)
        return None
    main = sorted(main, key=lambda r: (r["pct"] is None, -(r["pct"] or 0)))
    names = [r["channel"] for r in main]
    vals = [r["pct"] or 0.0 for r in main]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(main) + 1.6), dpi=160)
    y = range(len(main))
    ax.barh(list(y), vals, color="#4c6ef5", height=0.6)
    ax.set_yticks(list(y))
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("score lost, % of the gap to a trivial predictor")
    ax.set_title("%s signal fingerprint (channel switched off at test time)"
                 % meta.get("dataset", ""), fontsize=9)
    ax.axvline(10, color="#868e96", lw=0.8, ls="--")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for i, v in zip(y, vals):
        ax.text(max(v, 0) + 0.6, i, "%.0f%%" % v, va="center", fontsize=7)
    fig.tight_layout()
    path = os.path.join(fig_dir, meta.get("figure_name") or "fingerprint.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def expectations(meta, rows):
    """What the dataset is known for, read against the rows that were measured."""
    dataset = meta.get("dataset", "")
    pct = {r["channel"]: r["pct"] for r in rows
           if r["mode"] == "zero" and r["pct"] is not None}

    def best(prefix):
        v = [p for c, p in pct.items() if c.startswith(prefix)]
        return max(v) if v else None

    if dataset.startswith("Peptides-func"):
        near = max(x for x in (best("heads: hops 1-2"), best("heads: hops 3-5"), 0)
                   if x is not None)
        far = max(x for x in (best("heads: hops 11-"), best("heads: hops 21-"), 0)
                  if x is not None)
        glob = best("heads: global")
        verdict = ("agrees with" if far >= 10 or (glob or 0) >= 10
                   else "does not agree with")
        return ("Peptides-func is one of the Long Range Graph Benchmark (LRGB) "
                "datasets: the ten peptide function labels are properties of the "
                "whole chain, and the benchmark exists to show that models have to "
                "carry information over long distances. If that holds here, the "
                "heads that read far-apart residues (hops 11-20, 21-29) and the "
                "global head should cost more than the near-hop heads. Measured: "
                "the near-hop heads (1-5) cost %.0f%% of the gap, the far-hop heads "
                "(11-29) %.0f%%, the global head %s. This %s the long-range "
                "reading. Peptides-func is also known to be close to reachable by "
                "node features alone, so read the atom-feature row next to the "
                "attention rows, not instead of them."
                % (near, far, "n/a" if glob is None else "%.0f%%" % glob, verdict))
    if dataset.startswith("ZINC"):
        return ("ZINC12k asks for constrained solubility, which is built from a "
                "molecule's atoms, its ring count and its synthetic accessibility. "
                "So atom identity and short-range bonding should matter most, rings "
                "(short cycles, i.e. the exact path structure) should matter, and "
                "very long paths should matter least. Read the table above against "
                "that: a large loss for atom types and for the near-hop heads agrees "
                "with it; a large loss for the path term says the model reads bonds "
                "and path shape rather than distance alone; a small loss for the "
                "longest-hop head says little of the signal sits at that range.")
    return ("No expectation was written down for this dataset before the run, so "
            "the table above is reported without a verdict.")


def report_text(meta, rows, diag, base, trivial, val, chart):
    metric = meta.get("metric", "MAE")
    higher = meta.get("higher_is_better", False)

    def table(group):
        out = ["| channel | test %s | loss (%% of gap) | mean instead of zero |"
               % metric, "|---|---|---|---|"]
        seen = [r for r in rows if r.get("group") == group and r["mode"] == "zero"]
        for r in seen:
            m = next((x for x in rows if x["channel"] == r["channel"]
                      and x["mode"] == "mean"), None)
            val_txt = "%.4f" % r["mae"] + ("" if r.get("std") is None
                                           else " ± %.4f" % r["std"])
            out.append("| %s | %s | %s | %s |" % (
                r["channel"], val_txt,
                "n/a" if r["pct"] is None else "%.1f" % r["pct"],
                "n/a" if m is None or m["pct"] is None else "%.1f" % m["pct"]))
        return "\n".join(out)

    relied = [r["channel"] for r in rows
              if r["mode"] == "zero" and r.get("group") == "main"
              and (r["pct"] or 0) >= 10
              and all((x["pct"] or 0) >= 10 for x in rows
                      if x["channel"] == r["channel"] and x["mode"] == "mean")]
    weak = [r["channel"] for r in rows
            if r["mode"] == "zero" and r.get("group") == "main"
            and (r["pct"] or 0) < 10]

    L = []
    L.append("# %s signal fingerprint: which channels does the model rely on?\n"
             % meta.get("dataset", ""))
    L.append("Each row switches one channel of the trained model off at test time. "
             "Nothing was retrained. The loss is the share of the gap between the "
             "unchanged model and a trivial predictor (%s) that the change costs: "
             "0 = no loss, 100 = as bad as trivial. %s %s is better.\n"
             % (meta.get("trivial_how", "the training mean"),
                "Higher" if higher else "Lower", metric))
    L.append("## The model\n")
    L.append("| item | value |\n|---|---|")
    for k in ("checkpoint", "code_dir", "commit", "params", "hop_sets", "epoch",
              "checkpoint_best_epoch", "checkpoint_best_val", "checkpoint_best_test",
              "recorded_val", "recorded_test", "device", "torch"):
        if meta.get(k) is not None:
            L.append("| %s | %s |" % (k.replace("_", " "), meta[k]))
    L.append("| metric | %s (%s is better) |"
             % (metric, "higher" if higher else "lower"))
    L.append("| unchanged, re-evaluated | val %.4f, test %.4f |" % (val, base))
    L.append("| trivial (%s) | test %.4f |"
             % (meta.get("trivial_how", "training mean"), trivial))
    L.append("| random_global_prob | %s, train-time only (the model applies it "
             "under `self.training`; evaluation ran in eval mode) |"
             % meta.get("random_global_prob"))
    L.append("")
    L.append("## Fingerprint\n")
    L.append(table("main"))
    L.append("")
    L.append("- Channels are set to zero; the mean column replaces the channel by "
             "its mean over the test set instead, as a check. Atom types are "
             "shuffled over all test nodes (mean ± standard deviation of 3 shuffles).")
    L.append("- Drops do not add up: channels overlap, and later layers can make up "
             "for a loss.")
    if any(r["channel"] == "adjacency-power blend" for r in rows):
        L.append("- The adjacency-power blend row removes the score term only. The "
                 "hop masks themselves are still built from powers of the adjacency "
                 "matrix (`--mask_type adj_power`), which cannot be switched off "
                 "without changing which nodes each head sees. A constant bias "
                 "cancels inside the softmax, so its mean column equals its zero "
                 "column.")
    if any(r["channel"] == "path term, bond content" for r in rows) \
            and meta.get("edge_flags_off"):
        L.append("- Bonds enter this model **only** through the path embeddings "
                 "(`--use_edge_features` and `--use_edge_bias` are both off), so the "
                 "bond-content row is the whole bond signal.")
    if meta.get("block_diag_out"):
        L.append("- The output projection is block-diagonal (`--block_diag_out`), so "
                 "each head writes its own block of the output. Switching a head off "
                 "zeroes that block, its bias included.")
    L.append("")
    L.append("## Heads\n")
    note = meta.get("head_note", "")
    L.append("%s; every restricted head also attends to the node itself.\n"
             % (note[:1].upper() + note[1:]))
    L.append(table("heads"))
    L.append("")
    if any(r.get("group") == "groups" for r in rows):
        L.append("### Heads by group\n")
        L.append("Whole groups of heads switched off together.\n")
        L.append(table("groups"))
        L.append("")
    per_layer = {}
    for r in rows:
        if r.get("group") == "layer_heads" and r["mode"] == "zero":
            per_layer.setdefault(r["layer"], {})[r["head"]] = r["pct"]
    if per_layer:
        heads = sorted(next(iter(per_layer.values())))
        L.append("### One layer at a time\n")
        L.append("| layer | " + " | ".join("head %d" % h for h in heads) + " |")
        L.append("|---" * (len(heads) + 1) + "|")
        for li in sorted(per_layer):
            cells = ["%.1f" % per_layer[li][h] if per_layer[li].get(h) is not None
                     else "n/a" for h in heads]
            L.append("| %d | %s |" % (li, " | ".join(cells)))
        L.append("\nValues are the loss in % of the gap, with that head switched off "
                 "in that layer only.\n")
    L.append("## Sanity checks\n")
    L.append(table("sanity"))
    L.append("")
    L.append("## Profile\n")
    L.append("A model *relies* on a channel when both versions of off cost at least "
             "10% of the gap. The rule was fixed before the runs.\n")
    L.append("- **Relies on:** %s." % (", ".join(relied) if relied else "nothing"))
    L.append("- **Hardly uses:** %s." % (", ".join(weak) if weak else "nothing"))
    L.append("")
    L.append("### Against what the dataset is known for\n")
    L.append(expectations(meta, rows))
    L.append("")
    L.append("## Learned path gates and attention shares\n")
    L.append("| layer | gate g | head | hops | \\|k\\| | \\|P\\| | \\|gP\\|/\\|k\\| | "
             "out share | Pv/out |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for r in diag:
        def f(x):
            return "" if x is None else "%.3f" % x
        L.append("| %d | %s | %d | %s | %s | %s | %s | %s | %s |" % (
            r["layer"], f(r["gate"]), r["head"], r["hops"], f(r["k_norm"]),
            f(r["p_norm"]), f(r["gp_over_k"]), f(r["out_share"]), f(r["pv_over_out"])))
    L.append("\nSame quantities as the training log's diagnostics, over %d test "
             "batches. g is the per-layer gate on the path term; out share is the "
             "head's share of the attention output's norm; Pv/out is the share of "
             "that output carried by the path term.\n" % meta.get("diag_batches", 10))
    if meta.get("limit_batches"):
        L.append("> **Not a full run.** The switched-off rows used only %d test "
                 "batch(es), so they are not comparable with the unchanged model "
                 "or with each other. Run without --limit_batches for the result.\n"
                 % meta["limit_batches"])
    if chart:
        L.append("![fingerprint](figures/%s)\n" % os.path.basename(chart))
    L.append("Generated by `scripts/fingerprint_v2/fingerprint_v2.py` "
             "(VERSION %d), evaluation only.\n" % VERSION)
    return "\n".join(L)


# ----------------------------------------------------------------------- driver
def run(a):
    import torch
    t0 = time.time()
    ckpt = torch_load(a.ckpt)
    saved = dict(ckpt.get("args") or {})
    dataset = saved.get("dataset", a.dataset)
    raw_roots = a.raw_roots or find_raw_roots(a.data_root, dataset)
    print("dataset %s | cache folder %s | raw folders %s"
          % (dataset, a.data_root, raw_roots or "none"), flush=True)
    if not raw_roots:
        parent = os.path.dirname(a.data_root)
        near = [n for n in sorted(os.listdir(parent))[:40]
                if os.path.isdir(os.path.join(parent, n))] \
            if os.path.isdir(parent) else []
        print("  no raw dataset folder was found next to --data_root. If the "
              "dataset cannot be loaded, name it with --raw_roots. Folders "
              "there: %s" % ", ".join(near), flush=True)
    work = prepare_workdir(a.out, a.data_root, raw_roots, dataset)
    os.chdir(work)
    ns = load_snapshot(a.code_dir)
    # Files written by another environment (another PyTorch Geometric, numpy or
    # python) cannot always be read back. Each step rebuilds more of them under
    # --out; the model's own folders are never written to.
    steps = [("the processed dataset",
              lambda: [relink_raw_only(a.out, r) for r in raw_roots]),
             ("the distance and path cache",
              lambda: clear_dist_cache(a.out, dataset))]
    built, first_error = None, None
    for i in range(len(steps) + 1):
        try:
            built = build(ns, ckpt, a.device, a.num_workers, a.batch_size)
            break
        except Exception as e:
            if first_error is None:
                first_error = e
            if i == len(steps) or a.no_reprocess:
                raise first_error
            name, action = steps[i]
            print("\nloading the data failed: %s\n  %s"
                  % (type(e).__name__, str(e).splitlines()[0]), flush=True)
            print("  trying again, rebuilding %s under %s" % (name, a.out), flush=True)
            action()
    (args, unknown, train_loader, val_loader, test_loader, info, task,
     model) = built
    tr = ns["train_hop_v2"]
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("snapshot %s | params %d | hop sets %s | keys not in this argparse: %s"
          % (a.code_dir, n_params, model.head_hop_sets, unknown or "none"), flush=True)
    if model.training:
        raise RuntimeError("model is not in eval mode")

    print("the checkpoint says: epoch %s, best epoch %s, best val %s, best test %s"
          % tuple(ckpt.get(k) for k in ("epoch", "best_epoch", "best_val", "best_test")),
          flush=True)
    # Always the whole split: --limit_batches is for testing the plumbing, and a
    # part of a split cannot be compared with the recorded score.
    val = evaluate(model, val_loader, task, a.device, tr)
    base = evaluate(model, test_loader, task, a.device, tr)
    # The checkpoint's own numbers are the ones to reproduce: a line copied from
    # the training log can come from an earlier epoch than the file.
    rec_val = a.recorded_val if a.recorded_val is not None else ckpt.get("best_val")
    rec_test = a.recorded_test if a.recorded_test is not None else ckpt.get("best_test")
    ok = (rec_val is None or abs(val - rec_val) <= GATE_TOL) and \
         (rec_test is None or abs(base - rec_test) <= GATE_TOL)
    print("GATE %s | val %.6f (recorded %s) | test %.6f (recorded %s)"
          % ("pass" if ok else "FAIL", val, rec_val, base, rec_test), flush=True)
    if a.gate_only:
        print("GATE_JSON " + json.dumps(dict(code_dir=a.code_dir, val=val, test=base,
                                             ok=bool(ok), params=n_params)), flush=True)
        return 0 if ok else 3
    if not ok and not a.force:
        return 3

    trivial, trivial_how = trivial_score(task, train_loader, test_loader)
    metric = METRIC_NAMES.get(task.metric_name, task.metric_name)
    higher = bool(getattr(task, "higher_is_better", False))
    print("trivial (%s) test %s %.4f" % (trivial_how, metric, trivial), flush=True)

    rows = []

    def add(channel, group, mode, score, std=None, runs=1, note="", **extra):
        r = dict(channel=channel, group=group, mode=mode, mae=score, std=std,
                 runs=runs, note=note, pct=normalised(score, base, trivial))
        r.update(extra)
        rows.append(r)
        print("  %-34s %-5s %s %.4f  loss %s%%"
              % (channel, mode, metric, score,
                 "n/a" if r["pct"] is None else "%.1f" % r["pct"]), flush=True)
        return r

    def ev(before=None):
        return evaluate(model, test_loader, task, a.device, tr, before,
                        limit=a.limit_batches)

    print("sanity", flush=True)
    add("nothing off", "sanity", "zero", base, note="must equal the unchanged score")

    H = model.num_heads
    hop_sets = list(model.head_hop_sets)
    head_note = heads_note(hop_sets)
    block_diag = bool(getattr(args, "block_diag_out", False))
    names = {h: "heads: %s head" % head_label(hop_sets[h]) for h in range(H)}
    print("heads, one at a time (%d heads)" % H, flush=True)
    for h in range(H):
        for mode in ("zero", "mean"):
            with heads_off(model, h, mode):
                add(names[h], "heads", mode, ev(), head=h)

    groups = head_groups(hop_sets)
    if groups:
        print("heads, by group", flush=True)
    for name, hs in groups:
        for mode in ("zero", "mean"):
            with heads_off(model, hs, mode):
                add("%s (%d heads)" % (name, len(hs)), "groups", mode, ev(),
                    note="heads " + ",".join(str(x) for x in hs))

    if len(model.layers) > 1:
        print("heads, one layer at a time", flush=True)
        for li in range(len(model.layers)):
            for h in range(H):
                with heads_off(model, h, "zero", layers=[li]):
                    add("layer %d, head %d" % (li, h), "layer_heads", "zero", ev(),
                        layer=li, head=h)

    test_ds = getattr(test_loader.dataset, "pyg_dataset", test_loader.dataset)
    has_bonds = getattr(model.path_embedder, "edge_enc", None) is not None and \
        getattr(test_ds[0], "edge_attr", None) is not None
    use_blend = bool(getattr(args, "blend_adj_power", False)) and \
        getattr(model, "mask_type", None) == "adj_power"
    print("path embeddings%s%s, node features"
          % (", adjacency blend" if use_blend else "",
             ", bonds" if has_bonds else ""), flush=True)
    parts = [("whole", "path term, whole"),
             ("content", "path term, content only (distance kept)")]
    if has_bonds:
        parts.append(("bond", "path term, bond content"))
    for what, label in parts:
        for mode in ("zero", "mean"):
            with path_off(model, what, mode):
                add(label, "main", mode, ev())
    if use_blend:
        for mode in ("zero", "mean"):
            with adj_blend_off(model, mode):
                add("adjacency-power blend", "main", mode, ev())
    for mode in ("zero", "mean"):
        with node_features_off(model, mode):
            add("node (atom) features", "main", mode, ev())
    atoms = split_atom_types(test_loader)
    scores = []
    for seed in (0, 1, 2):
        setup, apply = shuffle_atoms(seed)
        setup(atoms)
        scores.append(ev(apply))
    mean = sum(scores) / len(scores)
    sd = math.sqrt(sum((m - mean) ** 2 for m in scores) / max(len(scores) - 1, 1))
    add("node (atom) features, shuffled", "main", "zero", mean, std=sd, runs=3,
        note="atom types permuted over all test nodes")

    # The head rows repeated as main rows, for the chart: the groups when there
    # are many heads, the heads themselves when there are few.
    for src_group in (["groups"] if groups else ["heads"]):
        for r in [x for x in rows if x["group"] == src_group and x["mode"] == "zero"]:
            for mode in ("zero", "mean"):
                s = next(x for x in rows if x["group"] == src_group
                         and x["mode"] == mode and x["channel"] == r["channel"])
                add(s["channel"], "main", mode, s["mae"], note="see Heads")
    if groups:                                   # the global head is its own row
        for h in [x for x, s in enumerate(hop_sets) if s is None]:
            for mode in ("zero", "mean"):
                s = next(x for x in rows if x["group"] == "heads"
                         and x["mode"] == mode and x.get("head") == h)
                add(s["channel"], "main", mode, s["mae"], note="see Heads")

    print("sanity: everything off", flush=True)
    for mode in ("zero", "mean"):
        with contextlib.ExitStack() as st:
            st.enter_context(heads_off(model, list(range(H)), mode))
            st.enter_context(path_off(model, "whole", mode))
            if use_blend:
                st.enter_context(adj_blend_off(model, mode))
            st.enter_context(node_features_off(model, mode))
            add("everything off", "sanity", mode, ev())

    diag = diagnostics(model, test_loader, a.device, tr, a.diag_batches)
    meta = dict(checkpoint=os.path.abspath(a.ckpt), code_dir=a.code_dir,
                checkpoint_best_val=ckpt.get("best_val"),
                checkpoint_best_test=ckpt.get("best_test"),
                checkpoint_best_epoch=ckpt.get("best_epoch"),
                commit=a.commit, params=n_params, hop_sets=str(model.head_hop_sets),
                epoch=ckpt.get("epoch"), recorded_val=rec_val, recorded_test=rec_test,
                device=a.device, torch=torch.__version__, dataset=dataset,
                metric=metric, higher_is_better=bool(higher), trivial_how=trivial_how,
                figure_name=a.figure_name, block_diag_out=block_diag,
                edge_flags_off=not (getattr(args, "use_edge_features", False)
                                    or getattr(args, "use_edge_bias", False)),
                head_note=head_note, head_groups=[(n, hs) for n, hs in groups],
                diag_batches=a.diag_batches, version=VERSION,
                limit_batches=a.limit_batches or None,
                random_global_prob=getattr(model, "random_global_prob", None),
                keys_not_in_argparse=unknown, minutes=round((time.time() - t0) / 60, 1))
    write_outputs(a.out, meta, rows, diag, base, trivial, val)
    print("done in %.1f min -> %s" % ((time.time() - t0) / 60, a.out), flush=True)
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--code_dirs", action="append", default=[],
                   help="a code snapshot, or a comma list of them; repeatable. "
                        "They are tried in the order given.")
    p.add_argument("--code_dir", help="one snapshot (used internally per child)")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data_root", required=True,
                   help="the dataset's folder, the one with dist_cache in it, "
                        "e.g. .../data/ZINC12k or .../data/Peptides-func")
    p.add_argument("--raw_roots", action="append", default=[],
                   help="a raw PyG dataset folder to link as well, e.g. .../data/ZINC "
                        "or .../data/peptides-func; repeatable, comma lists allowed. "
                        "Default: the folders next to --data_root whose name matches "
                        "the dataset.")
    p.add_argument("--zinc_root", help="old name of --raw_roots; still accepted")
    p.add_argument("--figure_name", default="fingerprint.png",
                   help="the chart's file name under <out>/figures")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=0,
                   help="evaluate in batches of this size instead of the one "
                        "the model was trained with. Only changes how much "
                        "memory a forward pass needs, not the scores.")
    p.add_argument("--dataset", default="ZINC12k")
    p.add_argument("--recorded_val", type=float)
    p.add_argument("--recorded_test", type=float)
    p.add_argument("--diag_batches", type=int, default=10)
    p.add_argument("--commit", help="note for the report: the snapshot's commit")
    p.add_argument("--limit_batches", type=int, default=0,
                   help="testing only: use this many test batches for the "
                        "switched-off rows. The unchanged model and the trivial "
                        "predictor always use the whole split, so the rows are "
                        "then not comparable with them.")
    p.add_argument("--no_reprocess", action="store_true",
                   help="do not rebuild the processed dataset under --out if it "
                        "cannot be read")
    p.add_argument("--gate_only", action="store_true")
    p.add_argument("--force", action="store_true",
                   help="go on even if the recorded score is not reproduced")
    a = p.parse_args(argv)

    # Absolute before anything chdirs into the work folder.
    if a.code_dir:
        a.code_dir = os.path.abspath(os.path.expanduser(a.code_dir))
    a.out = os.path.abspath(os.path.expanduser(a.out))
    a.ckpt = os.path.abspath(os.path.expanduser(a.ckpt))
    a.data_root = os.path.abspath(os.path.expanduser(a.data_root))
    given = list(a.raw_roots) + ([a.zinc_root] if a.zinc_root else [])
    a.raw_roots = [os.path.abspath(os.path.expanduser(d.strip()))
                   for group in given for d in group.split(",") if d.strip()]
    os.makedirs(a.out, exist_ok=True)
    tmp = os.path.join(a.out, "tmp")
    os.makedirs(tmp, exist_ok=True)
    os.environ.setdefault("TMPDIR", tmp)
    os.environ["TMP"] = os.environ["TEMP"] = tmp

    if a.code_dir:
        try:
            return run(a)
        except Exception as e:                   # the parent prints the summary
            import traceback
            traceback.print_exc()
            if is_oom(e):
                print("\nOUT OF MEMORY on %s. This is not a failed gate: the "
                      "model never finished a forward pass. Use a GPU that is "
                      "free (nvidia-smi), or evaluate in smaller batches "
                      "(--batch_size 16, or BATCH=16 for the shell script)."
                      % a.device, flush=True)
                return 4
            return 1

    if not a.code_dirs:
        p.error("give --code_dirs or --code_dir")
    dirs = [os.path.abspath(os.path.expanduser(d.strip()))
            for group in a.code_dirs for d in group.split(",") if d.strip()]
    # The children get every argument except --code_dirs (in either spelling).
    raw = list(argv if argv is not None else sys.argv[1:])
    base_argv, skip = [], False
    for x in raw:
        if skip:
            skip = False
            continue
        if x == "--code_dirs":
            skip = True
            continue
        if x.startswith("--code_dirs="):
            continue
        base_argv.append(x)
    chosen, results = None, []
    for d in dirs:
        print("\n== gate: %s" % d, flush=True)
        cmd = [sys.executable, os.path.abspath(__file__), "--code_dir", d,
               "--gate_only"] + base_argv
        r = subprocess.run(cmd)
        results.append((d, r.returncode))
        if r.returncode == 0:
            chosen = d
            break
        if r.returncode == 4:                    # no memory: the next snapshot
            break                                # will not fare any better
    if chosen is None:
        codes = {0: "gate passed", 3: "gate failed", 4: "out of memory"}
        print("\nNo snapshot was used. What happened to each:", flush=True)
        for d, rc in results:
            print("  %-60s %s" % (d, codes.get(rc, "crashed (exit %d)" % rc)),
                  flush=True)
        if any(rc == 4 for _, rc in results):
            print("\nNothing is wrong with the model or the code: the GPU did "
                  "not have room. Pick a free GPU, or run with smaller "
                  "evaluation batches (BATCH=16).", flush=True)
            return 4
        if all(rc == 3 for _, rc in results):
            print("Copy these to look at: the checkpoint, and each snapshot's "
                  "train_hop_v2.py, model_hop_masked_light_v2.py, data.py, "
                  "metrics_hop_v2.py, models.py, optim_utils.py.", flush=True)
        return 3
    print("\n== using %s" % chosen, flush=True)
    return subprocess.run([sys.executable, os.path.abspath(__file__),
                           "--code_dir", chosen] + base_argv).returncode


if __name__ == "__main__":
    sys.exit(main())
