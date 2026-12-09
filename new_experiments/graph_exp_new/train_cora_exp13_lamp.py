"""Exp 13: LaMP -- Label-aware Multi-view Propagation network for Cora 60/20/20.

Why: Exp 1-12 only improved the *feature* side (BoW -> frozen BGE -> fine-tuned LM ->
OOF LM). In the 60/20/20 regime ~60% of every test node's neighbours carry a known
training label and Cora's edge homophily is ~0.81, yet no model so far consumed those
labels. LaMP adds the label signal explicitly and fuses all text views early:

  1) Early multi-view fusion: per-view input dropout + Linear projection of
     {bow, OOF-BGE TA (orig), OOF-BGE EXPL, OOF LM top-3+probs (lmpred), GPT top-3
     (gptpred)} combined with softmax view gates and per-node view-dropout.
  2) Masked label prediction (UniMP, Shi et al. 2021): each epoch a random
     `label_mask_rate` fraction of training nodes have their label hidden from the
     input and become the loss targets; the rest feed their one-hot label through a
     label embedding. At eval all training labels are fed (val/test never are).
  3) Optional label reuse (Wang et al. 2021, "Bag of Tricks"): the model's own
     soft predictions for unlabeled nodes are fed back for R refinement passes.
  4) Backbone: `unimp` (TransformerConv w/ gated residual), `gcnii` (GCN2Conv) or
     `appnp` (residual MLP + personalized PageRank).
  5) Multiple initialisations per split (`--num_inits`), averaged in prob space.
  6) Optional validation-tuned Correct & Smooth using training labels only.

No leakage: TA/EXPL/lmpred come from Exp 12's 5-fold OOF cache (training-node features
are out-of-fold, val/test are 5-fold averages of models that never saw them); GPT
predictions are zero-shot; label inputs only ever contain training labels.

Saves save_dir/best_preds.pt with the same schema as train_cora_tape.py, so it
plugs straight into eval_tape_ensemble.py / eval_exp13_ensemble.py.
"""

from __future__ import annotations

import argparse
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCN2Conv, TransformerConv
from torch_geometric.utils import to_undirected

from correct_smooth import tune_cs
from train_cora_tape import _load_tape_tensor, _norm_adj_sparse

VIEW_CHOICES = ["bow", "orig", "expl", "lmpred", "gptpred"]


def _split_60_20_20(n: int, seed: int):
    """Identical to train_cora_tape._apply_split_60_20_20 and prepare_cora_tape_oof."""
    rng = np.random.RandomState(seed)
    perm = torch.from_numpy(rng.permutation(n)).long()
    n_tr, n_va = int(0.6 * n), int(0.2 * n)
    masks = []
    for idx in (perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]):
        m = torch.zeros(n, dtype=torch.bool)
        m[idx] = True
        masks.append(m)
    return masks


class LaMPNet(nn.Module):
    def __init__(
        self,
        view_dims: dict,
        view_in_drop: dict,
        num_classes: int,
        hidden: int,
        backbone: str,
        num_layers: int,
        heads: int,
        dropout: float,
        attn_dropout: float,
        view_dropout: float,
        use_label: bool,
        gcnii_alpha: float,
        gcnii_theta: float,
        prop_steps: int,
        prop_alpha: float,
        out_prop_steps: int,
    ):
        super().__init__()
        self.view_names = list(view_dims)
        self.backbone = backbone
        self.view_dropout = view_dropout
        self.prop_steps = prop_steps
        self.prop_alpha = prop_alpha
        self.out_prop_steps = out_prop_steps

        self.in_drops = nn.ModuleDict({v: nn.Dropout(view_in_drop[v]) for v in self.view_names})
        self.projs = nn.ModuleDict({v: nn.Linear(d, hidden) for v, d in view_dims.items()})
        self.view_gate = nn.Parameter(torch.zeros(len(self.view_names)))
        self.label_emb = nn.Linear(num_classes, hidden, bias=False) if use_label else None
        self.in_norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)

        if backbone == "unimp":
            assert hidden % heads == 0, "hidden_dim must be divisible by heads"
            self.convs = nn.ModuleList([
                TransformerConv(hidden, hidden // heads, heads=heads, concat=True,
                                beta=True, dropout=attn_dropout, root_weight=True)
                for _ in range(num_layers)
            ])
            self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(num_layers)])
        elif backbone == "gcnii":
            self.convs = nn.ModuleList([
                GCN2Conv(hidden, alpha=gcnii_alpha, theta=gcnii_theta, layer=i + 1,
                         shared_weights=True, cached=True, normalize=True)
                for i in range(num_layers)
            ])
            self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(num_layers)])
        elif backbone == "appnp":
            self.lin2 = nn.Linear(hidden, hidden)
            self.norm2 = nn.LayerNorm(hidden)
        else:
            raise ValueError(f"Unknown backbone {backbone}")
        self.head = nn.Linear(hidden, num_classes)

    def input_params(self):
        return list(self.projs.parameters())

    def _ppr(self, z0, adj, steps, alpha):
        z = z0
        for _ in range(steps):
            z = (1.0 - alpha) * torch.sparse.mm(adj, z) + alpha * z0
        return z

    def forward(self, xs: dict, edge_index, adj, label_in=None):
        gates = torch.softmax(self.view_gate, dim=0) * len(self.view_names)
        h = 0.0
        for i, v in enumerate(self.view_names):
            hv = self.projs[v](self.in_drops[v](xs[v]))
            if self.training and self.view_dropout > 0:
                keep = (torch.rand(hv.size(0), 1, device=hv.device) > self.view_dropout).float()
                hv = hv * keep / (1.0 - self.view_dropout)
            h = h + gates[i] * hv
        if self.label_emb is not None and label_in is not None:
            h = h + self.label_emb(label_in)
        h = F.gelu(self.in_norm(h))

        if self.backbone == "unimp":
            for conv, norm in zip(self.convs, self.norms):
                h = norm(h + self.drop(F.gelu(conv(self.drop(h), edge_index))))
            z = self.head(self.drop(h))
        elif self.backbone == "gcnii":
            h0 = h
            for conv, norm in zip(self.convs, self.norms):
                h = norm(F.gelu(conv(self.drop(h), h0, edge_index)))
            z = self.head(self.drop(h))
        else:  # appnp
            h = F.gelu(self.norm2(h + self.lin2(self.drop(h))))
            z = self._ppr(self.head(self.drop(h)), adj, self.prop_steps, self.prop_alpha)

        if self.out_prop_steps > 0 and self.backbone != "appnp":
            z = self._ppr(z, adj, self.out_prop_steps, self.prop_alpha)
        return z


def _forward_with_reuse(model, xs, edge_index, adj, label_in, known_mask, reuse_iters):
    """Label reuse: refine by feeding soft predictions of unknown nodes back as label input."""
    if model.label_emb is None:
        return model(xs, edge_index, adj, None)
    if reuse_iters > 0:
        with torch.no_grad():
            logits = model(xs, edge_index, adj, label_in)
            for _ in range(reuse_iters - 1):
                li = label_in.clone()
                li[~known_mask] = F.softmax(logits[~known_mask], dim=-1)
                logits = model(xs, edge_index, adj, li)
        label_in = label_in.clone()
        label_in[~known_mask] = F.softmax(logits[~known_mask], dim=-1).detach()
    return model(xs, edge_index, adj, label_in)


def _train_one(args, init_seed, xs, view_dims, view_in_drop, edge_index, adj, y, m_tr, m_va, m_te,
               num_classes, device):
    torch.manual_seed(init_seed)
    np.random.seed(init_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(init_seed)

    use_label = not args.no_label
    model = LaMPNet(
        view_dims=view_dims, view_in_drop=view_in_drop, num_classes=num_classes,
        hidden=args.hidden_dim, backbone=args.backbone, num_layers=args.num_layers,
        heads=args.heads, dropout=args.dropout, attn_dropout=args.attn_dropout,
        view_dropout=args.view_dropout, use_label=use_label,
        gcnii_alpha=args.gcnii_alpha, gcnii_theta=args.gcnii_theta,
        prop_steps=args.prop_steps, prop_alpha=args.prop_alpha,
        out_prop_steps=args.out_prop_steps,
    ).to(device)

    in_params = model.input_params()
    in_ids = {id(p) for p in in_params}
    rest = [p for p in model.parameters() if id(p) not in in_ids]
    opt = torch.optim.AdamW(
        [{"params": in_params, "weight_decay": args.in_weight_decay},
         {"params": rest, "weight_decay": args.weight_decay}],
        lr=args.lr,
    )
    warm = max(1, args.warmup_epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda ep: min(1.0, (ep + 1) / warm) * (
            args.lr_min / args.lr + (1 - args.lr_min / args.lr)
            * 0.5 * (1 + np.cos(np.pi * min(1.0, ep / max(1, args.max_epochs))))
        ),
    )

    n = y.numel()
    y_onehot = F.one_hot(y, num_classes).float()
    tr_idx = m_tr.nonzero(as_tuple=False).view(-1)
    eval_label_in = torch.zeros(n, num_classes, device=device)
    eval_label_in[m_tr] = y_onehot[m_tr]

    best = {"score": -1e9, "val_acc": 0.0, "test_acc": 0.0, "epoch": 0, "logits": None, "val_loss": 1e9}
    no_imp = 0
    for ep in range(1, args.max_epochs + 1):
        model.train()
        opt.zero_grad()
        if use_label:
            perm = tr_idx[torch.randperm(tr_idx.numel(), device=device)]
            n_tgt = max(1, int(round(args.label_mask_rate * perm.numel())))
            tgt_idx, inp_idx = perm[:n_tgt], perm[n_tgt:]
            known = torch.zeros(n, dtype=torch.bool, device=device)
            known[inp_idx] = True
            label_in = torch.zeros(n, num_classes, device=device)
            label_in[inp_idx] = y_onehot[inp_idx]
            logits = _forward_with_reuse(model, xs, edge_index, adj, label_in, known, args.label_reuse_iters)
        else:
            tgt_idx = tr_idx
            logits = model(xs, edge_index, adj, None)
        loss = F.cross_entropy(logits[tgt_idx], y[tgt_idx], label_smoothing=args.label_smoothing)
        loss.backward()
        if args.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            ev = _forward_with_reuse(model, xs, edge_index, adj, eval_label_in, m_tr, args.label_reuse_iters)
            va_loss = float(F.cross_entropy(ev[m_va], y[m_va]).item())
            va_acc = float((ev[m_va].argmax(-1) == y[m_va]).float().mean().item())
            te_acc = float((ev[m_te].argmax(-1) == y[m_te]).float().mean().item())

        if args.select_by == "val_acc":
            improved = va_acc > best["score"] + 1e-9 or (
                abs(va_acc - best["score"]) < 1e-9 and va_loss < best["val_loss"])
            score = va_acc
        else:
            improved = -va_loss > best["score"]
            score = -va_loss
        if improved:
            best.update(score=score, val_acc=va_acc, test_acc=te_acc, epoch=ep,
                        logits=ev.detach().cpu(), val_loss=va_loss)
            no_imp = 0
        else:
            no_imp += 1
            if ep > args.min_epochs and no_imp >= args.patience:
                break
        if args.log_every > 0 and ep % args.log_every == 0:
            print(f"  [init {init_seed}] ep {ep:4d} loss {loss.item():.4f} | val {va_acc:.4f} "
                  f"(loss {va_loss:.4f}) | test {te_acc:.4f}", flush=True)

    gates = torch.softmax(model.view_gate.detach().cpu(), 0).tolist()
    print(f"  [init {init_seed}] best val {best['val_acc']:.4f} | test {best['test_acc']:.4f} "
          f"(epoch {best['epoch']}) | view gates "
          + ", ".join(f"{v}={g:.2f}" for v, g in zip(model.view_names, gates)), flush=True)
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split_seed", type=int, default=-1)
    p.add_argument("--views", nargs="+", default=["bow", "orig", "expl", "lmpred", "gptpred"], choices=VIEW_CHOICES)
    p.add_argument("--oof_dir", default="./data/Cora/tape_oof_cache",
                   help="Exp 12 cache: h_orig_s{s}.pt, h_expl_s{s}.pt, h_pred_s{s}.pt")
    p.add_argument("--gpt_pred_path", default="./data/Cora/tape_cache/h_llm_pred.pt",
                   help="Zero-shot GPT top-3 one-hots from prepare_cora_tape.py (dropped with a warning if missing)")
    p.add_argument("--in_dropout_bow", type=float, default=0.5)
    p.add_argument("--in_dropout_text", type=float, default=0.2)
    p.add_argument("--in_dropout_pred", type=float, default=0.1)
    p.add_argument("--view_dropout", type=float, default=0.1)
    # architecture
    p.add_argument("--backbone", default="unimp", choices=["unimp", "gcnii", "appnp"])
    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--attn_dropout", type=float, default=0.2)
    p.add_argument("--gcnii_alpha", type=float, default=0.1)
    p.add_argument("--gcnii_theta", type=float, default=0.5)
    p.add_argument("--prop_steps", type=int, default=10)
    p.add_argument("--prop_alpha", type=float, default=0.1)
    p.add_argument("--out_prop_steps", type=int, default=0,
                   help="Extra APPNP smoothing on output logits for unimp/gcnii (0 = off)")
    # label trick
    p.add_argument("--no_label", action="store_true", default=False, help="Disable masked label input (ablation)")
    p.add_argument("--label_mask_rate", type=float, default=0.5)
    p.add_argument("--label_reuse_iters", type=int, default=0)
    # optimisation
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--lr_min", type=float, default=1e-4)
    p.add_argument("--warmup_epochs", type=int, default=10)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--in_weight_decay", type=float, default=2e-3)
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--max_epochs", type=int, default=500)
    p.add_argument("--min_epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=100)
    p.add_argument("--select_by", default="val_acc", choices=["val_acc", "val_loss"])
    p.add_argument("--num_inits", type=int, default=3, help="Independent inits per split, prob-averaged")
    p.add_argument("--cs", action="store_true", default=False,
                   help="Also report val-tuned Correct&Smooth (train labels only) on the averaged output")
    p.add_argument("--log_every", type=int, default=0)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--save_dir", required=True)
    args = p.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    device = args.device
    data = Planetoid(root="./data", name="Cora")[0]
    y_cpu = data.y.view(-1).long()
    n = int(y_cpu.numel())
    num_classes = int(y_cpu.max().item()) + 1
    sp_seed = args.seed if args.split_seed < 0 else args.split_seed
    m_tr, m_va, m_te = _split_60_20_20(n, sp_seed)
    print(f"[split 60/20/20 | seed={sp_seed}] train={int(m_tr.sum())} val={int(m_va.sum())} test={int(m_te.sum())}",
          flush=True)

    # ---- load views ----
    xs, view_in_drop = {}, {}
    for v in args.views:
        if v == "bow":
            x = F.normalize(data.x.float(), p=1, dim=-1)
            drop = args.in_dropout_bow
        elif v in ("orig", "expl", "lmpred"):
            fname = {"orig": "h_orig_s{}.pt", "expl": "h_expl_s{}.pt", "lmpred": "h_pred_s{}.pt"}[v].format(sp_seed)
            x = _load_tape_tensor(os.path.join(args.oof_dir, fname), expected_nodes=n)
            drop = args.in_dropout_text if v in ("orig", "expl") else args.in_dropout_pred
        else:  # gptpred
            if not os.path.exists(args.gpt_pred_path):
                print(f"[warn] {args.gpt_pred_path} missing -> dropping gptpred view", flush=True)
                continue
            x = _load_tape_tensor(args.gpt_pred_path, expected_nodes=n)
            drop = args.in_dropout_pred
        xs[v] = x.float().to(device)
        view_in_drop[v] = drop
    if not xs:
        raise RuntimeError("No input views could be loaded.")
    view_dims = {v: int(x.size(-1)) for v, x in xs.items()}
    print("[views] " + ", ".join(f"{v}:{d}" for v, d in view_dims.items()), flush=True)

    edge_index = to_undirected(data.edge_index, num_nodes=n).to(device)
    adj = _norm_adj_sparse(data.edge_index, n).to(device)
    y = y_cpu.to(device)
    m_tr_d, m_va_d, m_te_d = m_tr.to(device), m_va.to(device), m_te.to(device)

    runs = []
    for k in range(args.num_inits):
        runs.append(_train_one(args, args.seed * 1000 + k, xs, view_dims, view_in_drop, edge_index, adj,
                               y, m_tr_d, m_va_d, m_te_d, num_classes, device))

    probs = torch.stack([F.softmax(r["logits"], -1) for r in runs]).mean(0)
    va_acc = float((probs[m_va].argmax(-1) == y_cpu[m_va]).float().mean())
    te_acc = float((probs[m_te].argmax(-1) == y_cpu[m_te]).float().mean())
    ep_mean = int(round(np.mean([r["epoch"] for r in runs])))
    print(f"[init-ensemble x{args.num_inits}] val {va_acc:.4f} | test {te_acc:.4f}", flush=True)

    if args.cs:
        cfg, cs_probs = tune_cs(probs, y_cpu, m_tr, m_va, data.edge_index)
        cva = float((cs_probs[m_va].argmax(-1) == y_cpu[m_va]).float().mean())
        cte = float((cs_probs[m_te].argmax(-1) == y_cpu[m_te]).float().mean())
        print(f"CS: val Acc {cva:.4f} | test Acc {cte:.4f} | cfg {cfg}", flush=True)

    # Line parsed by the run script summary (same format as train_cora_tape.py)
    print(f"BEST: val Acc {va_acc:.4f} | test Acc {te_acc:.4f} (epoch {ep_mean})", flush=True)

    val_y = torch.full((n,), -1, dtype=torch.long)
    val_y[m_va] = y_cpu[m_va]
    test_y = torch.full((n,), -1, dtype=torch.long)
    test_y[m_te] = y_cpu[m_te]
    logits = probs.clamp_min(1e-9).log()
    out = os.path.join(args.save_dir, "best_preds.pt")
    torch.save({
        "val_logits": logits, "val_probs": probs, "val_y": val_y,
        "test_logits": logits, "test_probs": probs, "test_y": test_y,
        "feature_view": "+".join(view_dims), "split_mode": "60_20_20",
        "seed": args.seed, "best_epoch": ep_mean, "args": vars(args),
    }, out)
    print(f"[save_preds] Saved predictions -> {out}", flush=True)


if __name__ == "__main__":
    main()
