"""Standalone local propagation (APPNP + Residual MLP) view trainer for Cora Exp 11.

Complements HopMaskedTransformerModel in late-fusion ensembles (eval_tape_ensemble.py)
by providing strong local personalized PageRank diffusion over bow, diffused_bow,
and per-split fine-tuned TAPE embeddings (tape_orig, tape_expl, tape_llm_pred).

Saves save_dir/best_preds.pt with the exact same schema as train_cora_tape.py.
"""

from __future__ import annotations

import argparse
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid

from train_cora_tape import (
    _diffuse_features,
    _load_tape_tensor,
    _norm_adj_sparse,
    _normalize_feature_tensor,
)


class APPNPNet(nn.Module):
    """Residual MLP + K-step APPNP personalized PageRank propagation."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_classes: int,
        in_dropout: float = 0.5,
        dropout: float = 0.5,
        prop_steps: int = 10,
        alpha: float = 0.1,
    ):
        super().__init__()
        self.in_drop = nn.Dropout(in_dropout)
        self.drop = nn.Dropout(dropout)
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, num_classes)
        self.prop_steps = prop_steps
        self.alpha = alpha

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h0 = self.lin1(self.in_drop(x))
        h = F.gelu(self.norm1(h0))
        h = h + self.lin2(self.drop(h))
        h = F.gelu(self.norm2(h))
        z0 = self.head(self.drop(h))
        z = z0
        for _ in range(self.prop_steps):
            z = (1.0 - self.alpha) * torch.sparse.mm(adj, z) + self.alpha * z0
        return z


def _build_split_masks(n: int, data, split_mode: str, split_seed: int):
    if split_mode == "planetoid":
        m_tr = data.train_mask.bool()
        m_va = data.val_mask.bool()
        m_te = data.test_mask.bool()
    elif split_mode == "60_20_20":
        rng = np.random.RandomState(split_seed)
        perm = torch.from_numpy(rng.permutation(n)).long()
        n_tr = int(0.6 * n)
        n_va = int(0.2 * n)
        m_tr = torch.zeros(n, dtype=torch.bool)
        m_va = torch.zeros(n, dtype=torch.bool)
        m_te = torch.zeros(n, dtype=torch.bool)
        m_tr[perm[:n_tr]] = True
        m_va[perm[n_tr:n_tr + n_va]] = True
        m_te[perm[n_tr + n_va:]] = True
    else:
        raise ValueError(f"Unsupported split_mode: {split_mode}")
    return m_tr, m_va, m_te


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split_mode", default="60_20_20", choices=["planetoid", "60_20_20"])
    p.add_argument("--split_seed", type=int, default=-1)
    p.add_argument("--split_file", default=None, help="Override split with a make_tape_splits.py file")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--feature_view",
        default="bow",
        choices=["bow", "diffused_bow", "tape_orig", "tape_expl", "tape_llm_pred"],
    )
    p.add_argument("--diffuse_steps", type=int, default=2)
    p.add_argument("--feature_norm", default="none", choices=["none", "l1", "l2", "standard"])
    p.add_argument("--normalize_features", action="store_true", default=False)
    p.add_argument("--tape_cache_dir", default="./data/Cora/tape_finetune_cache")
    p.add_argument("--tape_emb_path", default=None)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--in_dropout", type=float, default=0.5)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--prop_steps", type=int, default=10)
    p.add_argument("--appnp_alpha", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--in_weight_decay", type=float, default=5e-3)
    p.add_argument("--max_epochs", type=int, default=400)
    p.add_argument("--patience", type=int, default=80)
    p.add_argument("--select_by", default="val_acc", choices=["val_acc", "val_loss"])
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--save_dir", required=True)
    p.add_argument("--save_preds", action="store_true", default=True)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    os.makedirs(args.save_dir, exist_ok=True)
    data = Planetoid(root="./data", name="Cora")[0]
    y = data.y.view(-1).long()
    n = int(y.numel())
    num_classes = int(y.max().item()) + 1

    sp_seed = args.seed if args.split_seed < 0 else args.split_seed
    if args.split_file:
        from cora_splits import load_split_file
        m_tr, m_va, m_te = load_split_file(args.split_file, n)
    else:
        m_tr, m_va, m_te = _build_split_masks(n, data, args.split_mode, sp_seed)

    x = data.x.float()
    if args.normalize_features and args.feature_view in ("bow", "diffused_bow"):
        x = F.normalize(x, p=1, dim=-1)

    if args.feature_view == "diffused_bow":
        x = _diffuse_features(x, data.edge_index, steps=args.diffuse_steps)
    elif args.feature_view in ("tape_orig", "tape_expl", "tape_llm_pred"):
        fname = {
            "tape_orig": "h_orig.pt",
            "tape_expl": "h_expl.pt",
            "tape_llm_pred": "h_llm_pred.pt",
        }[args.feature_view]
        path = args.tape_emb_path or os.path.join(args.tape_cache_dir, fname)
        x = _load_tape_tensor(path, expected_nodes=n)

    if args.feature_norm != "none":
        x = _normalize_feature_tensor(x, args.feature_norm, m_tr)

    adj = _norm_adj_sparse(data.edge_index, n).to(args.device)
    x = x.to(args.device)
    y_dev = y.to(args.device)
    m_tr_dev, m_va_dev, m_te_dev = m_tr.to(args.device), m_va.to(args.device), m_te.to(args.device)

    model = APPNPNet(
        in_dim=int(x.size(-1)),
        hidden_dim=args.hidden_dim,
        num_classes=num_classes,
        in_dropout=args.in_dropout,
        dropout=args.dropout,
        prop_steps=args.prop_steps,
        alpha=args.appnp_alpha,
    ).to(args.device)

    in_params = list(model.lin1.parameters())
    in_ids = {id(p) for p in in_params}
    rest_params = [p for p in model.parameters() if id(p) not in in_ids]
    opt = torch.optim.AdamW(
        [
            {"params": in_params, "weight_decay": args.in_weight_decay},
            {"params": rest_params, "weight_decay": args.weight_decay},
        ],
        lr=args.lr,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.max_epochs, eta_min=1e-4)

    best_score = -1e9 if args.select_by == "val_acc" else 1e9
    best_val_loss_tie = 1e9
    best_val_acc = 0.0
    best_test_acc = 0.0
    best_epoch = 0
    best_logits = None
    no_imp = 0

    for ep in range(1, args.max_epochs + 1):
        model.train()
        opt.zero_grad()
        logits = model(x, adj)
        loss = F.cross_entropy(logits[m_tr_dev], y_dev[m_tr_dev])
        loss.backward()
        opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            ev_logits = model(x, adj)
            va_loss = float(F.cross_entropy(ev_logits[m_va_dev], y_dev[m_va_dev]).item())
            va_acc = float((ev_logits[m_va_dev].argmax(-1) == y_dev[m_va_dev]).float().mean().item())
            te_acc = float((ev_logits[m_te_dev].argmax(-1) == y_dev[m_te_dev]).float().mean().item())

        improved = False
        if args.select_by == "val_acc":
            if (va_acc > best_score) or (abs(va_acc - best_score) < 1e-9 and va_loss < best_val_loss_tie):
                best_score = va_acc
                best_val_loss_tie = va_loss
                improved = True
        else:
            if va_loss < best_score:
                best_score = va_loss
                improved = True

        if improved:
            best_val_acc = va_acc
            best_test_acc = te_acc
            best_epoch = ep
            best_logits = ev_logits.detach().cpu()
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= args.patience:
                break

    print(
        f"BEST: val Acc {best_val_acc:.4f} | test Acc {best_test_acc:.4f} (epoch {best_epoch})",
        flush=True,
    )

    if args.save_preds and best_logits is not None:
        val_y = torch.full((n,), -1, dtype=torch.long)
        val_y[m_va] = y[m_va]
        test_y = torch.full((n,), -1, dtype=torch.long)
        test_y[m_te] = y[m_te]
        probs = F.softmax(best_logits, dim=-1)
        preds_path = os.path.join(args.save_dir, "best_preds.pt")
        torch.save(
            {
                "val_logits": best_logits,
                "val_probs": probs,
                "val_y": val_y,
                "test_logits": best_logits,
                "test_probs": probs,
                "test_y": test_y,
                "feature_view": args.feature_view,
                "split_mode": args.split_mode,
                "seed": args.seed,
                "best_epoch": best_epoch,
            },
            preds_path,
        )
        print(f"[save_preds] Saved predictions -> {preds_path}", flush=True)


if __name__ == "__main__":
    main()
