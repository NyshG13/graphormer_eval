"""2-layer Kipf & Welling GCN baseline on Cora (bow, ta_e5, ta_e_e5, or other cora_feat).

Supports Planetoid public split and saved/seeded 60/20/20 splits, saves best-val
logits/probs (best_preds.pt) and a result JSON matching train_cora_tape.py.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from cora_splits import load_split_file, split_60_20_20
from scripts.cora_llm.feat_loader import (
    CORA_FEAT_CHOICES,
    FEAT_FUSION_CHOICES,
    load_cora_feat,
    normalize_split_tag,
)


def build_norm_adj(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Symmetric normalized adjacency D^{-1/2} (A + I) D^{-1/2} as sparse COO tensor."""
    row, col = edge_index[0].long(), edge_index[1].long()
    self_idx = torch.arange(num_nodes, dtype=torch.long)
    r = torch.cat([row, col, self_idx], dim=0)
    c = torch.cat([col, row, self_idx], dim=0)
    lin = torch.unique(r * num_nodes + c)
    r = torch.div(lin, num_nodes, rounding_mode="floor")
    c = lin % num_nodes

    deg = torch.zeros(num_nodes, dtype=torch.float32)
    deg.scatter_add_(0, r, torch.ones_like(r, dtype=torch.float32))
    deg_inv_sqrt = deg.clamp(min=1.0).pow(-0.5)
    vals = deg_inv_sqrt[r] * deg_inv_sqrt[c]
    idx = torch.stack([r, c], dim=0)
    return torch.sparse_coo_tensor(idx, vals, (num_nodes, num_nodes)).coalesce()


class TwoLayerGCN(nn.Module):
    """Standard 2-layer Kipf & Welling GCN (supports optional split proj_concat first layer)."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_classes: int,
        dropout: float = 0.5,
        in_dropout: float | None = None,
        feat_fusion: str = "concat",
        part_dims: list[int] | None = None,
    ):
        super().__init__()
        self.dropout = float(dropout)
        self.in_dropout = self.dropout if in_dropout is None else float(in_dropout)
        self.use_proj_concat = (
            feat_fusion == "proj_concat" and part_dims is not None and len(part_dims) >= 2
        )
        if self.use_proj_concat:
            self.part_dims = [int(d) for d in part_dims]
            k = len(self.part_dims)
            out_dims = [hidden_dim // k + (1 if i < hidden_dim % k else 0) for i in range(k)]
            self.proj = nn.ModuleList([
                nn.Linear(in_d, out_d) for in_d, out_d in zip(self.part_dims, out_dims)
            ])
        else:
            self.part_dims = None
            self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h_in = F.dropout(x, p=self.in_dropout, training=self.training)
        if self.use_proj_concat:
            parts = torch.split(h_in, self.part_dims, dim=-1)
            h_lin = torch.cat([layer(p) for layer, p in zip(self.proj, parts)], dim=-1)
        else:
            h_lin = self.lin1(h_in)
        h = torch.sparse.mm(adj, h_lin)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return torch.sparse.mm(adj, self.lin2(h))


def train_eval_gcn(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    y: torch.Tensor,
    train_mask: torch.Tensor,
    val_mask: torch.Tensor,
    test_mask: torch.Tensor,
    hidden_dim: int = 64,
    dropout: float = 0.5,
    in_dropout: float | None = None,
    lr: float = 0.01,
    weight_decay: float = 5e-4,
    epochs: int = 400,
    patience: int = 100,
    seed: int = 0,
    device: str = "cpu",
    feat_fusion: str = "concat",
    part_dims: list[int] | None = None,
) -> dict:
    """Train 2-layer GCN, pick epoch strictly by val accuracy, return metrics + logits."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    num_nodes = int(x.size(0))
    num_classes = int(y.max().item()) + 1
    adj = build_norm_adj(edge_index.cpu(), num_nodes).to(device)
    x_dev = x.float().to(device)
    y_dev = y.view(-1).long().to(device)
    m_tr = train_mask.bool().to(device)
    m_va = val_mask.bool().to(device)
    m_te = test_mask.bool().to(device)

    model = TwoLayerGCN(
        x_dev.size(-1), hidden_dim, num_classes,
        dropout=dropout, in_dropout=in_dropout,
        feat_fusion=feat_fusion, part_dims=part_dims,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val = -1.0
    best_test = 0.0
    best_epoch = -1
    best_state = None
    no_imp = 0

    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        logits = model(x_dev, adj)
        loss = F.cross_entropy(logits[m_tr], y_dev[m_tr])
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            eval_logits = model(x_dev, adj)
            pred = eval_logits.argmax(dim=-1)
            va_acc = float((pred[m_va] == y_dev[m_va]).float().mean().item())
            te_acc = float((pred[m_te] == y_dev[m_te]).float().mean().item())

        if va_acc > best_val:
            best_val = va_acc
            best_test = te_acc
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        final_logits = model(x_dev, adj).detach().cpu()

    return {
        "best_val": float(best_val),
        "best_test": float(best_test),
        "best_epoch": int(best_epoch),
        "n_params": int(n_params),
        "logits": final_logits,
        "feature_dim": int(x.size(-1)),
    }


def _masked_y(y_full: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    out = y_full.clone()
    out[~mask] = -1
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_root", default="./data")
    p.add_argument("--cora_feat", default="bow", choices=list(CORA_FEAT_CHOICES))
    p.add_argument("--feat_fusion", default="concat", choices=list(FEAT_FUSION_CHOICES))
    p.add_argument("--cora_llm_dir", default="./features/cora_llm")
    p.add_argument("--split_mode", default="planetoid", choices=["planetoid", "60_20_20"])
    p.add_argument("--split_seed", type=int, default=-1)
    p.add_argument("--split_file", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hidden_dim", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--in_dropout", type=float, default=None)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--patience", type=int, default=100)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--save_dir", default="checkpoints_cora_llm/gcn")
    p.add_argument("--save_preds", action="store_true", default=False)
    p.add_argument("--save_result_json", default=None)
    args = p.parse_args()

    from torch_geometric.datasets import Planetoid

    data = Planetoid(root=args.data_root, name="Cora")[0]
    n = int(data.num_nodes)
    y_full = data.y.view(-1).long()

    if args.split_file:
        d = torch.load(args.split_file, map_location="cpu", weights_only=False)
        sp_seed = args.split_seed if args.split_seed >= 0 else int(d.get("seed", args.seed))
        m_tr, m_va, m_te = load_split_file(args.split_file, n)
        split_tag = "random_602020"
    elif args.split_mode == "60_20_20":
        sp_seed = args.seed if args.split_seed < 0 else args.split_seed
        m_tr, m_va, m_te = split_60_20_20(n, sp_seed)
        split_tag = "random_602020"
    else:
        sp_seed = args.seed
        m_tr, m_va, m_te = data.train_mask.bool(), data.val_mask.bool(), data.test_mask.bool()
        split_tag = "planetoid"

    part_dims = None
    if args.cora_feat == "bow":
        x = F.normalize(data.x.float(), p=1, dim=-1)
    else:
        x, part_dims = load_cora_feat(
            args.cora_feat,
            cora_llm_dir=args.cora_llm_dir,
            split_name=normalize_split_tag(split_tag),
            seed=sp_seed,
            expected_nodes=n,
            feat_fusion=args.feat_fusion,
            return_part_dims=True,
        )

    out = train_eval_gcn(
        x=x,
        edge_index=data.edge_index,
        y=y_full,
        train_mask=m_tr,
        val_mask=m_va,
        test_mask=m_te,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        in_dropout=args.in_dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        patience=args.patience,
        seed=args.seed,
        device=args.device,
        feat_fusion=args.feat_fusion,
        part_dims=part_dims,
    )

    print(
        f"[GCN cora_feat={args.cora_feat} split={split_tag} s={args.seed}] "
        f"dim={out['feature_dim']} BEST val acc {out['best_val']:.4f} | "
        f"test acc {out['best_test']:.4f} (epoch {out['best_epoch']})",
        flush=True,
    )

    preds_path = None
    if args.save_preds:
        os.makedirs(args.save_dir, exist_ok=True)
        probs = F.softmax(out["logits"], dim=-1)
        preds_path = os.path.join(args.save_dir, "best_preds.pt")
        torch.save(
            {
                "val_logits": out["logits"],
                "val_probs": probs,
                "val_y": _masked_y(y_full, m_va),
                "test_logits": out["logits"],
                "test_probs": probs,
                "test_y": _masked_y(y_full, m_te),
                "cora_feat": args.cora_feat,
                "feat_fusion": args.feat_fusion,
                "split_mode": args.split_mode,
                "split_file": args.split_file,
                "seed": args.seed,
                "best_epoch": out["best_epoch"],
            },
            preds_path,
        )

    if args.save_result_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_result_json)), exist_ok=True)
        res = {
            "model": "GCN",
            "cora_feat": args.cora_feat,
            "feat_fusion": args.feat_fusion,
            "split": split_tag,
            "split_seed": int(sp_seed),
            "seed": int(args.seed),
            "feature_dim": int(out["feature_dim"]),
            "best_val": float(out["best_val"]),
            "best_test": float(out["best_test"]),
            "best_epoch": int(out["best_epoch"]),
            "hidden_dim": int(args.hidden_dim),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "dropout": float(args.dropout),
            "in_dropout": float(args.in_dropout) if args.in_dropout is not None else float(args.dropout),
            "n_params": int(out["n_params"]),
            "preds_path": preds_path,
        }
        with open(args.save_result_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
