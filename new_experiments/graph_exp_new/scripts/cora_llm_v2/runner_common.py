"""Shared cached Cora runner for fast, exact in-process v2 tuning and 10-seed evaluation."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from cora_splits import load_split_file
from data import get_loaders
from metrics_hop_v2 import build_task
from model_cora_exp23 import HopMaskedTransformerModel
from scripts.cora_llm.feat_loader import load_cora_feat, resolve_feature_spec
from scripts.cora_llm.train_gcn import build_norm_adj, TwoLayerGCN
from train_cora_tape import _move_batch_to_device, build_optimizer_and_schedulers

V2_HOPMASKED_VARIANTS = [
    "bow",
    "ta_e5",
    "e_e5",
    "ta_e_e5__concat",
    "ta_e_e5__mean",
    "ta_e_e5__proj_concat",
    "kea_e5__mean",
    "kea_e5__proj_concat",
]

FUSED_CANDIDATES = [
    "ta_e_e5__concat",
    "ta_e_e5__mean",
    "ta_e_e5__proj_concat",
    "kea_e5__mean",
    "kea_e5__proj_concat",
]


def _masked_y(y_full: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    out = y_full.clone()
    out[~mask] = -1
    return out


class CoraSession:
    """Loads Planetoid Cora, shortest-path dist_masks, and splits once per process."""

    def __init__(
        self,
        data_root: str = "./data",
        cora_llm_dir: str = "./features/cora_llm",
        splits_dir: str = "./data/cora_llm/splits",
        hop_file: str = "cora_4hops_ego_biased_8heads.json",
        max_hops: int = 4,
        device: str | None = None,
    ):
        self.data_root = data_root
        self.cora_llm_dir = cora_llm_dir
        self.splits_dir = splits_dir
        self.hop_file = hop_file
        self.max_hops = max_hops
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        train_loader, _, _, train_ds, val_ds, test_ds, dataset_info = get_loaders(
            batch_size=1,
            num_workers=0,
            use_dist_masks=True,
            max_hops=max_hops,
            dist_mask_workers=4,
            use_lap_pe=False,
            lap_pe_dim=0,
            dataset_name="cora",
            return_info=True,
            subgraph_mode="partition",
            num_parts=1,
            seed=0,
            use_path_embeddings=False,
            dist_as_index=True,
            normalize_features=True,
            path_ties="single",
        )
        self.dataset_info = dict(dataset_info)
        self.base_bow_x = train_ds.graphs[0].x.clone()
        self.edge_index = train_ds.graphs[0].edge_index.clone()
        self.num_nodes = int(train_ds.graphs[0].num_nodes)

        from torch_geometric.datasets import Planetoid
        pyg_full = Planetoid(root=data_root, name="Cora")[0]
        self.y_full = pyg_full.y.view(-1).long()
        self.planetoid_masks = (
            pyg_full.train_mask.bool(),
            pyg_full.val_mask.bool(),
            pyg_full.test_mask.bool(),
        )

        # Precompute normalized adjacency once for GCN and GPU distance masks once for HopMasked
        self.gcn_adj = build_norm_adj(self.edge_index, self.num_nodes).to(self.device)
        batch0 = next(iter(train_loader))
        pyg_b, dist_m, node_m, _ = _move_batch_to_device(batch0, self.device, max_hops)
        self.base_batch = pyg_b
        self.dist_masks = dist_m
        self.node_masks = node_m

        # Preload splits & cached static tensors
        self._split_cache: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._feat_cache: dict[tuple[str, str], tuple[torch.Tensor, list[int] | None]] = {}

    def get_split_masks(self, split: str, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if split == "planetoid":
            return self.planetoid_masks
        key = (split, int(seed))
        if key not in self._split_cache:
            if split != "random_602020":
                raise ValueError(f"Unknown split {split!r}")
            sp_path = os.path.join(self.splits_dir, f"random_602020_s{seed}.pt")
            self._split_cache[key] = load_split_file(sp_path, self.num_nodes)
        return self._split_cache[key]

    def get_features(self, feat_spec: str) -> tuple[torch.Tensor, list[int] | None]:
        base, fusion = resolve_feature_spec(feat_spec)
        key = (base, fusion)
        if key in self._feat_cache:
            return self._feat_cache[key]
        if base == "bow":
            res = (self.base_bow_x, None)
        else:
            x, part_dims = load_cora_feat(
                base,
                cora_llm_dir=self.cora_llm_dir,
                expected_nodes=self.num_nodes,
                feat_fusion=fusion,
                return_part_dims=True,
            )
            res = (x, part_dims)
        self._feat_cache[key] = res
        return res

    def run_hopmasked(
        self,
        feat_spec: str,
        split: str,
        seed: int,
        hparams: dict,
        *,
        evaluate_test: bool = True,
        max_epochs: int = 500,
        patience: int = 100,
        grad_clip: float = 5.0,
        save_preds_path: str | None = None,
    ) -> dict:
        base, fusion = resolve_feature_spec(feat_spec)
        x_cpu, part_dims = self.get_features(feat_spec)
        m_tr, m_va, m_te = self.get_split_masks(split, seed)

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)

        y_tr_cpu = _masked_y(self.y_full, m_tr)
        y_va_cpu = _masked_y(self.y_full, m_va)
        y_te_cpu = _masked_y(self.y_full, m_te)
        y_tr_dev = y_tr_cpu.to(self.device)
        m_va_dev = m_va.to(self.device)
        m_te_dev = m_te.to(self.device)
        y_va_eval = self.y_full[m_va].to(self.device)
        y_te_eval = self.y_full[m_te].to(self.device) if evaluate_test else None

        self.base_batch.x = x_cpu.to(self.device)
        self.base_batch.y = y_tr_dev

        info = dict(self.dataset_info)
        info["node_feat_dim"] = int(x_cpu.size(-1))
        task = build_task("Cora", dataset_info=info, pos_weight=None, focal_gamma=0.0, label_smoothing=0.0)
        task.loss_fn = task.loss_fn.to(self.device)

        model = HopMaskedTransformerModel(
            hidden_dim=128,
            num_heads=8,
            ffn_ratio=2.0,
            num_layers=2,
            dropout=float(hparams["dropout"]),
            max_hops=self.max_hops,
            hop_mode="file",
            hop_file=self.hop_file,
            num_global_heads=0,
            output_dim=7,
            graph_pool="sum",
            task_level="node",
            dataset_name="Cora",
            node_feat_dim=info["node_feat_dim"],
            norm_type="layer",
            mask_type="shortest_path",
            embed_dropout=float(hparams["embed_dropout"]),
            no_random_global=True,
            init_residual_alpha=float(hparams.get("init_residual_alpha", 0.15)),
            drop_mask_prob=float(hparams.get("drop_mask_prob", 0.2)),
            in_dropout=float(hparams["in_dropout"]),
            sgc_alpha=float(hparams["sgc_alpha"]),
            missing_shell="self",
            linear_head=True,
            feat_fusion=fusion,
            feat_part_dims=part_dims,
        ).to(self.device)

        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        opt_args = SimpleNamespace(
            dataset="cora",
            lr=float(hparams["lr"]),
            lr_min=1e-4,
            weight_decay=float(hparams["weight_decay"]),
            in_weight_decay=float(hparams["in_weight_decay"]),
            warmup_ratio=0.01,
            lr_scheduler="cosine",
            cosine_epochs=None,
            max_epochs=max_epochs,
            reduce_lr_patience=30,
        )
        optimizer, scheduler, _ = build_optimizer_and_schedulers(model, opt_args, 1, True)

        cons_w = float(hparams["consistency_weight"])
        cons_t = float(hparams.get("consistency_temp", 0.5))

        best_val = -1.0
        best_test = None
        best_epoch = -1
        best_state = None
        no_imp = 0

        for epoch in range(max_epochs):
            model.train()
            optimizer.zero_grad()
            if cons_w > 0.0:
                logits1, _, aux1, _ = model(self.base_batch, self.dist_masks, self.node_masks)
                logits2, _, aux2, _ = model(self.base_batch, self.dist_masks, self.node_masks)
                logits1, logits2 = logits1.float(), logits2.float()
                aux_loss = 0.5 * (aux1.float() + aux2.float())
                task_loss = 0.5 * (task.loss(logits1, y_tr_dev) + task.loss(logits2, y_tr_dev))
                p_avg = 0.5 * (
                    F.softmax(logits1, dim=-1).detach()
                    + F.softmax(logits2, dim=-1).detach()
                )
                p_sharp = p_avg.pow(1.0 / max(cons_t, 1e-3))
                p_sharp = p_sharp / p_sharp.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                kl_loss = 0.5 * (
                    F.kl_div(F.log_softmax(logits1, dim=-1), p_sharp, reduction="batchmean")
                    + F.kl_div(F.log_softmax(logits2, dim=-1), p_sharp, reduction="batchmean")
                )
                loss = task_loss + aux_loss + cons_w * kl_loss
            else:
                logits, _, aux_loss, _ = model(self.base_batch, self.dist_masks, self.node_masks)
                loss = task.loss(logits.float(), y_tr_dev) + aux_loss.float()

            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            scheduler.step()

            model.eval()
            with torch.no_grad():
                eval_logits, _, _, _ = model(self.base_batch, self.dist_masks, self.node_masks)
                preds = eval_logits.argmax(dim=-1)
                va_acc = float((preds[m_va_dev] == y_va_eval).float().mean().item())
                te_acc = (
                    float((preds[m_te_dev] == y_te_eval).float().mean().item())
                    if evaluate_test else None
                )

            if va_acc > best_val:
                best_val = va_acc
                best_test = te_acc
                best_epoch = epoch
                no_imp = 0
                if save_preds_path is not None:
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                no_imp += 1
                if no_imp >= patience:
                    break

        if save_preds_path is not None and best_state is not None:
            model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
            model.eval()
            with torch.no_grad():
                best_logits, _, _, _ = model(self.base_batch, self.dist_masks, self.node_masks)
                best_logits = best_logits.float().cpu()
            best_probs = F.softmax(best_logits, dim=-1)
            os.makedirs(os.path.dirname(os.path.abspath(save_preds_path)), exist_ok=True)
            torch.save(
                {
                    "val_logits": best_logits,
                    "val_probs": best_probs,
                    "val_y": y_va_cpu,
                    "test_logits": best_logits,
                    "test_probs": best_probs,
                    "test_y": y_te_cpu,
                    "feat_spec": feat_spec,
                    "cora_feat": base,
                    "feat_fusion": fusion,
                    "split": split,
                    "seed": int(seed),
                    "best_epoch": int(best_epoch),
                },
                save_preds_path,
            )

        del model, optimizer, scheduler
        return {
            "model": "HopMasked",
            "feat_spec": feat_spec,
            "cora_feat": base,
            "feat_fusion": fusion,
            "split": split,
            "seed": int(seed),
            "feature_dim": int(x_cpu.size(-1)),
            "best_val": float(best_val),
            "best_test": float(best_test) if best_test is not None else None,
            "best_epoch": int(best_epoch),
            "n_params": int(n_params),
            "preds_path": save_preds_path,
            "hparams": dict(hparams),
        }

    def run_gcn(
        self,
        feat_spec: str,
        split: str,
        seed: int,
        hparams: dict,
        *,
        evaluate_test: bool = True,
        epochs: int = 400,
        patience: int = 100,
        save_preds_path: str | None = None,
    ) -> dict:
        base, fusion = resolve_feature_spec(feat_spec)
        x_cpu, part_dims = self.get_features(feat_spec)
        m_tr, m_va, m_te = self.get_split_masks(split, seed)

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)

        x_dev = x_cpu.float().to(self.device)
        y_dev = self.y_full.to(self.device)
        m_tr_dev = m_tr.to(self.device)
        m_va_dev = m_va.to(self.device)
        m_te_dev = m_te.to(self.device)

        model = TwoLayerGCN(
            x_dev.size(-1),
            int(hparams["hidden_dim"]),
            7,
            dropout=float(hparams["dropout"]),
            in_dropout=float(hparams["in_dropout"]),
            feat_fusion=fusion,
            part_dims=part_dims,
        ).to(self.device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        opt = torch.optim.Adam(
            model.parameters(),
            lr=float(hparams["lr"]),
            weight_decay=float(hparams["weight_decay"]),
        )

        best_val = -1.0
        best_test = None
        best_epoch = -1
        best_state = None
        no_imp = 0

        for ep in range(epochs):
            model.train()
            opt.zero_grad()
            logits = model(x_dev, self.gcn_adj)
            loss = F.cross_entropy(logits[m_tr_dev], y_dev[m_tr_dev])
            loss.backward()
            opt.step()

            model.eval()
            with torch.no_grad():
                eval_logits = model(x_dev, self.gcn_adj)
                preds = eval_logits.argmax(dim=-1)
                va_acc = float((preds[m_va_dev] == y_dev[m_va_dev]).float().mean().item())
                te_acc = (
                    float((preds[m_te_dev] == y_dev[m_te_dev]).float().mean().item())
                    if evaluate_test else None
                )

            if va_acc > best_val:
                best_val = va_acc
                best_test = te_acc
                best_epoch = ep
                no_imp = 0
                if save_preds_path is not None:
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                no_imp += 1
                if no_imp >= patience:
                    break

        if save_preds_path is not None and best_state is not None:
            model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
            model.eval()
            with torch.no_grad():
                best_logits = model(x_dev, self.gcn_adj).float().cpu()
            best_probs = F.softmax(best_logits, dim=-1)
            os.makedirs(os.path.dirname(os.path.abspath(save_preds_path)), exist_ok=True)
            torch.save(
                {
                    "val_logits": best_logits,
                    "val_probs": best_probs,
                    "val_y": _masked_y(self.y_full, m_va),
                    "test_logits": best_logits,
                    "test_probs": best_probs,
                    "test_y": _masked_y(self.y_full, m_te),
                    "feat_spec": feat_spec,
                    "cora_feat": base,
                    "feat_fusion": fusion,
                    "split": split,
                    "seed": int(seed),
                    "best_epoch": int(best_epoch),
                },
                save_preds_path,
            )

        del model, opt
        return {
            "model": "GCN",
            "feat_spec": feat_spec,
            "cora_feat": base,
            "feat_fusion": fusion,
            "split": split,
            "seed": int(seed),
            "feature_dim": int(x_cpu.size(-1)),
            "best_val": float(best_val),
            "best_test": float(best_test) if best_test is not None else None,
            "best_epoch": int(best_epoch),
            "n_params": int(n_params),
            "preds_path": save_preds_path,
            "hparams": dict(hparams),
        }
