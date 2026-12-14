# train_cora_tape.py
"""
Training script for Cora multi-view / TAPE experiments (Exp 6, 7, 8, 9)
built on top of train_cora_exp23.py without modifying any pre-existing file.

Adds:
  --split_mode      planetoid (140/500/1000) | 60_20_20 (random 60/20/20 per split_seed)
  --feature_view    bow | diffused_bow | teacher_pred | struct_motifs
                    | tape_orig | tape_expl | tape_llm_pred
  --save_preds      Save best-val logits/probs for late ensemble eval (eval_tape_ensemble.py)

Features:
- Hop-masked attention with configurable modes
- Multi-hop attention (H × K views)
- Adjacency-power walk-count blending
- Dynamic cross-hop mixer
- Edge features and attention bias
- Post-transformer GATv2 layers
- Grouped optimizer + cosine warmup scheduler
- ReduceLROnPlateau for adaptive learning
- Checkpoint save/resume and early stopping
"""

from __future__ import annotations

import argparse
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cora_splits import load_split_file
from data import DATASET_CHOICES, get_loaders
from metrics_hop_v2 import build_task, compute_pos_weight, compute_class_weights
from model_cora_exp23 import HopMaskedTransformerModel
from optim_utils import (
    build_grouped_optimizer_and_scheduler,
    build_warmup_cosine_scheduler,
    split_parameter_groups,
    WarmupOnlyScheduler,
)
from scripts.cora_llm.feat_loader import CORA_FEAT_CHOICES, FEAT_FUSION_CHOICES, load_cora_feat

os.environ["PYTHON_HASH_SEED"] = "42"
torch.manual_seed(42)
np.random.seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def _gather_train_labels(loader, num_classes):
    """Collect the (N, C) multi-label target matrix from a training loader."""
    ds = loader.dataset
    base = getattr(ds, "pyg_dataset", ds)
    rows = []
    for i in range(len(base)):
        g = base[i]
        y = g.y
        y = y.numpy() if hasattr(y, "numpy") else np.asarray(y)
        rows.append(y.reshape(-1)[:num_classes])
    return np.stack(rows, axis=0)


def _gather_node_labels(loader, num_classes):
    """Collect all per-node class indices from a training loader."""
    ds = loader.dataset
    base = getattr(ds, "pyg_dataset", ds)
    rows = []
    for i in range(len(base)):
        g = base[i]
        y = g.y
        y = y.numpy() if hasattr(y, "numpy") else np.asarray(y)
        rows.append(y.reshape(-1))
    labels = np.concatenate(rows, axis=0)
    return labels[labels >= 0]


def build_pos_or_class_weight(args, dataset_info, train_loader, device):
    """Compute loss weights when --use_pos_weight is set."""
    if not args.use_pos_weight:
        return None
    if dataset_info.get("level") == "link":
        print("--use_pos_weight ignored: link tasks use BCE over sampled pairs.",
              flush=True)
        return None
    ttype = dataset_info["task_type"]
    C = dataset_info["output_dim"]
    if ttype == "multi_label":
        w = compute_pos_weight(_gather_train_labels(train_loader, C), C)
        print(f"pos_weight: {np.round(w, 3)}", flush=True)
    elif ttype == "multiclass":
        w = compute_class_weights(_gather_node_labels(train_loader, C), C)
        print(f"class_weight: {np.round(w, 3)}", flush=True)
    else:
        return None
    return torch.as_tensor(w, dtype=torch.float32, device=device)


def build_parser():
    p = argparse.ArgumentParser(description="Train lightweight hop-masked transformer")

    # Dataset
    p.add_argument("--dataset", type=str, default="Peptides-func",
                   choices=DATASET_CHOICES)
    p.add_argument("--max_hops", type=int, default=40,
                   help="K — total hop levels in the precomputed dist_masks.")

    # Model
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--num_heads", type=int, default=8)
    p.add_argument("--ffn_ratio", type=float, default=4.0)
    p.add_argument("--num_layers", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--embed_dropout", type=float, default=0.0,
                   help="Dropout on initial node embeddings before transformer layers.")
    p.add_argument("--attn_dropout", type=float, default=None,
                   help="Decoupled attention dropout (default: same as --dropout).")
    p.add_argument("--graph_pool", type=str, default="sum",
                   choices=["sum", "mean", "attention"])
    p.add_argument("--norm_type", type=str, default="layer",
                   choices=["layer", "rms", "graph"])
    p.add_argument("--block_diag_out", action="store_true", default=False)
    p.add_argument("--dynamic_cross_hop", action="store_true", default=False)

    # Attention features
    p.add_argument("--blend_adj_power", action="store_true", default=False)
    p.add_argument("--use_edge_bias", action="store_true", default=False)
    p.add_argument("--use_edge_features", action="store_true", default=False)

    # Hop-to-head assignment
    p.add_argument("--hop_mode", type=str, default="contiguous",
                   choices=["contiguous", "window", "single", "interleaved",
                            "alternating", "file"])
    p.add_argument("--hop_window", type=int, default=1)
    p.add_argument("--num_global_heads", type=int, default=0)
    p.add_argument("--hop_file", type=str, default=None)
    p.add_argument("--no_random_global", action="store_true", default=False,
                   help="Disable random hop-to-global head promotion during training.")

    # Multi-hop attention
    p.add_argument("--multihop_attn", action="store_true", default=False)
    p.add_argument("--multihop_readout", type=str, default="sum",
                   choices=["sum", "mean"])
    p.add_argument("--multihop_no_global", action="store_true", default=False)

    # Mask type
    p.add_argument("--mask_type", type=str, default="shortest_path",
                   choices=["shortest_path", "adj_power"])
    p.add_argument("--adj_self_loops", action="store_true", default=False)

    # Post-transformer GATv2
    p.add_argument("--num_post_gat_layers", type=int, default=0)
    p.add_argument("--num_gat_heads", type=int, default=4)

    # Loss
    p.add_argument("--use_pos_weight", action="store_true", default=False)

    # Path-aware embeddings
    p.add_argument("--use_path_embeddings", action="store_true", default=False,
                   help="Enable path-aware embeddings for K/V conditioning in attention.")
    p.add_argument("--path_node_terms", type=str, default="all",
                   help="Inputs of the per-edge path MLP besides position: 'all' "
                        "or a comma list of edge,src,dst (e.g. 'edge' or 'edge,dst').")
    p.add_argument("--path_ties", type=str, default="single",
                   choices=["single", "uniform"],
                   help="Path embedding over tied shortest paths: 'single' = one "
                        "Floyd-Warshall path; 'uniform' = average over all shortest paths.")
    p.add_argument("--path_pool", choices=["sum", "attn"], default="sum",
                   help="How edges along a path are weighted: 'sum' = equally; 'attn' "
                        "= also a query-weighted summary (softmax over the path's edges, "
                        "query from the start node), added to P.")
    p.add_argument("--path_attn_heads", type=int, default=4,
                   help="Query heads for --path_pool attn (must divide hidden_dim).")
    p.add_argument("--path_rebuild", choices=["none", "shared", "per_layer"], default="none",
                   help="'none' = P built once from encoder output; 'shared' = rebuilt "
                        "before every layer from that layer's input node states (same "
                        "weights); 'per_layer' = rebuilt every layer, own weights per layer.")
    p.add_argument("--linear_head", action="store_true", default=False,
                   help="Output head = LayerNorm -> Dropout -> one Linear "
                        "(default: 2-layer MLP head).")
    p.add_argument("--one_linear", action="store_true", default=False,
                   help="Single-layer intermediate MLPs: path term GELU(W[x_u;e;x_v;pos]) "
                        "and one Linear as the cross-hop mixer output "
                        "(default: 2 layers with GELU).")
    p.add_argument("--one_linear_path", action="store_true", default=False,
                   help="Single-layer path term only: GELU(W[x_u;e;x_v;pos]).")
    p.add_argument("--one_linear_crosshop", action="store_true", default=False,
                   help="Single Linear as the cross-hop mixer output only.")
    p.add_argument("--head_dropout", type=float, default=None,
                   help="Dropout inside the output head (default: --dropout).")
    p.add_argument("--head_norm", choices=["layer", "none"], default="layer",
                   help="Norm at the start of the output head (after pooling).")
    p.add_argument("--final_norm", action="store_true", default=False,
                   help="LayerNorm on node embeddings after the last layer "
                        "(before pooling).")
    p.add_argument("--path_norm", choices=["sum", "term", "none"], default="sum",
                   help="Path-embedding LayerNorm: after the path sum (default; "
                        "cancels the 1/sqrt(k) scale), on each edge term, or none.")
    p.add_argument("--random_mask", choices=["off", "fixed", "resample"], default="off",
                   help="Ablation: shuffle each query's keys before building hop masks, "
                        "so heads see the same number of nodes but from any hop. "
                        "fixed = same per graph every epoch; resample = new every pass.")

    # Training
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr_min", type=float, default=1e-6)
    p.add_argument("--weight_decay", type=float, default=3e-4)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--max_epochs", type=int, default=500)
    p.add_argument("--patience", type=int, default=40)
    p.add_argument("--lr_scheduler", choices=["cosine", "plateau", "constant"],
                   default="cosine",
                   help="cosine: per-step warmup + cosine to lr_min over "
                        "--cosine_epochs. plateau: warmup, then ReduceLROnPlateau "
                        "(factor 0.5, --reduce_lr_patience). constant: warmup, then "
                        "constant lr. (Before this flag both cosine and plateau were "
                        "created; the cosine step overwrote the plateau cuts.)")
    p.add_argument("--cosine_epochs", type=int, default=None,
                   help="Cosine length in epochs. Default: the usual schedule length "
                        "for the dataset (DEFAULT_COSINE_EPOCHS, e.g. ZINC 2000, "
                        "Peptides 250, PascalVOC/COCO 200, PCQM-Contact 150), capped at "
                        "--max_epochs; other datasets use --max_epochs. After the "
                        "cosine ends the lr stays at --lr_min.")
    p.add_argument("--mrr_mode", choices=["raw", "filtered", "ext_filtered"],
                   default="raw",
                   help="Link-level MRR (PCQM-Contact): raw = LRGB/GraphGPS code "
                        "(other true tails and the self-loop stay candidates); filtered "
                        "removes other true tails; ext_filtered also removes the "
                        "self-loop (Tonshoff et al. 2023).")
    p.add_argument("--link_num_neg", type=int, default=1,
                   help="Training negatives per positive pair for link tasks "
                        "(random node of the same graph; reference uses 1).")
    p.add_argument("--reduce_lr_patience", type=int, default=10)
    p.add_argument("--warmup_ratio", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=5.0)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--dist_mask_workers", type=int, default=8)

    # Misc
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--save_dir", type=str, default="checkpoints_hop_masked_light")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--random_global_prob", type=float, default=0.0,
                   help="Exact train-time probability of global promotion.")
    p.add_argument("--missing_shell", choices=["self", "legacy_global"],
                   default="self")
    p.add_argument("--shell_beta", type=float, default=0.0,
                   help="Subtract beta * log(shell size) in restricted heads.")
    p.add_argument("--path_gates", choices=["tied", "split"], default="tied")
    p.add_argument("--path_channels", choices=["kv", "k", "v", "off"],
                   default="kv")
    p.add_argument("--continuous_edge_width", choices=["legacy", "observed"],
                   default="legacy")
    p.add_argument("--link_decoder", choices=["dot", "dot_path"], default="dot")
    p.add_argument("--link_negatives", choices=["legacy", "clean"],
                   default="legacy")
    p.add_argument("--amp", action="store_true", default=False,
                   help="bf16 autocast for the forward pass (CUDA only).")

    # Transductive (Cora / ogbn-*) settings
    p.add_argument("--subgraph_mode", type=str, default="partition",
                   choices=["partition", "egonet"])
    p.add_argument("--num_parts", type=int, default=3)
    p.add_argument("--egonet_hops", type=int, default=2)
    p.add_argument("--egonet_max_nodes", type=int, default=1024)
    p.add_argument("--normalize_features", action="store_true", default=False,
                   help="Row-normalize node features (L1 norm) for Planetoid datasets.")

    # 1-WL expressivity, spectral PE, motifs & regularization extensions
    p.add_argument("--use_degree_emb", action="store_true", default=False,
                   help="Add Graphormer-style degree centrality embedding at input.")
    p.add_argument("--use_degree_scaling", action="store_true", default=False,
                   help="Scale per-head attention output by 1 + alpha_h * log(shell_deg).")
    p.add_argument("--init_residual_alpha", type=float, default=0.0,
                   help="APPNP-style initial-feature residual weight per layer (0 disables).")
    p.add_argument("--drop_mask_prob", type=float, default=0.0,
                   help="DropEdge-style random dropping of non-self attention mask entries.")
    p.add_argument("--use_lap_pe", action="store_true", default=False,
                   help="Enable Laplacian eigenvector PE (with train-time random sign flips).")
    p.add_argument("--lap_pe_dim", type=int, default=8)
    p.add_argument("--use_node_motifs", action="store_true", default=False,
                   help="Encode node motifs (degree, triangles, clustering, k-core, RWSE).")
    p.add_argument("--rwse_steps", type=int, default=8,
                   help="Number of random-walk return steps in node motifs.")
    p.add_argument("--use_edge_motifs", action="store_true", default=False,
                   help="Populate structural edge_attr (triangles, Jaccard, Adamic-Adar, degs).")
    p.add_argument("--diag_routing", action="store_true", default=False,
                   help="Print per-head attention entropy and attended label homophily.")

    # Exp 2 (pure transformer refinements) & Exp 3 (hybrid / semi-supervised ablations)
    p.add_argument("--in_dropout", type=float, default=0.0,
                   help="Dropout applied directly on raw input features before encoder.")
    p.add_argument("--in_weight_decay", type=float, default=None,
                   help="Separate weight decay for the first input projection (encoder.proj).")
    p.add_argument("--qk_norm", action="store_true", default=False,
                   help="L2-normalize Q and K with learnable per-head temperature.")
    p.add_argument("--poly_gate", action="store_true", default=False,
                   help="Polynormer-style multiplicative ego gating on attention outputs.")
    p.add_argument("--poly_beta", type=float, default=0.5,
                   help="Bias offset beta in Polynormer gating: sigma(W_g h0) + beta.")
    p.add_argument("--sgc_alpha", type=float, default=0.0,
                   help="SGFormer-style fusion weight on parameter-free A_hat^2 H^(0) (1.0 = pure SGC).")
    p.add_argument("--consistency_weight", type=float, default=0.0,
                   help="GRAND-style 2-pass symmetric KL consistency weight across all nodes.")
    p.add_argument("--consistency_temp", type=float, default=0.5,
                   help="Sharpening temperature T for GRAND consistency target.")

    # Multi-view / TAPE / 60-20-20 split extensions (Exp 6-9)
    p.add_argument("--split_mode", type=str, default="planetoid",
                   choices=["planetoid", "60_20_20"],
                   help="Split protocol: standard Planetoid (140/500/1000) or random 60/20/20.")
    p.add_argument("--split_seed", type=int, default=-1,
                   help="Seed for 60_20_20 split generation (-1 uses --seed).")
    p.add_argument("--feature_view", type=str, default="bow",
                   choices=[
                       "bow", "diffused_bow", "teacher_pred", "struct_motifs",
                       "tape_orig", "tape_expl", "tape_llm_pred",
                   ],
                   help="Input node feature view for decoupled multi-view ensembling.")
    p.add_argument("--diffuse_steps", type=int, default=2,
                   help="Number of normalized adjacency propagation steps for diffused_bow.")
    p.add_argument("--feature_norm", type=str, default="none",
                   choices=["none", "l1", "l2", "standard"],
                   help="Optional post-view feature normalization (standard fits on train nodes).")
    p.add_argument("--teacher_lr", type=float, default=0.2,
                   help="Learning rate for 2-layer SGC graph teacher (teacher_pred view).")
    p.add_argument("--teacher_wd", type=float, default=5e-4,
                   help="Weight decay for 2-layer SGC graph teacher.")
    p.add_argument("--teacher_epochs", type=int, default=200,
                   help="Training epochs for 2-layer SGC graph teacher.")
    p.add_argument("--tape_cache_dir", type=str, default="./data/Cora/tape_cache",
                   help="Directory with h_orig.pt, h_expl.pt, h_llm_pred.pt from prepare_cora_tape.py.")
    p.add_argument("--tape_emb_path", type=str, default=None,
                   help="Optional direct tensor/.emb file overriding tape_cache_dir for the view.")
    p.add_argument("--save_preds", action="store_true", default=False,
                   help="Save best-checkpoint val/test logits & probs to save_dir/best_preds.pt.")
    p.add_argument("--cora_feat", type=str, default="bow",
                   choices=list(CORA_FEAT_CHOICES),
                   help="Cora LLM feature set (bow keeps original features; others load from --cora_llm_dir).")
    p.add_argument("--feat_fusion", type=str, default="concat",
                   choices=list(FEAT_FUSION_CHOICES),
                   help="Multi-part feature fusion mode: concat | mean | sum | proj_concat.")
    p.add_argument("--cora_llm_dir", type=str, default="./features/cora_llm",
                   help="Directory holding cached Cora LLM feature tensors.")
    p.add_argument("--split_file", type=str, default=None,
                   help="Optional saved 60/20/20 split .pt file overriding Planetoid/random split.")
    p.add_argument("--save_result_json", type=str, default=None,
                   help="Optional JSON output path for best val/test metrics and run metadata.")
    return p


def parse_args():
    args, unknown = build_parser().parse_known_args()
    print(args.__dict__)
    print("Unknown args = ", unknown)
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    return args


def _move_batch_to_device(batch, device, max_hops):
    # batch can be (pyg_batch, dist, node_masks) or
    #             (pyg_batch, dist, node_masks, path_data)
    # dist: int16 (B, N, N) distance index (-1 = none); the one-hot float
    # (B, K, N, N) hop masks are built on the device.
    if len(batch) == 4:
        pyg_batch, dist, node_masks, path_data = batch
    else:
        pyg_batch, dist, node_masks = batch
        path_data = None
    # path_data stays on CPU (the model moves what it needs); drop the copy the
    # collate attached to the batch so Batch.to() doesn't transfer it too.
    if getattr(pyg_batch, "path_data", None) is not None:
        del pyg_batch.path_data
    dist = dist.to(device, non_blocking=True)
    if dist.dim() == 3:
        hops = torch.arange(max_hops, device=device, dtype=dist.dtype)
        dist_masks = (dist.unsqueeze(1) == hops.view(1, -1, 1, 1)).float()
    else:
        dist_masks = dist
    return pyg_batch.to(device), dist_masks, node_masks.to(device), path_data


def _predict_on_device(task, logits):
    """Same output as task.predict, but stays on the device (no per-batch sync)."""
    logits = logits.detach()
    if task.task_type == "multi_label":
        return torch.sigmoid(logits)
    if task.task_type == "regression":
        return logits
    if task.task_type == "multiclass":
        return logits.argmax(dim=-1)
    raise ValueError(f"Unknown task_type: {task.task_type}")


def _run_link_epoch(model, loader, task, device, optimizer=None, scheduler=None,
                    grad_clip=1.0, amp=False):
    """Raw metric: mean of per-graph Exphormer-style raw MRR.

    Historical filtered/ext_filtered modes retain their original per-positive
    aggregation and are supported with the original dot decoder only.
    """
    from metrics_hop_v2 import (
        build_link_targets, build_clean_link_targets, pcqm_pair_logits,
        pcqm_graph_mrr, link_reciprocal_ranks,
    )

    is_train = optimizer is not None
    model.train(is_train)
    mode = getattr(task, "mrr_mode", "raw")
    num_neg = getattr(task, "link_num_neg", 1)
    sampler = getattr(task, "link_negatives", "legacy")
    build_pairs = (build_clean_link_targets if sampler == "clean"
                   else build_link_targets)

    losses = []
    rr_total = torch.zeros((), dtype=torch.float64, device=device)
    rr_count = 0
    for batch in loader:
        pyg, dm, nm, path_data = _move_batch_to_device(
            batch, device, model.max_hops
        )
        if path_data is not None:
            pyg.path_data = path_data
        if is_train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_train):
            with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16,
                enabled=amp and str(device).startswith("cuda"),
            ):
                h, _, aux, pair_bias = model(pyg, dm, nm)

            h = h.float()
            edges, labels = build_pairs(pyg, num_neg_per_pos=num_neg)
            logits = pcqm_pair_logits(h, edges, pyg, pair_bias)
            loss = (task.loss_fn(logits, labels.float()) if labels.numel()
                    else logits.sum() * 0.0) + aux.float()

        if is_train:
            loss.backward()
            if grad_clip is not None and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

        losses.append(loss.detach())
        if mode == "raw":
            rr = pcqm_graph_mrr(h.detach(), pyg, pair_bias)
        elif pair_bias is None:
            rr = link_reciprocal_ranks(h.detach(), pyg, mode)
        else:
            raise ValueError("dot_path is implemented for raw MRR only")
        rr_total += rr.double().sum()
        rr_count += rr.numel()

    mean_loss = torch.stack(losses).mean().item() if losses else 0.0
    return mean_loss, (rr_total.item() / rr_count if rr_count else 0.0)


def run_epoch(model, loader, task, device, optimizer=None, scheduler=None,
              grad_clip=1.0, amp=False, consistency_weight=0.0,
              consistency_temp=0.5):
    """Run one epoch. Returns (loss, metric)."""
    if getattr(task, "level", None) == "link":
        return _run_link_epoch(model, loader, task, device, optimizer=optimizer,
                               scheduler=scheduler, grad_clip=grad_clip, amp=amp)
    is_train = optimizer is not None
    model.train(is_train)

    # Loss / predictions / labels stay on the device; one transfer per epoch.
    loss_sum, n_batches, preds_acc, labels_acc = None, 0, [], []
    for batch in loader:
        pyg_batch, dist_masks, node_masks, path_data = _move_batch_to_device(
            batch, device, model.max_hops)
        # Attach path_data to batch if present
        if path_data is not None:
            pyg_batch.path_data = path_data
        if is_train:
            optimizer.zero_grad()
        with torch.set_grad_enabled(is_train):
            if is_train and consistency_weight > 0.0:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                    enabled=amp and str(device).startswith("cuda")):
                    logits1, _, aux1, _ = model(pyg_batch, dist_masks, node_masks)
                    logits2, _, aux2, _ = model(pyg_batch, dist_masks, node_masks)
                logits1, logits2 = logits1.float(), logits2.float()
                aux_loss = 0.5 * (aux1.float() + aux2.float())
                task_loss = 0.5 * (
                    task.loss(logits1, pyg_batch.y) + task.loss(logits2, pyg_batch.y)
                )
                p_avg = 0.5 * (
                    F.softmax(logits1, dim=-1).detach()
                    + F.softmax(logits2, dim=-1).detach()
                )
                p_sharp = p_avg.pow(1.0 / max(consistency_temp, 1e-3))
                p_sharp = p_sharp / p_sharp.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                kl_loss = 0.5 * (
                    F.kl_div(F.log_softmax(logits1, dim=-1), p_sharp, reduction="batchmean")
                    + F.kl_div(F.log_softmax(logits2, dim=-1), p_sharp, reduction="batchmean")
                )
                loss = task_loss + aux_loss + consistency_weight * kl_loss
                logits = 0.5 * (logits1 + logits2)
            else:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                    enabled=amp and str(device).startswith("cuda")):
                    logits, _, aux_loss, _ = model(pyg_batch, dist_masks, node_masks)
                logits, aux_loss = logits.float(), aux_loss.float()
                task_loss = task.loss(logits, pyg_batch.y)
                loss = task_loss + aux_loss

        if is_train:
            loss.backward()
            if grad_clip is not None and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

        tl = task_loss.detach()
        loss_sum = tl if loss_sum is None else loss_sum + tl
        n_batches += 1
        preds_acc.append(_predict_on_device(task, logits))
        labels_acc.append(pyg_batch.y.detach())

    y_pred = torch.cat(preds_acc, dim=0).cpu().numpy()
    y_true = torch.cat(labels_acc, dim=0).cpu().numpy()
    metric = task.compute_metric(y_pred, y_true)
    return float(loss_sum.item() / max(n_batches, 1)), float(metric)


def _k_core_numbers(adj_csr) -> np.ndarray:
    """Exact O(V + E) undirected k-core decomposition via bucket peeling."""
    import heapq
    n = adj_csr.shape[0]
    deg = np.asarray(adj_csr.sum(axis=1)).ravel().astype(np.int64)
    core = deg.copy()
    heap = [(int(deg[i]), i) for i in range(n)]
    heapq.heapify(heap)
    removed = np.zeros(n, dtype=bool)
    indptr, indices = adj_csr.indptr, adj_csr.indices
    while heap:
        d, u = heapq.heappop(heap)
        if removed[u] or d != deg[u]:
            continue
        removed[u] = True
        core[u] = d
        for v in indices[indptr[u]:indptr[u + 1]]:
            if not removed[v] and deg[v] > d:
                deg[v] -= 1
                heapq.heappush(heap, (int(deg[v]), int(v)))
    return core.astype(np.float64)


def _standardize_cols(arr: np.ndarray) -> np.ndarray:
    mean = arr.mean(axis=0, keepdims=True)
    std = arr.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return ((arr - mean) / std).astype(np.float32)


def _compute_graph_motifs(g, use_node_motifs: bool, rwse_steps: int,
                          use_edge_motifs: bool):
    """Compute node motif/RWSE features and structural edge motif features."""
    import scipy.sparse as sp
    n = int(g.num_nodes)
    ei = g.edge_index.cpu().numpy()
    u, v = ei[0], ei[1]
    keep = u != v
    u_nd, v_nd = u[keep], v[keep]
    A = sp.csr_matrix(
        (np.ones(len(u_nd), dtype=np.float64), (u_nd, v_nd)), shape=(n, n)
    )
    A = ((A + A.T) > 0).astype(np.float64).tocsr()
    A.setdiag(0.0)
    A.eliminate_zeros()

    deg = np.asarray(A.sum(axis=1)).ravel()
    A2 = (A @ A).tocsr()

    struct_x = None
    if use_node_motifs:
        tri = 0.5 * np.asarray(A.multiply(A2).sum(axis=1)).ravel()
        cc = np.where(deg >= 2.0, 2.0 * tri / np.maximum(deg * (deg - 1.0), 1.0), 0.0)
        core = _k_core_numbers(A)
        cols = [
            np.log1p(deg)[:, None],
            np.log1p(np.maximum(tri, 0.0))[:, None],
            cc[:, None],
            np.log1p(core)[:, None],
        ]
        if rwse_steps > 0:
            inv_d = np.where(deg > 0.0, 1.0 / np.maximum(deg, 1.0), 0.0)
            P = sp.diags(inv_d) @ A
            Pk = P.copy()
            rwse = np.zeros((n, rwse_steps), dtype=np.float64)
            for step in range(rwse_steps):
                rwse[:, step] = Pk.diagonal()
                if step + 1 < rwse_steps:
                    Pk = (Pk @ P).tocsr()
            cols.append(rwse)
        struct_x = torch.from_numpy(_standardize_cols(np.concatenate(cols, axis=1)))

    edge_attr = None
    if use_edge_motifs:
        cn = np.asarray(A2[u, v]).ravel()
        union = deg[u] + deg[v] - cn
        jaccard = np.where(union > 0.0, cn / np.maximum(union, 1.0), 0.0)
        inv_log = np.where(deg > 1.0, 1.0 / np.log(np.maximum(deg, 2.0)), 0.0)
        A_aa = (A.multiply(inv_log[None, :]) @ A).tocsr()
        aa = np.asarray(A_aa[u, v]).ravel()
        e_feats = np.stack(
            [np.log1p(np.maximum(cn, 0.0)), jaccard, aa,
             np.log1p(deg[u]), np.log1p(deg[v])],
            axis=1,
        )
        edge_attr = torch.from_numpy(_standardize_cols(e_feats))
    return struct_x, edge_attr


def enrich_datasets_with_motifs(train_ds, val_ds, test_ds, use_node_motifs: bool,
                                rwse_steps: int, use_edge_motifs: bool):
    """Attach struct_x and/or structural edge_attr onto in-memory graphs."""
    if not (use_node_motifs or use_edge_motifs):
        return 0, None
    cache = {}
    struct_dim, edge_dim = 0, None
    for ds in (train_ds, val_ds, test_ds):
        graphs = getattr(ds, "graphs", None)
        if graphs is None:
            graphs = [ds[i] for i in range(len(ds))]
        for g in graphs:
            key = (int(g.num_nodes), int(g.edge_index.data_ptr()), int(g.edge_index.numel()))
            if key not in cache:
                cache[key] = _compute_graph_motifs(
                    g, use_node_motifs, rwse_steps, use_edge_motifs
                )
            sx, ea = cache[key]
            if sx is not None:
                g.struct_x = sx
                struct_dim = int(sx.size(-1))
            if ea is not None:
                g.edge_attr = ea
                edge_dim = int(ea.size(-1))
    print(f"[motifs] node_struct_dim={struct_dim}, edge_motif_dim={edge_dim} "
          f"(cached {len(cache)} unique graph topologies)", flush=True)
    return struct_dim, edge_dim


@torch.no_grad()
def attn_diagnostics(model, loader, device, tag, max_batches=10, diag_routing=False):
    """Per layer/head: ||k||, ||P|| (after LayerNorm), gate g, ||g*P||/||k||,
    head share of attention-output norm, share of the V path term, plus optional
    attention entropy & attended label homophily (--diag_routing)."""
    mods = [layer.attn for layer in model.layers]
    was_training = model.training
    model.eval()
    routing_acc = [{} for _ in mods]
    cur_y = [None]

    def _make_observer(li):
        def _obs(attn, base, valid, node_mask):
            # attn: (B, H, N, N), valid: (B, H, N, N)
            B, H, N, _ = attn.shape
            ent = -(attn.clamp_min(1e-12) * attn.clamp_min(1e-12).log()).sum(dim=-1)  # (B, H, N)
            eff = ent.exp()
            nm = node_mask.unsqueeze(1).expand(B, H, N)
            acc = routing_acc[li]
            acc["ent_sum"] = acc.get("ent_sum", torch.zeros(H)) + (ent * nm).sum(dim=(0, 2)).cpu()
            acc["eff_sum"] = acc.get("eff_sum", torch.zeros(H)) + (eff * nm).sum(dim=(0, 2)).cpu()
            acc["n_nodes"] = acc.get("n_nodes", 0.0) + float(node_mask.sum().item())
            if cur_y[0] is not None and B == 1 and cur_y[0].numel() == N:
                y = cur_y[0]
                lbl_ok = y >= 0
                eye = torch.eye(N, device=y.device, dtype=torch.bool)
                same = (y[:, None] == y[None, :]) & lbl_ok[:, None] & lbl_ok[None, :] & (~eye)
                diff_or_same = lbl_ok[:, None] & lbl_ok[None, :] & (~eye)
                same_mass = (attn[0] * same.unsqueeze(0)).sum(dim=-1)          # (H, N)
                labeled_mass = (attn[0] * diff_or_same.unsqueeze(0)).sum(dim=-1)
                has_lbl = labeled_mass > 1e-6
                acc["hom_sum"] = acc.get("hom_sum", torch.zeros(H)) + torch.where(
                    has_lbl, same_mass / labeled_mass.clamp_min(1e-6), torch.zeros_like(same_mass)
                ).sum(dim=1).cpu()
                acc["hom_cnt"] = acc.get("hom_cnt", torch.zeros(H)) + has_lbl.sum(dim=1).float().cpu()
        return _obs

    for li, m in enumerate(mods):
        m.collect_stats, m.stats = True, {}
        if diag_routing and not model.multihop_attn:
            m.routing_observer = _make_observer(li)
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        pyg_batch, dist_masks, node_masks, path_data = _move_batch_to_device(
            batch, device, model.max_hops)
        if path_data is not None:
            pyg_batch.path_data = path_data
        cur_y[0] = getattr(pyg_batch, "y", None)
        model(pyg_batch, dist_masks, node_masks)
    for m in mods:
        m.collect_stats = False
        m.routing_observer = None
    model.train(was_training)

    print(f"\n=== attention diagnostics [{tag}] ({max_batches} batches) ===", flush=True)
    for li, m in enumerate(mods):
        st = m.stats
        if "k_norm" not in st:
            continue
        n = max(st.get("n_nodes", 1.0), 1.0)
        k_n = st["k_norm"] / n
        out_n = st["out_norm"] / n
        share = out_n / out_n.sum().clamp_min(1e-12)
        has_p = "p_norm" in st
        g = m.path_gate_scale.item() if hasattr(m, "path_gate_scale") else None
        hdr = f"layer {li}" + (f" | gate g = {g:+.4f}" if g is not None else "")
        if hasattr(m, "path_v_scale"):
            hdr += f" | V gate = {m.path_v_scale.item():+.4f}"
        if hasattr(m, "degree_scale"):
            ds = m.degree_scale.detach().cpu().numpy()
            hdr += f" | deg_scale mean={ds.mean():+.3f} (min={ds.min():+.3f}, max={ds.max():+.3f})"
        print(hdr, flush=True)
        extra_hdr = f" {'ent':>6} {'effN':>6} {'homoph':>7}" if (diag_routing and routing_acc[li]) else ""
        print(f"  {'head':>4} {'hops':>14} {'|k|':>8} {'|P|':>8} {'|gP|/|k|':>9} "
              f"{'out share':>9} {'Pv/out':>7}{extra_hdr}", flush=True)
        hop_sets = (model.per_layer_hop_sets[li] if not model.multihop_attn
                    else ["all"] * len(k_n))
        for h in range(len(k_n)):
            hs = hop_sets[h]
            hs = "GLOBAL" if hs is None else str(hs)
            if has_p:
                p_n = (st["p_norm"][h] / st["p_cnt"][h].clamp_min(1.0)).item()
                ratio = abs(g) * p_n / max(k_n[h].item(), 1e-12)
                pv = (st["pv_norm"][h] / n / out_n[h].clamp_min(1e-12)).item()
                ptxt = f"{p_n:>8.3f} {ratio:>9.4f}"
                pvtxt = f"{pv:>7.3f}"
            else:
                ptxt, pvtxt = f"{'-':>8} {'-':>9}", f"{'-':>7}"
            rtxt = ""
            if diag_routing and routing_acc[li]:
                ra = routing_acc[li]
                rn = max(ra.get("n_nodes", 1.0), 1.0)
                ent_h = (ra["ent_sum"][h] / rn).item()
                eff_h = (ra["eff_sum"][h] / rn).item()
                if "hom_cnt" in ra and ra["hom_cnt"][h] > 0:
                    hom_h = f"{(ra['hom_sum'][h] / ra['hom_cnt'][h]).item():>7.3f}"
                else:
                    hom_h = f"{'-':>7}"
                rtxt = f" {ent_h:>6.3f} {eff_h:>6.2f} {hom_h}"
            print(f"  {h:>4} {hs[:14]:>14} {k_n[h].item():>8.3f} {ptxt} "
                  f"{share[h].item():>9.3f} {pvtxt}{rtxt}", flush=True)
    print(flush=True)


# Usual cosine schedule length (epochs) per dataset: GraphGPS / Tonshoff et al.
# 2023 settings. Used when --cosine_epochs is not given (capped at max_epochs),
# so long --max_epochs / --patience budgets don't stretch the cosine.
DEFAULT_COSINE_EPOCHS = {
    "ZINC12k": 2000, "Peptides-func": 250, "Peptides-struct": 250,
    "PascalVOC-SP": 200, "COCO-SP": 200, "PCQM-Contact": 150,
    "MNIST": 150, "CIFAR10": 150, "PATTERN": 100, "CLUSTER": 100,
    "ogbg-molhiv": 100, "ogbg-molpcba": 100,
}


def cosine_horizon(args):
    if args.cosine_epochs:
        return args.cosine_epochs
    name = args.dataset
    try:                                     # resolve aliases (e.g. "zinc12k")
        from data import canonicalize_dataset_name
        name = canonicalize_dataset_name(name)
    except Exception:
        pass
    return min(DEFAULT_COSINE_EPOCHS.get(name, args.max_epochs), args.max_epochs)


def build_optimizer_and_schedulers(model, args, steps_per_epoch, higher_is_better):
    """(optimizer, per-step scheduler, plateau scheduler or None) for
    --lr_scheduler cosine | plateau | constant. Only one scheduler sets the lr
    after warmup, so plateau cuts are not overwritten."""
    spe = max(steps_per_epoch, 1)
    horizon = cosine_horizon(args) if args.lr_scheduler == "cosine" else args.max_epochs
    total_steps = max(horizon * spe, 1)
    named = list(model.named_parameters())
    if args.in_weight_decay is not None:
        in_proj_params, rest_named = [], []
        for name, param in named:
            if not param.requires_grad:
                continue
            lname = name.lower()
            if name.startswith("encoder.proj.") and "bias" not in lname and "norm" not in lname:
                in_proj_params.append(param)
            else:
                rest_named.append((name, param))
        recurrent, no_decay, regular = split_parameter_groups(rest_named)
        param_groups = []
        if recurrent:
            param_groups.append({"params": recurrent, "lr": args.lr, "weight_decay": 0.0})
        if no_decay:
            param_groups.append({"params": no_decay, "lr": args.lr, "weight_decay": 0.0})
        if in_proj_params:
            param_groups.append({"params": in_proj_params, "lr": args.lr,
                                 "weight_decay": args.in_weight_decay})
        if regular:
            param_groups.append({"params": regular, "lr": args.lr,
                                 "weight_decay": args.weight_decay})
        optimizer = torch.optim.AdamW(param_groups)
        scheduler = build_warmup_cosine_scheduler(
            optimizer=optimizer, total_steps=total_steps,
            lr_min=args.lr_min, warmup_ratio=args.warmup_ratio)
    else:
        optimizer, scheduler = build_grouped_optimizer_and_scheduler(
            named_parameters=named, lr_max=args.lr,
            lr_min=args.lr_min, weight_decay=args.weight_decay,
            total_steps=total_steps, warmup_ratio=args.warmup_ratio)
    plateau = None
    if args.lr_scheduler != "cosine":
        # Replace the cosine LambdaLR by a warmup that stops after warmup.
        for g in optimizer.param_groups:
            g["lr"] = g["initial_lr"]
        scheduler = WarmupOnlyScheduler(
            optimizer, warmup_steps=int(args.warmup_ratio * total_steps),
            lr_min=args.lr_min)
        if args.lr_scheduler == "plateau":
            plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max" if higher_is_better else "min", factor=0.5,
                patience=args.reduce_lr_patience, min_lr=args.lr_min)
    return optimizer, scheduler, plateau


def _apply_split_60_20_20(train_ds, val_ds, test_ds, dataset_name: str, split_seed: int, split_file: str = None):
    """Overwrite node label masks on train/val/test graphs using a 60/20/20 split or saved split_file."""
    if dataset_name != "Cora":
        raise ValueError(f"--split_mode 60_20_20 / --split_file expects Cora, got {dataset_name}")
    from torch_geometric.datasets import Planetoid

    full_data = Planetoid(root="./data", name="Cora")[0]
    y_full = full_data.y.view(-1).long()
    n = int(y_full.numel())

    if split_file:
        m_tr, m_va, m_te = load_split_file(split_file, n)
        split_masks = {"train": m_tr, "val": m_va, "test": m_te}
        tag = f"file={split_file}"
    else:
        rng = np.random.RandomState(split_seed)
        perm = torch.from_numpy(rng.permutation(n)).long()
        n_tr = int(0.6 * n)
        n_va = int(0.2 * n)
        idx_tr = perm[:n_tr]
        idx_va = perm[n_tr:n_tr + n_va]
        idx_te = perm[n_tr + n_va:]

        split_masks = {}
        for name, idx in [("train", idx_tr), ("val", idx_va), ("test", idx_te)]:
            m = torch.zeros(n, dtype=torch.bool)
            m[idx] = True
            split_masks[name] = m
        tag = f"seed={split_seed}"

    for split_key, ds in [("train", train_ds), ("val", val_ds), ("test", test_ds)]:
        keep = split_masks[split_key]
        for g in ds.graphs:
            nid = g.n_id.long() if hasattr(g, "n_id") and g.n_id is not None else torch.arange(g.num_nodes)
            y_new = y_full[nid].clone()
            y_new[~keep[nid]] = -1
            g.y = y_new

    print(
        f"[split 60/20/20 | {tag}] total={n} "
        f"train={int(split_masks['train'].sum())} val={int(split_masks['val'].sum())} test={int(split_masks['test'].sum())}",
        flush=True,
    )


def _norm_adj_sparse(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Symmetric normalized adjacency D^{-1/2} (A + I) D^{-1/2} as a torch sparse COO tensor."""
    row, col = edge_index[0].long(), edge_index[1].long()
    self_idx = torch.arange(num_nodes, dtype=torch.long)
    r = torch.cat([row, col, self_idx], dim=0)
    c = torch.cat([col, row, self_idx], dim=0)
    # Deduplicate edges so self-loops / symmetric pairs count once
    lin = r * num_nodes + c
    lin = torch.unique(lin)
    r = torch.div(lin, num_nodes, rounding_mode="floor")
    c = lin % num_nodes

    deg = torch.zeros(num_nodes, dtype=torch.float32)
    deg.scatter_add_(0, r, torch.ones_like(r, dtype=torch.float32))
    deg_inv_sqrt = deg.clamp(min=1.0).pow(-0.5)
    vals = deg_inv_sqrt[r] * deg_inv_sqrt[c]
    idx = torch.stack([r, c], dim=0)
    return torch.sparse_coo_tensor(idx, vals, (num_nodes, num_nodes)).coalesce()


def _diffuse_features(x: torch.Tensor, edge_index: torch.Tensor, steps: int) -> torch.Tensor:
    """Parameter-free normalized adjacency diffusion: A_hat^steps @ X."""
    out = x.float().clone()
    adj = _norm_adj_sparse(edge_index, out.size(0))
    for _ in range(max(0, int(steps))):
        out = torch.sparse.mm(adj, out)
    return out


def _fit_sgc_teacher_h_pred(
    edge_index: torch.Tensor,
    x_raw: torch.Tensor,
    y_train: torch.Tensor,
    num_classes: int,
    steps: int = 2,
    lr: float = 0.2,
    wd: float = 5e-4,
    epochs: int = 200,
    seed: int = 0,
) -> torch.Tensor:
    """Fit a fast 2-layer SGC teacher strictly on y_train >= 0 and emit top-3 + probs (N, 4*C)."""
    x_sgc = _diffuse_features(x_raw, edge_index, steps=steps)
    train_mask = y_train >= 0
    if int(train_mask.sum()) == 0:
        raise RuntimeError("SGC teacher received zero labeled training nodes.")

    rng_state = torch.random.get_rng_state()
    torch.manual_seed(seed)
    lin = nn.Linear(x_sgc.size(-1), num_classes)
    opt = torch.optim.Adam(lin.parameters(), lr=lr, weight_decay=wd)
    y_tr = y_train[train_mask].long()
    for _ in range(epochs):
        opt.zero_grad()
        logits = lin(x_sgc[train_mask])
        loss = F.cross_entropy(logits, y_tr)
        loss.backward()
        opt.step()
    torch.random.set_rng_state(rng_state)

    with torch.no_grad():
        logits_all = lin(x_sgc)
        probs = F.softmax(logits_all, dim=-1)
        tr_acc = float((logits_all[train_mask].argmax(dim=-1) == y_tr).float().mean().item())
        k = min(3, num_classes)
        topk_idx = probs.topk(k, dim=-1).indices
        topk_oh = torch.zeros(x_sgc.size(0), k * num_classes, dtype=torch.float32)
        for r in range(k):
            topk_oh[torch.arange(x_sgc.size(0)), r * num_classes + topk_idx[:, r]] = 1.0
        feats = torch.cat([topk_oh, probs], dim=-1)
    print(f"[teacher_pred] SGC({steps}-hop) fit on {int(train_mask.sum())} nodes | train_acc={tr_acc:.4f} | dim={feats.size(-1)}", flush=True)
    return feats


def _load_tape_tensor(path: str, expected_nodes: int) -> torch.Tensor:
    """Load a torch tensor or TAPE float16 memmap (.emb) of shape (N, D)."""
    if not path or not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing TAPE feature file: {path}. "
            f"Run prepare_cora_tape.py first or pass --tape_emb_path."
        )
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        obj = torch.load(path, map_location="cpu")
    except Exception:
        # Fallback for raw TAPE float16 memmap .emb files (N, 768)
        arr = np.memmap(path, dtype=np.float16, mode="r", shape=(expected_nodes, 768))
        obj = torch.from_numpy(np.array(arr, dtype=np.float32))
    if isinstance(obj, dict):
        for k in ("emb", "x", "features", "tensor"):
            if k in obj:
                obj = obj[k]
                break
    t = torch.as_tensor(obj, dtype=torch.float32)
    if t.dim() == 1:
        t = t.unsqueeze(-1)
    if t.size(0) != expected_nodes:
        raise RuntimeError(f"TAPE tensor {path} has {t.size(0)} rows, expected {expected_nodes}")
    return t


def _normalize_feature_tensor(x: torch.Tensor, mode: str, train_mask: torch.Tensor = None) -> torch.Tensor:
    if mode == "none":
        return x
    if mode == "l1":
        return F.normalize(x, p=1, dim=-1)
    if mode == "l2":
        return F.normalize(x, p=2, dim=-1)
    if mode == "standard":
        ref = x[train_mask] if (train_mask is not None and int(train_mask.sum()) > 1) else x
        mu = ref.mean(dim=0, keepdim=True)
        sd = ref.std(dim=0, keepdim=True).clamp(min=1e-6)
        return (x - mu) / sd
    raise ValueError(f"Unknown feature_norm: {mode}")


def _resolve_cora_llm_split_and_seed(args):
    if args.split_file:
        d = torch.load(args.split_file, map_location="cpu", weights_only=False)
        sp_seed = args.split_seed if args.split_seed >= 0 else int(d.get("seed", args.seed))
        return "random_602020", sp_seed
    if args.split_mode == "60_20_20":
        sp_seed = args.seed if args.split_seed < 0 else args.split_seed
        return "random_602020", sp_seed
    return "planetoid", args.seed


def _apply_feature_view(args, train_ds, val_ds, test_ds, dataset_info) -> int:
    """Transform g.x in-place across train/val/test according to args.cora_feat or args.feature_view. Returns new node_feat_dim."""
    cora_feat = getattr(args, "cora_feat", "bow")
    dataset_info["feat_part_dims"] = None
    if cora_feat != "bow":
        split_tag, feat_seed = _resolve_cora_llm_split_and_seed(args)
        n_total = sum(g.num_nodes for g in train_ds.graphs)
        fusion = getattr(args, "feat_fusion", "concat")
        feat_t, part_dims = load_cora_feat(
            cora_feat,
            cora_llm_dir=args.cora_llm_dir,
            split_name=split_tag,
            seed=feat_seed,
            expected_nodes=n_total,
            feat_fusion=fusion,
            return_part_dims=True,
        )
        dataset_info["feat_part_dims"] = part_dims
        for g in train_ds.graphs + val_ds.graphs + test_ds.graphs:
            nid = g.n_id.long() if hasattr(g, "n_id") and g.n_id is not None else torch.arange(g.num_nodes)
            g.x = feat_t[nid].clone()
        if args.feature_norm != "none":
            tr_mask = train_ds.graphs[0].y >= 0 if len(train_ds.graphs) == 1 else None
            for g in train_ds.graphs + val_ds.graphs + test_ds.graphs:
                m = (g.y >= 0) if len(train_ds.graphs) == 1 and g is train_ds.graphs[0] else tr_mask
                g.x = _normalize_feature_tensor(g.x, args.feature_norm, m)
        new_dim = int(train_ds.graphs[0].x.size(-1))
        print(f"[cora_feat={cora_feat} fusion={fusion}] node_feat_dim={new_dim} part_dims={part_dims} norm={args.feature_norm}", flush=True)
        return new_dim

    view = args.feature_view
    if view == "bow" and args.feature_norm == "none":
        return int(train_ds.graphs[0].x.size(-1))

    if len(train_ds.graphs) != 1 and view in ("teacher_pred", "tape_orig", "tape_expl", "tape_llm_pred"):
        if view == "teacher_pred":
            raise ValueError("--feature_view teacher_pred expects full-graph Cora (--num_parts 1).")

    if view == "diffused_bow":
        for g in train_ds.graphs + val_ds.graphs + test_ds.graphs:
            g.x = _diffuse_features(g.x, g.edge_index, steps=args.diffuse_steps)
    elif view == "teacher_pred":
        g_tr = train_ds.graphs[0]
        feats_tr = _fit_sgc_teacher_h_pred(
            g_tr.edge_index, g_tr.x, g_tr.y,
            num_classes=int(dataset_info["output_dim"]),
            steps=args.diffuse_steps,
            lr=args.teacher_lr,
            wd=args.teacher_wd,
            epochs=args.teacher_epochs,
            seed=args.seed,
        )
        nid_tr = g_tr.n_id.long() if hasattr(g_tr, "n_id") and g_tr.n_id is not None else torch.arange(g_tr.num_nodes)
        full_feats = torch.zeros(feats_tr.size(0), feats_tr.size(1), dtype=torch.float32)
        full_feats[nid_tr] = feats_tr
        for g in train_ds.graphs + val_ds.graphs + test_ds.graphs:
            nid = g.n_id.long() if hasattr(g, "n_id") and g.n_id is not None else torch.arange(g.num_nodes)
            g.x = full_feats[nid].clone()
    elif view == "struct_motifs":
        for g in train_ds.graphs + val_ds.graphs + test_ds.graphs:
            sx = getattr(g, "struct_x", None)
            if sx is None:
                rwse_k = args.rwse_steps if args.rwse_steps > 0 else 16
                sx, _ = _compute_graph_motifs(
                    g, use_node_motifs=True, rwse_steps=rwse_k, use_edge_motifs=False
                )
            else:
                del g.struct_x
            g.x = sx.float().clone()
    elif view in ("tape_orig", "tape_expl", "tape_llm_pred"):
        fname = {
            "tape_orig": "h_orig.pt",
            "tape_expl": "h_expl.pt",
            "tape_llm_pred": "h_llm_pred.pt",
        }[view]
        path = args.tape_emb_path or os.path.join(args.tape_cache_dir, fname)
        n_total = sum(g.num_nodes for g in train_ds.graphs)
        tape_t = _load_tape_tensor(path, expected_nodes=n_total)
        for g in train_ds.graphs + val_ds.graphs + test_ds.graphs:
            nid = g.n_id.long() if hasattr(g, "n_id") and g.n_id is not None else torch.arange(g.num_nodes)
            g.x = tape_t[nid].clone()

    if args.feature_norm != "none":
        tr_mask = train_ds.graphs[0].y >= 0 if len(train_ds.graphs) == 1 else None
        for g in train_ds.graphs + val_ds.graphs + test_ds.graphs:
            m = (g.y >= 0) if len(train_ds.graphs) == 1 and g is train_ds.graphs[0] else tr_mask
            g.x = _normalize_feature_tensor(g.x, args.feature_norm, m)

    new_dim = int(train_ds.graphs[0].x.size(-1))
    print(f"[feature_view={view}] node_feat_dim={new_dim} norm={args.feature_norm}", flush=True)
    return new_dim


@torch.no_grad()
def collect_split_predictions(model, loader, device, max_hops):
    """Collect (logits, probs, y) across a deterministic val/test loader."""
    model.eval()
    logits_list, y_list = [], []
    for batch in loader:
        pyg_batch, dist_masks, node_masks, path_data = _move_batch_to_device(batch, device, max_hops)
        if path_data is not None:
            pyg_batch.path_data = path_data
        logits, _, _, _ = model(pyg_batch, dist_masks, node_masks)
        logits_list.append(logits.float().detach().cpu())
        y_list.append(pyg_batch.y.view(-1).long().cpu())
    logits_cat = torch.cat(logits_list, dim=0)
    probs_cat = F.softmax(logits_cat, dim=-1)
    y_cat = torch.cat(y_list, dim=0)
    return {"logits": logits_cat, "probs": probs_cat, "y": y_cat}


def build_data_task_model(args):
    """Loaders, task and model from parsed args (shared with the profiler)."""
    loader_seed = 0 if (args.split_mode == "60_20_20" or args.split_file) else args.seed
    train_loader, val_loader, test_loader, train_ds, val_ds, test_ds, dataset_info = get_loaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_dist_masks=True,
        max_hops=args.max_hops,
        dist_mask_workers=args.dist_mask_workers,
        use_lap_pe=args.use_lap_pe,
        lap_pe_dim=args.lap_pe_dim if args.use_lap_pe else 0,
        dataset_name=args.dataset,
        return_info=True,
        subgraph_mode=args.subgraph_mode,
        num_parts=args.num_parts,
        egonet_hops=args.egonet_hops,
        egonet_max_nodes=args.egonet_max_nodes,
        seed=loader_seed,
        use_path_embeddings=args.use_path_embeddings,
        dist_as_index=True,
        normalize_features=args.normalize_features,
        path_ties=args.path_ties,
    )
    dataset_name = dataset_info["name"]

    if args.split_file or args.split_mode == "60_20_20":
        sp_seed = args.seed if args.split_seed < 0 else args.split_seed
        _apply_split_60_20_20(train_ds, val_ds, test_ds, dataset_name, sp_seed, split_file=args.split_file)

    struct_dim, motif_edge_dim = enrich_datasets_with_motifs(
        train_ds, val_ds, test_ds,
        use_node_motifs=args.use_node_motifs,
        rwse_steps=args.rwse_steps,
        use_edge_motifs=args.use_edge_motifs,
    )

    new_feat_dim = _apply_feature_view(args, train_ds, val_ds, test_ds, dataset_info)
    dataset_info["node_feat_dim"] = new_feat_dim
    for ds in (train_ds, val_ds, test_ds):
        if hasattr(ds, "_num_node_features"):
            ds._num_node_features = new_feat_dim
        else:
            ds.num_node_features = new_feat_dim
    if args.feature_view == "struct_motifs":
        struct_dim = 0

    pos_weight = build_pos_or_class_weight(args, dataset_info, train_loader, args.device)

    task = build_task(dataset_name, dataset_info=dataset_info, pos_weight=pos_weight,
                      focal_gamma=0.0, label_smoothing=0.0)
    task.loss_fn = task.loss_fn.to(args.device)
    task.mrr_mode = args.mrr_mode            # link-level tasks only
    task.link_num_neg = args.link_num_neg
    task.link_negatives = args.link_negatives
    if args.link_decoder == "dot_path" and args.mrr_mode != "raw":
        raise ValueError("--link_decoder dot_path requires --mrr_mode raw")

    print(f"[{dataset_name}] task={task.task_type} level={task.level} "
          f"metric={task.metric_name}",
          flush=True)

    edge_dim = motif_edge_dim if motif_edge_dim is not None else dataset_info.get("edge_feat_dim")
    if (motif_edge_dim is None
            and args.continuous_edge_width == "observed"
            and dataset_info["node_encoder"] == "linear"):
        ds = getattr(train_loader.dataset, "pyg_dataset", train_loader.dataset)
        e = getattr(ds[0], "edge_attr", None)
        if e is not None:
            edge_dim = 1 if e.ndim == 1 else int(e.shape[-1])

    model = HopMaskedTransformerModel(
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        ffn_ratio=args.ffn_ratio,
        num_layers=args.num_layers,
        dropout=args.dropout,
        max_hops=args.max_hops,
        hop_mode=args.hop_mode,
        hop_window=args.hop_window,
        hop_file=args.hop_file,
        num_global_heads=args.num_global_heads,
        output_dim=task.output_dim,
        graph_pool=args.graph_pool,
        task_level=task.level,
        dataset_name=dataset_name,
        node_feat_dim=dataset_info.get("node_feat_dim"),
        block_diag_out=args.block_diag_out,
        dynamic_cross_hop=args.dynamic_cross_hop,
        norm_type=args.norm_type,
        mask_type=args.mask_type,
        adj_self_loops=args.adj_self_loops,
        num_post_gat_layers=args.num_post_gat_layers,
        num_gat_heads=args.num_gat_heads,
        use_edge_features=args.use_edge_features,
        edge_feat_dim=edge_dim,
        blend_adj_power=args.blend_adj_power,
        use_edge_bias=args.use_edge_bias,
        multihop_attn=args.multihop_attn,
        multihop_readout=args.multihop_readout,
        multihop_include_global=not args.multihop_no_global,
        embed_dropout=args.embed_dropout,
        use_path_embeddings=args.use_path_embeddings,
        random_global_prob=args.random_global_prob,
        no_random_global=args.no_random_global,
        attn_dropout=args.attn_dropout,
        lap_pe_dim=args.lap_pe_dim if args.use_lap_pe else 0,
        use_degree_emb=args.use_degree_emb,
        use_degree_scaling=args.use_degree_scaling,
        struct_feat_dim=struct_dim,
        init_residual_alpha=args.init_residual_alpha,
        drop_mask_prob=args.drop_mask_prob,
        in_dropout=args.in_dropout,
        qk_norm=args.qk_norm,
        poly_gate=args.poly_gate,
        poly_beta=args.poly_beta,
        sgc_alpha=args.sgc_alpha,
        missing_shell=args.missing_shell,
        shell_beta=args.shell_beta,
        path_gates=args.path_gates,
        path_channels=args.path_channels,
        link_decoder=args.link_decoder,
        path_node_terms=args.path_node_terms,
        linear_head=args.linear_head,
        one_linear=args.one_linear,
        random_mask=args.random_mask,
        one_linear_path=args.one_linear_path,
        one_linear_crosshop=args.one_linear_crosshop,
        head_dropout=args.head_dropout,
        head_norm=args.head_norm,
        final_norm=args.final_norm,
        path_norm=args.path_norm,
        path_ties=args.path_ties,
        path_pool=args.path_pool,
        path_attn_heads=args.path_attn_heads,
        path_rebuild=args.path_rebuild,
        feat_fusion=args.feat_fusion,
        feat_part_dims=dataset_info.get("feat_part_dims"),
    ).to(args.device)
    return train_loader, val_loader, test_loader, dataset_info, task, model


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    os.makedirs(args.save_dir, exist_ok=True)
    (train_loader, val_loader, test_loader, dataset_info, task,
     model) = build_data_task_model(args)
    dataset_name = dataset_info["name"]

    if args.multihop_attn:
        print(f"Multi-hop attention: H×K views, readout={args.multihop_readout}",
              flush=True)
    else:
        print("Head -> hop set assignment:", flush=True)
        for h, s in enumerate(model.head_hop_sets):
            print(f"  head {h}: {'GLOBAL' if s is None else s}", flush=True)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable params: {n_params/1e6:.3f}M", flush=True)

    optimizer, scheduler, plateau_scheduler = build_optimizer_and_schedulers(
        model, args, len(train_loader), task.higher_is_better)
    print(f"lr scheduler: {args.lr_scheduler}"
          + (f" (cosine over {cosine_horizon(args)} epochs, then lr_min)"
             if args.lr_scheduler == "cosine" else ""), flush=True)

    best_val = -float("inf") if task.higher_is_better else float("inf")
    best_test = None
    best_epoch = -1
    epochs_since_improve = 0
    start_epoch = 0

    # Resume from checkpoint
    if args.checkpoint is not None:
        print(f"Loading checkpoint from: {args.checkpoint}", flush=True)
        ckpt = torch.load(args.checkpoint, map_location=args.device)

        model.load_state_dict(ckpt["model"])
        print("  ✓ model weights loaded", flush=True)

        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
            print("  ✓ optimizer state loaded", flush=True)

        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
            print("  ✓ step-scheduler state loaded", flush=True)
        elif "epoch" in ckpt:
            completed_steps = ckpt["epoch"] * len(train_loader)
            for _ in range(completed_steps):
                scheduler.step()
            print(f"  ✓ step-scheduler fast-forwarded ({completed_steps} steps)",
                  flush=True)

        if plateau_scheduler is not None and ckpt.get("plateau_scheduler"):
            plateau_scheduler.load_state_dict(ckpt["plateau_scheduler"])
            print("  ✓ plateau-scheduler state loaded", flush=True)

        if "best_val" in ckpt:
            best_val = ckpt["best_val"]
        if "best_test" in ckpt:
            best_test = ckpt["best_test"]
        if "best_epoch" in ckpt:
            best_epoch = ckpt["best_epoch"]
        if "epochs_since_improve" in ckpt:
            epochs_since_improve = ckpt["epochs_since_improve"]
        if "epoch" in ckpt:
            start_epoch = ckpt["epoch"] + 1

        print(f"  Resuming from epoch {start_epoch} "
              f"(best_val={best_val:.4f} at epoch {best_epoch})", flush=True)

    attn_diagnostics(model, val_loader, args.device, tag=f"start (epoch {start_epoch})",
                     diag_routing=args.diag_routing)

    for epoch in range(start_epoch, args.max_epochs):
        t0 = time.time()
        tr_loss, tr_metric = run_epoch(
            model, train_loader, task, args.device,
            optimizer=optimizer, scheduler=scheduler, grad_clip=args.grad_clip,
            amp=args.amp,
            consistency_weight=args.consistency_weight,
            consistency_temp=args.consistency_temp,
        )
        va_loss, va_metric = run_epoch(model, val_loader, task, args.device,
                                       amp=args.amp)
        if plateau_scheduler is not None:
            plateau_scheduler.step(va_metric)
        te_loss, te_metric = run_epoch(model, test_loader, task, args.device,
                                       amp=args.amp)
        dt = time.time() - t0

        improved = (
            va_metric > best_val if task.higher_is_better else va_metric < best_val
        )
        if improved:
            best_val = va_metric
            best_test = te_metric
            best_epoch = epoch
            epochs_since_improve = 0
            ckpt_path = os.path.join(args.save_dir, f"best_{dataset_name}.pt")
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "plateau_scheduler": (plateau_scheduler.state_dict()
                                          if plateau_scheduler is not None else None),
                    "args": vars(args),
                    "epoch": epoch,
                    "best_val": best_val,
                    "best_test": best_test,
                    "best_epoch": best_epoch,
                    "epochs_since_improve": epochs_since_improve,
                },
                ckpt_path,
            )
        else:
            epochs_since_improve += 1

        ml = task.metric_label
        print(
            f"epoch {epoch:03d} | {dt:5.1f}s | lr {optimizer.param_groups[0]['lr']:.2e} | "
            f"train loss {tr_loss:.4f} {ml} {tr_metric:.4f} | "
            f"val loss {va_loss:.4f} {ml} {va_metric:.4f} | "
            f"test loss {te_loss:.4f} {ml} {te_metric:.4f} | "
            f"best val {best_val:.4f} (epoch {best_epoch}, test {best_test})",
            flush=True,
        )

        if epochs_since_improve >= args.patience:
            print(f"early stopping at epoch {epoch} "
                  f"(no val improvement in {args.patience} epochs)", flush=True)
            break

    print(f"BEST: val {ml} {best_val:.4f} | test {ml} {best_test:.4f} "
          f"(epoch {best_epoch})", flush=True)

    best_path = os.path.join(args.save_dir, f"best_{dataset_name}.pt")
    saved_preds_path = None
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=args.device)["model"])
        attn_diagnostics(model, val_loader, args.device, tag=f"best (epoch {best_epoch})",
                         diag_routing=args.diag_routing)
        if args.save_preds:
            val_p = collect_split_predictions(model, val_loader, args.device, args.max_hops)
            test_p = collect_split_predictions(model, test_loader, args.device, args.max_hops)
            preds_path = os.path.join(args.save_dir, "best_preds.pt")
            torch.save({
                "val_logits": val_p["logits"],
                "val_probs": val_p["probs"],
                "val_y": val_p["y"],
                "test_logits": test_p["logits"],
                "test_probs": test_p["probs"],
                "test_y": test_p["y"],
                "feature_view": args.feature_view,
                "cora_feat": args.cora_feat,
                "feat_fusion": args.feat_fusion,
                "split_mode": args.split_mode,
                "split_file": args.split_file,
                "seed": args.seed,
                "best_epoch": best_epoch,
            }, preds_path)
            saved_preds_path = preds_path
            print(f"[save_preds] Saved predictions -> {preds_path}", flush=True)

    if args.save_result_json:
        split_tag, feat_seed = _resolve_cora_llm_split_and_seed(args)
        os.makedirs(os.path.dirname(os.path.abspath(args.save_result_json)), exist_ok=True)
        res = {
            "model": "HopMasked",
            "cora_feat": args.cora_feat,
            "feat_fusion": args.feat_fusion,
            "split": split_tag,
            "split_seed": int(feat_seed),
            "seed": int(args.seed),
            "feature_dim": int(dataset_info.get("node_feat_dim")),
            "best_val": float(best_val),
            "best_test": float(best_test) if best_test is not None else None,
            "best_epoch": int(best_epoch),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "embed_dropout": float(args.embed_dropout),
            "in_dropout": float(args.in_dropout),
            "in_weight_decay": float(args.in_weight_decay) if args.in_weight_decay is not None else None,
            "dropout": float(args.dropout),
            "sgc_alpha": float(args.sgc_alpha),
            "consistency_weight": float(args.consistency_weight),
            "init_residual_alpha": float(args.init_residual_alpha),
            "drop_mask_prob": float(args.drop_mask_prob),
            "n_params": int(n_params),
            "preds_path": saved_preds_path,
        }
        with open(args.save_result_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"[save_result_json] Saved result -> {args.save_result_json}", flush=True)


if __name__ == "__main__":
    main()

