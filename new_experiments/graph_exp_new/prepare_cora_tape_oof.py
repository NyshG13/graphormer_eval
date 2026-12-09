"""5-Fold Out-of-Fold (OOF) fine-tuned BGE feature generator for Cora Exp 12.

Fixes the two bottlenecks identified in Exp 10/11:
  1) Replaces fp16 DeBERTa [CLS] (which collapsed to 66-80%) with stable
     mean-pooled BAAI/bge-base-en-v1.5 (bf16 if supported else fp32, never fp16),
     selecting checkpoints by lowest validation loss (matching TAPE LMTrainer).
  2) Uses 5-fold stratified cross-fitting strictly inside each 60% training split
     (1,624 nodes -> 5 folds of ~1,299 train / ~325 held-out) so every training
     node gets true out-of-fold embeddings/predictions (zero memorization
     shortcut for downstream GNNs), while val/test average all 5 fold models.

Saves per seed s in --out_dir:
  - h_orig_s{s}.pt         (2708, D) L2-normalized OOF/5-fold-avg TA embeddings
  - h_expl_s{s}.pt         (2708, D) L2-normalized OOF/5-fold-avg EXPL embeddings
  - h_pred_s{s}.pt         (2708, 56) OOF top-3 one-hot + softmax probs (TA & EXPL)
  - lm_orig_preds_s{s}.pt  eval_tape_ensemble-compatible standalone LM predictions
  - lm_expl_preds_s{s}.pt  eval_tape_ensemble-compatible standalone LM predictions
"""

from __future__ import annotations

import argparse
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch_geometric.datasets import Planetoid

from prepare_cora_tape import _align_to_pyg, _load_gpt_responses, _load_tape_cora


class MeanPoolTextClassifier(nn.Module):
    """Mean-pooled Transformer encoder + dropout + linear classifier."""

    def __init__(self, model_name: str, num_classes: int, dropout: float = 0.2):
        super().__init__()
        from transformers import AutoModel
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = int(self.encoder.config.hidden_size)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        emb = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-9)
        logits = self.head(self.drop(emb))
        return emb, logits


def _split_60_20_20(n: int, seed: int):
    rng = np.random.RandomState(seed)
    perm = torch.from_numpy(rng.permutation(n)).long()
    n_tr = int(0.6 * n)
    n_va = int(0.2 * n)
    return perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]


def _stratified_kfold_indices(idx: torch.Tensor, y: torch.Tensor, k: int, seed: int) -> list[torch.Tensor]:
    rng = np.random.RandomState(seed)
    buckets = [[] for _ in range(k)]
    classes = torch.unique(y[idx]).tolist()
    for c in classes:
        cls_idx = idx[y[idx] == c].cpu().numpy().copy()
        rng.shuffle(cls_idx)
        for pos, node in enumerate(cls_idx):
            buckets[pos % k].append(int(node))
    return [torch.tensor(sorted(b), dtype=torch.long) for b in buckets]


def _probs_to_top3_and_probs(probs: torch.Tensor, k: int = 3) -> torch.Tensor:
    n, c = probs.shape
    topk = probs.topk(min(k, c), dim=-1).indices
    oh = torch.zeros(n, min(k, c) * c, dtype=torch.float32)
    rows = torch.arange(n)
    for r in range(min(k, c)):
        oh[rows, r * c + topk[:, r]] = 1.0
    return torch.cat([oh, probs.float()], dim=-1)


@torch.no_grad()
def _infer_subset(model, input_ids, attention_mask, indices, device, batch_size: int = 64, use_bf16: bool = False):
    model.eval()
    embs, logits_list = [], []
    ds = TensorDataset(input_ids[indices], attention_mask[indices])
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    for ids, mask in loader:
        ids = ids.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=use_bf16, dtype=torch.bfloat16):
            emb, logits = model(ids, mask)
        embs.append(F.normalize(emb.float(), p=2, dim=-1).cpu())
        logits_list.append(logits.float().cpu())
    return torch.cat(embs, dim=0), torch.cat(logits_list, dim=0)


def _train_oof_stream(
    tag: str,
    model_name: str,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    y: torch.Tensor,
    idx_tr: torch.Tensor,
    idx_va: torch.Tensor,
    idx_te: torch.Tensor,
    num_classes: int,
    device: str,
    n_folds: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    label_smoothing: float,
    max_grad_norm: float,
    seed: int,
    use_bf16: bool,
):
    from transformers import get_cosine_schedule_with_warmup

    n = int(y.numel())
    folds = _stratified_kfold_indices(idx_tr, y, n_folds, seed=seed * 100 + 7)
    eval_mask = torch.ones(n, dtype=torch.bool)
    eval_mask[idx_tr] = False
    idx_eval = eval_mask.nonzero(as_tuple=False).view(-1)

    oof_embs = torch.zeros(n, 1, dtype=torch.float32)  # resized on first fold
    oof_logits = torch.zeros(n, num_classes, dtype=torch.float32)
    eval_embs_sum = None
    eval_logits_sum = torch.zeros(idx_eval.numel(), num_classes, dtype=torch.float32)

    for k in range(n_folds):
        fold_seed = seed * 10 + k
        torch.manual_seed(fold_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(fold_seed)

        f_oof = folds[k]
        f_tr = torch.cat([folds[j] for j in range(n_folds) if j != k], dim=0)

        model = MeanPoolTextClassifier(model_name, num_classes=num_classes, dropout=0.2).to(device)
        if eval_embs_sum is None:
            hdim = int(model.head.in_features)
            oof_embs = torch.zeros(n, hdim, dtype=torch.float32)
            eval_embs_sum = torch.zeros(idx_eval.numel(), hdim, dtype=torch.float32)

        no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
        grouped = [
            {
                "params": [p for nm, p in model.named_parameters() if not any(nd in nm for nd in no_decay)],
                "weight_decay": weight_decay,
            },
            {
                "params": [p for nm, p in model.named_parameters() if any(nd in nm for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]
        opt = torch.optim.AdamW(grouped, lr=lr)
        tr_ds = TensorDataset(input_ids[f_tr], attention_mask[f_tr], y[f_tr])
        tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
        total_steps = max(1, len(tr_loader) * epochs)
        sched = get_cosine_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)

        best_val_loss = 1e9
        best_state = None
        for ep in range(1, epochs + 1):
            model.train()
            for ids, mask, lbl in tr_loader:
                ids = ids.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                lbl = lbl.to(device, non_blocking=True)
                opt.zero_grad()
                with torch.cuda.amp.autocast(enabled=use_bf16, dtype=torch.bfloat16):
                    _, logits = model(ids, mask)
                    loss = F.cross_entropy(logits.float(), lbl, label_smoothing=label_smoothing)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                opt.step()
                sched.step()

            _, va_logits = _infer_subset(model, input_ids, attention_mask, idx_va, device, use_bf16=use_bf16)
            va_loss = float(F.cross_entropy(va_logits, y[idx_va]).item())
            va_acc = float((va_logits.argmax(-1) == y[idx_va]).float().mean().item())
            if va_loss < best_val_loss:
                best_val_loss = va_loss
                best_state = {nm: p.detach().cpu().clone() for nm, p in model.state_dict().items()}

        model.load_state_dict({nm: p.to(device) for nm, p in best_state.items()})
        f_oof_e, f_oof_l = _infer_subset(model, input_ids, attention_mask, f_oof, device, use_bf16=use_bf16)
        oof_embs[f_oof] = f_oof_e
        oof_logits[f_oof] = f_oof_l
        oof_acc = float((f_oof_l.argmax(-1) == y[f_oof]).float().mean().item())

        f_ev_e, f_ev_l = _infer_subset(model, input_ids, attention_mask, idx_eval, device, use_bf16=use_bf16)
        eval_embs_sum += f_ev_e
        eval_logits_sum += f_ev_l
        print(
            f"[{tag} s={seed} fold={k+1}/{n_folds}] best_val_loss={best_val_loss:.4f} | oof_acc={oof_acc:.4f}",
            flush=True,
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    oof_embs[idx_eval] = F.normalize(eval_embs_sum / float(n_folds), p=2, dim=-1)
    oof_logits[idx_eval] = eval_logits_sum / float(n_folds)
    probs = F.softmax(oof_logits, dim=-1)

    tr_acc = float((oof_logits[idx_tr].argmax(-1) == y[idx_tr]).float().mean().item())
    va_acc = float((oof_logits[idx_va].argmax(-1) == y[idx_va]).float().mean().item())
    te_acc = float((oof_logits[idx_te].argmax(-1) == y[idx_te]).float().mean().item())
    print(
        f"[{tag} s={seed} 5-FOLD ENS] oof_tr={tr_acc:.4f} | val={va_acc:.4f} | test={te_acc:.4f}",
        flush=True,
    )
    return oof_embs, oof_logits, probs, va_acc, te_acc


def _save_best_preds(path: str, logits: torch.Tensor, probs: torch.Tensor, y: torch.Tensor, idx_va, idx_te, view: str, seed: int):
    n = int(y.numel())
    val_y = torch.full((n,), -1, dtype=torch.long)
    val_y[idx_va] = y[idx_va]
    test_y = torch.full((n,), -1, dtype=torch.long)
    test_y[idx_te] = y[idx_te]
    torch.save(
        {
            "val_logits": logits,
            "val_probs": probs,
            "val_y": val_y,
            "test_logits": logits,
            "test_probs": probs,
            "test_y": test_y,
            "feature_view": view,
            "split_mode": "60_20_20",
            "seed": seed,
            "best_epoch": 0,
        },
        path,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tape_repo_dir", required=True)
    p.add_argument("--out_dir", default="./data/Cora/tape_oof_cache")
    p.add_argument("--model_name", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--n_folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--max_length", type=int, default=384)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--overwrite", action="store_true", default=False)
    p.add_argument("--split_dir", default=None,
                   help="Use split_s{seed}.pt from make_tape_splits.py instead of the RandomState split")
    args = p.parse_args()

    from transformers import AutoTokenizer

    os.makedirs(args.out_dir, exist_ok=True)
    use_bf16 = str(args.device).startswith("cuda") and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()
    print(f"[config] model={args.model_name} bf16={use_bf16} folds={args.n_folds} epochs={args.epochs}", flush=True)

    pyg_data = Planetoid(root="./data", name="Cora")[0]
    y = pyg_data.y.view(-1).long()
    num_classes = int(y.max().item()) + 1
    n = int(y.numel())

    tape_data = _load_tape_cora(args.tape_repo_dir)
    perm = _align_to_pyg(tape_data, pyg_data)
    orig_texts = [str(tape_data.raw_texts[int(idx)]) for idx in perm]
    expl_raw, _ = _load_gpt_responses(args.tape_repo_dir, n)
    expl_texts = [expl_raw[int(idx)] for idx in perm]

    tok = AutoTokenizer.from_pretrained(args.model_name)
    enc_orig = tok(orig_texts, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
    enc_expl = tok(expl_texts, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")

    orig_vas, orig_tes, expl_vas, expl_tes = [], [], [], []
    for s in args.seeds:
        p_orig = os.path.join(args.out_dir, f"h_orig_s{s}.pt")
        p_expl = os.path.join(args.out_dir, f"h_expl_s{s}.pt")
        p_pred = os.path.join(args.out_dir, f"h_pred_s{s}.pt")
        p_lm_o = os.path.join(args.out_dir, f"lm_orig_preds_s{s}.pt")
        p_lm_e = os.path.join(args.out_dir, f"lm_expl_preds_s{s}.pt")

        if not args.overwrite and all(os.path.exists(x) for x in (p_orig, p_expl, p_pred, p_lm_o, p_lm_e)):
            print(f"[skip seed {s}] cached OOF embeddings already exist in {args.out_dir}", flush=True)
            continue

        if args.split_dir:
            from cora_splits import load_split_file
            m_tr, m_va, m_te = load_split_file(os.path.join(args.split_dir, f"split_s{s}.pt"), n)
            idx_tr, idx_va, idx_te = (m.nonzero(as_tuple=False).view(-1) for m in (m_tr, m_va, m_te))
            print(f"[split] seed {s}: loaded {args.split_dir}/split_s{s}.pt", flush=True)
        else:
            idx_tr, idx_va, idx_te = _split_60_20_20(n, s)
        h_orig, l_orig, pr_orig, ova, ote = _train_oof_stream(
            "TA", args.model_name, enc_orig["input_ids"], enc_orig["attention_mask"], y,
            idx_tr, idx_va, idx_te, num_classes, args.device, args.n_folds,
            args.epochs, args.batch_size, args.lr, args.weight_decay,
            args.label_smoothing, args.max_grad_norm, s, use_bf16,
        )
        h_expl, l_expl, pr_expl, eva, ete = _train_oof_stream(
            "EXPL", args.model_name, enc_expl["input_ids"], enc_expl["attention_mask"], y,
            idx_tr, idx_va, idx_te, num_classes, args.device, args.n_folds,
            args.epochs, args.batch_size, args.lr, args.weight_decay,
            args.label_smoothing, args.max_grad_norm, s, use_bf16,
        )

        h_pred = torch.cat([
            _probs_to_top3_and_probs(pr_orig, k=3),
            _probs_to_top3_and_probs(pr_expl, k=3),
        ], dim=-1)

        torch.save(h_orig, p_orig)
        torch.save(h_expl, p_expl)
        torch.save(h_pred, p_pred)
        _save_best_preds(p_lm_o, l_orig, pr_orig, y, idx_va, idx_te, "lm_orig", s)
        _save_best_preds(p_lm_e, l_expl, pr_expl, y, idx_va, idx_te, "lm_expl", s)

        orig_vas.append(ova); orig_tes.append(ote)
        expl_vas.append(eva); expl_tes.append(ete)

    if orig_tes:
        print("\n=== Standalone 5-Fold OOF BGE Summary ===", flush=True)
        print(f"TA   val {np.mean(orig_vas):.4f}±{np.std(orig_vas):.4f} | test {np.mean(orig_tes):.4f}±{np.std(orig_tes):.4f}", flush=True)
        print(f"EXPL val {np.mean(expl_vas):.4f}±{np.std(expl_vas):.4f} | test {np.mean(expl_tes):.4f}±{np.std(expl_tes):.4f}", flush=True)


if __name__ == "__main__":
    main()
