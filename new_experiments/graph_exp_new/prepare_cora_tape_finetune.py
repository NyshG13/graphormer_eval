"""Per-split fine-tuned DeBERTa-base feature generator for Cora Exp 10 & Exp 11.

Fine-tunes a pretrained encoder (default: microsoft/deberta-base) strictly on
each 60/20/20 training split (--seeds 0..4, matching train_cora_tape.py's exact
RandomState(seed) split) on both:
  1) orig: raw paper titles + abstracts (TA)
  2) expl: GPT-3.5 explanation responses (E)

For each seed s, saves aligned (2708, D) tensors in PyG Planetoid("Cora") order:
  - h_orig_s{s}.pt  (2708, 768) L2-normalized [CLS] embeddings from TA DeBERTa
  - h_expl_s{s}.pt  (2708, 768) L2-normalized [CLS] embeddings from E DeBERTa
  - h_pred_s{s}.pt  (2708, 56)  top-3 one-hot + softmax probs from both TA & E LMs

PyTorch 1.13.1 + transformers==4.38.2 compatible (no SentencePiece needed for
microsoft/deberta-base). Zero test/val leakage across splits.

Usage:
  CUDA_VISIBLE_DEVICES=0 python prepare_cora_tape_finetune.py \
      --tape_repo_dir /tmp/TAPE --out_dir ./data/Cora/tape_finetune_cache \
      --seeds 0 1 2 3 4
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

from prepare_cora_tape import (
    _align_to_pyg,
    _load_gpt_responses,
    _load_tape_cora,
    _map_labels_by_count,
)


class DebertaTextClassifier(nn.Module):
    """Lightweight [CLS] classifier around a pretrained Transformer encoder."""

    def __init__(self, model_name: str, num_classes: int, dropout: float = 0.2):
        super().__init__()
        from transformers import AutoModel
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = int(self.encoder.config.hidden_size)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_emb = out.last_hidden_state[:, 0]
        logits = self.head(self.drop(cls_emb))
        return cls_emb, logits


def _split_60_20_20(n: int, seed: int):
    rng = np.random.RandomState(seed)
    perm = torch.from_numpy(rng.permutation(n)).long()
    n_tr = int(0.6 * n)
    n_va = int(0.2 * n)
    return perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]


def _probs_to_top3_and_probs(probs: torch.Tensor, k: int = 3) -> torch.Tensor:
    n, c = probs.shape
    topk = probs.topk(min(k, c), dim=-1).indices
    oh = torch.zeros(n, min(k, c) * c, dtype=torch.float32)
    rows = torch.arange(n)
    for r in range(min(k, c)):
        oh[rows, r * c + topk[:, r]] = 1.0
    return torch.cat([oh, probs.float()], dim=-1)


@torch.no_grad()
def _extract_all(model, input_ids, attention_mask, device, batch_size: int = 64, use_amp: bool = True):
    model.eval()
    embs, logits_list = [], []
    ds = TensorDataset(input_ids, attention_mask)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    for ids, mask in loader:
        ids = ids.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            emb, logits = model(ids, mask)
        emb = F.normalize(emb.float(), p=2, dim=-1).cpu()
        embs.append(emb)
        logits_list.append(logits.float().cpu())
    return torch.cat(embs, dim=0), torch.cat(logits_list, dim=0)


def _finetune_one_stream(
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
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    label_smoothing: float,
    max_grad_norm: float,
    seed: int,
):
    from transformers import get_linear_schedule_with_warmup

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = DebertaTextClassifier(model_name, num_classes=num_classes).to(device)
    use_amp = str(device).startswith("cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    grouped = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    opt = torch.optim.AdamW(grouped, lr=lr)

    tr_ds = TensorDataset(input_ids[idx_tr], attention_mask[idx_tr], y[idx_tr])
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
    total_steps = max(1, len(tr_loader) * epochs)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)

    best_val = -1.0
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for ids, mask, lbl in tr_loader:
            ids = ids.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            lbl = lbl.to(device, non_blocking=True)
            opt.zero_grad()
            with torch.cuda.amp.autocast(enabled=use_amp):
                _, logits = model(ids, mask)
                loss = F.cross_entropy(logits, lbl, label_smoothing=label_smoothing)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += float(loss.item())

        _, all_logits = _extract_all(model, input_ids, attention_mask, device, batch_size=64, use_amp=use_amp)
        va_acc = float((all_logits[idx_va].argmax(-1) == y[idx_va]).float().mean().item())
        te_acc = float((all_logits[idx_te].argmax(-1) == y[idx_te]).float().mean().item())
        print(
            f"[{tag} s={seed}] ep {ep}/{epochs} | loss={loss_sum/max(len(tr_loader),1):.4f} "
            f"| val={va_acc:.4f} | test={te_acc:.4f}",
            flush=True,
        )
        if va_acc >= best_val:
            best_val = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    embs, all_logits = _extract_all(model, input_ids, attention_mask, device, batch_size=64, use_amp=use_amp)
    probs = F.softmax(all_logits, dim=-1)
    va_acc = float((probs[idx_va].argmax(-1) == y[idx_va]).float().mean().item())
    te_acc = float((probs[idx_te].argmax(-1) == y[idx_te]).float().mean().item())
    print(f"[{tag} s={seed} BEST] val={va_acc:.4f} | test={te_acc:.4f}", flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return embs, probs, va_acc, te_acc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tape_repo_dir", required=True, help="Path to TAPE repo dir (with cora_orig & gpt_responses/Cora)")
    p.add_argument("--out_dir", default="./data/Cora/tape_finetune_cache")
    p.add_argument("--model_name", default="microsoft/deberta-base")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--overwrite", action="store_true", default=False)
    args = p.parse_args()

    from transformers import AutoTokenizer

    os.makedirs(args.out_dir, exist_ok=True)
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
        p_lm = os.path.join(args.out_dir, f"lm_probs_s{s}.pt")

        if not args.overwrite and all(os.path.exists(x) for x in (p_orig, p_expl, p_pred)):
            print(f"[skip seed {s}] cached embeddings already exist in {args.out_dir}", flush=True)
            continue

        idx_tr, idx_va, idx_te = _split_60_20_20(n, s)
        h_orig, probs_orig, ova, ote = _finetune_one_stream(
            "TA", args.model_name, enc_orig["input_ids"], enc_orig["attention_mask"], y,
            idx_tr, idx_va, idx_te, num_classes, args.device, args.epochs, args.batch_size,
            args.lr, args.weight_decay, args.label_smoothing, args.max_grad_norm, s,
        )
        h_expl, probs_expl, eva, ete = _finetune_one_stream(
            "EXPL", args.model_name, enc_expl["input_ids"], enc_expl["attention_mask"], y,
            idx_tr, idx_va, idx_te, num_classes, args.device, args.epochs, args.batch_size,
            args.lr, args.weight_decay, args.label_smoothing, args.max_grad_norm, s,
        )

        h_pred = torch.cat([
            _probs_to_top3_and_probs(probs_orig, k=3),
            _probs_to_top3_and_probs(probs_expl, k=3),
        ], dim=-1)

        torch.save(h_orig, p_orig)
        torch.save(h_expl, p_expl)
        torch.save(h_pred, p_pred)
        torch.save({
            "probs_orig": probs_orig,
            "probs_expl": probs_expl,
            "idx_va": idx_va,
            "idx_te": idx_te,
            "y": y,
        }, p_lm)

        orig_vas.append(ova); orig_tes.append(ote)
        expl_vas.append(eva); expl_tes.append(ete)

    if orig_tes:
        print("\n=== Standalone Fine-Tuned DeBERTa Summary ===", flush=True)
        print(f"TA   val {np.mean(orig_vas):.4f}±{np.std(orig_vas):.4f} | test {np.mean(orig_tes):.4f}±{np.std(orig_tes):.4f}", flush=True)
        print(f"EXPL val {np.mean(expl_vas):.4f}±{np.std(expl_vas):.4f} | test {np.mean(expl_tes):.4f}±{np.std(expl_tes):.4f}", flush=True)


if __name__ == "__main__":
    main()
