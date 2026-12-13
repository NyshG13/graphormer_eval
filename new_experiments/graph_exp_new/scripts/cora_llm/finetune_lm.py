"""Step 2 (tape_lm): Fine-tune microsoft/deberta-base on TRAIN NODES ONLY of each
(split, seed) for both TA (title+abstract) and E (GPT explanation) text, then
extract (2708, 768) L2-normalized [CLS] embeddings cached under features/cora_llm/.
"""

from __future__ import annotations

import argparse
import json
import os

import torch
from torch_geometric.datasets import Planetoid

from prepare_cora_tape_finetune import _finetune_one_stream
from scripts.cora_llm.build_features import extract_explanation


def _load_split_indices(split: str, seed: int, pyg, splits_dir: str):
    if split == "planetoid":
        tr = pyg.train_mask.nonzero(as_tuple=False).view(-1)
        va = pyg.val_mask.nonzero(as_tuple=False).view(-1)
        te = pyg.test_mask.nonzero(as_tuple=False).view(-1)
        return tr, va, te
    if split == "random_602020":
        d = torch.load(os.path.join(splits_dir, f"random_602020_s{seed}.pt"),
                       map_location="cpu", weights_only=False)
        return d["idx_tr"], d["idx_va"], d["idx_te"]
    raise ValueError(f"Unknown split: {split}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cora_dir", default="./data/cora_llm")
    p.add_argument("--data_root", default="./data")
    p.add_argument("--out_dir", default="./features/cora_llm")
    p.add_argument("--lm_model", default="microsoft/deberta-base")
    p.add_argument("--splits", nargs="+", default=["planetoid", "random_602020"])
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--skip_lm_finetune", action="store_true", default=False)
    args = p.parse_args()

    if args.skip_lm_finetune:
        print("[tape_lm] --skip_lm_finetune set; skipping DeBERTa fine-tuning.", flush=True)
        return

    os.makedirs(args.out_dir, exist_ok=True)
    rows = [json.loads(ln) for ln in open(os.path.join(args.cora_dir, "cora_text.jsonl"), encoding="utf-8")]
    rows.sort(key=lambda r: int(r["planetoid_idx"]))
    pyg = Planetoid(root=args.data_root, name="Cora")[0]
    y = pyg.y.view(-1).long()
    splits_dir = os.path.join(args.cora_dir, "splits")

    ta_texts = [f"Title: {r['title']}\nAbstract: {r['abstract']}" for r in rows]
    e_texts = [extract_explanation(r["gpt_response"]) for r in rows]

    # Tokenize once lazily only if at least one target file is missing
    tok_cache = {}

    def _get_tok(stream: str):
        if stream not in tok_cache:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(args.lm_model)
            texts = ta_texts if stream == "ta" else e_texts
            enc = tok(texts, padding=True, truncation=True, max_length=args.max_length,
                      return_tensors="pt")
            tok_cache[stream] = (enc["input_ids"], enc["attention_mask"])
        return tok_cache[stream]

    for split in args.splits:
        for s in args.seeds:
            idx_tr, idx_va, idx_te = _load_split_indices(split, s, pyg, splits_dir)
            assert len(set(idx_tr.tolist()) & set(idx_te.tolist())) == 0
            assert len(set(idx_tr.tolist()) & set(idx_va.tolist())) == 0
            for stream in ("ta", "e"):
                out_path = os.path.join(args.out_dir, f"tape_lm_{stream}_{split}_s{s}.pt")
                if os.path.exists(out_path):
                    print(f"[tape_lm] skip {out_path} (exists)", flush=True)
                    continue
                ids, mask = _get_tok(stream)
                emb, _, _, _ = _finetune_one_stream(
                    tag=f"{stream}:{split}_s{s}",
                    model_name=args.lm_model,
                    input_ids=ids,
                    attention_mask=mask,
                    y=y,
                    idx_tr=idx_tr,
                    idx_va=idx_va,
                    idx_te=idx_te,
                    num_classes=7,
                    device=args.device,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    label_smoothing=args.label_smoothing,
                    max_grad_norm=1.0,
                    seed=s,
                )
                torch.save(emb, out_path)
                print(f"[tape_lm] saved {out_path} {tuple(emb.shape)}", flush=True)


if __name__ == "__main__":
    main()
