"""Step 2: Build frozen-LM and LLM-prediction node features for Cora.

Reads data/cora_llm/cora_text.jsonl + data/cora_llm/perm.pt (PyG Planetoid order)
and caches under features/cora_llm/ (skips existing files):
  - ta_e5.pt      (2708, 1024)  "query: Title: ...\\nAbstract: ..." -> e5-large-v2
  - ta_minilm.pt  (2708, 384)   "Title: ...\\nAbstract: ..." -> all-MiniLM-L6-v2
  - e_e5.pt       (2708, 1024)  explanation part of GPT response -> e5-large-v2
  - p.pt          (2708, 21)    top-3 ranked predictions one-hot (7 classes x 3 ranks)

Also logs parse failures and LLM zero-shot top-1 accuracy on Planetoid test
and the 10 random_602020 test splits to results/cora_llm/llm_zeroshot.json.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid


# Canonical TAPE class order (corresponds to _load_tape_cora class_map 0..6)
CORA_CLASS_NAMES = [
    "Case_Based",
    "Genetic_Algorithms",
    "Neural_Networks",
    "Probabilistic_Methods",
    "Reinforcement_Learning",
    "Rule_Learning",
    "Theory",
]

CORA_ALIASES = {
    0: ["case based", "case-based", "case_based", "case based reasoning"],
    1: ["genetic algorithms", "genetic algorithm", "genetic_algorithms"],
    2: ["neural networks", "neural network", "neural_networks"],
    3: ["probabilistic methods", "probabilistic method", "probabilistic_methods"],
    4: ["reinforcement learning", "reinforcement_learning"],
    5: ["rule learning", "rule_learning"],
    6: ["theory", "theoretical"],
}

# Fallback PyG Planetoid label map derived from unique Cora class counts:
# PyG counts [351, 217, 418, 818, 426, 298, 180] vs McCallum counts:
# Case_Based=298(5), Genetic_Algorithms=418(2), Neural_Networks=818(3),
# Probabilistic_Methods=426(4), Reinforcement_Learning=217(1), Rule_Learning=180(6), Theory=351(0).
DEFAULT_TAPE_TO_PYG_LABEL = {0: 5, 1: 2, 2: 3, 3: 4, 4: 1, 5: 6, 6: 0}


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def extract_explanation(gpt_response: str) -> str:
    """Extract the explanation portion of a TAPE GPT response."""
    txt = str(gpt_response or "").strip()
    if not txt:
        return ""
    m = re.search(r"(?im)^(?:explanation|reason|reasoning|justification|analysis)\s*:\s*", txt)
    if m:
        expl = txt[m.end():].strip()
        if expl:
            return expl
    # Otherwise strip leading Answer/Prediction/numbered-rank lines
    lines = txt.splitlines()
    kept = []
    past_header = False
    for ln in lines:
        s = ln.strip()
        if not s:
            if kept:
                kept.append("")
            continue
        if not past_header and (
            re.match(r"^(?:answer|prediction|category|categories|top[- ]?3)\s*:", s, re.I)
            or (re.match(r"^(?:\d+[.)]|[-*])\s*", s) and len(s.split()) <= 6)
        ):
            continue
        past_header = True
        kept.append(s)
    out = "\n".join(kept).strip()
    return out if out else txt


def parse_ranked_predictions(text: str, top_k: int = 3) -> Tuple[List[int], bool]:
    """Parse top-k ranked Cora classes (0..6 in canonical CORA_CLASS_NAMES order).

    Cascade:
      1) Exact match (numbered rank lines / aliases, ordered by first mention)
      2) Edit-distance fallback against the 7 canonical class names
      3) First-mention order over remaining matches
    Returns (ranked_class_ids, parse_failed) where parse_failed is True if no
    class matched at all.
    """
    low = re.sub(r"[_-]+", " ", str(text or "").lower())
    low = re.sub(r"\s+", " ", low).strip()
    if not low:
        return [], True

    # 1. Exact alias matching ordered by first mention in text (check header/prediction first)
    hits: List[Tuple[int, int]] = []
    for cls_id, aliases in CORA_ALIASES.items():
        best_pos: Optional[int] = None
        for al in aliases:
            al_norm = re.sub(r"[_-]+", " ", al.lower())
            # Match whole-word / boundary where possible
            m = re.search(r"(?<![a-z])" + re.escape(al_norm) + r"(?![a-z])", low)
            if m is not None and (best_pos is None or m.start() < best_pos):
                best_pos = m.start()
        if best_pos is not None:
            hits.append((best_pos, cls_id))
    hits.sort(key=lambda x: x[0])
    ranked = [c for _, c in hits]

    # 2. Edit-distance fallback if fewer than top_k classes found (especially when 0 exact matches)
    if len(ranked) < top_k:
        canon_norm = [c.replace("_", " ").lower() for c in CORA_CLASS_NAMES]
        # Candidate chunks: lines, comma/semicolon-separated segments, and 1-2 word windows
        raw_lines = [ln.strip() for ln in str(text).splitlines() if ln.strip()]
        chunks: List[Tuple[int, str]] = []
        offset = 0
        for ln in raw_lines[:8]:
            clean_ln = re.sub(r"^(?:answer|prediction|category|\d+[.)]|[-*])\s*:?\s*", "", ln.lower())
            for seg in re.split(r"[,;/]", clean_ln):
                seg = re.sub(r"[^a-z\s]", " ", seg)
                seg = re.sub(r"\s+", " ", seg).strip()
                if seg:
                    chunks.append((offset, seg))
                words = seg.split()
                for wlen in (1, 2, 3):
                    for wi in range(max(0, len(words) - wlen + 1)):
                        chunks.append((offset + wi, " ".join(words[wi:wi + wlen])))
            offset += len(ln) + 1

        best_per_cls: Dict[int, Tuple[int, float]] = {}
        for pos, ch in chunks:
            if len(ch) < 4:
                continue
            for cls_id, cname in enumerate(canon_norm):
                if cls_id in ranked:
                    continue
                d = levenshtein(ch, cname)
                max_len = max(len(ch), len(cname))
                if d <= max(2, int(0.30 * max_len)):
                    ratio = d / max_len
                    prev = best_per_cls.get(cls_id)
                    if prev is None or ratio < prev[1] or (ratio == prev[1] and pos < prev[0]):
                        best_per_cls[cls_id] = (pos, ratio)
        for cls_id, _ in sorted(best_per_cls.items(), key=lambda kv: (kv[1][0], kv[1][1])):
            ranked.append(cls_id)
            if len(ranked) >= top_k:
                break

    parse_failed = len(ranked) == 0
    return ranked[:top_k], parse_failed


def encode_texts(texts: List[str], model_name: str, device: str, batch_size: int = 32) -> torch.Tensor:
    """Mean-pool + L2-normalize text embeddings with a frozen HuggingFace encoder."""
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_txt = texts[i:i + batch_size]
            enc = tok(batch_txt, padding=True, truncation=True, max_length=512,
                      return_tensors="pt").to(device)
            res = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = (res * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-9)
            emb = F.normalize(emb, p=2, dim=-1).cpu().float()
            out.append(emb)
    return torch.cat(out, dim=0)


def build_prediction_tensor(
    gpt_responses: List[str],
    label_map: Dict[int, int],
    num_classes: int = 7,
    top_k: int = 3,
) -> Tuple[torch.Tensor, int, int, torch.Tensor]:
    """Return (p_21d, n_parse_failures, n_partial, top1_pyg_pred)."""
    n = len(gpt_responses)
    p = torch.zeros(n, top_k * num_classes, dtype=torch.float32)
    top1 = torch.full((n,), -1, dtype=torch.long)
    n_fail = 0
    n_partial = 0
    for i, resp in enumerate(gpt_responses):
        ranked, failed = parse_ranked_predictions(resp, top_k=top_k)
        if failed:
            n_fail += 1
        elif len(ranked) < top_k:
            n_partial += 1
        mapped = [label_map[c] for c in ranked]
        if mapped:
            top1[i] = mapped[0]
        for r, cls_pyg in enumerate(mapped):
            p[i, r * num_classes + cls_pyg] = 1.0
    return p, n_fail, n_partial, top1


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cora_dir", default="./data/cora_llm")
    p.add_argument("--data_root", default="./data")
    p.add_argument("--out_dir", default="./features/cora_llm")
    p.add_argument("--results_dir", default="./results/cora_llm")
    p.add_argument("--e5_model", default="intfloat/e5-large-v2")
    p.add_argument("--minilm_model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch_size", type=int, default=32)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    jsonl_path = os.path.join(args.cora_dir, "cora_text.jsonl")
    perm_path = os.path.join(args.cora_dir, "perm.pt")
    rows = [json.loads(ln) for ln in open(jsonl_path, encoding="utf-8")]
    rows.sort(key=lambda r: int(r["planetoid_idx"]))
    perm_obj = torch.load(perm_path, map_location="cpu", weights_only=False)
    label_map = {int(k): int(v) for k, v in perm_obj.get("label_map", DEFAULT_TAPE_TO_PYG_LABEL).items()}

    ta_e5_texts = [f"query: Title: {r['title']}\nAbstract: {r['abstract']}" for r in rows]
    ta_plain_texts = [f"Title: {r['title']}\nAbstract: {r['abstract']}" for r in rows]
    expl_texts = [extract_explanation(r["gpt_response"]) for r in rows]
    e_e5_texts = [f"query: {t}" for t in expl_texts]

    def _build_if_missing(fname, texts, model_name):
        path = os.path.join(args.out_dir, fname)
        if os.path.exists(path):
            print(f"[features] skip {fname} (exists)", flush=True)
            return torch.load(path, map_location="cpu")
        emb = encode_texts(texts, model_name, args.device, args.batch_size)
        torch.save(emb, path)
        print(f"[features] saved {path} {tuple(emb.shape)}", flush=True)
        return emb

    _build_if_missing("ta_e5.pt", ta_e5_texts, args.e5_model)
    _build_if_missing("ta_minilm.pt", ta_plain_texts, args.minilm_model)
    _build_if_missing("e_e5.pt", e_e5_texts, args.e5_model)

    p_path = os.path.join(args.out_dir, "p.pt")
    zs_path = os.path.join(args.results_dir, "llm_zeroshot.json")
    if not (os.path.exists(p_path) and os.path.exists(zs_path)):
        p_mat, n_fail, n_partial, top1 = build_prediction_tensor(
            [r["gpt_response"] for r in rows], label_map=label_map,
        )
        torch.save(p_mat, p_path)
        pyg = Planetoid(root=args.data_root, name="Cora")[0]
        y = pyg.y.view(-1).long()
        all_acc = float((top1 == y).float().mean().item())
        pl_acc = float((top1[pyg.test_mask] == y[pyg.test_mask]).float().mean().item())
        r60_accs = []
        splits_dir = os.path.join(args.cora_dir, "splits")
        for s in range(10):
            sp = os.path.join(splits_dir, f"random_602020_s{s}.pt")
            if os.path.exists(sp):
                te = torch.load(sp, map_location="cpu", weights_only=False)["idx_te"]
                r60_accs.append(float((top1[te] == y[te]).float().mean().item()))
        zs = {
            "n_nodes": len(rows),
            "n_parse_failures": n_fail,
            "n_partial_top3": n_partial,
            "all_acc": all_acc,
            "planetoid_test_acc": pl_acc,
            "random_602020_test_accs": r60_accs,
            "random_602020_test_acc_mean": float(np.mean(r60_accs)) if r60_accs else None,
            "random_602020_test_acc_std": float(np.std(r60_accs, ddof=1)) if len(r60_accs) > 1 else 0.0,
        }
        with open(zs_path, "w", encoding="utf-8") as f:
            json.dump(zs, f, indent=2)
        print(
            f"[features] saved {p_path} {tuple(p_mat.shape)} | parse_failures={n_fail} "
            f"| zero-shot planetoid={pl_acc:.4f}"
            + (f" random_602020={zs['random_602020_test_acc_mean']:.4f}" if r60_accs else ""),
            flush=True,
        )
    else:
        print("[features] skip p.pt and llm_zeroshot.json (exist)", flush=True)


if __name__ == "__main__":
    main()
