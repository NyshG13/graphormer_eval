"""Prepare aligned frozen LLM text & GPT-explanation embeddings for Cora (Path B).

Reads TAPE's Cora raw text (`dataset/cora_orig/cora`) and optional GPT-3.5
responses (`gpt_responses/cora/*.json`) from `--tape_repo_dir`, aligns node
indices 1-to-1 with PyG `Planetoid(root='./data', name='Cora')`, encodes text
with a **frozen** pretrained HuggingFace encoder (zero 60/20/20 leakage), and
saves:
  - h_orig.pt      (2708, D) L2-normalized embeddings of title + abstract
  - h_expl.pt      (2708, D) L2-normalized embeddings of GPT-3.5 explanations
  - h_llm_pred.pt  (2708, 21) top-3 ranked category one-hots parsed from GPT responses

Usage:
  git clone https://github.com/XiaoxinHe/TAPE.git /tmp/TAPE
  # (and download TAPE's cora_orig + gpt_responses/cora into /tmp/TAPE per TAPE README)
  python prepare_cora_tape.py --tape_repo_dir /tmp/TAPE --encoder_name BAAI/bge-base-en-v1.5 --device cuda:0
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid

CORA_CLASSES = [
    "case_based",
    "genetic_algorithms",
    "neural_networks",
    "probabilistic_methods",
    "reinforcement_learning",
    "rule_learning",
    "theory",
]

CORA_ALIASES = {
    "case_based": ["case based", "case-based", "case_based"],
    "genetic_algorithms": ["genetic algorithm", "genetic_algorithms"],
    "neural_networks": ["neural network", "neural_networks"],
    "probabilistic_methods": ["probabilistic method", "probabilistic_methods"],
    "reinforcement_learning": ["reinforcement learning", "reinforcement_learning"],
    "rule_learning": ["rule learning", "rule_learning"],
    "theory": ["theory"],
}


def _load_tape_cora(tape_repo_dir: str):
    """Load TAPE's Cora features, labels, and raw texts from cora_orig (raw McCallum or .pt)."""
    # 1. Raw McCallum directory layout shipped in TAPE's cora_orig.zip
    raw_dirs = [
        os.path.join(tape_repo_dir, "dataset", "cora_orig"),
        os.path.join(tape_repo_dir, "cora_orig"),
        tape_repo_dir,
    ]
    for base in raw_dirs:
        content_path = os.path.join(base, "cora.content")
        papers_path = os.path.join(base, "mccallum", "cora", "papers")
        extr_dir = os.path.join(base, "mccallum", "cora", "extractions")
        if os.path.isfile(content_path) and os.path.isfile(papers_path) and os.path.isdir(extr_dir):
            rows = np.genfromtxt(content_path, dtype=np.dtype(str))
            x = torch.from_numpy(rows[:, 1:-1].astype(np.float32))
            class_map = {
                name: i for i, name in enumerate([
                    "Case_Based", "Genetic_Algorithms", "Neural_Networks",
                    "Probabilistic_Methods", "Reinforcement_Learning",
                    "Rule_Learning", "Theory",
                ])
            }
            y = torch.tensor([class_map[lbl] for lbl in rows[:, -1]], dtype=torch.long)
            cite_ids = rows[:, 0]

            pid_to_fn = {}
            with open(papers_path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    parts = line.rstrip("\r\n").split("\t")
                    if len(parts) >= 2:
                        pid_to_fn[parts[0]] = parts[1].strip()

            raw_texts = []
            for pid in cite_ids:
                fn = pid_to_fn.get(str(pid), "")
                fpath = os.path.join(extr_dir, fn) if fn else ""
                ti, ab = "", ""
                if fpath and os.path.isfile(fpath):
                    with open(fpath, encoding="utf-8", errors="replace") as ef:
                        for line in ef.read().splitlines():
                            if "Title:" in line:
                                ti = line
                            if "Abstract:" in line:
                                ab = line
                raw_texts.append((ti + "\n" + ab).strip())

            print(f"[load] Loaded raw TAPE cora_orig from {base} ({len(raw_texts)} nodes)", flush=True)
            from types import SimpleNamespace
            return SimpleNamespace(x=x, y=y, raw_texts=raw_texts)

    # 2. Fallback: serialized PyG Data object
    candidates = [
        os.path.join(tape_repo_dir, "dataset", "cora_orig", "cora"),
        os.path.join(tape_repo_dir, "dataset", "cora_orig", "cora.pt"),
        os.path.join(tape_repo_dir, "cora_orig", "cora"),
        os.path.join(tape_repo_dir, "cora"),
    ]
    for c in candidates:
        if os.path.isfile(c):
            data = torch.load(c, map_location="cpu", weights_only=False) \
                if "weights_only" in torch.load.__code__.co_varnames else torch.load(c, map_location="cpu")
            raw_attr = getattr(data, "raw_texts", None) or getattr(data, "raw_text", None)
            if raw_attr is None:
                raise RuntimeError(f"No raw_texts/raw_text field found in {c}")
            from types import SimpleNamespace
            return SimpleNamespace(x=getattr(data, "x", None), y=getattr(data, "y", None), raw_texts=raw_attr)

    raise FileNotFoundError(
        f"Could not find TAPE cora_orig under {tape_repo_dir} "
        "(expected cora.content + mccallum/cora/papers or serialized cora/.pt)."
    )


def _align_to_pyg(tape_data, pyg_data) -> np.ndarray:
    """Return perm such that tape_node[perm[i]] == pyg_node[i]."""
    n = pyg_data.num_nodes
    if hasattr(tape_data, "x") and tape_data.x is not None and tape_data.x.shape == pyg_data.x.shape:
        tx = (tape_data.x > 0).cpu().numpy().astype(np.uint8)
        px = (pyg_data.x > 0).cpu().numpy().astype(np.uint8)
        ty = tape_data.y.view(-1).cpu().numpy()
        py = pyg_data.y.view(-1).cpu().numpy()
        if np.array_equal(tx, px) and np.array_equal(ty, py):
            print("[align] TAPE and PyG node orderings match identically.", flush=True)
            return np.arange(n, dtype=np.int64)
        # Match by (BoW bytes, label) hash
        t_map = {}
        for i in range(n):
            key = (tx[i].tobytes(), int(ty[i]))
            t_map.setdefault(key, []).append(i)
        perm = np.zeros(n, dtype=np.int64)
        for j in range(n):
            key = (px[j].tobytes(), int(py[j]))
            hits = t_map.get(key)
            if not hits:
                raise RuntimeError(f"Failed BoW alignment at PyG node {j}")
            perm[j] = hits.pop(0)
        print("[align] Re-aligned TAPE nodes to PyG ordering via BoW+label match.", flush=True)
        return perm
    print("[align] WARNING: TAPE data lacked .x; assuming identical node ordering to PyG.",
          flush=True)
    return np.arange(n, dtype=np.int64)


def _encode_texts(texts: list[str], encoder_name: str, device: str, batch_size: int = 64) -> torch.Tensor:
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(encoder_name)
    model = AutoModel.from_pretrained(encoder_name).to(device)
    model.eval()
    is_e5 = "e5" in encoder_name.lower()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_txt = [("passage: " + t if is_e5 else t) for t in texts[i:i + batch_size]]
            enc = tok(batch_txt, padding=True, truncation=True, max_length=512,
                      return_tensors="pt").to(device)
            res = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = (res * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-9)
            emb = F.normalize(emb, p=2, dim=-1).cpu()
            out.append(emb)
    return torch.cat(out, dim=0)


def _parse_top3_classes(text: str) -> list[int]:
    low = text.lower()
    hits = []
    for cls_idx, cls_name in enumerate(CORA_CLASSES):
        best_pos = None
        for alias in CORA_ALIASES[cls_name]:
            pos = low.find(alias)
            if pos != -1 and (best_pos is None or pos < best_pos):
                best_pos = pos
        if best_pos is not None:
            hits.append((best_pos, cls_idx))
    hits.sort()
    return [c for _, c in hits[:3]]


def _load_gpt_responses(tape_repo_dir: str, n_nodes: int) -> tuple[list[str], torch.Tensor]:
    candidates = [
        os.path.join(tape_repo_dir, "gpt_responses", "Cora"),
        os.path.join(tape_repo_dir, "gpt_responses", "cora"),
        os.path.join(tape_repo_dir, "dataset", "cora_gpt"),
        os.path.join(tape_repo_dir, "cora_gpt"),
    ]
    gpt_dir = next((c for c in candidates if os.path.isdir(c)), None)
    if gpt_dir is None:
        raise FileNotFoundError(f"Could not find TAPE gpt_responses/Cora dir under {tape_repo_dir}")

    expl_texts = []
    top3_oh = torch.zeros(n_nodes, 3 * len(CORA_CLASSES), dtype=torch.float32)
    found = 0
    for i in range(n_nodes):
        p = os.path.join(gpt_dir, f"{i}.json")
        if not os.path.exists(p):
            p = os.path.join(gpt_dir, f"{i}.txt")
        if not os.path.exists(p):
            expl_texts.append("")
            continue
        found += 1
        raw = open(p, encoding="utf-8", errors="replace").read()
        try:
            obj = json.loads(raw)
            txt = obj["choices"][0]["message"]["content"]
        except Exception:
            txt = raw
        expl_texts.append(txt)
        ranked = _parse_top3_classes(txt)
        for r, cls_idx in enumerate(ranked):
            top3_oh[i, r * len(CORA_CLASSES) + cls_idx] = 1.0
    print(f"[gpt] Loaded {found}/{n_nodes} GPT response files from {gpt_dir}", flush=True)
    return expl_texts, top3_oh


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tape_repo_dir", required=True, help="Path to cloned XiaoxinHe/TAPE repo")
    p.add_argument("--out_dir", default="./data/Cora/tape_cache")
    p.add_argument("--encoder_name", default="BAAI/bge-base-en-v1.5",
                   help="Frozen HF encoder (e.g. BAAI/bge-base-en-v1.5, intfloat/e5-large-v2, "
                        "sentence-transformers/all-MiniLM-L6-v2)")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--skip_gpt", action="store_true", default=False)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    pyg_data = Planetoid(root="./data", name="Cora")[0]
    tape_data = _load_tape_cora(args.tape_repo_dir)

    perm = _align_to_pyg(tape_data, pyg_data)
    orig_texts = [str(tape_data.raw_texts[int(idx)]) for idx in perm]

    print(f"Encoding {len(orig_texts)} raw texts with frozen {args.encoder_name}...", flush=True)
    h_orig = _encode_texts(orig_texts, args.encoder_name, args.device, args.batch_size)
    torch.save(h_orig, os.path.join(args.out_dir, "h_orig.pt"))
    print(f"Saved h_orig.pt {tuple(h_orig.shape)}", flush=True)

    if not args.skip_gpt:
        expl_raw, llm_pred_raw = _load_gpt_responses(args.tape_repo_dir, pyg_data.num_nodes)
        expl_texts = [expl_raw[int(idx)] for idx in perm]
        h_llm_pred = llm_pred_raw[torch.from_numpy(perm).long()]
        print(f"Encoding {len(expl_texts)} GPT explanations with frozen {args.encoder_name}...", flush=True)
        h_expl = _encode_texts(expl_texts, args.encoder_name, args.device, args.batch_size)
        torch.save(h_expl, os.path.join(args.out_dir, "h_expl.pt"))
        torch.save(h_llm_pred, os.path.join(args.out_dir, "h_llm_pred.pt"))
        print(f"Saved h_expl.pt {tuple(h_expl.shape)} and h_llm_pred.pt {tuple(h_llm_pred.shape)}",
              flush=True)


if __name__ == "__main__":
    main()
