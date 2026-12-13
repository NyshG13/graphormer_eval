"""Step 2 (KEA): Knowledge-Enhanced Augmentation (KEA-S, Chen et al. SIGKDD Explorations'24).

Prompt (zero ground-truth labels):
  "list the technical terms in this paper relevant to these AI sub-areas:
   <7 classes>, each with a 1-2 sentence description. Do not predict a category."

Backend selected by env var LLM_BACKEND = {none, hf, api}:
  none : skip KEA with a warning (writes results/cora_llm/kea_status.json).
  hf   : local instruct model on VM GPU (env LLM_MODEL), batched, temperature=0.
  api  : OpenAI-compatible endpoint (env LLM_API_BASE / OPENAI_BASE_URL,
         LLM_API_KEY / OPENAI_API_KEY, LLM_MODEL), temperature=0.

Saves a resumable jsonl cache (data/cora_llm/kea_responses.jsonl) and encodes as
KEA-S: each term description is encoded separately with frozen e5-large-v2 and
averaged per paper -> features/cora_llm/kea_desc_e5.pt (2708, 1024), which
--cora_feat kea_e5 concatenates with ta_e5 before build_node_encoder.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from typing import List

import torch
import torch.nn.functional as F

from scripts.cora_llm.build_features import encode_texts


KEA_SUBAREAS = (
    "Case-Based Reasoning, Genetic Algorithms, Neural Networks, "
    "Probabilistic Methods, Reinforcement Learning, Rule Learning, Theory"
)


def build_kea_prompt(title: str, abstract: str) -> str:
    return (
        f"list the technical terms in this paper relevant to these AI sub-areas: "
        f"{KEA_SUBAREAS}, each with a 1-2 sentence description. "
        f"Do not predict a category.\n\nTitle: {title}\nAbstract: {abstract}"
    )


def parse_kea_descriptions(response: str) -> List[str]:
    """Extract individual term+description entries for KEA-S separate encoding."""
    txt = str(response or "").strip()
    if not txt:
        return [""]
    entries = []
    for ln in txt.splitlines():
        s = ln.strip()
        if not s:
            continue
        s = re.sub(r"^(?:\d+[.)]|[-*•])\s*", "", s).strip()
        if len(s) >= 8:
            entries.append(s)
    return entries if entries else [txt]


def _generate_hf(
    prompts: List[str],
    model_id: str,
    batch_size: int,
    device: str = "cuda:0" if torch.cuda.is_available() else "cpu",
) -> List[str]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if str(device).startswith("cuda") and torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device)
    model.eval()
    outputs: List[str] = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        msgs = [[{"role": "user", "content": pr}] for pr in batch]
        if hasattr(tok, "apply_chat_template") and tok.chat_template is not None:
            formatted = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                         for m in msgs]
        else:
            formatted = batch
        enc = tok(formatted, return_tensors="pt", padding=True, truncation=True,
                  max_length=1024).to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **enc, max_new_tokens=384, do_sample=False, temperature=None, top_p=None,
                pad_token_id=tok.pad_token_id,
            )
        prompt_len = enc["input_ids"].shape[1]
        for row in gen:
            outputs.append(tok.decode(row[prompt_len:], skip_special_tokens=True).strip())
        if (i // batch_size) % 10 == 0:
            print(f"[kea hf] generated {min(i + batch_size, len(prompts))}/{len(prompts)}", flush=True)
    return outputs


def _generate_api(prompts: List[str], model_id: str, base_url: str, api_key: str) -> List[str]:
    import urllib.request

    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    outputs = []
    for idx, pr in enumerate(prompts):
        body = json.dumps({
            "model": model_id,
            "temperature": 0.0,
            "max_tokens": 384,
            "messages": [{"role": "user", "content": pr}],
        }).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=120) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
        outputs.append(obj["choices"][0]["message"]["content"].strip())
        if (idx + 1) % 100 == 0:
            print(f"[kea api] generated {idx + 1}/{len(prompts)}", flush=True)
    return outputs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cora_dir", default="./data/cora_llm")
    p.add_argument("--out_dir", default="./features/cora_llm")
    p.add_argument("--results_dir", default="./results/cora_llm")
    p.add_argument("--e5_model", default="intfloat/e5-large-v2")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--gen_batch_size", type=int, default=16)
    p.add_argument("--enc_batch_size", type=int, default=64)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)
    backend = os.environ.get("LLM_BACKEND", "none").strip().lower()
    model_id = os.environ.get("LLM_MODEL", "")
    status_path = os.path.join(args.results_dir, "kea_status.json")
    out_pt = os.path.join(args.out_dir, "kea_desc_e5.pt")

    if backend == "none":
        print("WARNING: LLM_BACKEND=none; skipping KEA feature generation.", flush=True)
        with open(status_path, "w", encoding="utf-8") as f:
            json.dump({"status": "skipped", "backend": "none", "model": None}, f, indent=2)
        return
    if backend not in ("hf", "api"):
        raise ValueError(f"LLM_BACKEND must be none|hf|api, got {backend!r}")
    if not model_id:
        raise RuntimeError(f"LLM_BACKEND={backend} requires LLM_MODEL env var to be set")

    if os.path.exists(out_pt):
        print(f"[kea] skip {out_pt} (exists)", flush=True)
        with open(status_path, "w", encoding="utf-8") as f:
            json.dump({"status": "run", "backend": backend, "model": model_id}, f, indent=2)
        return

    rows = [json.loads(ln) for ln in open(os.path.join(args.cora_dir, "cora_text.jsonl"), encoding="utf-8")]
    rows.sort(key=lambda r: int(r["planetoid_idx"]))

    cache_path = os.path.join(args.cora_dir, "kea_responses.jsonl")
    cached = {}
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    rec = json.loads(ln)
                    cached[int(rec["planetoid_idx"])] = rec["kea_response"]

    todo = [r for r in rows if int(r["planetoid_idx"]) not in cached]
    print(f"[kea] backend={backend} model={model_id} | cached={len(cached)}/{len(rows)}", flush=True)
    if todo:
        chunk_size = max(args.gen_batch_size * 4, args.gen_batch_size)
        with open(cache_path, "a", encoding="utf-8") as f:
            for start in range(0, len(todo), chunk_size):
                sub = todo[start:start + chunk_size]
                prompts = [build_kea_prompt(r["title"], r["abstract"]) for r in sub]
                if backend == "hf":
                    resps = _generate_hf(prompts, model_id, args.gen_batch_size, device=args.device)
                else:
                    base_url = os.environ.get("LLM_API_BASE") or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
                    api_key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
                    resps = _generate_api(prompts, model_id, base_url, api_key)
                for r, resp in zip(sub, resps):
                    idx = int(r["planetoid_idx"])
                    cached[idx] = resp
                    f.write(json.dumps({"planetoid_idx": idx, "kea_response": resp},
                                       ensure_ascii=False) + "\n")
                f.flush()

    # KEA-S: encode each term description separately with e5, mean-pool per node, L2 normalize
    all_desc_texts = []
    ptr = [0]
    for r in rows:
        entries = parse_kea_descriptions(cached[int(r["planetoid_idx"])])
        all_desc_texts.extend(f"query: {e}" for e in entries)
        ptr.append(len(all_desc_texts))
    desc_embs = encode_texts(all_desc_texts, args.e5_model, args.device, args.enc_batch_size)
    node_embs = []
    for i in range(len(rows)):
        seg = desc_embs[ptr[i]:ptr[i + 1]]
        node_embs.append(F.normalize(seg.mean(dim=0, keepdim=True), p=2, dim=-1))
    kea_desc = torch.cat(node_embs, dim=0)
    torch.save(kea_desc, out_pt)
    with open(status_path, "w", encoding="utf-8") as f:
        json.dump({"status": "run", "backend": backend, "model": model_id}, f, indent=2)
    print(f"[kea] saved KEA-S {out_pt} {tuple(kea_desc.shape)}", flush=True)


if __name__ == "__main__":
    main()
