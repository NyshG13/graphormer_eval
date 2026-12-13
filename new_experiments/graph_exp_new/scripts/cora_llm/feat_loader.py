"""Shared loader for Cora LLM-enhanced feature tensors under features/cora_llm/."""

from __future__ import annotations

import os
import torch

CORA_FEAT_CHOICES = (
    "bow",
    "ta_minilm",
    "ta_e5",
    "e_e5",
    "ta_e_e5",
    "kea_e5",
    "p",
    "tape_lm_ta",
    "tape_lm_e",
)

_SIMPLE_FILES = {
    "ta_minilm": "ta_minilm.pt",
    "ta_e5": "ta_e5.pt",
    "e_e5": "e_e5.pt",
    "p": "p.pt",
}


def _load_2d(path: str, expected_nodes: int) -> torch.Tensor:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing Cora LLM feature file: {path}. "
            f"Run the feature-building stage (scripts/cora_llm/) first."
        )
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        for k in ("emb", "x", "features", "tensor"):
            if k in obj:
                obj = obj[k]
                break
    t = torch.as_tensor(obj, dtype=torch.float32)
    if t.dim() == 1:
        t = t.unsqueeze(-1)
    if t.size(0) != expected_nodes:
        raise RuntimeError(f"Feature file {path} has {t.size(0)} rows, expected {expected_nodes}")
    return t


def normalize_split_tag(split_name: str) -> str:
    """Map CLI split names ('60_20_20', 'random_602020', 'planetoid') to file tag."""
    if split_name in ("60_20_20", "random_602020"):
        return "random_602020"
    if split_name == "planetoid":
        return "planetoid"
    raise ValueError(f"Unknown split name for cora_llm features: {split_name!r}")


def load_cora_feat(
    cora_feat: str,
    cora_llm_dir: str = "./features/cora_llm",
    split_name: str = "planetoid",
    seed: int = 0,
    expected_nodes: int = 2708,
) -> torch.Tensor | None:
    """Load requested Cora feature tensor (N, D), or None when cora_feat == 'bow'."""
    if cora_feat not in CORA_FEAT_CHOICES:
        raise ValueError(f"Unknown --cora_feat {cora_feat!r}; expected one of {CORA_FEAT_CHOICES}")
    if cora_feat == "bow":
        return None
    if cora_feat in _SIMPLE_FILES:
        return _load_2d(os.path.join(cora_llm_dir, _SIMPLE_FILES[cora_feat]), expected_nodes)
    if cora_feat == "ta_e_e5":
        ta = _load_2d(os.path.join(cora_llm_dir, "ta_e5.pt"), expected_nodes)
        ex = _load_2d(os.path.join(cora_llm_dir, "e_e5.pt"), expected_nodes)
        return torch.cat([ta, ex], dim=-1)
    if cora_feat == "kea_e5":
        ta = _load_2d(os.path.join(cora_llm_dir, "ta_e5.pt"), expected_nodes)
        kea = _load_2d(os.path.join(cora_llm_dir, "kea_desc_e5.pt"), expected_nodes)
        return torch.cat([ta, kea], dim=-1)
    tag = normalize_split_tag(split_name)
    stream = "ta" if cora_feat == "tape_lm_ta" else "e"
    fname = f"tape_lm_{stream}_{tag}_s{int(seed)}.pt"
    return _load_2d(os.path.join(cora_llm_dir, fname), expected_nodes)
