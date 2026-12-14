"""Shared loader for Cora LLM-enhanced feature tensors under features/cora_llm/."""

from __future__ import annotations

import os
import torch
import torch.nn.functional as F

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

FEAT_FUSION_CHOICES = ("concat", "mean", "sum", "proj_concat")
MULTI_PART_FEATS = {"ta_e_e5", "kea_e5"}

_SIMPLE_FILES = {
    "ta_minilm": "ta_minilm.pt",
    "ta_e5": "ta_e5.pt",
    "e_e5": "e_e5.pt",
    "p": "p.pt",
}


def resolve_feature_spec(spec: str) -> tuple[str, str]:
    """Parse 'ta_e_e5__proj_concat' -> ('ta_e_e5', 'proj_concat'), plain 'ta_e5' -> ('ta_e5', 'concat')."""
    if "__" in spec:
        base, fusion = spec.split("__", 1)
    else:
        base, fusion = spec, "concat"
    if base not in CORA_FEAT_CHOICES:
        raise ValueError(f"Unknown base feature {base!r} in spec {spec!r}")
    if fusion not in FEAT_FUSION_CHOICES:
        raise ValueError(f"Unknown fusion {fusion!r} in spec {spec!r}")
    return base, fusion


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


def fuse_feature_parts(
    parts: list[torch.Tensor],
    feat_fusion: str = "concat",
) -> tuple[torch.Tensor, list[int]]:
    """Fuse multi-part node tensors under concat | mean | sum | proj_concat."""
    if feat_fusion not in FEAT_FUSION_CHOICES:
        raise ValueError(f"Unknown feat_fusion {feat_fusion!r}; expected one of {FEAT_FUSION_CHOICES}")
    if len(parts) < 2:
        t = parts[0].float()
        return t, [int(t.size(-1))]

    if feat_fusion == "mean":
        normed = [F.normalize(p.float(), p=2, dim=-1) for p in parts]
        t = torch.stack(normed, dim=0).mean(dim=0)
        return t, [int(t.size(-1))]
    if feat_fusion == "sum":
        normed = [F.normalize(p.float(), p=2, dim=-1) for p in parts]
        t = torch.stack(normed, dim=0).sum(dim=0)
        return t, [int(t.size(-1))]
    # concat or proj_concat: keep parts concatenated along last dim and preserve part widths
    t = torch.cat([p.float() for p in parts], dim=-1)
    return t, [int(p.size(-1)) for p in parts]


def load_cora_feat(
    cora_feat: str,
    cora_llm_dir: str = "./features/cora_llm",
    split_name: str = "planetoid",
    seed: int = 0,
    expected_nodes: int = 2708,
    feat_fusion: str = "concat",
    return_part_dims: bool = False,
):
    """Load requested Cora feature tensor (N, D), or None when cora_feat == 'bow'."""
    if cora_feat not in CORA_FEAT_CHOICES:
        raise ValueError(f"Unknown --cora_feat {cora_feat!r}; expected one of {CORA_FEAT_CHOICES}")
    if feat_fusion not in FEAT_FUSION_CHOICES:
        raise ValueError(f"Unknown --feat_fusion {feat_fusion!r}; expected one of {FEAT_FUSION_CHOICES}")

    if cora_feat == "bow":
        return (None, None) if return_part_dims else None

    if cora_feat in _SIMPLE_FILES:
        t = _load_2d(os.path.join(cora_llm_dir, _SIMPLE_FILES[cora_feat]), expected_nodes)
        part_dims = [int(t.size(-1))]
    elif cora_feat == "ta_e_e5":
        ta = _load_2d(os.path.join(cora_llm_dir, "ta_e5.pt"), expected_nodes)
        ex = _load_2d(os.path.join(cora_llm_dir, "e_e5.pt"), expected_nodes)
        t, part_dims = fuse_feature_parts([ta, ex], feat_fusion=feat_fusion)
    elif cora_feat == "kea_e5":
        ta = _load_2d(os.path.join(cora_llm_dir, "ta_e5.pt"), expected_nodes)
        kea = _load_2d(os.path.join(cora_llm_dir, "kea_desc_e5.pt"), expected_nodes)
        t, part_dims = fuse_feature_parts([ta, kea], feat_fusion=feat_fusion)
    else:
        tag = normalize_split_tag(split_name)
        stream = "ta" if cora_feat == "tape_lm_ta" else "e"
        fname = f"tape_lm_{stream}_{tag}_s{int(seed)}.pt"
        t = _load_2d(os.path.join(cora_llm_dir, fname), expected_nodes)
        part_dims = [int(t.size(-1))]

    return (t, part_dims) if return_part_dims else t
