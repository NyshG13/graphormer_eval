"""Step 3: TAPE-style softmax ensemble evaluation over saved best_preds.pt files.

For the same (split, seed), averages softmax(logits) across:
  1. ens_e5:      {ta_e5, e_e5, p}
  2. ens_tape_lm: {tape_lm_ta, tape_lm_e, p}
Saves per-seed and mean±std val/test accuracy to results/cora_llm/ensembles.json.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

ENSEMBLE_SPECS = {
    "ens_e5": ["ta_e5", "e_e5", "p"],
    "ens_tape_lm": ["tape_lm_ta", "tape_lm_e", "p"],
}


def _masked_acc(scores: torch.Tensor, y: torch.Tensor) -> float:
    mask = y >= 0
    if int(mask.sum()) == 0:
        raise ValueError("No valid (>= 0) labels in split tensor")
    return float((scores[mask].argmax(dim=-1) == y[mask]).float().mean().item())


def evaluate_softmax_ensemble(pred_dicts: list[dict]) -> dict:
    """Average softmax(logits) across component best_preds dicts for one (split, seed)."""
    if not pred_dicts:
        raise ValueError("Empty pred_dicts list")
    y_va = pred_dicts[0]["val_y"]
    y_te = pred_dicts[0]["test_y"]
    val_probs = []
    test_probs = []
    for d in pred_dicts:
        if not torch.equal(d["val_y"], y_va):
            raise AssertionError("val_y mismatch across ensemble components")
        if not torch.equal(d["test_y"], y_te):
            raise AssertionError("test_y mismatch across ensemble components")
        val_probs.append(F.softmax(d["val_logits"].float(), dim=-1))
        test_probs.append(F.softmax(d["test_logits"].float(), dim=-1))
    va_mean = torch.stack(val_probs, dim=0).mean(dim=0)
    te_mean = torch.stack(test_probs, dim=0).mean(dim=0)
    return {
        "val_acc": _masked_acc(va_mean, y_va),
        "test_acc": _masked_acc(te_mean, y_te),
    }


def evaluate_all_ensembles(
    ckpt_root: str,
    splits: list[str],
    seeds: list[int],
    specs: dict[str, list[str]] | None = None,
) -> dict:
    specs = specs or ENSEMBLE_SPECS
    out = {}
    for split in splits:
        out[split] = {}
        for ens_name, feats in specs.items():
            per_seed = []
            missing = 0
            for s in seeds:
                paths = [os.path.join(ckpt_root, split, feat, f"s{s}", "best_preds.pt") for feat in feats]
                if not all(os.path.exists(p) for p in paths):
                    missing += 1
                    continue
                dicts = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
                res = evaluate_softmax_ensemble(dicts)
                per_seed.append({"seed": int(s), **res})
            if not per_seed:
                out[split][ens_name] = {
                    "components": feats,
                    "status": "skipped",
                    "n_seeds": 0,
                }
                continue
            vas = [r["val_acc"] for r in per_seed]
            tes = [r["test_acc"] for r in per_seed]
            out[split][ens_name] = {
                "components": feats,
                "status": "run",
                "n_seeds": len(per_seed),
                "missing_seeds": missing,
                "val_mean": float(np.mean(vas)),
                "val_std": float(np.std(vas)),
                "test_mean": float(np.mean(tes)),
                "test_std": float(np.std(tes)),
                "per_seed": per_seed,
            }
            print(
                f"[ensemble {split} | {ens_name} ({'+'.join(feats)}) n={len(per_seed)}] "
                f"val={out[split][ens_name]['val_mean']:.4f}±{out[split][ens_name]['val_std']:.4f} | "
                f"test={out[split][ens_name]['test_mean']:.4f}±{out[split][ens_name]['test_std']:.4f}",
                flush=True,
            )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt_root", default="checkpoints_cora_llm/runs")
    p.add_argument("--splits", nargs="+", default=["planetoid", "random_602020"])
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--out_json", default="./results/cora_llm/ensembles.json")
    args = p.parse_args()

    res = evaluate_all_ensembles(args.ckpt_root, args.splits, args.seeds)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"[ensemble] saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
