"""Step 3: Cora LLM v2 softmax ensembles over simplex weight grid (step 0.1) on VAL only.

Drops `p` from all ensembles. Evaluates four candidate sets per split:
  - ens_bow_ta_e:  {bow, ta_e5, e_e5}
  - ens_bow_tae:   {bow, ta_e_e5__concat}
  - ens_ta_e:      {ta_e5, e_e5}
  - ens_bow_fused: {bow, best_fused}

Picks one weight vector per (split, ensemble) maximizing mean val accuracy across
all seeds of that split, and also evaluates equal weights [1/m]*m for comparison.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def simplex_grid(num_members: int, steps: int = 10) -> list[tuple[float, ...]]:
    """All weights on the m-simplex in increments of 1/steps (default 0.1)."""
    if num_members <= 0:
        raise ValueError("num_members must be positive")
    if num_members == 1:
        return [(1.0,)]
    out: list[tuple[float, ...]] = []

    def _rec(idx: int, rem: int, cur: list[int]) -> None:
        if idx == num_members - 1:
            out.append(tuple(x / steps for x in (cur + [rem])))
            return
        for k in range(rem + 1):
            _rec(idx + 1, rem - k, cur + [k])

    _rec(0, steps, [])
    return out


def _masked_acc(probs: torch.Tensor, y: torch.Tensor) -> float:
    mask = y >= 0
    if int(mask.sum()) == 0:
        raise ValueError("No valid (>=0) labels in split tensor")
    return float((probs[mask].argmax(dim=-1) == y[mask]).float().mean().item())


def _extract_probs(pred_dict: dict, prefix: str) -> torch.Tensor:
    pk = f"{prefix}_probs"
    if pk in pred_dict and pred_dict[pk] is not None:
        return pred_dict[pk].float()
    return F.softmax(pred_dict[f"{prefix}_logits"].float(), dim=-1)


def select_simplex_weights_on_val(
    seed_preds: list[list[dict]],
    steps: int = 10,
) -> tuple[list[float], dict]:
    """Select one simplex weight vector w* maximizing mean VAL accuracy across all seeds."""
    m = len(seed_preds[0])
    grid = simplex_grid(m, steps=steps)

    # Pre-validate aligned y labels and stack val/test probs per seed
    seed_val_probs = []
    seed_test_probs = []
    seed_val_y = []
    seed_test_y = []
    for dicts in seed_preds:
        assert len(dicts) == m
        y_va = dicts[0]["val_y"]
        y_te = dicts[0]["test_y"]
        for d in dicts:
            if not torch.equal(d["val_y"], y_va):
                raise AssertionError("val_y mismatch across ensemble members for the same split/seed")
            if not torch.equal(d["test_y"], y_te):
                raise AssertionError("test_y mismatch across ensemble members for the same split/seed")
        seed_val_probs.append([_extract_probs(d, "val") for d in dicts])
        seed_test_probs.append([_extract_probs(d, "test") for d in dicts])
        seed_val_y.append(y_va)
        seed_test_y.append(y_te)

    # Search grid strictly on VAL accuracy (test probabilities are not touched here)
    best_w = None
    best_mean_val = -1.0
    for w in grid:
        va_accs = []
        for probs_list, y_va in zip(seed_val_probs, seed_val_y):
            blend = sum(wi * p for wi, p in zip(w, probs_list))
            va_accs.append(_masked_acc(blend, y_va))
        mean_va = float(np.mean(va_accs))
        if mean_va > best_mean_val + 1e-12:
            best_mean_val = mean_va
            best_w = list(w)

    eq_w = [1.0 / m] * m

    def _eval_fixed(w: list[float]) -> dict:
        per_seed = []
        for idx, (vp, tp, y_va, y_te) in enumerate(zip(seed_val_probs, seed_test_probs, seed_val_y, seed_test_y)):
            vb = sum(wi * p for wi, p in zip(w, vp))
            tb = sum(wi * p for wi, p in zip(w, tp))
            per_seed.append({
                "seed_idx": idx,
                "val_acc": _masked_acc(vb, y_va),
                "test_acc": _masked_acc(tb, y_te),
            })
        vas = [r["val_acc"] for r in per_seed]
        tes = [r["test_acc"] for r in per_seed]
        return {
            "weights": [round(float(x), 4) for x in w],
            "val_mean": float(np.mean(vas)),
            "val_std": float(np.std(vas)),
            "test_mean": float(np.mean(tes)),
            "test_std": float(np.std(tes)),
            "per_seed": per_seed,
        }

    return best_w, {
        "tuned": _eval_fixed(best_w),
        "equal": _eval_fixed(eq_w),
    }


def _candidate_sets_for_split(configs_dir: str, split: str) -> dict[str, list[str]]:
    bf_path = os.path.join(configs_dir, f"best_fused_{split}.json")
    best_fused = "ta_e_e5__concat"
    if os.path.exists(bf_path):
        with open(bf_path, encoding="utf-8") as f:
            best_fused = json.load(f)["best_fused"]
    return {
        "ens_bow_ta_e": ["bow", "ta_e5", "e_e5"],
        "ens_bow_tae": ["bow", "ta_e_e5__concat"],
        "ens_ta_e": ["ta_e5", "e_e5"],
        "ens_bow_fused": ["bow", best_fused],
    }


def evaluate_all_ensembles_v2(
    ckpt_root: str,
    configs_dir: str,
    splits: list[str],
    seeds: list[int],
) -> dict:
    out: dict = {}
    for split in splits:
        out[split] = {}
        csets = _candidate_sets_for_split(configs_dir, split)
        for ens_name, members in csets.items():
            assert "p" not in members, f"p must not be in {ens_name}"
            seed_preds = []
            used_seeds = []
            for s in seeds:
                paths = [
                    os.path.join(ckpt_root, "hopmasked", split, m, f"s{s}", "best_preds.pt")
                    for m in members
                ]
                if not all(os.path.exists(p) for p in paths):
                    continue
                seed_preds.append([torch.load(p, map_location="cpu", weights_only=False) for p in paths])
                used_seeds.append(int(s))

            if not seed_preds:
                out[split][ens_name] = {
                    "components": members,
                    "status": "skipped",
                    "n_seeds": 0,
                }
                continue

            _, stats = select_simplex_weights_on_val(seed_preds, steps=10)
            for mode_key in ("tuned", "equal"):
                for rec, s in zip(stats[mode_key]["per_seed"], used_seeds):
                    rec["seed"] = s

            out[split][ens_name] = {
                "components": members,
                "status": "run",
                "n_seeds": len(used_seeds),
                **stats,
            }
            t = stats["tuned"]
            e = stats["equal"]
            print(
                f"[ensemble_v2 {split} | {ens_name} ({'+'.join(members)}) n={len(used_seeds)}] "
                f"simplex w={t['weights']} -> val={t['val_mean']:.4f}±{t['val_std']:.4f} "
                f"test={t['test_mean']:.4f}±{t['test_std']:.4f} | "
                f"equal test={e['test_mean']:.4f}±{e['test_std']:.4f}",
                flush=True,
            )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt_root", default="./checkpoints_cora_llm_v2/runs")
    p.add_argument("--configs_dir", default="./configs/cora_llm_v2")
    p.add_argument("--splits", nargs="+", default=["planetoid", "random_602020"])
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--out_json", default="./results/cora_llm_v2/ensembles.json")
    args = p.parse_args()

    res = evaluate_all_ensembles_v2(args.ckpt_root, args.configs_dir, args.splits, args.seeds)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"[ensemble_v2] saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
