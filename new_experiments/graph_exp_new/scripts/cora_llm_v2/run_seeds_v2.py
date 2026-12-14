"""Step 4: Run final 10-seed HopMasked and GCN evaluations using v2 Optuna-tuned configs."""

from __future__ import annotations

import argparse
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from scripts.cora_llm_v2.runner_common import CoraSession
from scripts.cora_llm_v2.tune_v2 import available_hopmasked_variants, select_best_fused_by_val


def _load_best_hparams(configs_dir: str, model_key: str, feat_spec: str, split: str) -> dict:
    p = os.path.join(configs_dir, f"best_{model_key}_{feat_spec}_{split}.json")
    if not os.path.exists(p):
        raise FileNotFoundError(f"Missing tuned config {p}; run tune_v2.py first.")
    with open(p, encoding="utf-8") as f:
        return json.load(f)["hparams"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--splits", nargs="+", default=["planetoid", "random_602020"])
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--data_root", default="./data")
    p.add_argument("--cora_llm_dir", default="./features/cora_llm")
    p.add_argument("--splits_dir", default="./data/cora_llm/splits")
    p.add_argument("--hop_file", default="cora_4hops_ego_biased_8heads.json")
    p.add_argument("--configs_dir", default="./configs/cora_llm_v2")
    p.add_argument("--results_root", default="./results/cora_llm_v2/runs")
    p.add_argument("--ckpt_root", default="./checkpoints_cora_llm_v2/runs")
    p.add_argument("--max_epochs", type=int, default=500)
    p.add_argument("--gcn_epochs", type=int, default=400)
    p.add_argument("--patience", type=int, default=100)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    session = CoraSession(
        data_root=args.data_root,
        cora_llm_dir=args.cora_llm_dir,
        splits_dir=args.splits_dir,
        hop_file=args.hop_file,
        max_hops=4,
        device=args.device,
    )
    hm_variants = available_hopmasked_variants(args.cora_llm_dir)

    for split in args.splits:
        # 1. HopMasked 10-seed runs across all v2 variants
        for feat in hm_variants:
            hp = _load_best_hparams(args.configs_dir, "hopmasked", feat, split)
            for s in args.seeds:
                res_json = os.path.join(args.results_root, "hopmasked", split, feat, f"s{s}.json")
                preds_path = os.path.join(args.ckpt_root, "hopmasked", split, feat, f"s{s}", "best_preds.pt")
                if os.path.exists(res_json) and os.path.exists(preds_path):
                    continue
                os.makedirs(os.path.dirname(res_json), exist_ok=True)
                out = session.run_hopmasked(
                    feat, split, s, hp,
                    evaluate_test=True,
                    max_epochs=args.max_epochs,
                    patience=args.patience,
                    save_preds_path=preds_path,
                )
                with open(res_json, "w", encoding="utf-8") as f:
                    json.dump(out, f, indent=2)
                print(
                    f"[v2 HopMasked] {split} {feat} s={s} | val={out['best_val']:.4f} "
                    f"test={out['best_test']:.4f} (ep={out['best_epoch']}, params={out['n_params']})",
                    flush=True,
                )

        # 2. Tuned GCN 10-seed runs on bow, ta_e5, and best_fused
        best_fused = select_best_fused_by_val(args.configs_dir, split)
        for feat in ["bow", "ta_e5", best_fused]:
            hp = _load_best_hparams(args.configs_dir, "gcn", feat, split)
            for s in args.seeds:
                res_json = os.path.join(args.results_root, "gcn", split, feat, f"s{s}.json")
                preds_path = os.path.join(args.ckpt_root, "gcn", split, feat, f"s{s}", "best_preds.pt")
                if os.path.exists(res_json) and os.path.exists(preds_path):
                    continue
                os.makedirs(os.path.dirname(res_json), exist_ok=True)
                out = session.run_gcn(
                    feat, split, s, hp,
                    evaluate_test=True,
                    epochs=args.gcn_epochs,
                    patience=args.patience,
                    save_preds_path=preds_path,
                )
                with open(res_json, "w", encoding="utf-8") as f:
                    json.dump(out, f, indent=2)
                print(
                    f"[v2 GCN] {split} {feat} s={s} | val={out['best_val']:.4f} "
                    f"test={out['best_test']:.4f} (ep={out['best_epoch']}, params={out['n_params']})",
                    flush=True,
                )


if __name__ == "__main__":
    main()
