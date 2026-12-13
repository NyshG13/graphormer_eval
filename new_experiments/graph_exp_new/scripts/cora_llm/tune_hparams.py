"""Step 3: Per-feature validation-only hyperparameter tuning for HopMasked on Cora.

Searches lr in {1e-3, 5e-4}, weight_decay in {5e-4, 5e-5}, embed_dropout in {0.2, 0.5}
for each (split, cora_feat) using VALIDATION accuracy ONLY, saving results to
results/cora_llm/tuned_hparams.json. Resumable at trial granularity.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys

LR_GRID = (1e-3, 5e-4)
WD_GRID = (5e-4, 5e-5)
ED_GRID = (0.2, 0.5)


def pick_best_by_val(trials: list[dict]) -> dict:
    """Return the trial with the highest best_val (strictly ignores best_test)."""
    if not trials:
        raise ValueError("Cannot pick best hparams from empty trial list")
    best = max(trials, key=lambda t: float(t["best_val"]))
    return {
        "lr": float(best["lr"]),
        "weight_decay": float(best["weight_decay"]),
        "embed_dropout": float(best["embed_dropout"]),
        "val_acc": float(best["best_val"]),
    }


def _fmt_float(v: float) -> str:
    return f"{v:.0e}" if v < 1e-3 else str(v).replace(".", "p")


def _trial_tag(lr: float, wd: float, ed: float, seed: int) -> str:
    return f"lr{_fmt_float(lr)}_wd{_fmt_float(wd)}_ed{str(ed).replace('.', 'p')}_s{seed}"


def _base_hopmasked_flags(args) -> list[str]:
    return [
        "--dataset", "cora",
        "--hop_mode", "file",
        "--hop_file", args.hop_file,
        "--max_hops", "4",
        "--num_heads", "8",
        "--hidden_dim", "128",
        "--num_layers", "2",
        "--ffn_ratio", "2.0",
        "--num_parts", "1",
        "--batch_size", "1",
        "--in_dropout", "0.6",
        "--dropout", "0.4",
        "--in_weight_decay", "0.002",
        "--linear_head",
        "--lr_min", "0.0001",
        "--max_epochs", str(args.max_epochs),
        "--patience", str(args.patience),
        "--reduce_lr_patience", "30",
        "--no_random_global",
        "--normalize_features",
        "--missing_shell", "self",
        "--diag_routing",
        "--init_residual_alpha", "0.15",
        "--sgc_alpha", "0.5",
        "--consistency_weight", "0.5",
        "--consistency_temp", "0.5",
        "--drop_mask_prob", "0.2",
        "--cora_llm_dir", args.cora_llm_dir,
        "--num_workers", str(args.num_workers),
    ]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--features",
        nargs="+",
        default=["bow", "ta_minilm", "ta_e5", "e_e5", "ta_e_e5", "kea_e5", "p", "tape_lm_ta", "tape_lm_e"],
    )
    p.add_argument("--splits", nargs="+", default=["planetoid", "random_602020"])
    p.add_argument("--tune_seed", type=int, default=0)
    p.add_argument("--hop_file", default="cora_4hops_ego_biased_8heads.json")
    p.add_argument("--cora_llm_dir", default="./features/cora_llm")
    p.add_argument("--splits_dir", default="./data/cora_llm/splits")
    p.add_argument("--ckpt_root", default="checkpoints_cora_llm/tuning")
    p.add_argument("--results_dir", default="./results/cora_llm")
    p.add_argument("--logs_dir", default="./logs/cora_llm")
    p.add_argument("--out_json", default="./results/cora_llm/tuned_hparams.json")
    p.add_argument("--max_epochs", type=int, default=500)
    p.add_argument("--patience", type=int, default=100)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    os.makedirs(args.logs_dir, exist_ok=True)
    os.makedirs(args.ckpt_root, exist_ok=True)

    tuned = {}
    if os.path.exists(args.out_json):
        with open(args.out_json, "r", encoding="utf-8") as f:
            tuned = json.load(f)

    kea_path = os.path.join(args.cora_llm_dir, "kea_desc_e5.pt")

    for split in args.splits:
        for feat in args.features:
            if feat == "kea_e5" and not os.path.exists(kea_path):
                print(f"[tune] skip {split}:{feat} (missing {kea_path})", flush=True)
                continue
            if feat in ("tape_lm_ta", "tape_lm_e"):
                stream = "ta" if feat == "tape_lm_ta" else "e"
                lm_path = os.path.join(args.cora_llm_dir, f"tape_lm_{stream}_{split}_s{args.tune_seed}.pt")
                if not os.path.exists(lm_path):
                    print(f"[tune] skip {split}:{feat} (missing {lm_path})", flush=True)
                    continue

            trials = []
            for lr, wd, ed in itertools.product(LR_GRID, WD_GRID, ED_GRID):
                tag = _trial_tag(lr, wd, ed, args.tune_seed)
                res_json = os.path.join(args.results_dir, "tuning", split, feat, f"{tag}.json")
                if os.path.exists(res_json):
                    with open(res_json, "r", encoding="utf-8") as f:
                        trials.append(json.load(f))
                    continue

                save_dir = os.path.join(args.ckpt_root, split, feat, tag)
                os.makedirs(save_dir, exist_ok=True)
                os.makedirs(os.path.dirname(res_json), exist_ok=True)
                log_path = os.path.join(args.logs_dir, f"tune_{split}_{feat}_{tag}.log")

                cmd = [
                    sys.executable, "-u", "train_cora_tape.py",
                    *_base_hopmasked_flags(args),
                    "--cora_feat", feat,
                    "--seed", str(args.tune_seed),
                    "--lr", str(lr),
                    "--weight_decay", str(wd),
                    "--embed_dropout", str(ed),
                    "--save_dir", save_dir,
                    "--save_result_json", res_json,
                ]
                if split == "random_602020":
                    cmd += [
                        "--split_mode", "60_20_20",
                        "--split_seed", str(args.tune_seed),
                        "--split_file", os.path.join(args.splits_dir, f"random_602020_s{args.tune_seed}.pt"),
                    ]
                else:
                    cmd += ["--split_mode", "planetoid"]
                if args.device:
                    cmd += ["--device", args.device]

                print(f"[tune] {split} {feat} {tag}", flush=True)
                with open(log_path, "w", encoding="utf-8") as lf:
                    proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
                if proc.returncode != 0:
                    raise RuntimeError(f"Tuning run failed ({proc.returncode}); see {log_path}")
                with open(res_json, "r", encoding="utf-8") as f:
                    trials.append(json.load(f))

            best = pick_best_by_val(trials)
            tuned[f"{split}:{feat}"] = best
            print(
                f"[tune BEST by VAL] {split}:{feat} -> "
                f"lr={best['lr']} wd={best['weight_decay']} ed={best['embed_dropout']} "
                f"(val={best['val_acc']:.4f})",
                flush=True,
            )
            with open(args.out_json, "w", encoding="utf-8") as f:
                json.dump(tuned, f, indent=2)


if __name__ == "__main__":
    main()
