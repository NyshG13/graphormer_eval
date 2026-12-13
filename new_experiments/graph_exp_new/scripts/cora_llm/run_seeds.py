"""Step 4: Run 10-seed HopMasked and GCN evaluations using validation-tuned hparams.

Resumable: skips any (model, split, feat, seed) whose result JSON already exists.
Logs every run under logs/cora_llm/.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

ALL_HOPMASKED_FEATS = [
    "bow",
    "ta_minilm",
    "ta_e5",
    "e_e5",
    "ta_e_e5",
    "kea_e5",
    "p",
    "tape_lm_ta",
    "tape_lm_e",
]
GCN_FEATS = ["bow", "ta_e5", "ta_e_e5"]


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
        "--save_preds",
    ]


def _run_cmd(cmd: list[str], log_path: str) -> None:
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}); see {log_path}")


def _split_flags(split: str, seed: int, splits_dir: str) -> list[str]:
    if split == "random_602020":
        return [
            "--split_mode", "60_20_20",
            "--split_seed", str(seed),
            "--split_file", os.path.join(splits_dir, f"random_602020_s{seed}.pt"),
        ]
    if split == "planetoid":
        return ["--split_mode", "planetoid"]
    raise ValueError(f"Unknown split: {split}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--splits", nargs="+", default=["planetoid", "random_602020"])
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--hop_file", default="cora_4hops_ego_biased_8heads.json")
    p.add_argument("--cora_llm_dir", default="./features/cora_llm")
    p.add_argument("--splits_dir", default="./data/cora_llm/splits")
    p.add_argument("--tuned_json", default="./results/cora_llm/tuned_hparams.json")
    p.add_argument("--ckpt_root", default="checkpoints_cora_llm/runs")
    p.add_argument("--results_root", default="./results/cora_llm/runs")
    p.add_argument("--logs_dir", default="./logs/cora_llm")
    p.add_argument("--max_epochs", type=int, default=500)
    p.add_argument("--patience", type=int, default=100)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    tuned = {}
    if os.path.exists(args.tuned_json):
        with open(args.tuned_json, "r", encoding="utf-8") as f:
            tuned = json.load(f)

    kea_path = os.path.join(args.cora_llm_dir, "kea_desc_e5.pt")

    for split in args.splits:
        # 1. HopMasked runs across all available feature sets
        for feat in ALL_HOPMASKED_FEATS:
            if feat == "kea_e5" and not os.path.exists(kea_path):
                print(f"[runs] skip HopMasked {split}:{feat} (KEA skipped)", flush=True)
                continue
            hp = tuned.get(f"{split}:{feat}", {"lr": 1e-3, "weight_decay": 5e-4, "embed_dropout": 0.5})
            for s in args.seeds:
                if feat in ("tape_lm_ta", "tape_lm_e"):
                    stream = "ta" if feat == "tape_lm_ta" else "e"
                    lm_path = os.path.join(args.cora_llm_dir, f"tape_lm_{stream}_{split}_s{s}.pt")
                    if not os.path.exists(lm_path):
                        print(f"[runs] skip HopMasked {split}:{feat} s={s} (missing {lm_path})", flush=True)
                        continue

                res_json = os.path.join(args.results_root, "hopmasked", split, feat, f"s{s}.json")
                if os.path.exists(res_json):
                    continue

                save_dir = os.path.join(args.ckpt_root, split, feat, f"s{s}")
                os.makedirs(save_dir, exist_ok=True)
                os.makedirs(os.path.dirname(res_json), exist_ok=True)
                log_path = os.path.join(args.logs_dir, f"hopmasked_{split}_{feat}_s{s}.log")

                cmd = [
                    sys.executable, "-u", "train_cora_tape.py",
                    *_base_hopmasked_flags(args),
                    *_split_flags(split, s, args.splits_dir),
                    "--cora_feat", feat,
                    "--seed", str(s),
                    "--lr", str(hp["lr"]),
                    "--weight_decay", str(hp["weight_decay"]),
                    "--embed_dropout", str(hp["embed_dropout"]),
                    "--save_dir", save_dir,
                    "--save_result_json", res_json,
                ]
                if args.device:
                    cmd += ["--device", args.device]
                print(f"[run HopMasked] {split} {feat} s={s} (lr={hp['lr']}, wd={hp['weight_decay']}, ed={hp['embed_dropout']})", flush=True)
                _run_cmd(cmd, log_path)

        # 2. 2-layer GCN reference runs on bow, ta_e5, ta_e_e5
        for feat in GCN_FEATS:
            for s in args.seeds:
                res_json = os.path.join(args.results_root, "gcn", split, feat, f"s{s}.json")
                if os.path.exists(res_json):
                    continue
                save_dir = os.path.join(args.ckpt_root, "gcn", split, feat, f"s{s}")
                os.makedirs(save_dir, exist_ok=True)
                os.makedirs(os.path.dirname(res_json), exist_ok=True)
                log_path = os.path.join(args.logs_dir, f"gcn_{split}_{feat}_s{s}.log")

                cmd = [
                    sys.executable, "-u", "-m", "scripts.cora_llm.train_gcn",
                    *_split_flags(split, s, args.splits_dir),
                    "--cora_feat", feat,
                    "--cora_llm_dir", args.cora_llm_dir,
                    "--seed", str(s),
                    "--save_dir", save_dir,
                    "--save_preds",
                    "--save_result_json", res_json,
                ]
                if args.device:
                    cmd += ["--device", args.device]
                print(f"[run GCN] {split} {feat} s={s}", flush=True)
                _run_cmd(cmd, log_path)


if __name__ == "__main__":
    main()
