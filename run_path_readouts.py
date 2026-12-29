"""Matched graph readout comparisons using the existing v2 trainer."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

PRESETS = {
    "Peptides-func": """
        --max_hops 30 --num_heads 30 --num_global_heads 1 --hop_mode single
        --block_diag_out --ffn_ratio 1 --num_layers 1 --hidden_dim 240
        --batch_size 200 --max_epochs 2000 --patience 200 --warmup_ratio 0.05
        --lr 0.001 --weight_decay 3e-4 --num_workers 4""",
    "ZINC12k": """
        --batch_size 64 --mask_type adj_power --blend_adj_power
        --dropout 0.1 --ffn_ratio 1.0 --final_norm --grad_clip 5.0 --graph_pool sum
        --head_dropout 0.0 --head_norm layer --hop_mode contiguous --hop_window 1
        --linear_head --lr 0.0042 --lr_min 1e-06 --lr_scheduler plateau
        --max_hops 6 --multihop_readout sum --norm_type layer --num_gat_heads 4
        --num_global_heads 1 --hidden_dim 64 --num_heads 4 --num_layers 8
        --num_post_gat_layers 0 --one_linear_path --path_attn_heads 4
        --path_ties uniform --random_global_prob 0.1 --reduce_lr_patience 20
        --warmup_ratio 0.01 --weight_decay 3e-06 --max_epochs 2000 --patience 500""",
    "QM9-Gap": """
        --batch_size 64 --max_hops 10 --hidden_dim 80 --num_heads 4
        --num_global_heads 1 --num_layers 8 --ffn_ratio 2 --dropout 0.1
        --lr 0.0007 --lr_min 3e-6 --lr_scheduler cosine --warmup_ratio 0.04
        --max_epochs 150 --patience 40 --grad_clip 1""",
}
MODES = ("hop_pool", "residual", "endpoint", "gated")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=PRESETS)
    parser.add_argument("--modes", nargs="+", choices=("none", *MODES), default=MODES)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--pool", choices=["mean", "sum"], default="mean")
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    base = PRESETS[args.dataset].split()
    if args.batch_size:
        base[base.index("--batch_size")+1] = str(args.batch_size)
    batch = base[base.index("--batch_size")+1]
    root = Path("path_readouts") / args.dataset / f"seed{args.seed}_bs{batch}"
    for mode in args.modes:
        folder = root / f"{mode}_{args.pool}_{args.width}"
        cmd = [sys.executable, "-u", "train_hop_v2.py", "--dataset", args.dataset,
               "--seed", str(args.seed), "--device", args.device, *base,
               "--attention_mode", "softmax", "--use_path_embeddings",
               "--path_channels", "kv", "--path_node_terms", "all", "--path_norm", "sum",
               "--path_pool", "sum", "--path_rebuild", "none", "--path_readout", mode,
               "--path_readout_pool", args.pool, "--path_readout_width", str(args.width),
               "--save_dir", str(folder)]
        print(shlex.join(cmd), flush=True)
        if args.dry_run:
            continue
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "completed").exists():
            print("Already completed", folder)
            continue
        log = folder / "train.log"
        with log.open("w") as stream:
            subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=True)
        with log.open() as stream:
            best = next(line for line in stream if line.startswith("BEST:"))
        print(mode, best, flush=True)
        (folder / "completed").write_text(best)


if __name__ == "__main__":
    main()
