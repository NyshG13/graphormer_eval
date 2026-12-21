"""Train sequentially and audit the best raw-validation checkpoint per run."""
import argparse
import csv
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

DECODERS = ("dot", "dot_distance", "path_only", "dot_path_no_dist", "dot_path")
BASE = """
--dataset PCQM-Contact --hidden_dim 80 --num_layers 8 --num_heads 4 --ffn_ratio 2
--max_hops 10 --hop_mode contiguous --num_global_heads 1 --mask_type shortest_path
--missing_shell legacy_global --random_global_prob 0 --shell_beta 0
--use_path_embeddings --path_node_terms all --path_ties single
--path_pool sum --path_norm sum --path_rebuild none --path_channels kv --path_gates tied
--norm_type layer --head_norm layer --dropout 0.10 --head_dropout 0.10
--mrr_mode raw --batch_size 64 --lr 0.0007 --lr_min 0.000003 --weight_decay 0.0001
--lr_scheduler cosine --cosine_epochs 150 --warmup_ratio 0.04
--max_epochs 150 --patience 150 --grad_clip 1.0
""".split()


def run(cmd, log):
    print(shlex.join(cmd), flush=True)
    with log.open("w") as stream:
        subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=True,
                       env=dict(os.environ, OMP_NUM_THREADS="1"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--decoders", nargs="+", choices=DECODERS, default=DECODERS)
    parser.add_argument("--sampler", choices=["legacy", "reference"], default="legacy")
    parser.add_argument("--output", type=Path, default=Path("pcqm_ablations"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    root = args.output / args.sampler
    script = [sys.executable, "-u", "train_hop_v2.py", "--device", args.device]
    for seed in args.seeds:
        for decoder in args.decoders:
            folder = root / f"seed{seed}" / decoder
            best = folder / "best_PCQM-Contact.pt"
            done = folder / "trained.json"
            train = script + BASE + [
                "--link_decoder", decoder, "--seed", str(seed),
                "--save_dir", str(folder), "--link_negatives", args.sampler,
                "--link_num_neg", "2" if args.sampler == "reference" else "1"]
            audit = script + ["--audit_pcqm", str(best)]
            if args.dry_run:
                if not args.audit_only:
                    print(shlex.join(train))
                print(shlex.join(audit))
                continue
            folder.mkdir(parents=True, exist_ok=True)
            if not args.audit_only and not done.exists():
                if best.exists():
                    raise SystemExit(f"Unfinished run at {folder}. Use a new --output or --audit-only.")
                run(train, folder / "train.log")
                if not best.exists():
                    raise FileNotFoundError(best)
                done.write_text(json.dumps(train))
            if not best.exists():
                raise FileNotFoundError(best)
            log = folder / "audit.log"
            run(audit, log)
            rows = [json.loads(line.split(" ", 1)[1]) for line in log.read_text().splitlines()
                    if line.startswith("PCQM_AUDIT ")]
            if ([r["split"] for r in rows] != ["val", "test"] or
                    any((r["decoder"], r["seed"], r["sampler"]) !=
                        (decoder, seed, args.sampler) for r in rows)):
                raise ValueError(f"Check audit records in {log}")
            (folder / "scores.json").write_text(json.dumps(rows, indent=2))
            print(decoder, seed, "test raw", rows[1]["raw"], "neutral", rows[1]["raw_neutral"],
                  flush=True)
            with (root / "summary.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=sorted(rows[0]))
                writer.writeheader()
                for scores in sorted(root.glob("seed*/*/scores.json")):
                    writer.writerows(json.loads(scores.read_text()))


if __name__ == "__main__":
    main()
