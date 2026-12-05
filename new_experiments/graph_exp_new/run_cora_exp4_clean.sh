#!/usr/bin/env bash
# Exp 4: Clean combination of ONLY the winning flags from Exp 1, Exp 2, and Exp 3
# (drops qk_norm, poly_gate, spectral_lappe, wl1_deg_emb, motif_edge_bias, crosshop_1lin).
#
# Winners combined:
#   - Exp 1: missing_shell self, init_residual_alpha 0.15, (optional use_degree_scaling + node motifs)
#   - Exp 2: heads8_hd16 (cora_4hops_ego_biased_8heads.json), in_dropout 0.6/0.7 + dropout 0.4, in_weight_decay 0.002
#   - Exp 3: consistency_weight 0.5 (GRAND KL + drop_mask_prob 0.2), sgc_alpha 0.5
#
# Usage:  GPUS="3" SEEDS="0 1 2 3 4" nohup bash run_cora_exp4_clean.sh > log_cora_exp4.log 2>&1 &
#         SUMMARY_ONLY=1 bash run_cora_exp4_clean.sh

set -uo pipefail

GPUS=${GPUS:-"0"}
SEEDS=${SEEDS:-"0 1 2 3 4"}
ONLY=${ONLY:-}
LOGS=${LOGS:-cora_exp4_logs}
CKPT=${CKPT:-cora_exp4_ckpt}
SUMMARY_ONLY=${SUMMARY_ONLY:-0}
WORKERS=${WORKERS:-0}

COMMON="--dataset cora --hop_mode file --hop_file cora_4hops_ego_biased_8heads.json \
--max_hops 4 --num_heads 8 --hidden_dim 128 --num_layers 2 --ffn_ratio 2.0 \
--num_parts 1 --batch_size 1 --in_dropout 0.6 --dropout 0.4 --in_weight_decay 0.002 \
--linear_head --weight_decay 0.0005 --lr 0.002 --lr_min 0.0001 --max_epochs 500 \
--patience 100 --reduce_lr_patience 30 --no_random_global --normalize_features \
--missing_shell self --diag_routing --num_workers $WORKERS"

GRAND="--consistency_weight 0.5 --consistency_temp 0.5 --drop_mask_prob 0.2"

ABLATIONS=(
  "pure_h8_indrop06|"
  "pure_h8_indrop07|--in_dropout 0.7"
  "pure_h8_initres|--init_residual_alpha 0.15"
  "pure_h8_wl1_motif|--init_residual_alpha 0.15 --use_degree_scaling --use_node_motifs --rwse_steps 8"
  "grand05_h8_clean|$GRAND"
  "grand05_h8_initres|--init_residual_alpha 0.15 $GRAND"
  "exp4_sgc05_grand|--init_residual_alpha 0.15 --sgc_alpha 0.5 $GRAND"
  "exp4_sgc05_grand_07|--in_dropout 0.7 --init_residual_alpha 0.15 --sgc_alpha 0.5 $GRAND"
)

mkdir -p "$LOGS" "$CKPT"
read -r -a GPU_LIST <<< "$GPUS"
declare -A SLOT_PID=()

wait_for_slot() {
  while true; do
    for g in "${GPU_LIST[@]}"; do
      pid=${SLOT_PID[$g]:-}
      if [[ -z "$pid" ]] || ! kill -0 "$pid" 2>/dev/null; then
        echo "$g"; return
      fi
    done
    sleep 10
  done
}

wanted() { [[ -z "$ONLY" || " $ONLY " == *" $1 "* ]]; }

if [[ "$SUMMARY_ONLY" == 0 ]]; then
  for seed in $SEEDS; do
    for entry in "${ABLATIONS[@]}"; do
      name=${entry%%|*}; flags=${entry#*|}
      wanted "$name" || continue
      run="${name}_s${seed}"
      log="$LOGS/$run.log"
      if [[ -f "$log" ]] && grep -q "^BEST:" "$log"; then
        echo "skip $run (done)"; continue
      fi
      gpu=$(wait_for_slot)
      echo "start $run on cuda:$gpu"
      # shellcheck disable=SC2086
      OMP_NUM_THREADS=1 nohup python -u train_cora_exp23.py $COMMON $flags \
        --seed "$seed" --device "cuda:$gpu" --save_dir "$CKPT/$run" \
        > "$log" 2>&1 &
      SLOT_PID[$gpu]=$!
      sleep 2
    done
  done
  wait
fi

python - "$LOGS" <<'EOF'
import glob, os, re, sys
from collections import defaultdict
logs = sys.argv[1]
pat = re.compile(r"^BEST: val \S+ ([0-9.]+) \| test \S+ ([0-9.]+) \(epoch (\d+)\)")
par = re.compile(r"trainable params:\s*([0-9.]+)M")
res = defaultdict(list)
for f in sorted(glob.glob(os.path.join(logs, "*.log"))):
    name = os.path.basename(f)[:-4].rsplit("_s", 1)[0]
    txt = open(f).read().splitlines()
    best = [m for m in map(pat.match, txt) if m]
    p = next((m.group(1) for m in map(par.search, txt) if m), "-")
    if best:
        m = best[-1]
        res[name].append((float(m.group(1)), float(m.group(2)), int(m.group(3)), p))
    else:
        res[name].append(None)
rows = []
for name, runs in res.items():
    done = [r for r in runs if r]
    if not done:
        rows.append((name, None)); continue
    v = [r[0] for r in done]; t = [r[1] for r in done]
    mean = lambda x: sum(x) / len(x)
    sd = lambda x: (sum((a - mean(x)) ** 2 for a in x) / len(x)) ** 0.5
    rows.append((name, (mean(v), sd(v), mean(t), sd(t), len(done), len(runs),
                        int(mean([r[2] for r in done])), done[0][3])))
rows.sort(key=lambda r: (r[1] is None, -(r[1][0] if r[1] else 0)))
print(f"\n{'ablation':<22} {'val Acc':>15} {'test Acc':>15} {'runs':>6} {'best ep':>8} {'params':>7}")
for name, r in rows:
    if r is None:
        print(f"{name:<22} {'(running/failed)':>15}"); continue
    print(f"{name:<22} {r[0]:>8.4f}±{r[1]:.4f} {r[2]:>8.4f}±{r[3]:.4f} {r[4]:>3}/{r[5]:<2} "
          f"{r[6]:>8} {r[7]:>6}M")
print("\nSorted by val Acc (higher is better). Std over seeds.")
EOF
