#!/usr/bin/env bash
# Controlled multi-seed Cora ablations on top of EXP 9 using train_cora_v2_motif.py.
# Tests 1-WL degree/shell fixes, graph motifs (triangles/RWSE/edge-motifs/adj-power),
# spectral LapPE, initial-feature residual, DropMask, and v2 shell/path/crosshop options.
#
# Usage:  bash run_cora_v2_ablations.sh
#         GPUS="3" SEEDS="0 1 2 3 4" bash run_cora_v2_ablations.sh
#         ONLY="exp9_v2_self wl1_deg_scale motif_edge_bias" bash run_cora_v2_ablations.sh
#         SUMMARY_ONLY=1 bash run_cora_v2_ablations.sh

set -uo pipefail

GPUS=${GPUS:-"0"}
SEEDS=${SEEDS:-"0 1 2"}
ONLY=${ONLY:-}
LOGS=${LOGS:-cora_v2_ablation_logs}
CKPT=${CKPT:-cora_v2_ablation_ckpt}
SUMMARY_ONLY=${SUMMARY_ONLY:-0}
WORKERS=${WORKERS:-0}

# EXP 9 base configuration (val Acc 0.8060 / test Acc 0.8250 in v1)
COMMON="--dataset cora --hop_mode file --hop_file cora_4hops_ego_biased_16heads.json \
--max_hops 4 --num_heads 16 --hidden_dim 128 --num_layers 2 --ffn_ratio 2.0 \
--num_parts 1 --batch_size 1 --dropout 0.6 --linear_head --weight_decay 0.0005 \
--lr 0.002 --lr_min 0.0001 --max_epochs 500 --patience 100 --reduce_lr_patience 30 \
--no_random_global --normalize_features --diag_routing --num_workers $WORKERS"

ABLATIONS=(
  "exp9_v2_self|--missing_shell self"
  "exp9_v2_legacy|--missing_shell legacy_global"
  "exp9_plateau|--missing_shell self --lr_scheduler plateau"
  "wl1_deg_scale|--missing_shell self --use_degree_scaling"
  "wl1_deg_emb|--missing_shell self --use_degree_emb"
  "wl1_deg_both|--missing_shell self --use_degree_emb --use_degree_scaling"
  "motif_adj_power|--missing_shell self --blend_adj_power"
  "motif_edge_bias|--missing_shell self --use_edge_motifs --use_edge_bias"
  "motif_node_rwse|--missing_shell self --use_node_motifs --rwse_steps 8"
  "spectral_lappe|--missing_shell self --use_lap_pe --lap_pe_dim 8"
  "init_res_02|--missing_shell self --init_residual_alpha 0.2"
  "drop_mask_02|--missing_shell self --drop_mask_prob 0.2"
  "crosshop_1lin|--missing_shell self --dynamic_cross_hop --one_linear_crosshop"
  "path_motif|--missing_shell self --use_edge_motifs --use_path_embeddings --one_linear_path --path_ties uniform --path_norm none"
  "combined_wl1_motif|--missing_shell self --use_degree_emb --use_degree_scaling --use_node_motifs --rwse_steps 8 --use_edge_motifs --use_edge_bias --blend_adj_power --init_residual_alpha 0.15"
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
      OMP_NUM_THREADS=1 nohup python -u train_cora_v2_motif.py $COMMON $flags \
        --seed "$seed" --device "cuda:$gpu" --save_dir "$CKPT/$run" \
        > "$log" 2>&1 &
      SLOT_PID[$gpu]=$!
      sleep 2
    done
  done
  wait
fi

# ---------------- summary ----------------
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
print(f"\n{'ablation':<22} {'val ACC':>15} {'test ACC':>15} {'runs':>6} {'best ep':>8} {'params':>7}")
for name, r in rows:
    if r is None:
        print(f"{name:<22} {'(running/failed)':>15}"); continue
    print(f"{name:<22} {r[0]:>8.4f}±{r[1]:.4f} {r[2]:>8.4f}±{r[3]:.4f} {r[4]:>3}/{r[5]:<2} "
          f"{r[6]:>8} {r[7]:>6}M")
print("\nSorted by val ACC (higher is better). Std over seeds.")
EOF
