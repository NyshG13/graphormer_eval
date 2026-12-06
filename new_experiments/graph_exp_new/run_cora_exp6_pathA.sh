#!/usr/bin/env bash
set -euo pipefail

# Exp 6: Path A (Standard 140-label Planetoid Cora split, pure BoW + graph views).
# Trains decoupled views on grand05_h8_clean and evaluates late probability/logit ensembles.

SEEDS=(${SEEDS:-0 1 2 3 4})
GPUS=(${GPUS:-0})
LOG_DIR="cora_exp6_logs"
CKPT_ROOT="cora_exp6_ckpt"
SUMMARY_ONLY="${SUMMARY_ONLY:-0}"

mkdir -p "$LOG_DIR" "$CKPT_ROOT"

BASE_FLAGS="--dataset cora --split_mode planetoid --hop_mode file --hop_file cora_4hops_ego_biased_8heads.json --max_hops 4 --num_heads 8 --num_layers 2 --ffn_ratio 2.0 --num_parts 1 --batch_size 1 --dropout 0.4 --in_weight_decay 0.002 --linear_head --weight_decay 0.0005 --lr 0.002 --lr_min 0.0001 --max_epochs 500 --patience 100 --reduce_lr_patience 30 --no_random_global --normalize_features --missing_shell self --diag_routing --consistency_weight 0.5 --consistency_temp 0.5 --drop_mask_prob 0.2 --save_preds"

VIEWS=(
  "bow|--feature_view bow --hidden_dim 128 --in_dropout 0.6"
  "diffused_bow|--feature_view diffused_bow --diffuse_steps 2 --feature_norm l2 --hidden_dim 128 --in_dropout 0.3"
  "teacher_pred|--feature_view teacher_pred --diffuse_steps 2 --hidden_dim 64 --in_dropout 0.1"
  "struct_motifs|--feature_view struct_motifs --use_node_motifs --rwse_steps 16 --feature_norm standard --hidden_dim 64 --in_dropout 0.1"
)

if [[ "$SUMMARY_ONLY" != "1" ]]; then
  pids=()
  job_idx=0
  for entry in "${VIEWS[@]}"; do
    name="${entry%%|*}"
    vflags="${entry#*|}"
    for s in "${SEEDS[@]}"; do
      gpu="${GPUS[$((job_idx % ${#GPUS[@]}))]}"
      job_idx=$((job_idx + 1))
      log="$LOG_DIR/${name}_s${s}.log"
      ckpt="$CKPT_ROOT/${name}_s${s}"
      mkdir -p "$ckpt"
      CUDA_VISIBLE_DEVICES="$gpu" python -u train_cora_tape.py \
        $BASE_FLAGS $vflags --seed "$s" --save_dir "$ckpt" > "$log" 2>&1 &
      pids+=($!)
      if (( ${#pids[@]} >= ${#GPUS[@]} * 2 )); then
        wait -n || true
      fi
    done
  done
  wait
fi

echo "=== Exp 6: Path A (140-label Cora) Single Views ==="
printf "%-18s %16s %16s %6s %8s\n" "view" "val Acc" "test Acc" "runs" "best ep"
for entry in "${VIEWS[@]}"; do
  name="${entry%%|*}"
  python - "$LOG_DIR" "$name" "${SEEDS[*]}" << 'PY'
import glob, math, os, re, sys, numpy as np
log_dir, name, seeds_str = sys.argv[1], sys.argv[2], sys.argv[3]
seeds = seeds_str.split()
vals, tests, eps = [], [], []
for s in seeds:
    p = os.path.join(log_dir, f"{name}_s{s}.log")
    if not os.path.exists(p):
        continue
    txt = open(p, errors="replace").read()
    m = re.search(r"BEST:\s+val\s+\S+\s+([0-9.]+)\s*\|\s*test\s+\S+\s+([0-9.]+)\s*\(epoch\s+(\d+)\)", txt)
    if m:
        vals.append(float(m.group(1)))
        tests.append(float(m.group(2)))
        eps.append(int(m.group(3)))
if vals:
    vm, vs = np.mean(vals), np.std(vals)
    tm, ts = np.mean(tests), np.std(tests)
    print(f"{name:<18s} {vm:0.4f}±{vs:0.4f} {tm:0.4f}±{ts:0.4f} {len(vals)}/{len(seeds):<4d} {int(round(np.mean(eps))):>6d}")
else:
    print(f"{name:<18s} {'--':>16s} {'--':>16s} 0/{len(seeds):<4d} {'--':>8s}")
PY
done

echo ""
echo "=== Exp 6: Path A Late Ensembles ==="
python eval_tape_ensemble.py --ckpt_root "$CKPT_ROOT" --views bow diffused_bow --seeds "${SEEDS[@]}" --label "bow+diffused" || true
python eval_tape_ensemble.py --ckpt_root "$CKPT_ROOT" --views bow diffused_bow teacher_pred --seeds "${SEEDS[@]}" --label "bow+diffused+teacher" || true
python eval_tape_ensemble.py --ckpt_root "$CKPT_ROOT" --views bow diffused_bow teacher_pred struct_motifs --seeds "${SEEDS[@]}" --label "all_4_pathA" || true
