#!/usr/bin/env bash
set -euo pipefail

# Exp 9: Path B on 60/20/20 random Cora splits (matched seed-for-seed with Exp 8).
# Supports frozen embeddings from prepare_cora_tape.py (default) or optional TAPE .emb paths:
#   TAPE_EMB_ORIG=/path/to/cora_orig.emb TAPE_EMB_EXPL=/path/to/cora_expl.emb bash run_cora_exp9_602020_pathB.sh

SEEDS=(${SEEDS:-0 1 2 3 4})
GPUS=(${GPUS:-0})
TAPE_CACHE_DIR="${TAPE_CACHE_DIR:-./data/Cora/tape_cache}"
TAPE_EMB_ORIG="${TAPE_EMB_ORIG:-}"
TAPE_EMB_EXPL="${TAPE_EMB_EXPL:-}"
LOG_DIR="cora_exp9_logs"
CKPT_ROOT="cora_exp9_ckpt"
SUMMARY_ONLY="${SUMMARY_ONLY:-0}"

mkdir -p "$LOG_DIR" "$CKPT_ROOT"

BASE_FLAGS="--dataset cora --split_mode 60_20_20 --hop_mode file --hop_file cora_4hops_ego_biased_8heads.json --max_hops 4 --num_heads 8 --num_layers 2 --ffn_ratio 2.0 --num_parts 1 --batch_size 1 --dropout 0.4 --in_weight_decay 0.002 --linear_head --weight_decay 0.0005 --lr 0.002 --lr_min 0.0001 --max_epochs 500 --patience 100 --reduce_lr_patience 30 --no_random_global --normalize_features --missing_shell self --diag_routing --consistency_weight 0.5 --consistency_temp 0.5 --drop_mask_prob 0.2 --save_preds"

ORIG_FLAGS="--feature_view tape_orig --tape_cache_dir $TAPE_CACHE_DIR --hidden_dim 128 --in_dropout 0.3"
[[ -n "$TAPE_EMB_ORIG" ]] && ORIG_FLAGS="$ORIG_FLAGS --tape_emb_path $TAPE_EMB_ORIG"

EXPL_FLAGS="--feature_view tape_expl --tape_cache_dir $TAPE_CACHE_DIR --hidden_dim 128 --in_dropout 0.3"
[[ -n "$TAPE_EMB_EXPL" ]] && EXPL_FLAGS="$EXPL_FLAGS --tape_emb_path $TAPE_EMB_EXPL"

VIEWS=(
  "bow|--feature_view bow --hidden_dim 128 --in_dropout 0.6"
  "tape_orig|$ORIG_FLAGS"
  "tape_expl|$EXPL_FLAGS"
  "tape_llm_pred|--feature_view tape_llm_pred --tape_cache_dir $TAPE_CACHE_DIR --hidden_dim 64 --in_dropout 0.1"
)

if [[ "$SUMMARY_ONLY" != "1" ]]; then
  if [[ -z "$TAPE_EMB_ORIG" && ! -f "$TAPE_CACHE_DIR/h_orig.pt" ]]; then
    echo "ERROR: Missing $TAPE_CACHE_DIR/h_orig.pt (or set TAPE_EMB_ORIG). Run prepare_cora_tape.py first." >&2
    exit 1
  fi
  pids=()
  job_idx=0
  for entry in "${VIEWS[@]}"; do
    name="${entry%%|*}"
    vflags="${entry#*|}"
    if [[ "$name" == "tape_expl" && -z "$TAPE_EMB_EXPL" && ! -f "$TAPE_CACHE_DIR/h_expl.pt" ]]; then
      echo "[skip] $name (missing $TAPE_CACHE_DIR/h_expl.pt)"
      continue
    fi
    if [[ "$name" == "tape_llm_pred" && ! -f "$TAPE_CACHE_DIR/h_llm_pred.pt" ]]; then
      echo "[skip] $name (missing $TAPE_CACHE_DIR/h_llm_pred.pt)"
      continue
    fi
    for s in "${SEEDS[@]}"; do
      if [[ "$name" == "bow" && -f "cora_exp8_ckpt/bow_s${s}/best_preds.pt" && ! -f "$CKPT_ROOT/bow_s${s}/best_preds.pt" ]]; then
        mkdir -p "$CKPT_ROOT/bow_s${s}"
        cp "cora_exp8_ckpt/bow_s${s}/best_preds.pt" "$CKPT_ROOT/bow_s${s}/best_preds.pt"
        [[ -f "cora_exp8_logs/bow_s${s}.log" ]] && cp "cora_exp8_logs/bow_s${s}.log" "$LOG_DIR/bow_s${s}.log"
        echo "[reuse] copied bow seed $s from Exp 8"
        continue
      fi
      gpu="${GPUS[$((job_idx % ${#GPUS[@]}))]}"
      job_idx=$((job_idx + 1))
      log="$LOG_DIR/${name}_s${s}.log"
      ckpt="$CKPT_ROOT/${name}_s${s}"
      mkdir -p "$ckpt"
      CUDA_VISIBLE_DEVICES="$gpu" python -u train_cora_tape.py \
        $BASE_FLAGS $vflags --seed "$s" --split_seed "$s" --save_dir "$ckpt" > "$log" 2>&1 &
      pids+=($!)
      if (( ${#pids[@]} >= ${#GPUS[@]} * 2 )); then
        wait -n || true
      fi
    done
  done
  wait
fi

echo "=== Exp 9: Path B (60/20/20 Cora) Single Views ==="
printf "%-18s %16s %16s %6s %8s\n" "view" "val Acc" "test Acc" "runs" "best ep"
for entry in "${VIEWS[@]}"; do
  name="${entry%%|*}"
  python - "$LOG_DIR" "$name" "${SEEDS[*]}" << 'PY'
import os, re, sys, numpy as np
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
echo "=== Exp 9: Path B (60/20/20) Late Ensembles ==="
python eval_tape_ensemble.py --ckpt_root "$CKPT_ROOT" --views bow tape_orig --seeds "${SEEDS[@]}" --label "bow+orig" || true
python eval_tape_ensemble.py --ckpt_root "$CKPT_ROOT" --views bow tape_orig tape_expl --seeds "${SEEDS[@]}" --label "bow+orig+expl" || true
python eval_tape_ensemble.py --ckpt_root "$CKPT_ROOT" --views bow tape_orig tape_expl tape_llm_pred --seeds "${SEEDS[@]}" --label "all_4_pathB_602020" || true
