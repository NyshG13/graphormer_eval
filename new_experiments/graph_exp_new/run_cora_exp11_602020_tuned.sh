#!/usr/bin/env bash
set -euo pipefail

# Exp 11 (Step 2): 60/20/20 Tuned HopMaskedTransformer (SGC + InitRes + Post-GAT)
# + Local APPNP Propagation Views on Exp 10's Fine-Tuned DeBERTa Embeddings.

SEEDS=(${SEEDS:-0 1 2 3 4})
GPUS=(${GPUS:-0})
TAPE_FT_DIR="${TAPE_FT_DIR:-./data/Cora/tape_finetune_cache}"
LOG_DIR="cora_exp11_logs"
CKPT_ROOT="cora_exp11_ckpt"
SUMMARY_ONLY="${SUMMARY_ONLY:-0}"

mkdir -p "$LOG_DIR" "$CKPT_ROOT"

HT_COMMON="--dataset cora --split_mode 60_20_20 --hop_mode file --hop_file cora_4hops_ego_biased_8heads.json --max_hops 4 --num_heads 8 --num_layers 2 --ffn_ratio 2.0 --num_parts 1 --batch_size 1 --dropout 0.4 --in_weight_decay 0.002 --linear_head --weight_decay 0.0005 --lr 0.002 --lr_min 0.0001 --max_epochs 400 --patience 80 --reduce_lr_patience 25 --no_random_global --normalize_features --missing_shell self --diag_routing --sgc_alpha 0.35 --init_residual_alpha 0.15 --num_post_gat_layers 1 --num_gat_heads 4 --consistency_weight 0.2 --consistency_temp 0.5 --drop_mask_prob 0.1 --save_preds"

HT_VIEWS=(
  "ht_bow|--feature_view bow --hidden_dim 128 --in_dropout 0.6"
  "ht_diffused|--feature_view diffused_bow --diffuse_steps 2 --feature_norm l2 --hidden_dim 128 --in_dropout 0.3"
  "ht_orig|--feature_view tape_orig --hidden_dim 128 --in_dropout 0.2"
  "ht_expl|--feature_view tape_expl --hidden_dim 128 --in_dropout 0.2"
  "ht_pred|--feature_view tape_llm_pred --hidden_dim 64 --in_dropout 0.1"
)

APPNP_VIEWS=(
  "appnp_bow|--feature_view bow --normalize_features --hidden_dim 128 --in_dropout 0.5 --dropout 0.5 --prop_steps 10 --appnp_alpha 0.1 --lr 0.01 --select_by val_loss"
  "appnp_orig|--feature_view tape_orig --hidden_dim 128 --in_dropout 0.3 --dropout 0.5 --prop_steps 10 --appnp_alpha 0.1 --lr 0.01 --select_by val_loss"
  "appnp_expl|--feature_view tape_expl --hidden_dim 128 --in_dropout 0.3 --dropout 0.5 --prop_steps 10 --appnp_alpha 0.1 --lr 0.01 --select_by val_loss"
  "appnp_pred|--feature_view tape_llm_pred --hidden_dim 64 --in_dropout 0.1 --dropout 0.4 --prop_steps 10 --appnp_alpha 0.1 --lr 0.01 --select_by val_loss"
)

if [[ "$SUMMARY_ONLY" != "1" ]]; then
  for s in "${SEEDS[@]}"; do
    for f in "h_orig_s${s}.pt" "h_expl_s${s}.pt" "h_pred_s${s}.pt"; do
      if [[ ! -f "$TAPE_FT_DIR/$f" ]]; then
        echo "ERROR: Missing $TAPE_FT_DIR/$f. Run prepare_cora_tape_finetune.py first." >&2
        exit 1
      fi
    done
  done

  pids=()
  job_idx=0
  for entry in "${HT_VIEWS[@]}"; do
    name="${entry%%|*}"
    vflags="${entry#*|}"
    for s in "${SEEDS[@]}"; do
      emb_flag=""
      [[ "$name" == "ht_orig" ]] && emb_flag="--tape_emb_path $TAPE_FT_DIR/h_orig_s${s}.pt"
      [[ "$name" == "ht_expl" ]] && emb_flag="--tape_emb_path $TAPE_FT_DIR/h_expl_s${s}.pt"
      [[ "$name" == "ht_pred" ]] && emb_flag="--tape_emb_path $TAPE_FT_DIR/h_pred_s${s}.pt"

      gpu="${GPUS[$((job_idx % ${#GPUS[@]}))]}"
      job_idx=$((job_idx + 1))
      log="$LOG_DIR/${name}_s${s}.log"
      ckpt="$CKPT_ROOT/${name}_s${s}"
      mkdir -p "$ckpt"
      CUDA_VISIBLE_DEVICES="$gpu" python -u train_cora_tape.py \
        $HT_COMMON $vflags $emb_flag --seed "$s" --split_seed "$s" --save_dir "$ckpt" > "$log" 2>&1 &
      pids+=($!)
      if (( ${#pids[@]} >= ${#GPUS[@]} * 2 )); then
        wait -n || true
      fi
    done
  done
  wait

  # Lightweight APPNP views (very fast; run sequentially or across GPUs)
  for entry in "${APPNP_VIEWS[@]}"; do
    name="${entry%%|*}"
    vflags="${entry#*|}"
    for s in "${SEEDS[@]}"; do
      emb_flag=""
      [[ "$name" == "appnp_orig" ]] && emb_flag="--tape_emb_path $TAPE_FT_DIR/h_orig_s${s}.pt"
      [[ "$name" == "appnp_expl" ]] && emb_flag="--tape_emb_path $TAPE_FT_DIR/h_expl_s${s}.pt"
      [[ "$name" == "appnp_pred" ]] && emb_flag="--tape_emb_path $TAPE_FT_DIR/h_pred_s${s}.pt"

      gpu="${GPUS[$((job_idx % ${#GPUS[@]}))]}"
      job_idx=$((job_idx + 1))
      log="$LOG_DIR/${name}_s${s}.log"
      ckpt="$CKPT_ROOT/${name}_s${s}"
      mkdir -p "$ckpt"
      CUDA_VISIBLE_DEVICES="$gpu" python -u train_cora_exp11_gnn.py \
        --split_mode 60_20_20 --seed "$s" --split_seed "$s" $vflags $emb_flag --save_dir "$ckpt" > "$log" 2>&1
    done
  done
fi

echo "=== Exp 11: 60/20/20 Tuned Transformer & APPNP Single Views ==="
printf "%-18s %16s %16s %6s %8s\n" "view" "val Acc" "test Acc" "runs" "best ep"
for entry in "${HT_VIEWS[@]}" "${APPNP_VIEWS[@]}"; do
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
echo "=== Exp 11: Tuned 60/20/20 & Hybrid Late Ensembles ==="
python eval_tape_ensemble.py --ckpt_root "$CKPT_ROOT" --views ht_orig ht_expl ht_pred --seeds "${SEEDS[@]}" --label "ht_text_pred" || true
python eval_tape_ensemble.py --ckpt_root "$CKPT_ROOT" --views ht_bow ht_diffused ht_orig ht_expl ht_pred --seeds "${SEEDS[@]}" --label "ht_all_5" || true
python eval_tape_ensemble.py --ckpt_root "$CKPT_ROOT" --views appnp_bow appnp_orig appnp_expl appnp_pred --seeds "${SEEDS[@]}" --label "appnp_all_4" || true
python eval_tape_ensemble.py --ckpt_root "$CKPT_ROOT" --views ht_orig ht_expl ht_pred appnp_orig appnp_expl appnp_pred --seeds "${SEEDS[@]}" --label "hybrid_text_6" || true
python eval_tape_ensemble.py --ckpt_root "$CKPT_ROOT" --views ht_diffused ht_orig ht_expl ht_pred appnp_bow appnp_orig appnp_expl appnp_pred --seeds "${SEEDS[@]}" --label "hybrid_all_8" || true
