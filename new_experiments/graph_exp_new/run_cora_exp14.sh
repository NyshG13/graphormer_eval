#!/usr/bin/env bash
set -euo pipefail

# Exp 14: Is 92% the same target, and is the LM the bottleneck?
#   Phase A  error-overlap diagnostic on Exp 12 + Exp 13 checkpoints (no training, seconds)
#   Phase B  re-run the best pipeline on TAPE's EXACT 60/20/20 splits (TAPE seeds 0-3):
#            make_tape_splits -> 5-fold OOF bge-base on those splits -> LaMP x4 + APPNP x4 + LM x2
#            and compare with the SAME model set on our PyG-order splits (seeds 0-3)
#   Phase C  stronger LM: 5-fold OOF bge-large on our splits -> LaMP x4 + APPNP x4 + LM x2,
#            then fuse with Exp 12/13 and re-run the diagnostic
#
# Run all:   nohup env GPUS="0" bash run_cora_exp14.sh > cora_exp14_summary.txt 2>&1 &
# Subset:    PHASES="A" ...   |   PHASES="B" ...   |   SUMMARY_ONLY=1 (re-print tables only)
# Needs: TAPE repo with cora_orig + gpt_responses at $TAPE_REPO_DIR (as for Exp 12),
#        ./data/Cora/tape_oof_cache (Exp 12), cora_exp12_ckpt + cora_exp13_ckpt.

PHASES="${PHASES:-A B C}"
SEEDS=(${SEEDS:-0 1 2 3 4})
TAPE_SEEDS=(${TAPE_SEEDS:-0 1 2 3})
GPUS=(${GPUS:-0})
JOBS_PER_GPU="${JOBS_PER_GPU:-3}"
NUM_INITS="${NUM_INITS:-3}"
SUMMARY_ONLY="${SUMMARY_ONLY:-0}"
TAPE_REPO_DIR="${TAPE_REPO_DIR:-/tmp/TAPE}"
GPT_PRED_PATH="${GPT_PRED_PATH:-./data/Cora/tape_cache/h_llm_pred.pt}"
LM_BASE="${LM_BASE:-BAAI/bge-base-en-v1.5}"
LM_LARGE="${LM_LARGE:-BAAI/bge-large-en-v1.5}"
LM_LARGE_LR="${LM_LARGE_LR:-2e-5}"
LM_LARGE_BS="${LM_LARGE_BS:-16}"
EXP12="${EXP12_CKPT:-cora_exp12_ckpt}"
EXP13="${EXP13_CKPT:-cora_exp13_ckpt}"
SPLIT_DIR_TAPE="./data/Cora/splits_tape"
OOF_TAPESPLIT="./data/Cora/tape_oof_cache_tapesplit"
OOF_LARGE="./data/Cora/tape_oof_cache_large"
CK_B="cora_exp14b_tapesplit_ckpt"
CK_C="cora_exp14c_large_ckpt"
LOG_DIR="cora_exp14_logs"
mkdir -p "$LOG_DIR"

has_phase() { [[ " $PHASES " == *" $1 "* ]]; }
echo "[exp14] phases: $PHASES | seeds: ${SEEDS[*]} | TAPE seeds: ${TAPE_SEEDS[*]} | GPUs: ${GPUS[*]} | $(date)"

LAMP_VIEWS=(
  "lamp_appnp|--backbone appnp --prop_steps 10 --prop_alpha 0.1 --lr 0.01"
  "lamp_unimp_prop|--backbone unimp --out_prop_steps 10"
  "lamp_unimp_text|--backbone unimp --views orig expl lmpred gptpred"
  "lamp_gcnii|--backbone gcnii --num_layers 8 --lr 0.005"
)
APPNP_VIEWS=(
  "appnp_bow|--feature_view bow --normalize_features --hidden_dim 128 --in_dropout 0.5 --dropout 0.5 --prop_steps 10 --appnp_alpha 0.1 --lr 0.01 --select_by val_loss"
  "appnp_orig|--feature_view tape_orig --hidden_dim 128 --in_dropout 0.3 --dropout 0.5 --prop_steps 10 --appnp_alpha 0.1 --lr 0.01 --select_by val_loss"
  "appnp_expl|--feature_view tape_expl --hidden_dim 128 --in_dropout 0.3 --dropout 0.5 --prop_steps 10 --appnp_alpha 0.1 --lr 0.01 --select_by val_loss"
  "appnp_pred|--feature_view tape_llm_pred --hidden_dim 64 --in_dropout 0.1 --dropout 0.4 --prop_steps 10 --appnp_alpha 0.1 --lr 0.01 --select_by val_loss"
)
ALL_VIEWS=(lamp_appnp lamp_unimp_prop lamp_unimp_text lamp_gcnii appnp_bow appnp_orig appnp_expl appnp_pred lm_orig lm_expl)

MAX_JOBS=$(( ${#GPUS[@]} * JOBS_PER_GPU ))
RUNNING=0
JOB_IDX=0
launch() {  # launch LOGFILE CMD...   (throttled, round-robin over GPUS)
  local log="$1"; shift
  local gpu="${GPUS[$((JOB_IDX % ${#GPUS[@]}))]}"
  JOB_IDX=$((JOB_IDX + 1))
  CUDA_VISIBLE_DEVICES="$gpu" "$@" > "$log" 2>&1 &
  RUNNING=$((RUNNING + 1))
  if (( RUNNING >= MAX_JOBS )); then
    wait -n || true
    RUNNING=$((RUNNING - 1))
  fi
}
drain() { wait || true; RUNNING=0; }

check_oof() {  # check_oof DIR seeds...
  local dir="$1"; shift
  for s in "$@"; do
    for f in h_orig_s${s}.pt h_expl_s${s}.pt h_pred_s${s}.pt lm_orig_preds_s${s}.pt lm_expl_preds_s${s}.pt; do
      [[ -f "$dir/$f" ]] || { echo "ERROR: missing $dir/$f" >&2; return 1; }
    done
  done
}

run_graph_views() {  # run_graph_views CKPT_ROOT TAG OOF_DIR SPLIT_DIR(or "") seeds...
  local ck="$1" tag="$2" oof="$3" sdir="$4"; shift 4
  local s entry name vflags split_flag emb
  for s in "$@"; do
    split_flag=""
    [[ -n "$sdir" ]] && split_flag="--split_file $sdir/split_s${s}.pt"
    for v in lm_orig lm_expl; do
      mkdir -p "$ck/${v}_s${s}"
      cp "$oof/${v}_preds_s${s}.pt" "$ck/${v}_s${s}/best_preds.pt"
    done
    for entry in "${LAMP_VIEWS[@]}"; do
      name="${entry%%|*}"; vflags="${entry#*|}"
      mkdir -p "$ck/${name}_s${s}"
      launch "$LOG_DIR/${tag}_${name}_s${s}.log" python -u train_cora_exp13_lamp.py \
        --oof_dir "$oof" --gpt_pred_path "$GPT_PRED_PATH" --num_inits "$NUM_INITS" --cs \
        $vflags $split_flag --seed "$s" --split_seed "$s" --device cuda:0 --save_dir "$ck/${name}_s${s}"
    done
    for entry in "${APPNP_VIEWS[@]}"; do
      name="${entry%%|*}"; vflags="${entry#*|}"
      emb=""
      case "$name" in
        appnp_orig) emb="--tape_emb_path $oof/h_orig_s${s}.pt" ;;
        appnp_expl) emb="--tape_emb_path $oof/h_expl_s${s}.pt" ;;
        appnp_pred) emb="--tape_emb_path $oof/h_pred_s${s}.pt" ;;
      esac
      mkdir -p "$ck/${name}_s${s}"
      launch "$LOG_DIR/${tag}_${name}_s${s}.log" python -u train_cora_exp11_gnn.py \
        --split_mode 60_20_20 $vflags $emb $split_flag --seed "$s" --split_seed "$s" --save_dir "$ck/${name}_s${s}"
    done
  done
  drain
}

specs() {  # specs ROOT view... -> ROOT:view ...
  local root="$1"; shift
  local v; for v in "$@"; do printf '%s:%s ' "$root" "$v"; done
}
EXP13_SET="$(specs "$EXP13" lamp_appnp lamp_unimp_prop lamp_unimp_text lamp_gcnii)"
EXP12_SET="$(specs "$EXP12" appnp_bow appnp_orig appnp_expl appnp_pred lm_orig lm_expl)"
EXP12_HT="$(specs "$EXP12" ht_diffused ht_orig ht_expl ht_pred)"

# ------------------------------------------------------------------ Phase A
if has_phase A; then
  echo ""
  echo "################ Phase A: error-overlap diagnostic (Exp 12 + Exp 13, our splits) ################"
  python analyze_exp14_errors.py --seeds "${SEEDS[@]}" --label "exp12+exp13 fusion_full (14 models)" \
    --specs $(specs "$EXP13" lamp_unimp lamp_unimp_reuse lamp_gcnii lamp_appnp) $EXP12_HT $EXP12_SET || true
fi

# ------------------------------------------------------------------ Phase B / C training
if [[ "$SUMMARY_ONLY" != "1" ]]; then
  if has_phase B; then
    echo "[B] building TAPE splits + OOF bge-base on TAPE splits ($(date))"
    python make_tape_splits.py --tape_repo_dir "$TAPE_REPO_DIR" --out_dir "$SPLIT_DIR_TAPE" --seeds "${TAPE_SEEDS[@]}" \
      > "$LOG_DIR/B_make_splits.log" 2>&1 \
      && grep -h "tape split\|label agreement\|align\]" "$LOG_DIR/B_make_splits.log" \
      || echo "[B] make_tape_splits.py FAILED (see $LOG_DIR/B_make_splits.log) -> Phase B will be skipped"
  fi
  # LM fine-tuning: B (base, TAPE splits) and C (large, our splits); in parallel when >=2 GPUs
  prep_pids=()
  if has_phase B; then
    CUDA_VISIBLE_DEVICES="${GPUS[0]}" python -u prepare_cora_tape_oof.py --tape_repo_dir "$TAPE_REPO_DIR" \
      --model_name "$LM_BASE" --split_dir "$SPLIT_DIR_TAPE" --out_dir "$OOF_TAPESPLIT" --seeds "${TAPE_SEEDS[@]}" \
      --device cuda:0 > "$LOG_DIR/B_prep_oof_base_tapesplit.log" 2>&1 &
    prep_pids+=($!)
    (( ${#GPUS[@]} >= 2 )) || { wait "${prep_pids[@]}" || true; prep_pids=(); }
  fi
  if has_phase C; then
    echo "[C] 5-fold OOF fine-tuning $LM_LARGE on our splits ($(date))"
    CUDA_VISIBLE_DEVICES="${GPUS[$(( ${#GPUS[@]} - 1 ))]}" python -u prepare_cora_tape_oof.py --tape_repo_dir "$TAPE_REPO_DIR" \
      --model_name "$LM_LARGE" --lr "$LM_LARGE_LR" --batch_size "$LM_LARGE_BS" --out_dir "$OOF_LARGE" --seeds "${SEEDS[@]}" \
      --device cuda:0 > "$LOG_DIR/C_prep_oof_large.log" 2>&1 &
    prep_pids+=($!)
  fi
  (( ${#prep_pids[@]} )) && { wait "${prep_pids[@]}" || true; }
  echo "[exp14] LM fine-tuning done ($(date))"

  if has_phase B && check_oof "$OOF_TAPESPLIT" "${TAPE_SEEDS[@]}"; then
    echo "[B] training graph views on TAPE splits ($(date))"
    run_graph_views "$CK_B" B "$OOF_TAPESPLIT" "$SPLIT_DIR_TAPE" "${TAPE_SEEDS[@]}"
  fi
  if has_phase C && check_oof "$OOF_LARGE" "${SEEDS[@]}"; then
    echo "[C] training graph views on bge-large OOF features ($(date))"
    run_graph_views "$CK_C" C "$OOF_LARGE" "" "${SEEDS[@]}"
  fi
fi

E13="python eval_exp13_ensemble.py"
# ------------------------------------------------------------------ Phase B results
if has_phase B; then
  echo ""
  echo "################ Phase B: TAPE's exact splits (seeds ${TAPE_SEEDS[*]}) vs our splits ################"
  grep -h "tape split\|label agreement\|align\]" "$LOG_DIR/B_make_splits.log" 2>/dev/null || true
  grep -h "5-FOLD ENS\|^TA \|^EXPL " "$LOG_DIR/B_prep_oof_base_tapesplit.log" 2>/dev/null || true
  python summarize_exp_logs.py --log_dir "$LOG_DIR" --views $(printf 'B_%s ' "${ALL_VIEWS[@]:0:8}") \
    --seeds "${TAPE_SEEDS[@]}" --title "B: single models on TAPE splits" || true
  $E13 --seeds "${TAPE_SEEDS[@]}" --label "B: TAPE splits, 10 models" --specs $(specs "$CK_B" "${ALL_VIEWS[@]}") || true
  $E13 --seeds "${TAPE_SEEDS[@]}" --label "REF: our splits, same 10 models (seeds ${TAPE_SEEDS[*]})" \
    --specs $EXP13_SET $EXP12_SET || true
  python analyze_exp14_errors.py --seeds "${TAPE_SEEDS[@]}" --label "B: TAPE splits, 10 models" \
    --specs $(specs "$CK_B" "${ALL_VIEWS[@]}") || true
fi

# ------------------------------------------------------------------ Phase C results
if has_phase C; then
  echo ""
  echo "################ Phase C: bge-large OOF LM ($LM_LARGE) on our splits ################"
  grep -h "5-FOLD ENS\|^TA \|^EXPL " "$LOG_DIR/C_prep_oof_large.log" 2>/dev/null || true
  python summarize_exp_logs.py --log_dir "$LOG_DIR" --views $(printf 'C_%s ' "${ALL_VIEWS[@]:0:8}") \
    --seeds "${SEEDS[@]}" --title "C: single models on bge-large features" || true
  $E13 --seeds "${SEEDS[@]}" --label "C: bge-large, 10 models" --specs $(specs "$CK_C" "${ALL_VIEWS[@]}") || true
  $E13 --seeds "${SEEDS[@]}" --label "REF: bge-base (Exp 12/13), same 10 models" --specs $EXP13_SET $EXP12_SET || true
  $E13 --seeds "${SEEDS[@]}" --label "C: bge-large + bge-base fusion (24 models)" \
    --specs $(specs "$CK_C" "${ALL_VIEWS[@]}") $EXP13_SET $EXP12_SET $EXP12_HT || true
  python analyze_exp14_errors.py --seeds "${SEEDS[@]}" --label "C: bge-large + bge-base fusion" \
    --specs $(specs "$CK_C" "${ALL_VIEWS[@]}") $EXP13_SET $EXP12_SET $EXP12_HT || true
fi
echo ""
echo "[exp14] finished $(date)"
