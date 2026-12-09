#!/usr/bin/env bash
set -euo pipefail

# Exp 13: 60/20/20 LaMP -- Label-aware Multi-view Propagation (UniMP masked-label
# graph transformer over early-fused BoW + OOF-BGE TA/EXPL + OOF LM preds + GPT preds)
# + validation-tuned Correct & Smooth on single models and on Exp 12+13 ensembles.
#
# Prerequisites (from Exp 12 / Exp 7-9; nothing new to precompute):
#   ./data/Cora/tape_oof_cache/h_{orig,expl,pred}_s{seed}.pt   (prepare_cora_tape_oof.py)  REQUIRED
#   ./data/Cora/tape_cache/h_llm_pred.pt                        (prepare_cora_tape.py)      optional (gptpred view)
#   ./cora_exp12_ckpt/*                                         (run_cora_exp12_602020_oof.sh) optional (fusion)

SEEDS=(${SEEDS:-0 1 2 3 4})
GPUS=(${GPUS:-0})
JOBS_PER_GPU="${JOBS_PER_GPU:-3}"
NUM_INITS="${NUM_INITS:-3}"
TAPE_OOF_DIR="${TAPE_OOF_DIR:-./data/Cora/tape_oof_cache}"
GPT_PRED_PATH="${GPT_PRED_PATH:-./data/Cora/tape_cache/h_llm_pred.pt}"
EXP12_CKPT="${EXP12_CKPT:-cora_exp12_ckpt}"
LOG_DIR="cora_exp13_logs"
CKPT_ROOT="cora_exp13_ckpt"
SUMMARY_ONLY="${SUMMARY_ONLY:-0}"

mkdir -p "$LOG_DIR" "$CKPT_ROOT"

COMMON="--oof_dir $TAPE_OOF_DIR --gpt_pred_path $GPT_PRED_PATH --num_inits $NUM_INITS --cs"

VIEWS=(
  # main model: UniMP backbone, all 5 views, masked label prediction
  "lamp_unimp|--backbone unimp"
  # ablation: identical but no label input (isolates the label-trick gain)
  "lamp_unimp_nolabel|--backbone unimp --no_label"
  # + label reuse (2 refinement passes feeding back soft predictions)
  "lamp_unimp_reuse|--backbone unimp --label_reuse_iters 2"
  # + 10-step APPNP smoothing of the output logits
  "lamp_unimp_prop|--backbone unimp --out_prop_steps 10"
  # stronger regularisation (BoW projection overfits after ~30 epochs at lr 5e-3)
  "lamp_unimp_reg|--backbone unimp --lr 0.002 --in_dropout_bow 0.7 --dropout 0.6"
  # text-only (no BoW)
  "lamp_unimp_text|--backbone unimp --views orig expl lmpred gptpred"
  # alternative backbones with the same label-aware fusion front-end
  "lamp_gcnii|--backbone gcnii --num_layers 8 --lr 0.005"
  "lamp_appnp|--backbone appnp --prop_steps 10 --prop_alpha 0.1 --lr 0.01"
)

if [[ "$SUMMARY_ONLY" != "1" ]]; then
  for s in "${SEEDS[@]}"; do
    for f in "h_orig_s${s}.pt" "h_expl_s${s}.pt" "h_pred_s${s}.pt"; do
      if [[ ! -f "$TAPE_OOF_DIR/$f" ]]; then
        echo "ERROR: Missing $TAPE_OOF_DIR/$f. Run prepare_cora_tape_oof.py (Exp 12 prerequisite) first." >&2
        exit 1
      fi
    done
  done
  [[ -f "$GPT_PRED_PATH" ]] || echo "WARNING: $GPT_PRED_PATH missing -> gptpred view will be dropped."

  max_jobs=$(( ${#GPUS[@]} * JOBS_PER_GPU ))
  running=0
  job_idx=0
  for entry in "${VIEWS[@]}"; do
    name="${entry%%|*}"
    vflags="${entry#*|}"
    for s in "${SEEDS[@]}"; do
      gpu="${GPUS[$((job_idx % ${#GPUS[@]}))]}"
      job_idx=$((job_idx + 1))
      ckpt="$CKPT_ROOT/${name}_s${s}"
      mkdir -p "$ckpt"
      CUDA_VISIBLE_DEVICES="$gpu" python -u train_cora_exp13_lamp.py \
        $COMMON $vflags --seed "$s" --split_seed "$s" --device cuda:0 --save_dir "$ckpt" \
        > "$LOG_DIR/${name}_s${s}.log" 2>&1 &
      running=$((running + 1))
      if (( running >= max_jobs )); then
        wait -n || true
        running=$((running - 1))
      fi
    done
  done
  wait
fi

echo "=== Exp 13: 60/20/20 LaMP single models (init-ensemble x${NUM_INITS}) ==="
printf "%-22s %16s %16s %16s %16s %6s\n" "view" "val Acc" "test Acc" "C&S val" "C&S test" "runs"
for entry in "${VIEWS[@]}"; do
  name="${entry%%|*}"
  python - "$LOG_DIR" "$name" "${SEEDS[*]}" << 'PY'
import os, re, sys, numpy as np
log_dir, name, seeds = sys.argv[1], sys.argv[2], sys.argv[3].split()
v, t, cv, ct = [], [], [], []
for s in seeds:
    p = os.path.join(log_dir, f"{name}_s{s}.log")
    if not os.path.exists(p):
        continue
    txt = open(p, errors="replace").read()
    m = re.search(r"BEST:\s+val Acc\s+([0-9.]+)\s*\|\s*test Acc\s+([0-9.]+)", txt)
    c = re.search(r"CS:\s+val Acc\s+([0-9.]+)\s*\|\s*test Acc\s+([0-9.]+)", txt)
    if m:
        v.append(float(m.group(1))); t.append(float(m.group(2)))
    if c:
        cv.append(float(c.group(1))); ct.append(float(c.group(2)))
f = lambda a: f"{np.mean(a):.4f}±{np.std(a):.4f}" if a else "--"
print(f"{name:<22s} {f(v):>16s} {f(t):>16s} {f(cv):>16s} {f(ct):>16s} {len(v)}/{len(seeds)}")
PY
done

E="python eval_exp13_ensemble.py --seeds ${SEEDS[*]}"
C="$CKPT_ROOT"
echo ""
echo "=== Exp 13: Ensembles (+ val-tuned Correct & Smooth, train labels only) ==="
$E --label "lamp_backbones_3" --specs $C:lamp_unimp $C:lamp_gcnii $C:lamp_appnp || true
$E --label "lamp_label_all_7" --specs $C:lamp_unimp $C:lamp_unimp_reuse $C:lamp_unimp_prop $C:lamp_unimp_reg \
   $C:lamp_unimp_text $C:lamp_gcnii $C:lamp_appnp || true

if [[ -d "$EXP12_CKPT" ]]; then
  X="$EXP12_CKPT"
  echo ""
  echo "=== Exp 12 baseline + C&S only (isolates the C&S gain on hybrid_full_10) ==="
  $E --label "exp12_hybrid_full_10+CS" --specs $X:ht_diffused $X:ht_orig $X:ht_expl $X:ht_pred \
     $X:appnp_bow $X:appnp_orig $X:appnp_expl $X:appnp_pred $X:lm_orig $X:lm_expl || true
  echo ""
  echo "=== Exp 12 + Exp 13 fusion ==="
  $E --label "fusion_lamp3+exp12_lm_appnp" --specs $C:lamp_unimp $C:lamp_gcnii $C:lamp_appnp \
     $X:appnp_orig $X:appnp_expl $X:lm_orig $X:lm_expl || true
  $E --label "fusion_full" --specs $C:lamp_unimp $C:lamp_unimp_reuse $C:lamp_gcnii $C:lamp_appnp \
     $X:ht_diffused $X:ht_orig $X:ht_expl $X:ht_pred $X:appnp_bow $X:appnp_orig $X:appnp_expl $X:appnp_pred \
     $X:lm_orig $X:lm_expl || true
else
  echo "[info] $EXP12_CKPT not found -> skipping Exp 12 + Exp 13 fusion ensembles."
fi
