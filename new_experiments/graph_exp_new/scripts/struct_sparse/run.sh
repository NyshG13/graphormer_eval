#!/usr/bin/env bash
# EXP 1 — Peptides-struct: PART A (softmax, trial #103) vs PART B (sparse attention).
#
# One nohup call runs everything, in order:
#   PART A (4 seeds) -> push -> PART B tuning (val only) -> PART B final (4 seeds)
#   -> robustness (extra random edges) -> report -> push
#
#   cd new_experiments/graph_exp_new
#   mkdir -p logs/struct_sparse
#   nohup bash scripts/struct_sparse/run.sh > logs/struct_sparse/nohup.out 2>&1 &
#
# Resumable: a stage whose result JSON already exists is skipped, so re-running
# the same command after an interruption continues where it stopped.
#
#   --quick   2 epochs, 1 seed, 1 tuning config per variant; writes to
#             results/struct_sparse_quick/ and never pushes.

set -u -o pipefail

QUICK=0
for arg in "$@"; do
  case "$arg" in
    --quick) QUICK=1 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

# ---------------------------------------------------------------- environment
cd "$(dirname "$0")/../.." || exit 1          # -> new_experiments/graph_exp_new
EXP_DIR="$PWD"
REPO="$(git rev-parse --show-toplevel)"

# Never use the shared /tmp: it is cleaned under running jobs on this VM.
export TMPDIR="$REPO/external/tmp"
mkdir -p "$TMPDIR"

# Only physical GPU 3 unless the caller already chose a device.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"
export PYTHONPATH="$EXP_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

if [ "$QUICK" -eq 1 ]; then
  RESULTS="results/struct_sparse_quick"
  CKPTS="checkpoints_struct_sparse_quick"
  LOGS="logs/struct_sparse_quick"
  SEEDS=(0)
  RUN_ARGS=(--max_epochs 2 --patience 2)
else
  RESULTS="results/struct_sparse"
  CKPTS="checkpoints_struct_sparse"
  LOGS="logs/struct_sparse"
  SEEDS=(0 1 2 3)
  RUN_ARGS=()
fi
PROGRESS="$LOGS/progress.txt"
mkdir -p "$RESULTS"/{partA,tune,final,robust} "$CKPTS" "$LOGS"

log()  { echo "[$(date '+%F %T')] $*"; }
note() { echo "[$(date '+%F %T')] $*" >> "$PROGRESS"; }

STAGE_T0=0
stage_start() { STAGE_T0=$(date +%s); note "START  $1"; log "=== START $1"; }
stage_end()   {
  local el=$(( $(date +%s) - STAGE_T0 ))
  note "END    $1  elapsed ${el}s ($((el/3600))h$(( (el%3600)/60 ))m)"
  log "=== END $1 (${el}s)"
}

log "EXP 1 struct sparse attention | quick=$QUICK"
log "repo $REPO | exp dir $EXP_DIR | TMPDIR $TMPDIR"
log "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
python - <<'PY'
import torch
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)} "
          f"({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB), "
          f"visible devices: {torch.cuda.device_count()}", flush=True)
else:
    print("GPU: none visible — running on CPU", flush=True)
PY
note "=== run.sh start (quick=$QUICK, CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)"

# STRUCT_SPARSE_TRAIN_CMD exists so the pipeline test can substitute a stub
# trainer; leave it unset for real runs.
TRAIN="${STRUCT_SPARSE_TRAIN_CMD:-python -m scripts.struct_sparse.train_struct_sparse}"

# run <result-json> <log-name> <extra args...>
run() {
  local out="$1"; shift
  local name="$1"; shift
  if [ -f "$out" ]; then
    log "skip $name (result exists)"
    return 0
  fi
  log "run  $name"
  # shellcheck disable=SC2086
  $TRAIN --out "$out" --ckpt "$CKPTS/$name.pt" \
      ${RUN_ARGS[@]+"${RUN_ARGS[@]}"} "$@" \
      >> "$LOGS/$name.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    log "FAILED $name (exit $rc) — see $LOGS/$name.log"
    note "FAIL   $name (exit $rc)"
  fi
  return $rc
}

# push <message> — retries 3 times; prints what to copy by hand if it fails.
push() {
  local msg="$1"
  if [ "$QUICK" -eq 1 ]; then
    log "quick mode: not pushing"
    return 0
  fi
  ( cd "$REPO" && git add -A "new_experiments/graph_exp_new/$RESULTS" \
        "new_experiments/graph_exp_new/scripts/struct_sparse" >/dev/null 2>&1 )
  if ( cd "$REPO" && git diff --cached --quiet ); then
    log "nothing new to commit"
    return 0
  fi
  ( cd "$REPO" && git commit -q -m "$msg" ) || { log "commit failed"; return 1; }
  local branch
  branch="$( cd "$REPO" && git rev-parse --abbrev-ref HEAD )"
  for attempt in 1 2 3; do
    if ( cd "$REPO" && git push origin "$branch" ); then
      log "pushed ($msg)"
      note "PUSH   ok: $msg"
      return 0
    fi
    log "push attempt $attempt failed; retrying in 30s"
    sleep 30
  done
  log "PUSH FAILED after 3 attempts. Copy these by hand:"
  log "  $EXP_DIR/$RESULTS  (results + REPORT.md + results.csv)"
  log "  $EXP_DIR/$LOGS     (logs)"
  note "PUSH   FAILED: $msg"
  return 1
}

# --------------------------------------------------------------- PART A
stage_start "PART A — softmax baseline (#103), ${#SEEDS[@]} seed(s)"
for s in "${SEEDS[@]}"; do
  run "$RESULTS/partA/A_s$s.json" "A_s$s" \
      --variant A --seed "$s" --eval_test
done
stage_end "PART A"
python -m scripts.struct_sparse.report --dir "$RESULTS" >> "$LOGS/report.log" 2>&1
push "EXP1 struct sparse: PART A (softmax baseline, #103 config) results"

# --------------------------------------------------------------- PART B tuning
stage_start "PART B tuning — validation MAE only, seed 0"

# B1: alpha mode x warmup fraction
if [ "$QUICK" -eq 1 ]; then
  B1_GRID=("fixed 1.5 0.1")
  B2_GRID=("1.0 0.7")
else
  B1_GRID=("fixed 1.5 0.1" "fixed 1.5 0.3" "learnable 1.5 0.1" "learnable 1.5 0.3")
  B2_GRID=("0.1 0.5" "0.1 0.7" "1.0 0.5" "1.0 0.7")
fi

for spec in "${B1_GRID[@]}"; do
  set -- $spec
  mode="$1"; alpha="$2"; warm="$3"
  run "$RESULTS/tune/B1_${mode}_a${alpha}_w${warm}.json" "B1_tune_${mode}_a${alpha}_w${warm}" \
      --variant B1 --seed 0 \
      --attn_activation entmax --entmax_alpha_mode "$mode" \
      --entmax_alpha "$alpha" --entmax_warmup_frac "$warm"
done

for spec in "${B2_GRID[@]}"; do
  set -- $spec
  beta="$1"; rfin="$2"
  run "$RESULTS/tune/B2_b${beta}_r${rfin}.json" "B2_tune_b${beta}_r${rfin}" \
      --variant B2 --seed 0 \
      --attn_ib on --ib_beta "$beta" --ib_r_final "$rfin"
done

# B3 = best B1 x best B2, chosen on validation MAE alone.
B1_FLAGS="$(python -m scripts.struct_sparse.select_best --dir "$RESULTS/tune" --prefix B1 --show 2>>"$LOGS/select.log")"
B2_FLAGS="$(python -m scripts.struct_sparse.select_best --dir "$RESULTS/tune" --prefix B2 --show 2>>"$LOGS/select.log")"
log "best B1: $B1_FLAGS"
log "best B2: $B2_FLAGS"
if [ -z "$B1_FLAGS" ] || [ -z "$B2_FLAGS" ]; then
  log "FATAL: could not select the best B1/B2 config — stopping before the final runs"
  note "FAIL   tuning selection"
  exit 1
fi
# shellcheck disable=SC2086
run "$RESULTS/tune/B3_best.json" "B3_tune_best" \
    --variant B3 --seed 0 $B1_FLAGS $B2_FLAGS
stage_end "PART B tuning"

# --------------------------------------------------------------- PART B final
stage_start "PART B final — ${#SEEDS[@]} seed(s) per variant"
for s in "${SEEDS[@]}"; do
  # shellcheck disable=SC2086
  run "$RESULTS/final/B1_s$s.json" "B1_s$s" \
      --variant B1 --seed "$s" --eval_test $B1_FLAGS
  # shellcheck disable=SC2086
  run "$RESULTS/final/B2_s$s.json" "B2_s$s" \
      --variant B2 --seed "$s" --eval_test $B2_FLAGS
  # shellcheck disable=SC2086
  run "$RESULTS/final/B3_s$s.json" "B3_s$s" \
      --variant B3 --seed "$s" --eval_test $B1_FLAGS $B2_FLAGS
done
stage_end "PART B final"

# --------------------------------------------------------------- robustness
stage_start "Robustness — extra random edges on test (no retraining)"
for s in "${SEEDS[@]}"; do
  for v in A B1 B2 B3; do
    case "$v" in
      A)  flags="" ;;
      B1) flags="$B1_FLAGS" ;;
      B2) flags="$B2_FLAGS" ;;
      B3) flags="$B1_FLAGS $B2_FLAGS" ;;
    esac
    ckpt="$CKPTS/${v}_s$s.pt"
    if [ ! -f "$ckpt" ]; then
      log "skip robustness $v seed $s (no checkpoint at $ckpt)"
      continue
    fi
    out="$RESULTS/robust/${v}_s$s.json"
    if [ -f "$out" ]; then
      log "skip robustness $v seed $s (result exists)"
      continue
    fi
    # shellcheck disable=SC2086
    $TRAIN --variant "$v" --seed "$s" --out "$out" \
        --robust_from "$ckpt" --extra_edge_frac 0.05 0.10 $flags \
        >> "$LOGS/robust_${v}_s$s.log" 2>&1 \
      || { log "FAILED robustness $v seed $s"; note "FAIL   robust ${v}_s$s"; }
  done
done
stage_end "Robustness"

# --------------------------------------------------------------- report
stage_start "Report"
python -m scripts.struct_sparse.report --dir "$RESULTS" 2>&1 | tee -a "$LOGS/report.log"
stage_end "Report"

push "EXP1 struct sparse: PART B (entmax / IB attention) results and report"

note "=== run.sh done"
log "done. Report: $EXP_DIR/$RESULTS/REPORT.md"
