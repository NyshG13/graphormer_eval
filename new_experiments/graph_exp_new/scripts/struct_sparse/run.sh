#!/usr/bin/env bash
# EXP 1 — Peptides-struct: PART B (sparse attention) vs PART A (softmax, trial #103).
#
# One nohup call runs everything, in this order:
#   PART A (softmax baseline, 4 seeds) -> push
#   -> PART B tuning (validation only) -> PART B finals
#   -> robustness (extra random edges, A/B1/B2/B3) -> report -> push
#
#   cd new_experiments/graph_exp_new
#   mkdir -p logs/struct_sparse
#   CUDA_VISIBLE_DEVICES=3 nohup bash scripts/struct_sparse/run.sh \
#       > logs/struct_sparse/nohup.out 2>&1 &
#
# Resumable at two levels: a run whose result JSON exists is skipped, and a run
# killed mid-training resumes from its per-epoch resume state (same trajectory,
# RNG included). Stopping this script and starting it again — on a different set
# of GPUs if you like — therefore loses no finished epochs.
#
#   --gpus "0 1 3"   spread the pending runs over these physical GPUs, one run
#                    per GPU at a time (default: CUDA_VISIBLE_DEVICES, else 3).
#   --quick          2 epochs, 1 seed, 1 tuning config per variant; writes to
#                    results/struct_sparse_quick/ and never pushes.

set -u -o pipefail

QUICK=0
GPUS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --quick) QUICK=1; shift ;;
    --gpus)  shift; [ $# -gt 0 ] || { echo "--gpus needs a value" >&2; exit 2; }
             # shellcheck disable=SC2206
             GPUS=(${1//,/ }); shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

# ---------------------------------------------------------------- environment
cd "$(dirname "$0")/../.." || exit 1          # -> new_experiments/graph_exp_new
EXP_DIR="$PWD"
REPO="$(git rev-parse --show-toplevel)"

# Never use the shared /tmp: it is cleaned under running jobs on this VM.
export TMPDIR="$REPO/external/tmp"
mkdir -p "$TMPDIR"

if [ ${#GPUS[@]} -eq 0 ]; then
  # shellcheck disable=SC2206
  GPUS=(${CUDA_VISIBLE_DEVICES:-3})
  # shellcheck disable=SC2206
  GPUS=(${GPUS[*]//,/ })
fi
NUM_GPUS=${#GPUS[@]}
export PYTHONPATH="$EXP_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
# The interpreter every step uses. Override it to run under a particular venv
# (the VM targets python 3.10.12 / torch 1.13.1); the tests set it so they
# exercise run.sh under the interpreter being tested.
PYBIN="${STRUCT_SPARSE_PYTHON:-python}"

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
# Each training process records its own python/torch/CUDA banner here too.
export STRUCT_SPARSE_PROGRESS="$EXP_DIR/$PROGRESS"

log()  { echo "[$(date '+%F %T')] $*"; }
note() { echo "[$(date '+%F %T')] $*" >> "$PROGRESS"; }

STAGE_T0=0
stage_start() { STAGE_T0=$(date +%s); note "START  $1"; log "=== START $1"; }
stage_end()   {
  local el=$(( $(date +%s) - STAGE_T0 ))
  note "END    $1  elapsed ${el}s ($((el/3600))h$(( (el%3600)/60 ))m)"
  log "=== END $1 (${el}s)"
}

log "EXP 1 struct sparse attention | quick=$QUICK | GPUs: ${GPUS[*]}"
log "repo $REPO | exp dir $EXP_DIR | TMPDIR $TMPDIR"
for gpu in "${GPUS[@]}"; do
  CUDA_VISIBLE_DEVICES="$gpu" "$PYBIN" - "$gpu" <<'PY'
import sys, torch
gpu = sys.argv[1]
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU {gpu}: {p.name} ({p.total_memory/1e9:.1f} GB)", flush=True)
else:
    print(f"GPU {gpu}: not visible — a run placed here would fall back to CPU",
          flush=True)
PY
done
note "=== run.sh start (quick=$QUICK, GPUs ${GPUS[*]})"

# The VM runs torch 1.13.1 / python 3.10.12 / CUDA 11.7. Record what this run
# actually got: a silent interpreter change is the first thing to rule out when
# a resumed run behaves differently from the one before it.
ENV_BANNER="$("$PYBIN" -c 'from torch_compat import version_banner; print(version_banner())' 2>&1 | tail -1)"
log "env: $ENV_BANNER"
note "ENV    $ENV_BANNER"

# STRUCT_SPARSE_TRAIN_CMD exists so the pipeline test can substitute a stub
# trainer; leave it unset for real runs.
TRAIN="${STRUCT_SPARSE_TRAIN_CMD:-$PYBIN scripts/struct_sparse/train_struct_sparse.py}"

# ------------------------------------------------------------- dataset cache
# Build the distance-mask cache once, in one process: several workers starting
# at the same time would otherwise all compute it and write the same files.
ensure_cache() {
  if [ -n "${STRUCT_SPARSE_TRAIN_CMD:-}" ]; then return 0; fi   # stubbed tests
  stage_start "Dataset cache"
  CUDA_VISIBLE_DEVICES="" "$PYBIN" - >> "$LOGS/dataset_cache.log" 2>&1 <<'PY'
from data import get_loaders
get_loaders(batch_size=32, num_workers=0, use_dist_masks=True, max_hops=40,
            dist_mask_workers=8, dataset_name="Peptides-struct",
            return_info=True)
print("distance-mask cache ready", flush=True)
PY
  local rc=$?
  stage_end "Dataset cache"
  if [ $rc -ne 0 ]; then
    log "FATAL: could not build the distance-mask cache — see $LOGS/dataset_cache.log"
    note "FAIL   dataset cache"
    exit 1
  fi
}

# ------------------------------------------------------------- job dispatch
# queue <result-json> <name> <args...>   — add one run to the current stage.
JOBS=()
queue() {
  local out="$1"; shift
  local name="$1"; shift
  JOBS+=("$out"$'\t'"$name"$'\t'"$*")
}

# One GPU's share of a stage: every NUM_GPUS-th queued run, in order.
worker() {
  local jobfile="$1" offset="$2" gpu="$3"
  local rc=0 lineno=0 out name jobargs
  while IFS=$'\t' read -r out name jobargs; do
    lineno=$((lineno + 1))
    [ $(( (lineno - 1) % NUM_GPUS )) -eq "$offset" ] || continue
    if [ -f "$out" ]; then
      log "skip $name (result exists)"
      continue
    fi
    log "run  $name on GPU $gpu"
    # shellcheck disable=SC2086
    if CUDA_VISIBLE_DEVICES="$gpu" $TRAIN --out "$out" \
          --ckpt "$CKPTS/$name.pt" ${RUN_ARGS[@]+"${RUN_ARGS[@]}"} $jobargs \
          >> "$LOGS/$name.log" 2>&1; then
      log "done $name"
    else
      log "FAILED $name (GPU $gpu) — see $LOGS/$name.log"
      note "FAIL   $name (gpu $gpu)"
      rc=1
    fi
  done < "$jobfile"
  return $rc
}

# Run everything queued, spread over the GPUs, and wait for all of it.
dispatch() {
  local n=${#JOBS[@]}
  if [ "$n" -eq 0 ]; then
    log "nothing queued"
    return 0
  fi
  local jobfile="$TMPDIR/struct_sparse_jobs.$$.$RANDOM"
  printf '%s\n' "${JOBS[@]}" > "$jobfile"
  JOBS=()
  log "dispatching $n run(s) over $NUM_GPUS GPU(s): ${GPUS[*]}"
  local pids=() offset=0 rc=0
  for gpu in "${GPUS[@]}"; do
    worker "$jobfile" "$offset" "$gpu" &
    pids+=($!)
    offset=$((offset + 1))
  done
  for pid in "${pids[@]}"; do
    wait "$pid" || rc=1
  done
  rm -f "$jobfile"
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

report() {
  "$PYBIN" scripts/struct_sparse/report.py --dir "$RESULTS" 2>&1 \
    | tee -a "$LOGS/report.log"
}

preflight() {
  if "$PYBIN" -c "import scripts.struct_sparse.sparse_attn" 2>/dev/null; then
    return 0
  fi
  log "FATAL: cannot import scripts.struct_sparse from $EXP_DIR."
  log "  Check that the branch is checked out and up to date:"
  log "    git -C \"$REPO\" status --short --branch | head -1"
  log "    ls $EXP_DIR/scripts/struct_sparse"
  note "FAIL   preflight: scripts.struct_sparse not importable"
  exit 1
}

preflight
ensure_cache

# ========================================================== PART A
# The baseline runs first: it is the reference every PART B number is judged
# against, and it is the run most likely to expose an environment problem.
stage_start "PART A — softmax baseline (#103), ${#SEEDS[@]} seed(s)"
for s in "${SEEDS[@]}"; do
  queue "$RESULTS/partA/A_s$s.json" "A_s$s" --variant A --seed "$s" --eval_test
done
dispatch || log "some PART A runs failed — continuing"
for s in "${SEEDS[@]}"; do
  [ -f "$RESULTS/partA/A_s$s.json" ] || log "WARNING: missing $RESULTS/partA/A_s$s.json"
done
stage_end "PART A"
push "EXP1 struct sparse: PART A softmax baseline (#103), ${#SEEDS[@]} seed(s)"

# ========================================================== PART B — tuning
stage_start "PART B tuning — validation MAE only, seed 0"
if [ "$QUICK" -eq 1 ]; then
  B1_GRID=("fixed 1.5 0.1")
  B2_GRID=("1.0 0.7")
else
  B1_GRID=("fixed 1.5 0.1" "fixed 1.5 0.3" "learnable 1.5 0.1" "learnable 1.5 0.3")
  B2_GRID=("0.1 0.5" "0.1 0.7" "1.0 0.5" "1.0 0.7")
fi

for spec in "${B1_GRID[@]}"; do
  # shellcheck disable=SC2086
  set -- $spec
  queue "$RESULTS/tune/B1_${1}_a${2}_w${3}.json" "B1_tune_${1}_a${2}_w${3}" \
      --variant B1 --seed 0 \
      --attn_activation entmax --entmax_alpha_mode "$1" \
      --entmax_alpha "$2" --entmax_warmup_frac "$3"
done
for spec in "${B2_GRID[@]}"; do
  # shellcheck disable=SC2086
  set -- $spec
  queue "$RESULTS/tune/B2_b${1}_r${2}.json" "B2_tune_b${1}_r${2}" \
      --variant B2 --seed 0 --attn_ib on --ib_beta "$1" --ib_r_final "$2"
done
dispatch || log "some tuning runs failed — continuing with what finished"

# B3 = best B1 x best B2, chosen on validation MAE alone.
B1_FLAGS="$("$PYBIN" scripts/struct_sparse/select_best.py --dir "$RESULTS/tune" --prefix B1 --show 2>>"$LOGS/select.log")"
B2_FLAGS="$("$PYBIN" scripts/struct_sparse/select_best.py --dir "$RESULTS/tune" --prefix B2 --show 2>>"$LOGS/select.log")"
log "best B1: $B1_FLAGS"
log "best B2: $B2_FLAGS"
if [ -z "$B1_FLAGS" ] || [ -z "$B2_FLAGS" ]; then
  log "FATAL: could not select the best B1/B2 config — stopping before the finals"
  note "FAIL   tuning selection"
  exit 1
fi
note "SELECT B1: $B1_FLAGS"
note "SELECT B2: $B2_FLAGS"
# shellcheck disable=SC2086
queue "$RESULTS/tune/B3_best.json" "B3_tune_best" \
    --variant B3 --seed 0 $B1_FLAGS $B2_FLAGS
dispatch || log "the B3 tuning run failed — continuing"
stage_end "PART B tuning"

# ========================================================== PART B — finals
stage_start "PART B finals — ${#SEEDS[@]} seed(s) per variant"
for s in "${SEEDS[@]}"; do
  # shellcheck disable=SC2086
  queue "$RESULTS/final/B1_s$s.json" "B1_s$s" \
      --variant B1 --seed "$s" --eval_test $B1_FLAGS
  # shellcheck disable=SC2086
  queue "$RESULTS/final/B2_s$s.json" "B2_s$s" \
      --variant B2 --seed "$s" --eval_test $B2_FLAGS
  # shellcheck disable=SC2086
  queue "$RESULTS/final/B3_s$s.json" "B3_s$s" \
      --variant B3 --seed "$s" --eval_test $B1_FLAGS $B2_FLAGS
done
dispatch || log "some final B runs failed — continuing"
stage_end "PART B finals"

# ========================================================== robustness
# Every final checkpoint — A, B1, B2, B3 — must be on disk: a missing one means
# its training run never finished, and a robustness table built from a subset
# would compare variants on different seeds.
stage_start "Robustness — extra random edges on test (no retraining)"
MISSING=()
for s in "${SEEDS[@]}"; do
  for v in A B1 B2 B3; do
    [ -f "$CKPTS/${v}_s$s.pt" ] || MISSING+=("$CKPTS/${v}_s$s.pt")
  done
done
if [ ${#MISSING[@]} -gt 0 ]; then
  log "FATAL: ${#MISSING[@]} final checkpoint(s) missing — robustness cannot run:"
  for m in "${MISSING[@]}"; do log "  missing $m"; done
  log "  Re-run this script: finished runs are skipped and the missing ones retried."
  note "FAIL   robustness: ${#MISSING[@]} checkpoint(s) missing (${MISSING[*]})"
  exit 1
fi
for s in "${SEEDS[@]}"; do
  for v in A B1 B2 B3; do
    case "$v" in
      A)  flags="" ;;
      B1) flags="$B1_FLAGS" ;;
      B2) flags="$B2_FLAGS" ;;
      B3) flags="$B1_FLAGS $B2_FLAGS" ;;
    esac
    # shellcheck disable=SC2086
    queue "$RESULTS/robust/${v}_s$s.json" "robust_${v}_s$s" \
        --variant "$v" --seed "$s" --robust_from "$CKPTS/${v}_s$s.pt" \
        --extra_edge_frac 0.05 0.10 $flags
  done
done
dispatch || log "some robustness runs failed — continuing"
stage_end "Robustness"

# ========================================================== report
stage_start "Report"
report
stage_end "Report"
push "EXP1 struct sparse: PART B (entmax / IB attention), robustness and the full report"

note "=== run.sh done"
log "done. Report: $EXP_DIR/$RESULTS/REPORT.md"
