#!/usr/bin/env bash
# EXP 3 (MERW node features, PATTERN) with the IB gate: 2 seeds, detection, report.
#
#   mkdir -p logs/pattern_gate_merw
#   nohup bash scripts/pattern_gate_merw/run.sh > logs/pattern_gate_merw/nohup.out 2>&1 &
#
#   --quick          2 epochs, 1 seed, small subset, runtime estimate, no push
#   EXP3_LOG=...     EXP 3's log, if it is not found automatically
#   EXP3_CKPT=...    EXP 3's best_PATTERN.pt, for the softmax control
#   GPUS="1 3"       physical GPUs as numbered by nvidia-smi: seed 0, seed 1.
#                    With one GPU (GPUS=3) the seeds run one after the other.
#   BUDGET_HOURS=6   total GPU-hours; 0.6 of them are kept for detection
#   ALLOW_BUSY=1     start even if another process is using one of the GPUs
#
# Resumable: finished steps are skipped, a killed run continues from its last epoch.
set -u -o pipefail

QUICK=0
for arg in "$@"; do
  case "$arg" in
    --quick) QUICK=1 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

cd "$(dirname "$0")/../.." || exit 1
EXP_DIR="$PWD"
REPO="$(git rev-parse --show-toplevel)" || exit 1
export TMPDIR="$REPO/external/tmp"                     # never the shared /tmp
mkdir -p "$TMPDIR"
export PYTHONPATH="$EXP_DIR${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID                    # same numbering as nvidia-smi
PYBIN="${PATTERN_GATE_PYTHON:-python}"
read -r -a GPU_LIST <<< "${GPUS:-1 3}"
BUDGET_HOURS="${BUDGET_HOURS:-6}"
BRANCH=pattern-gate-merw
TAG=pattern_gate_merw; [ "$QUICK" = 0 ] || TAG="${TAG}_quick"
ROOT="${PATTERN_GATE_ROOT:-$EXP_DIR}"                  # the tests use a scratch folder
WORK="${PATTERN_GATE_WORKDIR:-$EXP_DIR}"               # where ./data lives
RESULTS="$ROOT/results/$TAG"; LOGS="$ROOT/logs/$TAG"; CKPTS="$ROOT/checkpoints_$TAG"
mkdir -p "$RESULTS"/{train,detect,pred} "$LOGS" "$CKPTS"
S="$EXP_DIR/scripts/pattern_gate_merw"

note() { echo "[$(date '+%F %T')] $*" | tee -a "$LOGS/progress.txt"; }
die()  { note "FATAL  $*"; exit 1; }

LOCK="$RESULTS/.run_lock"
if ! mkdir "$LOCK" 2>/dev/null; then
  OLD="$(cat "$LOCK/pid" 2>/dev/null || true)"
  if [ -n "$OLD" ] && kill -0 "$OLD" 2>/dev/null; then
    die "run.sh is already running here (pid $OLD)"
  fi
fi
echo $$ > "$LOCK/pid"
WORKERS=()
cleanup() { rm -f "${LOCK:?}/pid"; rmdir "${LOCK:?}" 2>/dev/null; }
stop() {
  note "STOP   interrupted; run the same command again to resume"
  # Each worker is a subshell; its python child has to be stopped too.
  for p in ${WORKERS[@]+"${WORKERS[@]}"}; do pkill -P "$p" 2>/dev/null; kill "$p" 2>/dev/null; done
  wait; exit 130
}
trap cleanup EXIT
trap stop INT TERM

[ "${#GPU_LIST[@]}" -ge 1 ] || die "GPUS is empty"
if [ "${#GPU_LIST[@]}" -ne "$(printf '%s\n' "${GPU_LIST[@]}" | sort -u | wc -l)" ]; then
  die "GPUS lists the same GPU twice: ${GPU_LIST[*]}"
fi
[ "${#GPU_LIST[@]}" -le 2 ] || die "there are two seeds, so at most two GPUs: ${GPU_LIST[*]}"
note "=== run.sh | quick=$QUICK | physical GPUs ${GPU_LIST[*]} | budget $BUDGET_HOURS GPU-hours"
note "ENV    $("$PYBIN" -c 'from torch_compat import version_banner; print(version_banner())' 2>&1 | tail -1)"
if [ "$QUICK" = 0 ] && [ -z "${PATTERN_GATE_NO_PUSH:-}" ] \
   && [ "$(git rev-parse --abbrev-ref HEAD)" != "$BRANCH" ]; then
  die "check out $BRANCH first (results are pushed there)"
fi
if [ -z "${PATTERN_GATE_CPU:-}" ] && command -v nvidia-smi >/dev/null; then
  for g in "${GPU_LIST[@]}"; do
    note "GPU $g  $(nvidia-smi --id="$g" --query-gpu=name,pci.bus_id --format=csv,noheader)"
    BUSY="$(nvidia-smi --id="$g" --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')"
    if [ -n "${BUSY// /}" ] && [ -z "${ALLOW_BUSY:-}" ]; then
      die "GPU $g is in use (pids $BUSY). Stop that job, or set ALLOW_BUSY=1"
    fi
  done
fi

# --------------------------------------------------------------- EXP 3's config
note "START  find EXP 3's config and checkpoint"
CUDA_VISIBLE_DEVICES=-1 "$PYBIN" "$S/exp3.py" "$RESULTS/exp3.json.new" 2>&1 | tee "$LOGS/exp3.txt"
[ "${PIPESTATUS[0]}" = 0 ] || die "EXP 3 not resolved, see the message above"
mv "$RESULTS/exp3.json.new" "$RESULTS/exp3.json"
while IFS= read -r line; do echo "         $line" >> "$LOGS/progress.txt"; done < "$LOGS/exp3.txt"

cd "$WORK" || die "no such folder: $WORK"
note "START  dataset, distances and MERW walks (cached, CPU)"
CUDA_VISIBLE_DEVICES=-1 "$PYBIN" -c "
import sys
from scripts.pattern_gate_merw import exp3 as X
from scripts.pattern_gate.common import read_json
X.build(read_json(sys.argv[1]), 0, 'cpu', 0)" "$RESULTS/exp3.json" \
  > "$LOGS/dataset_cache.log" 2>&1 || die "failed, see $LOGS/dataset_cache.log"
note "END    dataset"

# --------------------------------------------------------------------- the runs
MAX_H="$("$PYBIN" -c "print(max(0.05, (float('$BUDGET_HOURS') - 0.6) / 2))")"
FLAGS=(--exp3 "$RESULTS/exp3.json" --attn_ib on --ib_beta 1.0 --max_hours "$MAX_H")
[ "$QUICK" = 0 ] || FLAGS+=(--max_epochs 2 --ib_r_epochs 1 --select_from 1 --min_epochs 2
                            --train_fraction 0.05 --eval_fraction 0.1)
LOADERS=4; [ -z "${PATTERN_GATE_CPU:-}" ] || LOADERS=0   # tests load data in-process
EVAL_FRACTION=1.0; [ "$QUICK" = 0 ] || EVAL_FRACTION=0.1

on_gpu() {             # <physical gpu> <job> <script> <args...>
  local g="$1" job="$2" script="$3"; shift 3
  local t0=$SECONDS vis="$g"
  [ -z "${PATTERN_GATE_CPU:-}" ] || vis=-1             # tests hide the GPUs
  note "START  $job on physical GPU $g"
  { echo; echo "=== $job | physical GPU $g | $(date '+%F %T')"; } >> "$LOGS/$job.log"
  if CUDA_VISIBLE_DEVICES="$vis" PATTERN_GATE_GPU="$g" \
       "$PYBIN" "$S/$script" --num_workers "$LOADERS" "$@" >> "$LOGS/$job.log" 2>&1; then
    note "DONE   $job on physical GPU $g in $(( (SECONDS - t0) / 60 )) min | $(grep -E '^\[(done|skip)\]' "$LOGS/$job.log" | tail -1)"
  else
    note "FAILED $job on physical GPU $g, see $LOGS/$job.log"; return 1
  fi
}
worker() {             # <seed> <physical gpu>
  on_gpu "$2" "B2_s$1" train.py "${FLAGS[@]}" --name "B2_s$1" --seed "$1" \
      --out "$RESULTS/train/B2_s$1.json" --ckpt "$CKPTS/B2_s$1.pt" \
      --pred "$RESULTS/pred/B2_s$1" \
  && on_gpu "$2" "detect_B2_s$1" detect.py --result "$RESULTS/train/B2_s$1.json" \
      --out "$RESULTS/detect/B2_s$1.json"
}
SEEDS=(0 1); [ "$QUICK" = 0 ] || SEEDS=(0)
FAIL=0
wait_all() { local p; for p in "${WORKERS[@]}"; do wait "$p" || FAIL=1; done; WORKERS=(); }
if [ "${#GPU_LIST[@]}" -eq 1 ]; then                   # never two jobs on one GPU
  for s in "${SEEDS[@]}"; do worker "$s" "${GPU_LIST[0]}" & WORKERS=($!); wait_all; done
else
  for s in "${SEEDS[@]}"; do worker "$s" "${GPU_LIST[$s]}" & WORKERS+=($!); done
  wait_all
fi

if "$PYBIN" -c "import json,sys; sys.exit(not json.load(open(sys.argv[1]))['ckpt'])" "$RESULTS/exp3.json"; then
  on_gpu "${GPU_LIST[0]}" control_EXP3 detect.py --control "$RESULTS/exp3.json" \
    --out "$RESULTS/detect/EXP3_softmax.json" --eval_fraction "$EVAL_FRACTION" & WORKERS=($!)
  wait "${WORKERS[0]}" || note "WARNING the softmax control failed; the report goes on without it"
  WORKERS=()
else
  note "SKIP   softmax control: EXP 3's checkpoint was not found"
fi

"$PYBIN" "$S/report.py" --results "$RESULTS" 2>&1 | tee "$LOGS/report.log" \
  || die "report failed, see $LOGS/report.log"
note "REPORT $RESULTS/REPORT.md"

if [ "$QUICK" = 1 ]; then
  [ "$FAIL" = 0 ] || die "a quick step failed, see above"
  "$PYBIN" "$S/estimate.py" "$RESULTS/train/B2_s0.json" "$RESULTS/detect/B2_s0.json" "$MAX_H" \
    | tee -a "$LOGS/progress.txt"
  note "=== done (quick: not pushed)"; exit 0
fi
[ "$FAIL" = 0 ] || note "WARNING a seed failed; the report covers what finished"
note "=== done"
[ -z "${PATTERN_GATE_NO_PUSH:-}" ] || exit "$FAIL"

cd "$EXP_DIR" || exit 1
PATHS=("results/$TAG" "logs/$TAG/progress.txt")
git add "${PATHS[@]}" || die "git add failed"
if git diff --cached --quiet -- "${PATHS[@]}"; then
  echo "nothing new to commit"
else
  git commit -q -m "PATTERN gate on EXP 3 (MERW): results" -- "${PATHS[@]}" || die "git commit failed"
fi
for attempt in 1 2 3; do
  if git push origin "$BRANCH"; then echo "pushed to $BRANCH"; exit "$FAIL"; fi
  echo "push attempt $attempt failed"; [ "$attempt" = 3 ] || sleep 30
done
echo "PUSH FAILED. Copy these by hand:"
printf '  %s\n' "$EXP_DIR/results/$TAG" "$EXP_DIR/logs/$TAG/progress.txt"
exit 1
