#!/usr/bin/env bash
# PATTERN noise detection: softmax attention (A) vs the IB gate (B2).
#
#   mkdir -p logs/pattern_gate
#   nohup bash scripts/pattern_gate/run.sh > logs/pattern_gate/nohup.out 2>&1 &
#
#   --quick          2 epochs, 1 seed, 5% of the data, estimate of the full
#                    runtime; writes to results/pattern_gate_quick, never pushes
#   MAX_HOPS=40      K. Any other value gets its own folders (..._k3)
#   GPUS="1 3"       physical GPUs as numbered by nvidia-smi, one worker each
#   BUDGET_HOURS=12  no new training job starts once this many GPU-hours are used
#   ALLOW_BUSY=1     start even if another process is using one of the GPUs
#
# Order: stage 1 (A s0, B2 tuning x2, A s1) -> barrier -> stage 2 (final B2)
#        -> barrier -> detect.py -> report -> push.
# Resumable: finished jobs are skipped, a killed one continues from its last epoch.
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
# CUDA's own numbering is fastest-first; make it match nvidia-smi.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
PYBIN="${PATTERN_GATE_PYTHON:-python}"
MAX_HOPS="${MAX_HOPS:-40}"
BUDGET_HOURS="${BUDGET_HOURS:-12}"
read -r -a GPU_LIST <<< "${GPUS:-1 3}"
BRANCH=pattern-gate

TAG="pattern_gate"
[ "$MAX_HOPS" = 40 ] || TAG="${TAG}_k${MAX_HOPS}"
[ "$QUICK" = 0 ] || TAG="${TAG}_quick"
ROOT="${PATTERN_GATE_ROOT:-}"          # the tests put everything in a scratch folder
RESULTS="${ROOT}results/$TAG"; LOGS="${ROOT}logs/$TAG"; CKPTS="${ROOT}checkpoints_$TAG"
mkdir -p "$RESULTS"/{train,detect} "$LOGS" "$CKPTS"

note() { echo "[$(date '+%F %T')] $*" | tee -a "$LOGS/progress.txt"; }
die()  { note "FATAL  $*"; exit 1; }

# One run.sh per result folder: a second one would double up jobs on the GPUs.
LOCK="$RESULTS/.run_lock"
if ! mkdir "$LOCK" 2>/dev/null; then
  OLD="$(cat "$LOCK/pid" 2>/dev/null || true)"
  if [ -n "$OLD" ] && kill -0 "$OLD" 2>/dev/null; then
    die "run.sh is already running here (pid $OLD)"
  fi
  note "stale lock from pid ${OLD:-unknown} removed"
fi
echo $$ > "$LOCK/pid"
WORKERS=()
cleanup() { rm -rf "$LOCK"; }
stop() {
  note "STOP   run.sh interrupted; run the same command again to resume"
  [ ${#WORKERS[@]} -eq 0 ] || kill "${WORKERS[@]}" 2>/dev/null
  wait; exit 130
}
trap cleanup EXIT
trap stop INT TERM

note "=== run.sh | quick=$QUICK | K=$MAX_HOPS | physical GPUs ${GPU_LIST[*]} | budget $BUDGET_HOURS GPU-hours"
note "ENV    $("$PYBIN" -c 'from torch_compat import version_banner; print(version_banner())' 2>&1 | tail -1)"
"$PYBIN" -c "import scripts.pattern_gate.detect" || die "cannot import scripts.pattern_gate"
if [ "$QUICK" = 0 ] && [ "$(git rev-parse --abbrev-ref HEAD)" != "$BRANCH" ] \
   && [ -z "${PATTERN_GATE_NO_PUSH:-}" ]; then
  die "check out $BRANCH first (results are pushed there)"
fi
if [ "${#GPU_LIST[@]}" -ne "$(printf '%s\n' "${GPU_LIST[@]}" | sort -u | wc -l)" ]; then
  die "GPUS lists the same GPU twice: ${GPU_LIST[*]}"
fi
if command -v nvidia-smi >/dev/null && [ -z "${PATTERN_GATE_SYNTHETIC:-}" ]; then
  for g in "${GPU_LIST[@]}"; do
    note "GPU $g  $(nvidia-smi --id="$g" --query-gpu=name,pci.bus_id --format=csv,noheader)"
    BUSY="$(nvidia-smi --id="$g" --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')"
    if [ -n "${BUSY// /}" ] && [ -z "${ALLOW_BUSY:-}" ]; then
      die "GPU $g is in use (pids $BUSY). Stop that job, or set ALLOW_BUSY=1"
    fi
  done
fi
if [ "$MAX_HOPS" -gt 9 ]; then
  note "WARNING K=$MAX_HOPS: PATTERN's largest distance is 2, so at this K every head sees every node and the model cannot see the edges. Expect about 50% weighted accuracy. MAX_HOPS=3 fixes this."
fi

# Dataset download and distance cache, once, before two workers could race for it.
if [ -z "${PATTERN_GATE_SYNTHETIC:-}" ]; then
  note "START  dataset cache"
  CUDA_VISIBLE_DEVICES="" "$PYBIN" -c "
from scripts.pattern_gate import common as C
C.get_data($MAX_HOPS, 64, 0)" >> "$LOGS/dataset_cache.log" 2>&1 \
    || die "dataset cache failed, see $LOGS/dataset_cache.log"
  note "END    dataset cache"
fi

JOBS=("$PYBIN" scripts/pattern_gate/jobs.py)
ARGS=(--results "$RESULTS" --logs "$LOGS" --ckpts "$CKPTS"
      --max_hops "$MAX_HOPS" --budget_hours "$BUDGET_HOURS")
[ "$QUICK" = 0 ] || ARGS+=(--quick)
"${JOBS[@]}" reset "${ARGS[@]}" || die "queue reset failed"

run_stage() {          # <number> <label>
  note "START  stage $1: $2"
  "${JOBS[@]}" plan --stage "$1" "${ARGS[@]}" || die "planning stage $1 failed"
  WORKERS=()
  for g in "${GPU_LIST[@]}"; do
    CUDA_VISIBLE_DEVICES="$g" "${JOBS[@]}" worker --stage "$1" "${ARGS[@]}" &
    WORKERS+=($!)
  done
  local rc=0
  for p in "${WORKERS[@]}"; do wait "$p" || rc=1; done
  WORKERS=()
  [ $rc -eq 0 ] || die "a stage $1 worker crashed"
  note "END    stage $1: $2 | $("${JOBS[@]}" summary "${ARGS[@]}" | head -1)"
}
run_stage 1 "A and B2 tuning"
run_stage 2 "final B2"
run_stage 3 "noise detection"

note "START  report"
"$PYBIN" scripts/pattern_gate/report.py --results "$RESULTS" --logs "$LOGS" \
  2>&1 | tee -a "$LOGS/report.log" || die "report failed, see $LOGS/report.log"
note "END    report: $EXP_DIR/$RESULTS/REPORT.md"

if [ "$QUICK" = 1 ]; then
  "${JOBS[@]}" summary "${ARGS[@]}" | tee -a "$LOGS/progress.txt"
  note "=== done (quick: not pushed)"
  exit 0
fi
note "=== done"
[ -z "${PATTERN_GATE_NO_PUSH:-}" ] || exit 0

PATHS=("$RESULTS" "$LOGS/progress.txt")
git add "${PATHS[@]}" || die "git add failed"
if git diff --cached --quiet -- "${PATHS[@]}"; then
  echo "nothing new to commit"
else
  git commit -q -m "PATTERN gate experiment: results (K=$MAX_HOPS)" -- "${PATHS[@]}" \
    || die "git commit failed"
fi
for attempt in 1 2 3; do
  if git push origin "$BRANCH"; then echo "pushed to $BRANCH"; exit 0; fi
  echo "push attempt $attempt failed"; [ "$attempt" = 3 ] || sleep 30
done
echo "PUSH FAILED. Copy these by hand:"
printf '  %s\n' "$EXP_DIR/$RESULTS" "$EXP_DIR/$LOGS/progress.txt"
exit 1
