#!/usr/bin/env bash
# PATTERN improve: R1..R5 on EXP 1 (pattern_pemb), in three stages.
#   Stage A: R1 seeds 0, 1                  -> REPORT_stageA.md, pushed at once
#   Stage B: R2, R3, R4, R5 seed 0
#   Stage C: the best of R1-R5 (val weighted accuracy, seed 0), seeds 0-3
#            (finished seeds are reused)      -> REPORT.md + results.csv, pushed
# One job per GPU at a time: each stage's jobs go into a queue file that the GPU
# workers take from under a lock; a stage ends (barrier) when every worker is done.
#
#   GPUS="1 3" PI_WORKDIR=~/graphormer_eval/graphormer_ensemble/new_experiments/graph_exp_new \
#     nohup bash scripts/pattern_improve/run.sh > logs/pattern_improve.log 2>&1 &
#   tail -f logs/pattern_improve.log
#
#   --quick         2 epochs per run, results/pattern_improve_quick, no push
#   GPUS="1 3"      physical GPUs (nvidia-smi numbering), one worker each
#   PI_WORKDIR      the folder with ./data (caches are reused). Default: this folder.
#   PI_MAX_HOURS    training hours per run (default 1.5: at most 9 runs = 13.5 of the
#                   14 GPU-hour cap)
#   PI_WORKERS      data-loader processes per run (default 4)
#   PI_ROOT         the results' parent folder (the tests' scratch folder); set = no push
# Rerunning the same command resumes: finished runs are skipped, a run continues
# from its last epoch.
set -u -o pipefail

QUICK=""
[ "${1:-}" = "--quick" ] && QUICK=1
cd "$(dirname "$0")/../.." || exit 1
EXP_DIR="$PWD"
REPO="$(git rev-parse --show-toplevel)" || exit 1
export TMPDIR="$REPO/external/tmp"                     # never the shared /tmp
mkdir -p "$TMPDIR"
export PYTHONPATH="$EXP_DIR${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID                    # same numbering as nvidia-smi
PYBIN="${PI_PYTHON:-python}"
BRANCH=pattern-improve
read -r -a GPU_LIST <<< "${GPUS:-1 3}"
[ "${#GPU_LIST[@]}" -gt 0 ] || { echo "GPUS is empty"; exit 1; }
WORK="$(cd "${PI_WORKDIR:-$EXP_DIR}" && pwd)" || { echo "no folder ${PI_WORKDIR:-}"; exit 1; }
NW="${PI_WORKERS:-4}"
MAX_HOURS="${PI_MAX_HOURS:-1.5}"
BASE="${PI_BASE:-$EXP_DIR/results/pattern_pemb/config.json}"   # PI_BASE: tests

if [ -n "$QUICK" ]; then
  TAG=pattern_improve_quick; EPOCHS=2
else
  TAG=pattern_improve; EPOCHS=0
  if [ -z "${PI_ROOT:-}" ] && [ "$(git rev-parse --abbrev-ref HEAD)" != "$BRANCH" ]; then
    echo "check out $BRANCH first (the report is pushed there)"; exit 1
  fi
fi
ROOT="${PI_ROOT:-$EXP_DIR}"
OUT="$ROOT/results/$TAG"; CKPTS="$ROOT/checkpoints_$TAG"
mkdir -p "$OUT/train" "$OUT/pred" "$CKPTS/queue"
PY="$EXP_DIR/scripts/pattern_improve"
echo "== pattern_improve ${QUICK:+(quick) }| GPUs ${GPU_LIST[*]} | data in $WORK | results $OUT"
echo "   at most $MAX_HOURS h per run, at most 9 runs (cap 14 GPU-hours)"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu \
  --format=csv,noheader | sed 's/^/   GPU /'
cd "$WORK" || exit 1

echo "== config: R1..R5, data caches, parameters, class weights, K=3 heads (CPU)"
CUDA_VISIBLE_DEVICES=-1 PATTERN_GATE_GPU=cpu "$PYBIN" "$PY/config.py" \
  --base "$BASE" --out "$OUT/config.json" --num_workers 0 ${PI_CONFIG_FLAGS:-} \
  || { echo "configuration failed"; exit 1; }

# ---- the queue: one line per job "RUN:SEED"; a mkdir lock guards each take.
take() {                        # $1 = queue file; prints the next job, or nothing
  local q=$1 job=""
  until mkdir "$q.lock" 2>/dev/null; do sleep 0.2; done
  if [ -s "$q" ]; then
    IFS= read -r job < "$q"
    sed -i '1d' "$q"
  fi
  rmdir "$q.lock"
  printf '%s' "$job"
}
worker() {                      # $1 = physical GPU, $2 = queue file
  local gpu=$1 q=$2 job r s
  while job="$(take "$q")"; [ -n "$job" ]; do
    r=${job%%:*}; s=${job##*:}
    echo "   [GPU $gpu] start $r seed $s"
    CUDA_VISIBLE_DEVICES="$gpu" PATTERN_GATE_GPU="$gpu" "$PYBIN" "$PY/train.py" \
      --config "$OUT/config.json" --run "$r" --seed "$s" \
      --out "$OUT/train/${r}_s$s.json" --ckpt "$CKPTS/${r}_s$s.pt" \
      --pred "$OUT/pred/${r}_s$s" --max_hours "$MAX_HOURS" --max_epochs "$EPOCHS" \
      --num_workers "$NW" || echo "   [GPU $gpu] FAILED $r seed $s (exit $?)"
    echo "   [GPU $gpu] end $r seed $s"
  done
}
stage() {                       # $1 = stage name, then the jobs; returns after all end
  local name=$1 q="$CKPTS/queue/stage_$1" pids=() g; shift
  rmdir "$q.lock" 2>/dev/null   # a lock left by a killed run (no worker runs now)
  : > "$q"
  for job in "$@"; do
    [ -f "$OUT/train/${job%%:*}_s${job##*:}.json" ] && { echo "   [skip] $job done"; continue; }
    echo "$job" >> "$q"
  done
  echo "== stage $name: $(tr '\n' ' ' < "$q")"
  for g in "${GPU_LIST[@]}"; do
    worker "$g" "$q" &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done          # barrier
  echo "== stage $name finished"
}
missing() {                     # the given jobs whose result is not there
  local job miss=()
  for job in "$@"; do
    [ -f "$OUT/train/${job%%:*}_s${job##*:}.json" ] || miss+=("$job")
  done
  echo "${miss[*]:-}"
}
push() {                        # $1 = commit message
  [ -z "$QUICK" ] || return 0
  [ -z "${PI_ROOT:-}" ] || { echo "PI_ROOT is set: not pushed"; return 0; }
  ( cd "$EXP_DIR" || exit 1
    git add "results/$TAG" || exit 1
    if git diff --cached --quiet -- "results/$TAG"; then
      echo "nothing new to commit"
    else
      git commit -q -m "$1" -- "results/$TAG" || exit 1
    fi
    for attempt in 1 2 3; do
      if git push origin "$BRANCH"; then echo "pushed to $BRANCH"; exit 0; fi
      echo "push attempt $attempt failed"; [ "$attempt" = 3 ] || sleep 30
    done
    echo "PUSH FAILED. Copy $OUT by hand."; exit 1 )
}

stage A R1:0 R1:1
"$PYBIN" "$PY/report.py" --out "$OUT" --stage A ${QUICK:+--quick} || echo "stage A report failed"
push "PATTERN improve: Stage A results (R1, seeds 0 and 1)"

stage B R2:0 R3:0 R4:0 R5:0
M="$(missing R1:0 R2:0 R3:0 R4:0 R5:0)"
[ -z "$M" ] || echo "   WARNING: no result for $M; Stage C chooses among the rest"
BEST="$("$PYBIN" "$PY/report.py" --out "$OUT" --choose)" || { echo "no run to repeat"; exit 1; }
echo "   Stage C repeats $BEST (best val weighted accuracy of seed 0)"
stage C "$BEST:0" "$BEST:1" "$BEST:2" "$BEST:3"

echo "== report"
"$PYBIN" "$PY/report.py" --out "$OUT" ${QUICK:+--quick} || { echo "report failed"; exit 1; }
[ -z "$QUICK" ] || { echo "quick run done (not pushed): $OUT/REPORT.md"; exit 0; }
push "PATTERN improve: results (Stages A, B, C)"
