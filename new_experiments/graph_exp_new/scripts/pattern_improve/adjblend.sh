#!/usr/bin/env bash
# PATTERN: R8 = R7 + --blend_adj_power (shortest-path masks), R9 = R8 + --path_scale k
# (path sum divided by k, not sqrt(k)). 4 seeds each, compared with R7's 4 seeds.
#   stage H1: R8, R9 seeds 0-1   -> report, pushed
#   stage H2: R8, R9 seeds 2-3   -> report, pushed
#   report:   results/pattern_improve/adjblend/REPORT.md (+ results.csv, summary.json)
#
#   GPUS="1 3" PI_WORKDIR=~/graphormer_eval/graphormer_ensemble/new_experiments/graph_exp_new \
#     nohup bash scripts/pattern_improve/adjblend.sh > logs/pattern_improve_adjblend.log 2>&1 &
#   tail -f logs/pattern_improve_adjblend.log
#
#   --quick         2 epochs per run, results/pattern_improve_quick/adjblend, no push
#   GPUS="1 3"      physical GPUs (nvidia-smi numbering), one worker each
#   PI_WORKDIR      the folder with ./data (caches are reused). Default: this folder.
#   PI_MAX_HOURS    training hours per run (default 4: 100 epochs at up to 140 s/epoch)
#   PI_WORKERS      data-loader processes per run (default 4)
#   PI_ROOT         the results' parent folder (the tests' scratch folder); set = no push
#   PI_FOLLOWUP     the follow-up folder with R7's config and results
#                   (default results/pattern_improve/followup)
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
MAX_HOURS="${PI_MAX_HOURS:-4}"

if [ -n "$QUICK" ]; then
  TAG=pattern_improve_quick; EPOCHS=2
else
  TAG=pattern_improve; EPOCHS=0
  if [ -z "${PI_ROOT:-}" ] && [ "$(git rev-parse --abbrev-ref HEAD)" != "$BRANCH" ]; then
    echo "check out $BRANCH first (the report is pushed there)"; exit 1
  fi
fi
ROOT="${PI_ROOT:-$EXP_DIR}"
SRC="${PI_FOLLOWUP:-$EXP_DIR/results/pattern_improve/followup}"
OUT="$ROOT/results/$TAG/adjblend"; CKPTS="$ROOT/checkpoints_${TAG}_adjblend"
mkdir -p "$OUT/train" "$OUT/pred" "$CKPTS/queue"
PY="$EXP_DIR/scripts/pattern_improve"
[ -f "$SRC/config.json" ] || { echo "no $SRC/config.json: run final.sh first"; exit 1; }
echo "== pattern_improve adjblend ${QUICK:+(quick) }| R8 = R7 + blend_adj_power, R9 = R8 + path_scale k | GPUs ${GPU_LIST[*]} | data in $WORK | results $OUT"
echo "   at most $MAX_HOURS h per run; 4 seeds each, seeds 0-1 first"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu \
  --format=csv,noheader | sed 's/^/   GPU /'
cd "$WORK" || exit 1

echo "== config: R8, R9 from R7, parameters (CPU)"
CUDA_VISIBLE_DEVICES=-1 PATTERN_GATE_GPU=cpu "$PYBIN" "$PY/adjblend.py" config \
  --src "$SRC/config.json" --out "$OUT/config.json" \
  --num_workers 0 || { echo "configuration failed"; exit 1; }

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
push() {                        # $1 = commit message
  [ -z "$QUICK" ] || return 0
  [ -z "${PI_ROOT:-}" ] || { echo "PI_ROOT is set: not pushed"; return 0; }
  ( cd "$EXP_DIR" || exit 1
    git add "results/$TAG/adjblend" || exit 1
    if git diff --cached --quiet -- "results/$TAG/adjblend"; then
      echo "nothing new to commit"
    else
      git commit -q -m "$1" -- "results/$TAG/adjblend" || exit 1
    fi
    for attempt in 1 2 3; do
      if git push origin "$BRANCH"; then echo "pushed to $BRANCH"; exit 0; fi
      echo "push attempt $attempt failed"; [ "$attempt" = 3 ] || sleep 30
    done
    echo "PUSH FAILED. Copy $OUT by hand."; exit 1 )
}
report() {
  "$PYBIN" "$PY/adjblend.py" report --out "$OUT" --ref "$SRC" ${QUICK:+--quick} \
    || echo "report failed"
}
missing() {                     # the runs of the given jobs that have no result
  local job m=""
  for job in "$@"; do
    [ -f "$OUT/train/${job%%:*}_s${job##*:}.json" ] || m="$m $job"
  done
  printf '%s' "$m"
}

H1="R8:0 R9:0 R8:1 R9:1"
H2="R8:2 R9:2 R8:3 R9:3"
# shellcheck disable=SC2086
stage H1 $H1
report
push "PATTERN R8 (adjacency blend) and R9 (path sum / k): seeds 0-1"
# shellcheck disable=SC2086
stage H2 $H2
report
push "PATTERN R8 (adjacency blend) and R9 (path sum / k): 4 seeds"
# shellcheck disable=SC2086
M="$(missing $H1 $H2)"
if [ -n "$M" ]; then
  echo "   no result for:$M (see FAILED above). Rerun the same command to resume."; exit 1
fi
[ -z "$QUICK" ] || { echo "quick run done (not pushed): $OUT/REPORT.md"; exit 0; }
echo "== done: $OUT/REPORT.md"
