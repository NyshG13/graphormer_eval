#!/usr/bin/env bash
# PATTERN final batch, then stop.
#   stage G1: R6 seeds 2, 3 and R7 seeds 0, 1 (R7 = R6 with GRIT's optimisation
#             settings), two GPUs, one job each at a time  -> provisional report, pushed
#   rule:     R7's mean val weighted accuracy (seeds 0-1) above R6's -> stage G2: R7
#             seeds 2, 3, and R7 is the final model; otherwise R6 is
#   report:   results/pattern_improve/FINAL_REPORT.md (+ final_results.csv), pushed
# Runs go into results/pattern_improve/followup/ next to R6's seeds 0 and 1.
#
#   GPUS="1 3" PI_WORKDIR=~/graphormer_eval/graphormer_ensemble/new_experiments/graph_exp_new \
#     nohup bash scripts/pattern_improve/final.sh > logs/pattern_improve_final.log 2>&1 &
#   tail -f logs/pattern_improve_final.log
#
#   --quick         2 epochs per run (and R6 seeds 0-1 again), results/pattern_improve_quick,
#                   no push
#   GPUS="1 3"      physical GPUs (nvidia-smi numbering), one worker each
#   PI_WORKDIR      the folder with ./data (caches are reused). Default: this folder.
#   PI_MAX_HOURS    training hours per run (default 4: 100 epochs at up to 140 s/epoch)
#   PI_WORKERS      data-loader processes per run (default 4)
#   PI_ROOT         the results' parent folder (the tests' scratch folder); set = no push
#   PI_MAIN         pattern_improve's results folder (default results/pattern_improve)
#   PI_FOLLOWUP     the follow-up folder with R6's config (default results/pattern_improve/followup)
#   PI_MARGIN       the tests only (the rule has none)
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
MARGIN="${PI_MARGIN:-0}"

if [ -n "$QUICK" ]; then
  TAG=pattern_improve_quick; EPOCHS=2
else
  TAG=pattern_improve; EPOCHS=0
  if [ -z "${PI_ROOT:-}" ] && [ "$(git rev-parse --abbrev-ref HEAD)" != "$BRANCH" ]; then
    echo "check out $BRANCH first (the report is pushed there)"; exit 1
  fi
fi
ROOT="${PI_ROOT:-$EXP_DIR}"
MAIN="${PI_MAIN:-$EXP_DIR/results/pattern_improve}"
SRC="${PI_FOLLOWUP:-$EXP_DIR/results/pattern_improve/followup}"
DEST="$ROOT/results/$TAG"
OUT="$DEST/followup"; CKPTS="$ROOT/checkpoints_${TAG}_followup"
mkdir -p "$OUT/train" "$OUT/pred" "$CKPTS/queue"
PY="$EXP_DIR/scripts/pattern_improve"
[ -f "$MAIN/config.json" ] || { echo "no $MAIN/config.json: run run.sh first"; exit 1; }
[ -f "$SRC/config.json" ] || { echo "no $SRC/config.json: run followup.sh first"; exit 1; }
echo "== pattern_improve final batch ${QUICK:+(quick) }| R6 seeds 2-3, R7 (GRIT optimisation) | GPUs ${GPU_LIST[*]} | data in $WORK | results $OUT"
echo "   at most $MAX_HOURS h per run; R7 seeds 2-3 only if R7's mean val weighted accuracy (seeds 0-1) beats R6's"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu \
  --format=csv,noheader | sed 's/^/   GPU /'
cd "$WORK" || exit 1

echo "== config: R7 from R6, parameters (CPU)"
CUDA_VISIBLE_DEVICES=-1 PATTERN_GATE_GPU=cpu "$PYBIN" "$PY/final.py" config \
  --main "$MAIN/config.json" --src "$SRC/config.json" --out "$OUT/config.json" \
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
    local_paths=("results/$TAG/followup" "results/$TAG/FINAL_REPORT.md"
                 "results/$TAG/final_results.csv" "results/$TAG/final_ablation.json")
    git add "${local_paths[@]}" || exit 1
    if git diff --cached --quiet -- "${local_paths[@]}"; then
      echo "nothing new to commit"
    else
      git commit -q -m "$1" -- "${local_paths[@]}" || exit 1
    fi
    for attempt in 1 2 3; do
      if git push origin "$BRANCH"; then echo "pushed to $BRANCH"; exit 0; fi
      echo "push attempt $attempt failed"; [ "$attempt" = 3 ] || sleep 30
    done
    echo "PUSH FAILED. Copy $DEST by hand."; exit 1 )
}
report() {
  "$PYBIN" "$PY/final.py" report --out "$OUT" --main "$MAIN" --dest "$DEST" \
    ${QUICK:+--quick} --margin "$MARGIN" || echo "report failed"
}

# R6 seeds 0-1 are done in the real run (skipped); the quick run trains them too.
stage G1 R7:0 R7:1 R6:2 R6:3 R6:0 R6:1
DECISION="$("$PYBIN" "$PY/final.py" decide --out "$OUT" --margin "$MARGIN")"
echo "   decision: $DECISION"
report
if [ "$DECISION" = "missing" ]; then
  echo "   a run of R6 or R7 (seeds 0-1) has no result (see FAILED above): nothing decided."
  echo "   Rerun the same command to resume."; exit 1
fi
if [ "$DECISION" = "more" ]; then
  push "PATTERN final batch: R6 seeds 2-3, R7 seeds 0-1 (R7 wins on val; seeds 2-3 next)"
  stage G2 R7:2 R7:3
  report
  push "PATTERN final report: R7 is the final model (4 seeds)"
else
  echo "   R6 is the final model (R7 did not beat it on val)"
  push "PATTERN final report: R6 is the final model (4 seeds); R7 on 2 seeds"
fi
[ -z "$QUICK" ] || { echo "quick run done (not pushed): $DEST/FINAL_REPORT.md"; exit 0; }
echo "== done: $DEST/FINAL_REPORT.md"
