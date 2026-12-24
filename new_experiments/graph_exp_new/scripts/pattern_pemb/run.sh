#!/usr/bin/env bash
# PATTERN: corrected path embeddings (EXP 1) and + MERW (EXP 2), 2 seeds each,
# plus the free check of vanilla_pemb's old checkpoint. Writes
# results/pattern_pemb/REPORT.md + results.csv, commits and pushes to pattern-pemb.
#
#   GPUS="1 3" PEMB_WORKDIR=~/graphormer_eval/graphormer_ensemble/new_experiments/graph_exp_new \
#     nohup bash scripts/pattern_pemb/run.sh > logs/pattern_pemb.log 2>&1 &
#   tail -f logs/pattern_pemb.log
#
#   --quick          2 epochs, seed 0 only, results/pattern_pemb_quick, no push
#   GPUS="1 3"       physical GPUs (nvidia-smi numbering). Seed i runs on the i-th
#                    one: EXP 1 first, then EXP 2, one job per GPU at a time. With
#                    fewer GPUs than seeds the seeds share them in turn.
#   PEMB_WORKDIR     the folder that holds vanilla_pemb's log and checkpoint, EXP 3's,
#                    and ./data (the caches are reused). Default: this folder.
#   PEMB_MAX_HOURS   training hours per run (default 2: 4 runs = the 8 GPU-hour cap)
#   PEMB_FORCE=1     go on even if vanilla_pemb's checkpoint does not reproduce its log
#   PEMB_LOG, PEMB_CKPT   vanilla_pemb's files, if the search does not find them
# Rerunning the same command resumes: finished steps are skipped, a run continues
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
PYBIN="${PEMB_PYTHON:-python}"
BRANCH=pattern-pemb
read -r -a GPU_LIST <<< "${GPUS:-1 3}"
[ "${#GPU_LIST[@]}" -gt 0 ] || { echo "GPUS is empty"; exit 1; }
WORK="$(cd "${PEMB_WORKDIR:-$EXP_DIR}" && pwd)" || { echo "no folder ${PEMB_WORKDIR:-}"; exit 1; }
NW="${PEMB_WORKERS:-4}"
MAX_HOURS="${PEMB_MAX_HOURS:-2}"

if [ -n "$QUICK" ]; then
  TAG=pattern_pemb_quick; SEEDS=(0); EPOCHS=2
else
  TAG=pattern_pemb; SEEDS=(0 1); EPOCHS=0
  if [ "$(git rev-parse --abbrev-ref HEAD)" != "$BRANCH" ]; then
    echo "check out $BRANCH first (the report is pushed there)"; exit 1
  fi
fi
ROOT="${PEMB_ROOT:-$EXP_DIR}"                        # PEMB_ROOT: the tests' scratch folder
OUT="$ROOT/results/$TAG"; CKPTS="$ROOT/checkpoints_$TAG"
mkdir -p "$OUT/train" "$OUT/pred" "$CKPTS"
PY="$EXP_DIR/scripts/pattern_pemb"
echo "== pattern_pemb ${QUICK:+(quick) }| GPUs ${GPU_LIST[*]} | seeds ${SEEDS[*]} | data and old runs in $WORK"
echo "   results $OUT | at most $MAX_HOURS h per run, $(( ${#SEEDS[@]} * 2 )) runs"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu \
  --format=csv,noheader | sed 's/^/   GPU /'
cd "$WORK" || exit 1

echo "== 1/4 free check: vanilla_pemb's own checkpoint (GPU ${GPU_LIST[0]})"
CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" PATTERN_GATE_GPU="${GPU_LIST[0]}" \
  "$PYBIN" "$PY/old_run.py" --out "$OUT" --roots "$WORK" --num_workers "$NW"
RC=$?
if [ "$RC" = 4 ] && [ -z "${PEMB_FORCE:-}" ]; then
  echo "vanilla_pemb's checkpoint does not reproduce its log with any model code;"
  echo "see $OUT/vanilla_pemb.json. PEMB_FORCE=1 goes on anyway."; exit 1
elif [ "$RC" != 0 ] && [ "$RC" != 4 ]; then
  echo "free check failed (exit $RC)"; exit 1
fi

echo "== 2/4 EXP 1 / EXP 2 configuration, data caches, check against vanilla_pemb's code (CPU)"
CUDA_VISIBLE_DEVICES=-1 PATTERN_GATE_GPU=cpu "$PYBIN" "$PY/config.py" \
  --vanilla "$OUT/vanilla_pemb.json" --exp3 "$EXP_DIR/results/pattern_eval/results.json" \
  --out "$OUT/config.json" --num_workers 0 || { echo "configuration failed"; exit 1; }

echo "== 3/4 training"
worker() {                      # $1 = physical GPU, then EXP:seed jobs in order
  local gpu=$1 job e s; shift
  for job in "$@"; do
    e=${job%%:*}; s=${job##*:}
    echo "   [GPU $gpu] start $e seed $s"
    CUDA_VISIBLE_DEVICES="$gpu" PATTERN_GATE_GPU="$gpu" "$PYBIN" "$PY/train.py" \
      --config "$OUT/config.json" --exp "$e" --seed "$s" \
      --out "$OUT/train/${e}_s$s.json" --ckpt "$CKPTS/${e}_s$s.pt" \
      --pred "$OUT/pred/${e}_s$s" --max_hours "$MAX_HOURS" --max_epochs "$EPOCHS" \
      --num_workers "$NW" || echo "   [GPU $gpu] FAILED $e seed $s (exit $?)"
  done
}
PIDS=()
for g in "${!GPU_LIST[@]}"; do
  JOBS=()
  for e in EXP1 EXP2; do
    for i in "${!SEEDS[@]}"; do
      [ $(( i % ${#GPU_LIST[@]} )) = "$g" ] && JOBS+=("$e:${SEEDS[$i]}")
    done
  done
  [ "${#JOBS[@]}" -gt 0 ] || continue
  echo "   GPU ${GPU_LIST[$g]}: ${JOBS[*]}"
  worker "${GPU_LIST[$g]}" "${JOBS[@]}" &
  PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait "$p"; done

echo "== 4/4 report"
"$PYBIN" "$PY/report.py" --out "$OUT" --exp3 "$EXP_DIR/results/pattern_eval/results.json" \
  ${QUICK:+--quick} || { echo "report failed"; exit 1; }
[ -z "$QUICK" ] || { echo "quick run done (not pushed): $OUT/REPORT.md"; exit 0; }
[ -z "${PEMB_ROOT:-}" ] || { echo "PEMB_ROOT is set: not pushed"; exit 0; }

cd "$EXP_DIR" || exit 1
git add "results/$TAG" || exit 1
if git diff --cached --quiet -- "results/$TAG"; then
  echo "nothing new to commit"
else
  git commit -q -m "PATTERN path embeddings (corrected) with and without MERW: results" \
    -- "results/$TAG" || exit 1
fi
for attempt in 1 2 3; do
  if git push origin "$BRANCH"; then echo "pushed to $BRANCH"; exit 0; fi
  echo "push attempt $attempt failed"; [ "$attempt" = 3 ] || sleep 30
done
echo "PUSH FAILED. Copy $OUT by hand."
exit 1
