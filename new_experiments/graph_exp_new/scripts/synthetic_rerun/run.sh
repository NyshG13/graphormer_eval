#!/usr/bin/env bash
# Synthetic rerun: does the current path-embedding code fix edge order (4b), position
# lookup (5) and tied shortest paths (7 invariant)? 36 runs, one per GPU at a time.
#
#   bash scripts/synthetic_rerun/run.sh --tests              CPU tests, no GPU
#   GPUS=1,3 bash scripts/synthetic_rerun/run.sh --quick     2 epochs, time estimate, no push
#   mkdir -p logs && GPUS=1,3 nohup bash scripts/synthetic_rerun/run.sh > logs/synthetic_rerun.log 2>&1 &
#
#   GPUS=1,3        GPU ids as in nvidia-smi, one worker each (required)
#   SR_BUDGET_H=8   no new run starts after this many GPU-hours
#   SR_WORKERS=4    data-loader processes per run
#   SR_PYTHON       python to use (default: python)
#   SR_ROOT         other output folder (used by the tests); set = no push
# Rerunning the same command resumes: finished runs are skipped, failed ones retried.
set -u -o pipefail

MODE="${1:-full}"
case "$MODE" in full|--quick|--tests) ;; *) echo "unknown option $MODE"; exit 1 ;; esac
cd "$(dirname "$0")/../.." || exit 1
EXP_DIR="$PWD"
REPO="$(git rev-parse --show-toplevel)" || exit 1
export TMPDIR="$REPO/external/tmp"                     # never the shared /tmp
mkdir -p "$TMPDIR"
export PYTHONPATH="$EXP_DIR${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID                    # same numbering as nvidia-smi
PY="${SR_PYTHON:-python}"
HERE="scripts/synthetic_rerun"
BRANCH=virtual_node

if [ "$MODE" = --tests ]; then
  export CUDA_VISIBLE_DEVICES=-1
  "$PY" python_test_embeddings.py && "$PY" test_path_embeddings.py \
    && "$PY" "$HERE/test_synthetic_rerun.py" && echo "ALL TESTS PASSED"
  exit $?
fi

[ -n "${GPUS:-}" ] || { echo "set GPUS, e.g. GPUS=1,3 bash $HERE/run.sh"; exit 1; }
IFS=', ' read -r -a GPU_LIST <<< "$GPUS"
BUDGET="${SR_BUDGET_H:-8}"
QUICK=(); TAG=synthetic_rerun
[ "$MODE" = --quick ] && { QUICK=(--quick); TAG=synthetic_rerun_quick; }
if [ "$MODE" = full ] && [ -z "${SR_ROOT:-}" ] \
   && [ "$(git rev-parse --abbrev-ref HEAD)" != "$BRANCH" ]; then
  echo "check out $BRANCH first (the report is pushed there)"; exit 1
fi
ROOT="${SR_ROOT:-$EXP_DIR}"
OUT="$ROOT/results/$TAG"; LOGS="$ROOT/logs/$TAG"; DATA="$ROOT/synthetic_rerun_data"
mkdir -p "$OUT" "$LOGS"
[ "$MODE" = --quick ] && { rm -rf "$OUT/runs"; echo '*' > "$OUT/.gitignore"; }

echo "== synthetic rerun ($MODE) | GPUs ${GPU_LIST[*]} | budget $BUDGET GPU-hours | $OUT"
"$PY" -c "from torch_compat import version_banner; print('  ', version_banner())"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,name,memory.used,memory.total \
  --format=csv,noheader | sed 's/^/   GPU /'

echo "== older binding-test results under ${SR_HOME:-$HOME}"
"$PY" "$HERE/jobs.py" find_old --results "$OUT" --home "${SR_HOME:-$HOME}" \
  || echo "   search failed; continuing"

echo "== datasets and distance caches (CPU, a few minutes the first time)"
CUDA_VISIBLE_DEVICES=-1 "$PY" "$HERE/jobs.py" prep --results "$OUT" --data "$DATA" \
  ${QUICK[@]+"${QUICK[@]}"} > "$LOGS/prep.log" 2>&1 \
  || { tail -n 20 "$LOGS/prep.log"; echo "dataset preparation failed"; exit 1; }
grep '^   [0-9]' "$LOGS/prep.log"

echo "== runs"
PIDS=()
stop() { trap - INT TERM; [ ${#PIDS[@]} -eq 0 ] || kill "${PIDS[@]}" 2>/dev/null; wait; exit 130; }
trap stop INT TERM
RUN_ID="$(date +%s).$$"
for g in "${GPU_LIST[@]}"; do
  "$PY" "$HERE/jobs.py" worker --gpu "$g" --results "$OUT" --logs "$LOGS" --data "$DATA" \
    --budget_h "$BUDGET" --run_id "$RUN_ID" --num_workers "${SR_WORKERS:-4}" \
    ${QUICK[@]+"${QUICK[@]}"} &
  PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait "$p"; done
trap - INT TERM

if [ "$MODE" = --quick ]; then
  "$PY" "$HERE/jobs.py" estimate --results "$OUT" --budget_h "$BUDGET" --n_gpus "${#GPU_LIST[@]}"
  echo "quick run done (nothing pushed)"; exit 0
fi

echo "== report"
"$PY" "$HERE/report.py" --results "$OUT" --logs "$LOGS" --budget_h "$BUDGET" \
  || { echo "report failed"; exit 1; }
[ -z "${SR_ROOT:-}" ] || { echo "SR_ROOT is set: not pushed"; exit 0; }
FILES=("results/$TAG" "logs/$TAG/progress.txt")
git add "${FILES[@]}" || exit 1
if git diff --cached --quiet -- "${FILES[@]}"; then
  echo "nothing new to commit"
else
  git commit -q -m "Synthetic rerun: results on the current path-embedding code" -- "${FILES[@]}" \
    || { echo "COMMIT FAILED. Copy: $OUT and $LOGS/progress.txt"; exit 1; }
fi
for attempt in 1 2 3; do
  if git push origin "$BRANCH"; then echo "pushed to $BRANCH"; exit 0; fi
  echo "push attempt $attempt failed"; [ "$attempt" = 3 ] || sleep 30
done
echo "PUSH FAILED. The results are committed locally. Files to copy:"
find "$OUT" "$LOGS/progress.txt" -type f
exit 1
