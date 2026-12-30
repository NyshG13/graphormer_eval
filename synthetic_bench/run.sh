#!/usr/bin/env bash
# Synthetic benchmark on the VM. Run setup_env.sh once first.
#   bash synthetic_bench/run.sh tests                        CPU tests
#   GPUS=1,3 bash synthetic_bench/run.sh quick               1 epoch, tiny data, no push
#   mkdir -p external && GPUS=1,3 nohup bash synthetic_bench/run.sh pilot > external/pilot.log 2>&1 &
#   same for: quick2 (1 epoch of every tuning configuration, no push), c2check, tune
# GPUS: ids as in nvidia-smi, one worker each (default 1,3). SB_WORKERS: loader processes
# per run (default 4). The same command again resumes: finished runs are kept.
set -u -o pipefail
MODE="${1:-}"
case "$MODE" in tests|quick|quick2|pilot|c2check|tune) ;; *) sed -n 2,9p "$0"; exit 1 ;; esac
cd "$(dirname "$0")/.." || exit 1
REPO="$PWD"
export TMPDIR="$REPO/external/tmp" PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" SB_PRE_WORKERS="${SB_PRE_WORKERS:-8}"
mkdir -p "$TMPDIR"
PY="${SB_PYTHON:-$REPO/external/venv-bench/bin/python}"
[ -n "${SB_PYTHON:-}" ] || [ -e external/venv-bench/.ready ] || {
  echo "environment not ready: bash synthetic_bench/setup_env.sh must end with SETUP DONE"; exit 1; }

if [ "$MODE" = tests ]; then
  export CUDA_VISIBLE_DEVICES=-1
  "$PY" -m synthetic_bench.test_tasks && "$PY" -m synthetic_bench.test_jobs | tail -n 1 && "$PY" synthetic_bench/test_my_model.py | tail -n 1 \
    && "$PY" -m synthetic_bench.test_models --all && echo "ALL TESTS PASSED"
  exit $?
fi

IFS=', ' read -r -a GPU_LIST <<< "${GPUS:-1,3}"
BRANCH=synthetic-bench
if [[ "$MODE" != quick* ]] && [ "$(git rev-parse --abbrev-ref HEAD)" != "$BRANCH" ]; then
  echo "check out $BRANCH first (results are pushed there)"; exit 1
fi
if [ "$MODE" = tune ] && [ ! -e results/synthetic_bench/C2_CHECK.md ]; then
  echo "run c2check first; tuning starts only after its report is reviewed"; exit 1
fi
echo "== $MODE | GPUs ${GPU_LIST[*]} | commit $(git rev-parse --short HEAD)"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,name,memory.used,memory.total \
  --format=csv,noheader | sed 's/^/   GPU /'

echo "== datasets (CPU)"
DATA=external/synthetic_bench_data; FLAG=()
[[ "$MODE" = quick* ]] && { DATA="${DATA}_quick"; FLAG=(--quick); rm -rf "results/synthetic_bench/runs/$MODE"; }
CUDA_VISIBLE_DEVICES=-1 "$PY" -m synthetic_bench.tasks --out "$DATA" ${FLAG[@]+"${FLAG[@]}"} || exit 1
echo "== Graphormer preprocessing (CPU, first time only)"
CUDA_VISIBLE_DEVICES=-1 "$PY" -m synthetic_bench.jobs prep --stage "$MODE" || exit 1

echo "== runs"
PIDS=(); RUN_ID="$(date +%s).$$"
stop() { trap - INT TERM; [ ${#PIDS[@]} -eq 0 ] || kill "${PIDS[@]}" 2>/dev/null; wait; exit 130; }
trap stop INT TERM
for g in "${GPU_LIST[@]}"; do
  "$PY" -m synthetic_bench.jobs worker --stage "$MODE" --gpu "$g" --run_id "$RUN_ID" \
    --workers "${SB_WORKERS:-4}" &
  PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait "$p"; done
trap - INT TERM

echo "== report"
case "$MODE" in
  quick2) N=$(ls results/synthetic_bench/runs/quick2/*.json 2>/dev/null | wc -l)
          [ "$N" = 40 ] && { echo "quick2: all 40 runs work (nothing pushed)"; exit 0; }
          echo "quick2: only $N of 40 runs worked, see external/synthetic_bench_logs/quick2"; exit 1 ;;
  c2check) "$PY" -m synthetic_bench.report_c2 || exit 1 ;;
  tune) "$PY" -m synthetic_bench.report_tune || exit 1 ;;
  *) "$PY" -m synthetic_bench.report_pilot --stage "$MODE" || exit 1 ;;
esac
[ "$MODE" = quick ] && { echo "quick run done (nothing pushed)"; exit 0; }
cp "external/synthetic_bench_logs/$MODE/progress.txt" "results/synthetic_bench/progress_$MODE.txt"
git add results/synthetic_bench
git diff --cached --quiet || git commit -q -m "Synthetic benchmark: $MODE results" -- results/synthetic_bench \
  || { echo "COMMIT FAILED; results are in results/synthetic_bench"; exit 1; }
for i in 1 2 3; do
  git push origin "$BRANCH" && { echo "pushed to $BRANCH"; exit 0; }
  sleep 20
done
echo "PUSH FAILED (committed locally): results/synthetic_bench"; exit 1
