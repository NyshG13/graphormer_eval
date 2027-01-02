#!/usr/bin/env bash
# Synthetic benchmark on the VM. Run setup_env.sh once first.
#   bash synthetic_bench/run.sh tests                        CPU tests
#   GPUS=1,3 bash synthetic_bench/run.sh quick               1 epoch, tiny data, no push
#   mkdir -p external && GPUS=1,3 nohup bash synthetic_bench/run.sh pilot > external/pilot.log 2>&1 &
#   same for: c2check, tune, fix, final (runs, then attribution); quick2, quick3, quick4: tiny, no push
#   official_pilot: one old run again (must match), then the authors' recipes. The first GPU
#   does the 400,000-step Graphormer run, the others the rest; pushes after each part.
# GPUS: ids as in nvidia-smi, one worker per entry (default 1,3); 0,0,2,2 = two runs at once on each. SB_WORKERS: loader processes
# per run (default 4). The same command again resumes: finished runs are kept.
set -u -o pipefail
MODE="${1:-}"
case "$MODE" in tests|quick|quick2|quick3|quick4|pilot|c2check|tune|fix|final|official_pilot) ;; *) sed -n 2,11p "$0"; exit 1 ;; esac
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
  "$PY" -m synthetic_bench.test_tasks && "$PY" -m synthetic_bench.test_jobs | tail -n 1 && "$PY" -m synthetic_bench.test_attribution && "$PY" -m synthetic_bench.test_official && "$PY" synthetic_bench/test_my_model.py | tail -n 1 \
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
if [ "$MODE" = final ] && [ ! -e results/synthetic_bench/final_configs.json ]; then
  echo "run fix first: it writes final_configs.json, which phase 5 uses"; exit 1
fi
echo "== $MODE | GPUs ${GPU_LIST[*]} | commit $(git rev-parse --short HEAD)"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,name,memory.used,memory.total \
  --format=csv,noheader | sed 's/^/   GPU /'

echo "== GPU check"
for g in "${GPU_LIST[@]}"; do
  CUDA_VISIBLE_DEVICES="$g" "$PY" - "$g" "$MODE" <<'PYEOF' || exit 1
import sys, warnings
import torch
g, mode = sys.argv[1:]
if not torch.cuda.is_available():
    print(f"   GPU {g}: not usable by torch {torch.__version__}")
    sys.exit(0 if mode.startswith("quick") and sys.platform == "win32" else 1)
name = torch.cuda.get_device_name(0)
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x = torch.randn(64, 64, device="cuda:0", requires_grad=True)
        (x @ x).relu().sum().backward()
        assert torch.isfinite(x.grad).all()
except Exception as e:
    print(f"   GPU {g}: {name} does not work with torch {torch.__version__}: {str(e).splitlines()[0]}\n"
          "   On a Blackwell card run first: bash synthetic_bench/setup_env.sh blackwell")
    sys.exit(1)
free, total = torch.cuda.mem_get_info(0)
print(f"   GPU {g}: {name} works with torch {torch.__version__}, "
      f"{free / 2**30:.0f} of {total / 2**30:.0f} GB free")
PYEOF
done
echo "== datasets (CPU)"
DATA=external/synthetic_bench_data; FLAG=()
[[ "$MODE" = quick* ]] && { DATA="${DATA}_quick"; FLAG=(--quick); rm -rf "results/synthetic_bench/runs/$MODE" "results/synthetic_bench/runs/${MODE}attr"; }
CUDA_VISIBLE_DEVICES=-1 "$PY" -m synthetic_bench.tasks --out "$DATA" ${FLAG[@]+"${FLAG[@]}"} || exit 1
echo "== Graphormer preprocessing (CPU, first time only)"
PREP="$MODE"; [ "$MODE" != official_pilot ] || PREP=official
CUDA_VISIBLE_DEVICES=-1 "$PY" -m synthetic_bench.jobs prep --stage "$PREP" || exit 1

PIDS=()
stop() { trap - INT TERM; [ ${#PIDS[@]} -eq 0 ] || kill "${PIDS[@]}" 2>/dev/null; wait; exit 130; }
trap stop INT TERM
run_stage() {  # all jobs of a stage; the second pass retries failed ones (e.g. a full GPU)
  local pass g p
  for pass in 1 2; do
    "$PY" -m synthetic_bench.jobs check --stage "$1" > /dev/null && break
    echo "== $1 runs, pass $pass"; PIDS=(); RUN_ID="$(date +%s).$$"
    for g in "${GPU_LIST[@]}"; do
      "$PY" -m synthetic_bench.jobs worker --stage "$1" --gpu "$g" --run_id "$RUN_ID" \
        --workers "${SB_WORKERS:-4}" &
      PIDS+=($!)
    done
    for p in "${PIDS[@]}"; do wait "$p"; done
  done
  PIDS=()
  "$PY" -m synthetic_bench.jobs check --stage "$1"
}
push_results() {  # stage names whose progress files are added
  local s i
  for s in "$@"; do
    cp "external/synthetic_bench_logs/$s/progress.txt" "results/synthetic_bench/progress_$s.txt"
  done
  git add results/synthetic_bench
  if [ -d results/synthetic_bench/figures ]; then git add -f results/synthetic_bench/figures; fi
  git diff --cached --quiet -- results/synthetic_bench \
    || git commit -q -m "Synthetic benchmark: $1 results" -- results/synthetic_bench \
    || { echo "COMMIT FAILED; results are in results/synthetic_bench"; return 1; }
  for i in 1 2 3; do
    git push origin "$BRANCH" && { echo "pushed to $BRANCH"; return 0; }
    sleep 20
  done
  echo "PUSH FAILED (committed locally): results/synthetic_bench"; return 1
}

if [ "$MODE" = official_pilot ]; then
  ALL=("${GPU_LIST[@]}")
  GPU_LIST=("${ALL[0]}"); run_stage envcheck
  "$PY" -m synthetic_bench.report_official envcheck || { echo "STOPPED before the pilot"; exit 1; }
  report() { "$PY" -m synthetic_bench.report_official pilot && push_results "$@"; }
  if [ ${#ALL[@]} -gt 1 ]; then
    ( trap stop INT TERM; run_stage official_long ) & LONG_PID=$!
    stop_both() { kill "$LONG_PID" 2>/dev/null; stop; }
    trap stop_both INT TERM
    GPU_LIST=("${ALL[@]:1}"); run_stage official
    report official envcheck
    echo "== the 400,000-step run continues on GPU ${ALL[0]}"
    wait "$LONG_PID"
  else
    run_stage official; report official envcheck
    run_stage official_long
  fi
  report official_long official envcheck
  exit
fi
run_stage "$MODE"; COMPLETE=$?
echo "== report"
case "$MODE" in
  quick) "$PY" -m synthetic_bench.report_pilot --stage quick; exit ;;
  quick2|quick4) exit $COMPLETE ;;
  quick3) [ $COMPLETE = 0 ] && run_stage quick3attr && echo "quick3: everything works (nothing pushed)"; exit ;;
  c2check) "$PY" -m synthetic_bench.report_c2 || exit 1 ;;
  tune) "$PY" -m synthetic_bench.report_tune || exit 1 ;;
  fix) "$PY" -m synthetic_bench.report_fix || exit 1 ;;
  final) "$PY" -m synthetic_bench.report_final && push_results final
         run_stage attribution
         "$PY" -m synthetic_bench.report_final && "$PY" -m synthetic_bench.report_attribution && push_results attribution final; exit ;;
  *) "$PY" -m synthetic_bench.report_pilot --stage "$MODE" || exit 1 ;;
esac
push_results "$MODE"
