#!/usr/bin/env bash
# Signal fingerprints: switch one channel of each trained model off at test time.
# Evaluation only, nothing is trained.
#
#   bash scripts/fingerprints/run.sh --tests                          CPU tests
#   DEVICE=cuda GPUS=3 bash scripts/fingerprints/run.sh --quick       2 batches, no push
#   DEVICE=cuda GPUS=3 bash scripts/fingerprints/run.sh               all, then push
#
#   DEVICE    cpu or cuda (default cuda)
#   GPUS      GPU ids as in nvidia-smi, e.g. 3 or 1,3 (one checkpoint per GPU at a time)
#   FP_SRC    folder with the checkpoints_* folders and data/
#             (default ~/graphormer_eval/new_experiments/graph_exp_new; checkpoints are
#             only read, but a missing dataset cache is built in its data/ folder)
#   FP_EXTRA  extra folder to search for G16a*/best_Peptides-func.pt and
#             combined_s*/best_ZINC12k.pt
#   FP_ONLY   only these: pattern,func,struct,zinc,cora_pub,cora_602020
#   FP_WORKERS  data-loader processes (default 0: test batches stay in memory,
#               and batches from worker processes each hold files open)
#    FP_PYTHON  python to use
# Rerunning the same command resumes.
set -u -o pipefail
MODE="${1:-full}"
case "$MODE" in full|--quick|--tests) ;; *) echo "unknown option $MODE"; exit 1 ;; esac
cd "$(dirname "$0")/../.." || exit 1
EXP_DIR="$PWD"
REPO="$(git rev-parse --show-toplevel)" || exit 1
export TMPDIR="$REPO/external/tmp" PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p "$TMPDIR"
PY="${FP_PYTHON:-python}"; HERE="$EXP_DIR/scripts/fingerprints"; BRANCH=virtual_node
DEVICE="${DEVICE:-cuda}"; GPUS="${GPUS:-}"
SRC="${FP_SRC:-$HOME/graphormer_eval/new_experiments/graph_exp_new}"

echo "== code revisions the models were trained with"
for r in a04d062 6909918 0208592 57d0d00 9f94fd5 bca9cf1 32c09a9 7bf259f; do
  git cat-file -e "$r^{commit}" 2>/dev/null || { git fetch -q origin; break; }
done
if [ "$MODE" = --tests ]; then
  export CUDA_VISIBLE_DEVICES=-1
  "$PY" "$HERE/test_fingerprints.py" --repo "$REPO" && echo "ALL TESTS PASSED"
  exit $?
fi
case "$DEVICE" in
  cpu) ;;
  cuda) [ -n "$GPUS" ] || { echo "set GPUS, e.g. DEVICE=cuda GPUS=3 bash scripts/fingerprints/run.sh"; exit 1; } ;;
  *) echo "DEVICE must be cpu or cuda"; exit 1 ;;
esac
[ -d "$SRC" ] || { echo "no folder $SRC; set FP_SRC"; exit 1; }
SRC="$(cd "$SRC" && pwd)"
if [ "$MODE" = full ] && [ -z "${FP_ONLY:-}" ] && [ "$(git rev-parse --abbrev-ref HEAD)" != "$BRANCH" ]; then
  echo "check out $BRANCH first (the report is pushed there)"; exit 1
fi
TAG=fingerprints; QUICK=()
[ "$MODE" = --quick ] && { TAG=fingerprints_quick; QUICK=(--quick); }
OUT="$EXP_DIR/results/$TAG"; LOGS="$EXP_DIR/logs/$TAG"
mkdir -p "$OUT" "$LOGS"
[ "$MODE" = --quick ] && { rm -rf "$OUT/runs"; echo '*' > "$OUT/.gitignore"; }
echo "== fingerprints ($MODE) | device $DEVICE ${GPUS:+(GPUs $GPUS)} | checkpoints in $SRC"
"$PY" "$HERE/fp_run.py" --out "$OUT" --logs "$LOGS" --src "$SRC" --extra "${FP_EXTRA:-}" \
  --repo "$REPO" --device "$DEVICE" --gpus "$GPUS" --workers "${FP_WORKERS:-0}" \
  --only "${FP_ONLY:-}" ${QUICK[@]+"${QUICK[@]}"} || exit 1
echo "== report"
"$PY" "$HERE/fp_report.py" --results "$OUT" ${QUICK[@]+"${QUICK[@]}"} || exit 1
[ "$MODE" = full ] || { echo "quick run done (nothing pushed)"; exit 0; }
[ -z "${FP_ONLY:-}" ] || { echo "FP_ONLY is set: not pushed"; exit 0; }

FILES=("results/$TAG")
[ -f "$OUT/.gitignore" ] || printf '*.partial\n*.tmp\n*.ready\n' > "$OUT/.gitignore"
git add "${FILES[@]}" || exit 1
ls "$OUT"/figures/*.png >/dev/null 2>&1 && git add -f "$OUT"/figures/*.png   # *.png is ignored
if git diff --cached --quiet -- "${FILES[@]}"; then echo "nothing new to commit"
else git commit -q -m "Signal fingerprints: results" -- "${FILES[@]}" \
  || { echo "COMMIT FAILED. Copy: $OUT"; exit 1; }
fi
for attempt in 1 2 3; do
  if git push origin "$BRANCH"; then echo "pushed to $BRANCH"; exit 0; fi
  echo "push attempt $attempt failed"; [ "$attempt" = 3 ] || sleep 30
done
echo "PUSH FAILED. The results are committed locally. Files to copy:"; find "$OUT" -type f
exit 1
