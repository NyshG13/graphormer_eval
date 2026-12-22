#!/usr/bin/env bash
# Evaluate EXP 3 and EXP 4 on PATTERN from their own checkpoints (no training),
# write results/pattern_eval/REPORT.md, commit it and push to pattern-eval.
#
#   bash scripts/pattern_eval/run.sh 2>&1 | tee logs/pattern_eval.log
#
#   GPU=3            physical GPU as numbered by nvidia-smi (default 3)
#   CPU=1            evaluate on the CPU instead
#   EXP3_LOG, EXP3_CKPT, EXP4_LOG, EXP4_CKPT   only if the search does not find them
set -u -o pipefail

cd "$(dirname "$0")/../.." || exit 1
EXP_DIR="$PWD"
REPO="$(git rev-parse --show-toplevel)" || exit 1
export TMPDIR="$REPO/external/tmp"                     # never the shared /tmp
mkdir -p "$TMPDIR"
export PYTHONPATH="$EXP_DIR${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID                    # same numbering as nvidia-smi
PYBIN="${PATTERN_EVAL_PYTHON:-python}"
BRANCH=pattern-eval
OUT="${PATTERN_EVAL_ROOT:-$EXP_DIR}/results/pattern_eval"
WORK="${PATTERN_EVAL_WORKDIR:-$EXP_DIR}"               # where ./data lives
ROOTS=(); [ -z "${PATTERN_EVAL_ROOTS:-}" ] || read -r -a ROOTS <<< "$PATTERN_EVAL_ROOTS"

if [ -n "${CPU:-}" ]; then
  export CUDA_VISIBLE_DEVICES=-1 PATTERN_GATE_GPU=cpu
else
  export CUDA_VISIBLE_DEVICES="${GPU:-3}" PATTERN_GATE_GPU="${GPU:-3}"
fi
if [ -z "${PATTERN_EVAL_NO_PUSH:-}" ] && [ "$(git rev-parse --abbrev-ref HEAD)" != "$BRANCH" ]; then
  echo "check out $BRANCH first (the report is pushed there)"; exit 1
fi

cd "$WORK" || exit 1
"$PYBIN" "$EXP_DIR/scripts/pattern_eval/evaluate.py" --out "$OUT" \
  ${ROOTS[@]+--roots "${ROOTS[@]}"} --num_workers "${PATTERN_EVAL_WORKERS:-4}"
RC=$?
[ -f "$OUT/REPORT.md" ] || { echo "no report written (exit $RC)"; exit 1; }
echo "report: $OUT/REPORT.md"
[ -z "${PATTERN_EVAL_NO_PUSH:-}" ] || exit "$RC"

cd "$EXP_DIR" || exit 1
git add results/pattern_eval || exit 1
if git diff --cached --quiet -- results/pattern_eval; then
  echo "nothing new to commit"
else
  git commit -q -m "PATTERN evaluation of EXP 3 and EXP 4: results" -- results/pattern_eval || exit 1
fi
for attempt in 1 2 3; do
  if git push origin "$BRANCH"; then echo "pushed to $BRANCH"; exit "$RC"; fi
  echo "push attempt $attempt failed"; [ "$attempt" = 3 ] || sleep 30
done
echo "PUSH FAILED. Copy $OUT by hand."
exit 1
