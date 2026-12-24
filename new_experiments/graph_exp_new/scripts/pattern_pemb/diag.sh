#!/usr/bin/env bash
# Diagnostics for the finished pattern_pemb report (CPU only, no training):
# re-evaluates vanilla_pemb and EXP 3 from their checkpoints to save their pattern
# probabilities, rebuilds results/pattern_pemb/REPORT.md + results.csv with AUROC and
# the cutoff-tuned weighted accuracy (diagnostic) for every run, commits and pushes
# to pattern-pemb.
#
#   PEMB_WORKDIR=~/graphormer_eval/graphormer_ensemble/new_experiments/graph_exp_new \
#     nohup bash scripts/pattern_pemb/diag.sh > logs/pattern_pemb_diag.log 2>&1 &
#   tail -f logs/pattern_pemb_diag.log
#
#   PEMB_WORKDIR   the folder with ./data (the caches are reused). Default: this folder.
#   PEMB_ROOT      the results' parent folder (the tests' scratch folder); set = no push
set -u -o pipefail

cd "$(dirname "$0")/../.." || exit 1
EXP_DIR="$PWD"
REPO="$(git rev-parse --show-toplevel)" || exit 1
export TMPDIR="$REPO/external/tmp"                     # never the shared /tmp
mkdir -p "$TMPDIR"
export PYTHONPATH="$EXP_DIR${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=-1 PATTERN_GATE_GPU=cpu    # CPU only
PYBIN="${PEMB_PYTHON:-python}"
BRANCH=pattern-pemb
WORK="$(cd "${PEMB_WORKDIR:-$EXP_DIR}" && pwd)" || { echo "no folder ${PEMB_WORKDIR:-}"; exit 1; }
ROOT="${PEMB_ROOT:-$EXP_DIR}"
OUT="$ROOT/results/pattern_pemb"
EXP3="${PEMB_EXP3:-$EXP_DIR/results/pattern_eval/results.json}"   # PEMB_EXP3: tests
PY="$EXP_DIR/scripts/pattern_pemb"
if [ -z "${PEMB_ROOT:-}" ] && [ "$(git rev-parse --abbrev-ref HEAD)" != "$BRANCH" ]; then
  echo "check out $BRANCH first (the report is pushed there)"; exit 1
fi
[ -f "$OUT/vanilla_pemb.json" ] || { echo "no $OUT/vanilla_pemb.json: run run.sh first"; exit 1; }
echo "== pattern_pemb diagnostics (CPU) | data in $WORK | results $OUT"

echo "== 1/2 vanilla_pemb and EXP 3: pattern probabilities from their checkpoints (CPU)"
( cd "$WORK" && "$PYBIN" "$PY/reeval.py" --out "$OUT" --exp3 "$EXP3" \
    --num_workers "${PEMB_WORKERS:-2}" )
RC=$?
[ "$RC" = 0 ] || echo "   re-evaluation exit $RC: the report marks what is missing (see above)"

echo "== 2/2 report"
"$PYBIN" "$PY/report.py" --out "$OUT" --exp3 "$EXP3" || { echo "report failed"; exit 1; }
[ -z "${PEMB_ROOT:-}" ] || { echo "PEMB_ROOT is set: not pushed"; exit 0; }

cd "$EXP_DIR" || exit 1
git add results/pattern_pemb || exit 1
if git diff --cached --quiet -- results/pattern_pemb; then
  echo "nothing new to commit"
else
  git commit -q -m "PATTERN pattern_pemb report: AUROC and cutoff-tuned diagnostics" \
    -- results/pattern_pemb || exit 1
fi
for attempt in 1 2 3; do
  if git push origin "$BRANCH"; then echo "pushed to $BRANCH"; exit 0; fi
  echo "push attempt $attempt failed"; [ "$attempt" = 3 ] || sleep 30
done
echo "PUSH FAILED. Copy $OUT by hand."
exit 1
