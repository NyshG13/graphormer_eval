#!/usr/bin/env bash
# Fingerprint the ZINC12k model of train_hop_v2.py: switch one channel off at
# test time. Evaluation only; nothing is trained.
#
# The model's repository (REPO, default ~/graphormer_eval) is only READ: the
# code snapshots are taken with `git archive`, which does not touch the working
# tree, the index or the current branch. Everything written goes under OUT.
#
#   bash run_fingerprint_v2.sh --tests          CPU tests, a tiny random model
#   DEVICE=cuda GPUS=0 bash run_fingerprint_v2.sh --quick    1 batch per split
#   DEVICE=cuda GPUS=0 bash run_fingerprint_v2.sh            the whole test set
#
#   DEVICE   cpu or cuda (default cuda)
#   GPUS     one GPU id as in nvidia-smi, e.g. 0 or 3 (default 0)
#   REPO     the model's repository (default ~/graphormer_eval)
#   CKPT     the checkpoint (default
#            $REPO/checkpoints_zinc_v2_adj_on_path_on_softmax/best_ZINC12k.pt)
#   DATA     the dataset folder   (default $REPO/data/ZINC12k)
#   ZINC     the raw PyG dataset  (default $REPO/data/ZINC)
#   OUT      where everything is written (default ~/fingerprint_zinc_v2)
#   ORDER    code snapshots to try, in order (default f34ed95,10862c5,c794823)
#   PY       python to use (default python)
set -u -o pipefail

MODE="${1:-full}"
case "$MODE" in full|--quick|--tests) ;; *) echo "unknown option $MODE"; exit 1 ;; esac

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="${REPO:-$HOME/graphormer_eval}"
OUT="${OUT:-$HOME/fingerprint_zinc_v2}"
CKPT="${CKPT:-$REPO/checkpoints_zinc_v2_adj_on_path_on_softmax/best_ZINC12k.pt}"
DATA="${DATA:-$REPO/data/ZINC12k}"
ZINC="${ZINC:-$REPO/data/ZINC}"
ORDER="${ORDER:-f34ed95,10862c5,c794823}"
PY="${PY:-python}"
DEVICE="${DEVICE:-cuda}"
GPUS="${GPUS:-0}"

# Recorded by the training run (BEST: val MAE 0.1430 | test MAE 0.1041, epoch 349).
RECORDED_VAL="${RECORDED_VAL:-0.1430}"
RECORDED_TEST="${RECORDED_TEST:-0.1041}"

mkdir -p "$OUT/tool" "$OUT/tmp" || exit 1
export TMPDIR="$OUT/tmp" TMP="$OUT/tmp" TEMP="$OUT/tmp"
export PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1
if [ "$DEVICE" = cuda ]; then
  export CUDA_VISIBLE_DEVICES="$GPUS"          # cuda:0 inside = this GPU
  DEV=cuda
else
  export CUDA_VISIBLE_DEVICES=-1
  DEV=cpu
fi

# ---- the code snapshots (read-only on $REPO) -------------------------------
IFS=',' read -r -a COMMITS <<< "$ORDER"
DIRS=""
CODE_ARGS=()
for c in "${COMMITS[@]}"; do
  d="$OUT/code_$c"
  if [ ! -f "$d/train_hop_v2.py" ]; then
    echo "== extracting $c -> $d"
    rm -rf "$d"; mkdir -p "$d" || exit 1
    if ! git -C "$REPO" archive "$c" | tar -x -C "$d"; then
      echo "commit $c is not in $REPO."
      echo "Nothing is fetched or changed there by this script. Either name"
      echo "other commits in ORDER, or copy a code snapshot into $OUT/code_$c"
      echo "yourself (train_hop_v2.py, model_hop_masked_light_v2.py, data.py,"
      echo "metrics_hop_v2.py, models.py, optim_utils.py and what they import)."
      exit 1
    fi
  fi
  DIRS="${DIRS:+$DIRS,}$d"
  CODE_ARGS+=(--code_dirs "$d")      # one flag each: a comma list is mangled by
done                                 # Git Bash's path conversion on Windows
echo "== snapshots: $DIRS"

# ---- tests ------------------------------------------------------------------
FIRST="${DIRS%%,*}"
echo "== tests (CPU, a tiny random model)"
CUDA_VISIBLE_DEVICES=-1 "$PY" "$HERE/test_fingerprint_v2.py" --code_dir "$FIRST" \
  | grep -v '^Returning' || { echo "TESTS FAILED"; exit 1; }
if [ "$MODE" = --tests ]; then exit 0; fi

# ---- the run ----------------------------------------------------------------
EXTRA=""
if [ "$MODE" = --quick ]; then EXTRA="--limit_batches 1 --diag_batches 1"; fi

echo "== fingerprint on $DEV (GPU ${CUDA_VISIBLE_DEVICES}) -> $OUT"
for try in 1 2 3; do
  # shellcheck disable=SC2086
  "$PY" "$HERE/fingerprint_v2.py" \
      "${CODE_ARGS[@]}" --ckpt "$CKPT" --data_root "$DATA" --zinc_root "$ZINC" \
      --out "$OUT" --device "$DEV" --num_workers 0 \
      --recorded_val "$RECORDED_VAL" --recorded_test "$RECORDED_TEST" \
      --commit "$ORDER" $EXTRA
  rc=$?
  [ $rc -eq 0 ] && break
  [ $rc -eq 3 ] && break                       # the gate failed: retrying cannot help
  echo "attempt $try failed (exit $rc)"
  sleep 5
done

if [ "${rc:-1}" -ne 0 ]; then
  echo
  echo "FAILED (exit $rc). Copy these off the machine to look at:"
  echo "  $CKPT"
  for c in "${COMMITS[@]}"; do
    echo "  $OUT/code_$c/{train_hop_v2,model_hop_masked_light_v2,data,metrics_hop_v2,models,optim_utils}.py"
  done
  echo "  $OUT/*.csv $OUT/REPORT.md   (if they exist)"
  exit "$rc"
fi

echo
echo "== written"
ls -1 "$OUT"/*.csv "$OUT"/*.md "$OUT"/*.json "$OUT"/figures/* 2>/dev/null
echo
echo "The work folder $OUT/work only holds links to the dataset; it can be deleted."
