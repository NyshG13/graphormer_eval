#!/usr/bin/env bash
# Fingerprint a train_hop_v2.py model: switch one channel off at test time.
# Evaluation only; nothing is trained.
#
# The model's repository (REPO, default ~/graphormer_eval) is only READ. The
# code snapshots are either a copy of its working tree (cp, read-only) or a
# `git archive` of a commit, which does not touch the working tree, the index
# or the current branch. Everything written goes under OUT.
#
#   TASK=func bash run_fingerprint_v2.sh --tests     CPU tests, a tiny model
#   TASK=func DEVICE=cuda GPUS=0 bash run_fingerprint_v2.sh --quick   1 batch
#   TASK=func DEVICE=cuda GPUS=0 bash run_fingerprint_v2.sh           the lot
#
#   TASK     func or zinc (default zinc): picks the defaults below
#   DEVICE   cpu or cuda (default cuda)
#   GPUS     one GPU id as in nvidia-smi, e.g. 0 or 3 (default 0)
#   REPO     the model's repository (default ~/graphormer_eval)
#   CKPT     the checkpoint
#   DATA     the folder with dist_cache in it (e.g. $REPO/data/Peptides-func)
#   RAW      extra raw PyG dataset folders, comma separated (default: found
#            next to DATA by name, e.g. data/peptides-func, data/ZINC)
#   OUT      where everything is written
#   ORDER    code snapshots to try, in order. An entry is
#              worktree  a copy of $REPO's working tree (uncommitted edits too)
#              auto      the last commit at or before the checkpoint's date
#              <commit>  `git archive` of that commit
#   PY       python to use (default python)
set -u -o pipefail

MODE="${1:-full}"
case "$MODE" in full|--quick|--tests) ;; *) echo "unknown option $MODE"; exit 1 ;; esac

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="${REPO:-$HOME/graphormer_eval}"
TASK="${TASK:-zinc}"
case "$TASK" in
  zinc)
    OUT="${OUT:-$HOME/fingerprint_zinc_v2}"
    CKPT="${CKPT:-$REPO/checkpoints_zinc_v2_adj_on_path_on_softmax/best_ZINC12k.pt}"
    DATA="${DATA:-$REPO/data/ZINC12k}"
    ORDER="${ORDER:-f34ed95,10862c5,c794823}"
    FIGURE="${FIGURE:-fingerprint.png}"
    ;;
  func)
    OUT="${OUT:-$HOME/fingerprint_func_v2}"
    CKPT="${CKPT:-$REPO/checkpoints_func_v2_on_softmax/best_Peptides-func.pt}"
    DATA="${DATA:-$REPO/data/Peptides-func}"
    ORDER="${ORDER:-worktree,HEAD,auto}"
    FIGURE="${FIGURE:-fingerprint_func.png}"
    ;;
  *) echo "unknown TASK $TASK (use zinc or func)"; exit 1 ;;
esac
RAW="${RAW:-}"
PY="${PY:-python}"
DEVICE="${DEVICE:-cuda}"
GPUS="${GPUS:-0}"

# What the run must reproduce. Empty (the default) means the checkpoint's own
# best_val / best_test, which is what the file itself was saved with; a line
# copied from a training log can come from an earlier epoch than the file.
RECORDED_VAL="${RECORDED_VAL:-}"
RECORDED_TEST="${RECORDED_TEST:-}"
GATE_ARGS=()
[ -n "$RECORDED_VAL" ] && GATE_ARGS+=(--recorded_val "$RECORDED_VAL")
[ -n "$RECORDED_TEST" ] && GATE_ARGS+=(--recorded_test "$RECORDED_TEST")
RAW_ARGS=()
[ -n "$RAW" ] && RAW_ARGS+=(--raw_roots "$RAW")

mkdir -p "$OUT/tmp" || exit 1
export TMPDIR="$OUT/tmp" TMP="$OUT/tmp" TEMP="$OUT/tmp"
export PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1
if [ "$DEVICE" = cuda ]; then
  export CUDA_VISIBLE_DEVICES="$GPUS"          # cuda:0 inside = this GPU
  DEV=cuda
else
  export CUDA_VISIBLE_DEVICES=-1
  DEV=cpu
fi

[ -f "$CKPT" ] || { echo "no checkpoint at $CKPT"; exit 1; }
[ -d "$DATA" ] || { echo "no data folder at $DATA"; exit 1; }

# ---- the code snapshots (read-only on $REPO) -------------------------------
# A snapshot is just a folder the tool imports from, so a copy of the working
# tree and a `git archive` of a commit are equally good. The working-tree copy
# takes the top-level python files and the packages next to them, never the
# datasets or the checkpoints.
copy_worktree() {
  src="$1"; dst="$2"
  mkdir -p "$dst" || return 1
  find "$src" -maxdepth 1 -type f \
       \( -name '*.py' -o -name '*.pyx' -o -name '*.pxd' -o -name '*.json' \) \
       -exec cp -p {} "$dst/" \; || return 1
  # sub, not d: d is the snapshot folder of the loop that calls this
  for sub in "$src"/*/; do
    b="$(basename "$sub")"
    case "$b" in
      data|old_data|.git|checkpoints*|results*|runs|wandb|logs|*.egg-info) continue ;;
    esac
    [ -f "$sub/__init__.py" ] || continue
    mb="$(du -sm "$sub" 2>/dev/null | cut -f1)"
    if [ "${mb:-0}" -gt 200 ]; then echo "  skipping package $b (${mb} MB)"; continue; fi
    cp -rp "$sub" "$dst/" || return 1
  done
  [ -f "$dst/train_hop_v2.py" ]
}

IFS=',' read -r -a SNAPS <<< "$ORDER"
DIRS=""
CODE_ARGS=()
for c in "${SNAPS[@]}"; do
  rev="$c"
  if [ "$c" = auto ]; then
    when="$(date -r "$CKPT" +%Y-%m-%dT%H:%M:%S 2>/dev/null)"
    rev="$(git -C "$REPO" log -1 --format=%h --before="$when" HEAD 2>/dev/null)"
    if [ -z "$rev" ]; then echo "== no commit before $when; skipping 'auto'"; continue; fi
    echo "== 'auto' = $rev (the last commit at or before $when)"
  fi
  if [ "$rev" != worktree ]; then                # name the folder after the sha,
    sha="$(git -C "$REPO" rev-parse --short "$rev" 2>/dev/null)"   # not after HEAD
    [ -n "$sha" ] && rev="$sha"
  fi
  d="$OUT/code_$rev"
  if [ ! -f "$d/train_hop_v2.py" ]; then
    echo "== building snapshot $rev -> $d"
    rm -rf "$d"; mkdir -p "$d" || exit 1
    if [ "$rev" = worktree ]; then
      if ! copy_worktree "$REPO" "$d"; then
        echo "could not copy the working tree of $REPO (nothing there was changed)."
        rm -rf "$d"; continue
      fi
    elif ! git -C "$REPO" archive "$rev" | tar -x -C "$d"; then
      echo "commit $rev is not in $REPO."
      echo "Nothing is fetched or changed there by this script. Either name"
      echo "other snapshots in ORDER, or copy a code snapshot into $d"
      echo "yourself (train_hop_v2.py, model_hop_masked_light_v2.py, data.py,"
      echo "metrics_hop_v2.py, models.py, optim_utils.py and what they import)."
      rm -rf "$d"; continue
    fi
  fi
  DIRS="${DIRS:+$DIRS,}$d"
  CODE_ARGS+=(--code_dirs "$d")      # one flag each: a comma list is mangled by
done                                 # Git Bash's path conversion on Windows
[ -n "$DIRS" ] || { echo "no usable code snapshot"; exit 1; }
echo "== snapshots: $DIRS"

# ---- tests ------------------------------------------------------------------
FIRST="${DIRS%%,*}"
echo "== tests (CPU, tiny random models)"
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
      "${CODE_ARGS[@]}" --ckpt "$CKPT" --data_root "$DATA" \
      ${RAW_ARGS+"${RAW_ARGS[@]}"} \
      --out "$OUT" --device "$DEV" --num_workers 0 --figure_name "$FIGURE" \
      ${GATE_ARGS+"${GATE_ARGS[@]}"} --commit "$ORDER" $EXTRA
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
  IFS=',' read -r -a GOT <<< "$DIRS"
  for d in "${GOT[@]}"; do
    echo "  $d/{train_hop_v2,model_hop_masked_light_v2,data,metrics_hop_v2,models,optim_utils}.py"
  done
  echo "  $OUT/*.csv $OUT/REPORT.md   (if they exist)"
  exit "$rc"
fi

echo
echo "== written"
ls -1 "$OUT"/*.csv "$OUT"/*.md "$OUT"/*.json "$OUT"/figures/* 2>/dev/null
echo
echo "The work folder $OUT/work only holds links to the dataset; it can be deleted."
