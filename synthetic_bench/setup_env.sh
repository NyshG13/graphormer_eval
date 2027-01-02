#!/usr/bin/env bash
# Environment + official baseline code, everything inside external/ of this repo:
#   bash synthetic_bench/setup_env.sh              torch 1.13.1, CUDA 11.7 (A6000 and older)
#   bash synthetic_bench/setup_env.sh blackwell    torch 2.7.1, CUDA 12.8 (Blackwell; also runs on the A6000)
# Everything except torch, torch_scatter and torch_sparse is the same in both.
# Safe to run again. Uses no GPU, no root and never /tmp.
set -eu -o pipefail
case "${1:-}" in
  "") TORCH=1.13.1 AUDIO=0.13.1 CU=cu117 SCATTER=2.1.1+pt113cu117 SPARSE=0.6.17+pt113cu117 PYG_TORCH=1.13.1 ;;
  blackwell) TORCH=2.7.1 AUDIO=2.7.1 CU=cu128 SCATTER=2.1.2+pt27cu128 SPARSE=0.6.18+pt27cu128 PYG_TORCH=2.7.0 ;;
  *) echo "usage: bash synthetic_bench/setup_env.sh [blackwell]"; exit 1 ;;
esac
export PYTHONNOUSERSITE=1
cd "$(dirname "$0")/.."
REPO="$PWD"; EXT="$REPO/external"
export TMPDIR="$EXT/tmp" UV_CACHE_DIR="$EXT/uv-cache" UV_PYTHON_INSTALL_DIR="$EXT/python"
export PIP_CACHE_DIR="$EXT/pip-cache"
mkdir -p "$TMPDIR" "$EXT/baselines"

fetch() {  # name, url, commit
  local d="$EXT/baselines/$1"
  if [ "$(git -C "$d" rev-parse HEAD 2>/dev/null || true)" != "$3" ] || [ ! -e "$d/.git" ]; then
    mkdir -p "$d"; [ -e "$d/.git" ] || git -C "$d" init -q
    for _ in 1 2 3 4 5; do
      git -C "$d" fetch -q --depth 1 "$2" "$3" && git -C "$d" checkout -q FETCH_HEAD && break
      sleep 5
    done
    [ "$(git -C "$d" rev-parse -q --verify HEAD || true)" = "$3" ] || {
      echo "DOWNLOAD FAILED: $1. Run the same command again."; exit 1; }
  fi
  echo "   $1 $(git -C "$d" rev-parse --short HEAD)"
}
echo "== official code (pinned commits)"
fetch GraphGPS   https://github.com/rampasek/GraphGPS.git            28015707cbab7f8ad72bed0ee872d068ea59c94b
fetch GRIT       https://github.com/LiamMa/GRIT.git                  6c988ea600a606fbb49a2246c64a2d37396b3ab5
fetch Graphormer https://github.com/microsoft/Graphormer.git         c55f56923c2d7cd654161a6c84b28a2db65b5f3d
# The commit Graphormer pins as its submodule. Used from source: its compiled parts
# (BLEU, data indexing, ...) are not used by Graphormer's model.
fetch fairseq    https://github.com/facebookresearch/fairseq.git     98ebe4f1ada75d006717d84f9d603519d8ff5579

echo "== Python 3.10 environment"
# A fixed uv version, not the one on PATH: versions differ in what metadata they accept.
UV="$EXT/tools/bin/uv"; UV_VERSION=0.13.17
if ! "$UV" --version 2>/dev/null | grep -q " $UV_VERSION"; then
  python3 -m pip install -q --upgrade --target "$EXT/tools" "uv==$UV_VERSION"
fi
"$UV" --version | sed 's/^/   /'
VENV="$EXT/venv-bench"; PY="$VENV/bin/python"
rm -f "$VENV/.ready"
[ -x "$PY" ] || "$UV" venv -q --python 3.10 "$VENV"
"$UV" pip install -q --python "$PY" "torch==$TORCH+$CU" "torchaudio==$AUDIO+$CU" \
  --index-url "https://download.pytorch.org/whl/$CU"
# The lock lists every package, so nothing has to be resolved here.
"$UV" pip install -q --python "$PY" --no-deps -r synthetic_bench/requirements.lock.txt
"$UV" pip install -q --python "$PY" "torch_scatter==$SCATTER" "torch_sparse==$SPARSE" \
  --no-index --no-deps -f "https://data.pyg.org/whl/torch-$PYG_TORCH+$CU.html"
"$UV" pip check --python "$PY" 2>&1 | tail -n 5 || true
"$PY" -c "import torch, torch_geometric as g, torch_scatter, torch_sparse, numpy as n
print('   torch', torch.__version__, '| pyg', g.__version__, '| numpy', n.__version__, '| cuda ok', torch.cuda.is_available())"

echo "== Graphormer: compile its algos.pyx, import the model"
if ! ( cd "$EXT/baselines/Graphormer" \
       && { ls graphormer/data/algos.*.so >/dev/null 2>&1 \
            || CFLAGS="-I$("$PY" -c 'import numpy; print(numpy.get_include())')" \
               "$VENV/bin/cythonize" -i graphormer/data/algos.pyx > "$TMPDIR/algos.log" 2>&1; } \
       && PYTHONPATH="$EXT/baselines/fairseq" "$PY" -c "
from graphormer.models.graphormer import GraphormerEncoder
from graphormer.data import algos; print('   OK', algos.__file__)" ); then
  echo "STOP: official Graphormer cannot be used here. Send me this output and $TMPDIR/algos.log"
  exit 1
fi
touch "$VENV/.ready"
echo "SETUP DONE"
