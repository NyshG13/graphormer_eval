#!/usr/bin/env bash
# Read-only: one table row per PATTERN training run found under ROOT (default $HOME):
# config (path embeddings, MERW, K, hop_mode), code era, learned gates, BEST line.
#
#   conda activate s2gnn            # torch, to read the checkpoints' gates
#   bash scripts/inspect_pattern_runs.sh [ROOT ...] | tee logs/inspect_pattern_runs.md
set -u -o pipefail
cd "$(dirname "$0")/.." || exit 1
REPO="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
export TMPDIR="$REPO/external/tmp"          # never /tmp
mkdir -p "$TMPDIR" logs
export CUDA_VISIBLE_DEVICES=""              # checkpoints are read on the CPU
exec "${PYTHON:-python}" scripts/inspect_pattern_runs.py "$@"
