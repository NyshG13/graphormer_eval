#!/usr/bin/env bash
# LLMNodeBed EXP1 on Cora. Usage: bash scripts/llmnb_exp1/run.sh [--quick]
# Env: CUDA_VISIBLE_DEVICES (default 3), PYTHON_BIN, RUNS (seeds 0..RUNS-1, default 4 as in the paper).
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1

# The VM's shared /tmp is cleaned while jobs run, so every temporary file goes here instead.
export TMPDIR="${PWD}/external/tmp"
export TMP="${TMPDIR}" TEMP="${TMPDIR}"
mkdir -p "${TMPDIR}" || exit 1
DEPS="${PWD}/external/pydeps_tf4.42.4"
export PYTHONPATH="${DEPS}${PYTHONPATH:+:${PYTHONPATH}}"

QUICK=0
for arg in "$@"; do
    case "$arg" in
        --quick) QUICK=1 ;;
        *) echo "Usage: $0 [--quick]" >&2; exit 2 ;;
    esac
done

# Order GPUs as nvidia-smi does, so that index 3 means physical GPU 3 to CUDA as well.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"
export WANDB_DISABLED=true TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

PY="${PYTHON_BIN:-$(command -v python3 || command -v python)}"
BRANCH=cora-llmnb-exp1
NB_FULL="external/LLMNodeBed"
NB="${NB_FULL}"
RUNS="${RUNS:-4}"
OUT="results/llmnb_exp1"
LOGS="logs/llmnb_exp1"
TRIALS=30
EXTRA=()
REPORT_EXTRA=()
LM_EXTRA=()
SETUP_EXTRA=()
if [[ "${QUICK}" == 1 ]]; then
    RUNS=2
    OUT="results/llmnb_exp1_quick"
    LOGS="logs/llmnb_exp1_quick"
    NB="external/LLMNodeBed_quick"
    TRIALS=3
    EXTRA=(--quick --max_epochs 5)
    REPORT_EXTRA=(--quick)
    LM_EXTRA=(--epochs 1)
    SETUP_EXTRA=(--quick_root "${NB}")
fi
if ! [[ "${RUNS}" =~ ^[0-9]+$ ]] || (( RUNS < 2 )); then
    echo "RUNS must be an integer of at least 2" >&2
    exit 2
fi
mapfile -t SEEDS < <(seq 0 $((RUNS - 1)))

mkdir -p "${OUT}" "${LOGS}" external
PROGRESS="${LOGS}/progress.txt"
say() { echo "$*" | tee -a "${PROGRESS}"; }

exec 9>"external/.llmnb_exp1.lock"
if command -v flock >/dev/null && ! flock -n 9; then
    echo "Another llmnb_exp1 run is active." >&2
    exit 1
fi

T_START=$(date +%s)
say "=== LLMNodeBed EXP1 start $(date '+%F %T') quick=${QUICK} seeds=${SEEDS[*]} trials=${TRIALS} ==="
say "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
[[ "${CUDA_VISIBLE_DEVICES}" == 3 ]] || say "WARNING: this experiment is meant to run on physical GPU 3 only."

# LLMNodeBed's transformers version and the packages its TAPE code needs go into a private folder,
# so your environment is not changed. (tokenizers < 0.19 cannot read Mistral's tokenizer.json.)
PINS=(transformers==4.42.4 tokenizers==0.19.1 accelerate==0.33.0 yacs==0.1.8
      huggingface_hub==0.36.2 safetensors==0.4.3 pytz==2024.1 psutil==6.0.0)
deps_ok() {
    "${PY}" -c '
import transformers, tokenizers, accelerate, yacs, huggingface_hub, safetensors, pytz, psutil
from importlib.metadata import version
from packaging.specifiers import SpecifierSet
need = {"transformers": "==4.42.4", "tokenizers": "==0.19.1", "accelerate": "==0.33.0", "yacs": "==0.1.8",
        "huggingface_hub": ">=0.23.2,<1.0", "safetensors": ">=0.4.1"}
bad = [f"{k} {version(k)} (need {v})" for k, v in need.items() if version(k) not in SpecifierSet(v)]
if bad:
    raise SystemExit("wrong version: " + ", ".join(bad))
print("packages ok:", ", ".join(f"{k} {version(k)}" for k in need))
' 2>&1 | tail -n 1
    return "${PIPESTATUS[0]}"
}
if DEPS_MSG="$(deps_ok)"; then
    say "${DEPS_MSG}"
else
    say "Installing pinned packages into ${DEPS} (${DEPS_MSG})"
    rm -rf -- "${DEPS:?}"
    "${PY}" -m pip install -q --no-deps --target "${DEPS}" "${PINS[@]}" 2>&1 | tee -a "${PROGRESS}"
    if DEPS_MSG="$(deps_ok)"; then
        say "${DEPS_MSG}"
    else
        say "ABORT: package install failed: ${DEPS_MSG}"
        exit 1
    fi
fi
for pkg in numpy scipy sklearn torch torch_geometric optuna transformers yacs pytz accelerate; do
    "${PY}" -c "import ${pkg}" 2>/dev/null || say "ERROR: Python package '${pkg}' is missing (using ${PY})"
done

nvidia-smi -i "${CUDA_VISIBLE_DEVICES}" --query-gpu=name,memory.used,memory.total --format=csv 2>&1 | tee -a "${PROGRESS}"
if ! "${PY}" - 2>&1 <<'PYEOF' | tee -a "${PROGRESS}"
import sys, torch
n = torch.cuda.device_count()
print("torch.cuda.device_count() =", n)
if n != 1:
    sys.exit("ERROR: expected exactly 1 visible GPU")
print("torch.cuda.get_device_name(0) =", torch.cuda.get_device_name(0))
PYEOF
then
    say "ABORT: GPU check failed"
    exit 1
fi

FAILED=()
stage() {
    local name="$1" t0 rc
    shift
    t0=$(date +%s)
    say "[${name}] START $(date '+%F %T')"
    "$@" >>"${LOGS}/${name}.log" 2>&1
    rc=$?
    if [[ ${rc} == 0 ]]; then
        say "[${name}] DONE $(date '+%F %T') elapsed $(($(date +%s) - t0))s"
    else
        FAILED+=("${name}")
        say "[${name}] FAILED (exit ${rc}) $(date '+%F %T') elapsed $(($(date +%s) - t0))s, see ${LOGS}/${name}.log"
    fi
}

S=scripts/llmnb_exp1
GNN=("${PY}" "${S}/run_experiment.py" --nb_root "${NB}" --out "${OUT}" --seeds "${SEEDS[@]}"
     --tune_seeds 0 1 --trials "${TRIALS}" --device cuda:0 "${EXTRA[@]}")

stage setup "${PY}" "${S}/setup_llmnb.py" --nb_root "${NB_FULL}" "${SETUP_EXTRA[@]}"
stage embedding "${PY}" "${S}/theirs.py" --nb_root "${NB}" embedding
stage lm_finetune "${PY}" "${S}/theirs.py" --nb_root "${NB}" lm --seeds "${SEEDS[@]}" \
    --summary "${OUT}/lm_finetune.json" "${LM_EXTRA[@]}"
stage reproduction "${GNN[@]}" --stage grid
stage tuning "${GNN[@]}" --stage tune
stage final "${GNN[@]}" --stage final
stage significance "${PY}" "${S}/significance.py" --out "${OUT}" --seeds "${SEEDS[@]}"
stage report "${PY}" "${S}/report.py" --out "${OUT}" --seeds "${SEEDS[@]}" "${REPORT_EXTRA[@]}"

say "Failed stages: ${FAILED[*]:-none}"
say "=== Finished $(date '+%F %T') total $(($(date +%s) - T_START))s ==="

if [[ "${QUICK}" == 1 ]]; then
    say "Quick mode: nothing is committed or pushed."
    [[ ${#FAILED[@]} == 0 ]]
    exit $?
fi

PATHS=("${OUT}" docs/LLMNB_EXP1_DEVIATIONS.md "${PROGRESS}")
push_results() {
    if [[ "$(git branch --show-current)" != "${BRANCH}" ]]; then
        echo "Not on ${BRANCH}; refusing to commit."
        return 1
    fi
    git add -- "${PATHS[@]}" || return 1
    if ! git diff --cached --quiet -- "${PATHS[@]}"; then
        git commit -q -m "Add LLMNodeBed EXP1 results" -- "${PATHS[@]}" || return 1
    fi
    local i
    for i in 1 2 3; do
        GIT_TERMINAL_PROMPT=0 git push origin "HEAD:${BRANCH}" && return 0
        echo "push attempt ${i}/3 failed"
        sleep 15
    done
    return 1
}
if push_results >>"${LOGS}/push.log" 2>&1; then
    echo "Pushed results to origin/${BRANCH}"
else
    echo "PUSH FAILED (see ${LOGS}/push.log). Copy these from ${PWD}:"
    printf '  %s\n' "${PATHS[@]}"
fi
[[ ${#FAILED[@]} == 0 ]]
