#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${WORK_DIR}"

QUICK=0
for arg in "$@"; do
    case "$arg" in
        --quick)
            QUICK=1
            ;;
        *)
            echo "Unknown argument: $arg" >&2
            echo "Usage: $0 [--quick]" >&2
            exit 2
            ;;
    esac
done

if [[ -n "${PYTHON_BIN:-}" ]]; then
    PY="${PYTHON_BIN}"
elif command -v python3 >/dev/null 2>&1; then
    PY="python3"
else
    PY="python"
fi

if ! "${PY}" -c "import numpy, torch, torch_geometric, optuna, scipy" 2>/dev/null; then
    echo "[ERROR] Active Python (${PY}) is missing required packages (numpy, torch, torch_geometric, optuna, scipy)." >&2
    if command -v conda >/dev/null 2>&1; then
        conda env list >&2 || true
    fi
    exit 1
fi

DEVICE_FLAG=()
if [[ -n "${CORA_LLM_DEVICE:-}" ]]; then
    DEVICE_FLAG=(--device "${CORA_LLM_DEVICE}")
fi

if [[ "${QUICK}" == "1" ]]; then
    N_TRIALS=5
    SEEDS=(0 1)
    RESULTS_DIR="./results/cora_llm_v2_quick"
    CONFIGS_DIR="./configs/cora_llm_v2_quick"
    CKPT_DIR="./checkpoints_cora_llm_v2_quick/runs"
    LOGS_DIR="./logs/cora_llm_v2_quick"
else
    N_TRIALS=60
    SEEDS=(0 1 2 3 4 5 6 7 8 9)
    RESULTS_DIR="./results/cora_llm_v2"
    CONFIGS_DIR="./configs/cora_llm_v2"
    CKPT_DIR="./checkpoints_cora_llm_v2/runs"
    LOGS_DIR="./logs/cora_llm_v2"
fi

mkdir -p "${LOGS_DIR}" "${RESULTS_DIR}" "${CONFIGS_DIR}" "${CKPT_DIR}"
SUMMARY_LOG="${LOGS_DIR}/summary.txt"
: > "${SUMMARY_LOG}"

echo "=== Cora LLM v2 Pipeline (quick=${QUICK}, n_trials=${N_TRIALS}, n_seeds=${#SEEDS[@]}) ===" | tee -a "${SUMMARY_LOG}"
echo "WorkDir: ${WORK_DIR}" | tee -a "${SUMMARY_LOG}"
echo "" | tee -a "${SUMMARY_LOG}"

TOTAL_T0=$(date +%s)

run_stage() {
    local name="$1"
    shift
    local t0
    t0=$(date +%s)
    echo "[stage:${name}] START $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "${SUMMARY_LOG}"
    "$@" 2>&1 | tee "${LOGS_DIR}/stage_${name}.log"
    local dt=$(( $(date +%s) - t0 ))
    echo "[stage:${name}] DONE in ${dt}s" | tee -a "${SUMMARY_LOG}"
    echo "" | tee -a "${SUMMARY_LOG}"
}

# 1. Verify cached features & splits (do NOT regenerate LLM/KEA/DeBERTa outputs)
check_caches() {
    local required=(
        "data/cora_llm/perm.pt"
        "features/cora_llm/ta_e5.pt"
        "features/cora_llm/e_e5.pt"
    )
    for f in "${required[@]}"; do
        if [[ ! -f "${f}" ]]; then
            echo "[ERROR] Missing cached v1 artifact: ${f}. Run v1 feature prep first." >&2
            exit 1
        fi
    done
    for s in "${SEEDS[@]}"; do
        if [[ ! -f "data/cora_llm/splits/random_602020_s${s}.pt" ]]; then
            echo "[ERROR] Missing split file: data/cora_llm/splits/random_602020_s${s}.pt" >&2
            exit 1
        fi
    done
    if [[ -f "features/cora_llm/kea_desc_e5.pt" ]]; then
        echo "[check_caches] OK (found ta_e5.pt, e_e5.pt, kea_desc_e5.pt, splits)"
    else
        echo "[check_caches] OK (ta_e5.pt, e_e5.pt, splits ready; kea_desc_e5.pt absent -> KEA fusions will skip)"
    fi
}

run_stage check_caches check_caches

# 2. Validation-only Optuna TPE tuning (HopMasked first, then GCN on bow/ta_e5/best_fused)
run_stage tune_hopmasked "${PY}" -u -m scripts.cora_llm_v2.tune_v2 \
    --mode hopmasked \
    --n_trials "${N_TRIALS}" \
    --tune_seeds 0 1 \
    --configs_dir "${CONFIGS_DIR}" \
    --optuna_db "${RESULTS_DIR}/optuna.db" \
    "${DEVICE_FLAG[@]}"

run_stage tune_gcn "${PY}" -u -m scripts.cora_llm_v2.tune_v2 \
    --mode gcn \
    --n_trials "${N_TRIALS}" \
    --tune_seeds 0 1 \
    --configs_dir "${CONFIGS_DIR}" \
    --optuna_db "${RESULTS_DIR}/optuna.db" \
    "${DEVICE_FLAG[@]}"

# 3. Final 10-seed runs (or 2 seeds under --quick)
run_stage runs "${PY}" -u -m scripts.cora_llm_v2.run_seeds_v2 \
    --seeds "${SEEDS[@]}" \
    --configs_dir "${CONFIGS_DIR}" \
    --results_root "${RESULTS_DIR}/runs" \
    --ckpt_root "${CKPT_DIR}" \
    "${DEVICE_FLAG[@]}"

# 4. Simplex-tuned & equal-weight ensembles (without p)
run_stage ensembles "${PY}" -u -m scripts.cora_llm_v2.ensemble_v2 \
    --ckpt_root "${CKPT_DIR}" \
    --configs_dir "${CONFIGS_DIR}" \
    --seeds "${SEEDS[@]}" \
    --out_json "${RESULTS_DIR}/ensembles.json"

# 5. Paired significance vs tuned bow & vs tuned GCN
run_stage significance "${PY}" -u -m scripts.cora_llm_v2.significance \
    --results_dir "${RESULTS_DIR}"

# 6. Final report (.md + .csv)
run_stage report "${PY}" -u -m scripts.cora_llm_v2.summarize_v2 \
    --results_dir "${RESULTS_DIR}" \
    --configs_dir "${CONFIGS_DIR}" \
    --v1_csv "./results/cora_llm/FINAL.csv"

TOTAL_DT=$(( $(date +%s) - TOTAL_T0 ))
echo "=== Total pipeline elapsed: ${TOTAL_DT}s ===" | tee -a "${SUMMARY_LOG}"

if [[ "${QUICK}" == "1" ]]; then
    echo "[stage:push] SKIPPED in --quick smoke test mode." | tee -a "${SUMMARY_LOG}"
    exit 0
fi

# 7. Commit & push results to cora-llm-v2 (exclude optuna.db via -f avoidance / gitignore)
t0_push=$(date +%s)
rm -f results/cora_llm_v2/optuna.db-journal results/cora_llm_v2/optuna.db-wal results/cora_llm_v2/optuna.db-shm
git add results/cora_llm_v2 configs/cora_llm_v2 logs/cora_llm_v2/summary.txt
if ! git diff --cached --quiet; then
    git commit -m "Add Cora LLM v2 experiment results and tuned configs"
fi
if git push origin HEAD:cora-llm-v2; then
    dt_push=$(( $(date +%s) - t0_push ))
    echo "[stage:push] DONE in ${dt_push}s (pushed to origin/cora-llm-v2)" | tee -a "${SUMMARY_LOG}"
else
    echo "[stage:push] WARNING: git push failed. Please copy these files manually:" | tee -a "${SUMMARY_LOG}"
    echo "  - new_experiments/graph_exp_new/results/cora_llm_v2/" | tee -a "${SUMMARY_LOG}"
    echo "  - new_experiments/graph_exp_new/configs/cora_llm_v2/" | tee -a "${SUMMARY_LOG}"
    echo "  - new_experiments/graph_exp_new/logs/cora_llm_v2/summary.txt" | tee -a "${SUMMARY_LOG}"
fi
