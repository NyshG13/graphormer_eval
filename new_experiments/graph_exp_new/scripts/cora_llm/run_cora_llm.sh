#!/usr/bin/env bash
set -euo pipefail

# Resolve new_experiments/graph_exp_new whether invoked from repo root or subdir.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${WORK_DIR}"

SKIP_LM_FLAG=()
if [[ "${SKIP_LM_FINETUNE:-0}" == "1" ]]; then
    SKIP_LM_FLAG=(--skip_lm_finetune)
fi
for arg in "$@"; do
    case "$arg" in
        --skip_lm_finetune)
            SKIP_LM_FLAG=(--skip_lm_finetune)
            ;;
        *)
            echo "Unknown argument: $arg" >&2
            echo "Usage: $0 [--skip_lm_finetune]" >&2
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

if ! "${PY}" -c "import numpy, torch, torch_geometric, transformers" 2>/dev/null; then
    echo "[ERROR] Active Python (${PY}) is missing required packages (numpy, torch, torch_geometric, transformers)." >&2
    if command -v conda >/dev/null 2>&1; then
        echo "Available conda environments:" >&2
        conda env list >&2 || true
        echo "Activate your PyTorch environment first (e.g. 'conda activate <env>') or set PYTHON_BIN=/path/to/python." >&2
    fi
    exit 1
fi

DEVICE_FLAG=()
if [[ -n "${CORA_LLM_DEVICE:-}" ]]; then
    DEVICE_FLAG=(--device "${CORA_LLM_DEVICE}")
fi

mkdir -p logs/cora_llm results/cora_llm data/cora_llm features/cora_llm
SUMMARY_LOG="logs/cora_llm/summary.txt"
: > "${SUMMARY_LOG}"

echo "=== Cora LLM Pipeline ===" | tee -a "${SUMMARY_LOG}"
echo "WorkDir: ${WORK_DIR}" | tee -a "${SUMMARY_LOG}"
echo "LLM_BACKEND=${LLM_BACKEND:-none} LLM_MODEL=${LLM_MODEL:-unset} SKIP_LM_FINETUNE=${#SKIP_LM_FLAG[@]}" | tee -a "${SUMMARY_LOG}"
echo "" | tee -a "${SUMMARY_LOG}"

TOTAL_T0=$(date +%s)

run_stage() {
    local name="$1"
    shift
    local t0
    t0=$(date +%s)
    echo "[stage:${name}] START $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "${SUMMARY_LOG}"
    "$@" 2>&1 | tee "logs/cora_llm/stage_${name}.log"
    local dt=$(( $(date +%s) - t0 ))
    echo "[stage:${name}] DONE in ${dt}s" | tee -a "${SUMMARY_LOG}"
    echo "" | tee -a "${SUMMARY_LOG}"
}

# 1. Download TAPE Cora raw text + GPT-3.5 responses (idempotent; purges any wrong dataset dump)
run_stage download "${PY}" -u -m scripts.cora_llm.download_tape --tape_dir ./data/cora_llm/TAPE

# 2. Node alignment + strict bijection/label/edge assertions + fixed 60/20/20 splits
if [[ -f "data/cora_llm/perm.pt" && -f "data/cora_llm/cora_text.jsonl" ]]; then
    echo "[stage:align] SKIP (data/cora_llm/perm.pt and cora_text.jsonl exist)" | tee -a "${SUMMARY_LOG}"
else
    run_stage align "${PY}" -u -m scripts.cora_llm.align_cora \
        --tape_repo_dir ./data/cora_llm/TAPE --data_root ./data --out_dir ./data/cora_llm
fi

run_stage splits "${PY}" -u -m scripts.cora_llm.make_splits \
    --data_root ./data --out_dir ./data/cora_llm/splits

# 3. Cached frozen text features (ta_e5, ta_minilm, e_e5, p)
run_stage features "${PY}" -u -m scripts.cora_llm.build_features \
    --cora_dir ./data/cora_llm --data_root ./data \
    --out_dir ./features/cora_llm --results_dir ./results/cora_llm \
    "${DEVICE_FLAG[@]}"

# 4. Optional KEA-S (driven by LLM_BACKEND={none,hf,api})
run_stage kea "${PY}" -u -m scripts.cora_llm.kea \
    --cora_dir ./data/cora_llm --out_dir ./features/cora_llm \
    --results_dir ./results/cora_llm "${DEVICE_FLAG[@]}"

# 5. Optional TAPE LM fine-tuning (DeBERTa on train nodes only per split & seed)
if [[ ${#SKIP_LM_FLAG[@]} -gt 0 ]]; then
    echo "[stage:lm_finetune] SKIP (--skip_lm_finetune set)" | tee -a "${SUMMARY_LOG}"
else
    run_stage lm_finetune "${PY}" -u -m scripts.cora_llm.finetune_lm \
        --cora_dir ./data/cora_llm --data_root ./data --out_dir ./features/cora_llm \
        "${DEVICE_FLAG[@]}"
fi

# 6. Validation-only per-feature tuning
run_stage tuning "${PY}" -u -m scripts.cora_llm.tune_hparams \
    --cora_llm_dir ./features/cora_llm --splits_dir ./data/cora_llm/splits \
    --results_dir ./results/cora_llm --logs_dir ./logs/cora_llm \
    --out_json ./results/cora_llm/tuned_hparams.json \
    "${DEVICE_FLAG[@]}"

# 7. 10-seed HopMasked + 2-layer GCN runs on Planetoid & random_602020
run_stage runs_10seeds "${PY}" -u -m scripts.cora_llm.run_seeds \
    --cora_llm_dir ./features/cora_llm --splits_dir ./data/cora_llm/splits \
    --tuned_json ./results/cora_llm/tuned_hparams.json \
    --results_root ./results/cora_llm/runs --logs_dir ./logs/cora_llm \
    "${DEVICE_FLAG[@]}"

# 8. TAPE-style softmax ensembles
run_stage ensembles "${PY}" -u -m scripts.cora_llm.ensemble \
    --ckpt_root checkpoints_cora_llm/runs \
    --out_json ./results/cora_llm/ensembles.json

# 9. Final report (.md + .csv)
run_stage report "${PY}" -u -m scripts.cora_llm.summarize_results \
    --results_dir ./results/cora_llm

TOTAL_DT=$(( $(date +%s) - TOTAL_T0 ))
echo "=== Total pipeline elapsed: ${TOTAL_DT}s ===" | tee -a "${SUMMARY_LOG}"

# 10. Commit & push results to cora-llm
t0_push=$(date +%s)
git add results/cora_llm logs/cora_llm/summary.txt
if ! git diff --cached --quiet; then
    git commit -m "Add Cora LLM experiment results"
fi
if git push origin HEAD:cora-llm; then
    dt_push=$(( $(date +%s) - t0_push ))
    echo "[stage:push] DONE in ${dt_push}s (pushed to origin/cora-llm)" | tee -a "${SUMMARY_LOG}"
else
    echo "[stage:push] WARNING: git push failed. Please copy these files manually:" | tee -a "${SUMMARY_LOG}"
    echo "  - new_experiments/graph_exp_new/results/cora_llm/" | tee -a "${SUMMARY_LOG}"
    echo "  - new_experiments/graph_exp_new/logs/cora_llm/summary.txt" | tee -a "${SUMMARY_LOG}"
fi
