#!/usr/bin/env bash
# Optional overrides: DEVICE, SEED, MU, OUT, plus train_hop_v2.py flags as arguments.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
seed=${SEED:-0}
root=${OUT:-attention_ablations}/seed$seed
for dataset in ZINC12k Peptides-func Peptides-struct; do
    for mode in softmax entmax gated null; do
        dir="$root/$dataset/$mode"
        if [[ -f "$dir/completed" ]]; then
            echo "Already completed $dir"
            continue
        fi
        mkdir -p "$dir"
        echo "Running $dir"
        python -u train_hop_v2.py --device "${DEVICE:-cuda:0}" \
            --use_path_embeddings --num_global_heads 1 --batch_size 32 \
            --gate_budget "${MU:-0.01}" "$@" --seed "$seed" --dataset "$dataset" \
            --attention_mode "$mode" --save_dir "$dir" > "$dir/train.log" 2>&1 || {
                tail -n 20 "$dir/train.log" >&2
                exit 1
            }
        grep '^BEST:' "$dir/train.log"
        touch "$dir/completed"
    done
done
