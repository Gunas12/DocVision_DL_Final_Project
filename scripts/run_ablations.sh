#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
seeds=("$@")
if (( $# == 0 )); then seeds=(13 42 2024); fi
for seed in "${seeds[@]}"; do
    case "$seed" in
        13|42|2024) ;;
        *) echo "Expected project seed 13, 42 or 2024, got $seed" >&2; exit 2 ;;
    esac
done
for seed in "${seeds[@]}"; do
    for variant in no_layout no_image frozen_lower; do
        echo "Training M1 variant $variant, seed $seed"
        "${PYTHON:-python}" -m docvision.training.train_tagger \
            --config "configs/ablations/$variant.yaml" --seed "$seed" \
            --device cuda --output_dir checkpoints/ablations --resume auto \
            --override precision=bf16 gradient_checkpointing=true training.save_every_steps=25
    done
done
