#!/usr/bin/env bash
# gen_sweep_data.sh — Generate training and validation NPZ files for all models.
#
# Reads configs from configs/ and model priors from model_configs.json.
# Writes {model}_train.npz and {model}_val.npz to the output directory.
#
# Usage:
#   ./gen_sweep_data.sh <output_dir> [julia_threads]
#
# Examples:
#   ./gen_sweep_data.sh data/                  # all 5 models, auto threads
#   ./gen_sweep_data.sh data/ 8                # use 8 Julia threads
#   ./gen_sweep_data.sh data/ 1 configs/test/  # use test configs (small n_samples)

set -euo pipefail

OUTPUT_DIR="${1:?Usage: $0 <output_dir> [julia_threads] [config_dir]}"
JULIA_THREADS="${2:-auto}"
CONFIG_DIR="${3:-configs}"

mkdir -p "$OUTPUT_DIR"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "============================================================"
echo " Generating training data"
echo "   configs:  $CONFIG_DIR/"
echo "   output:   $OUTPUT_DIR/"
echo "   threads:  $JULIA_THREADS"
echo "============================================================"

for config in "$CONFIG_DIR"/*.json; do
    model=$(python3 -c "import json; print(json.load(open('$config'))['model'])")
    train_out="$OUTPUT_DIR/${model}_train.npz"
    val_out="$OUTPUT_DIR/${model}_val.npz"

    if [[ -f "$train_out" && -f "$val_out" ]]; then
        echo "[SKIP] $model — both NPZ files already exist"
        continue
    fi

    echo ""
    echo "[$model] $(basename $config)"
    julia --project="$SCRIPT_DIR" -t "$JULIA_THREADS" \
        "$SCRIPT_DIR/simulate_training.jl" "$config" "$OUTPUT_DIR"
done

echo ""
echo "============================================================"
echo " Done. Output files in $OUTPUT_DIR/"
echo "============================================================"
