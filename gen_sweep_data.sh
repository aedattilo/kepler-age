#!/usr/bin/env bash
# gen_sweep_data.sh — Generate sweep training/validation NPZ files with Julia.
#
# USAGE:
#   # 1. Generate configs (Python)
#   python gen_sim_config.py sweep stellarCatalogs/dr25-berger-lu-bouma-merged.csv \
#       completeness/out20260429_merged_25x25_stack.fits.gz sweep_configs/
#
#   # 2. Run Julia over all configs (one train + one val per model)
#   ./gen_sweep_data.sh sweep_configs/ sweep_data/
#
# Each config JSON produces one NPZ file. Existing NPZ files are skipped.
# The output directory contains:
#   sweep_data/2param_train.npz
#   sweep_data/2param_val.npz
#   sweep_data/3param_train.npz
#   ...

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <config_dir> <output_dir> [julia_threads]"
    echo "  config_dir:    directory of JSON configs from gen_sim_config.py sweep"
    echo "  output_dir:    directory for output NPZ files"
    echo "  julia_threads: number of Julia threads (default: auto)"
    exit 1
fi

CONFIG_DIR="$1"
OUTPUT_DIR="$2"
JULIA_THREADS="${3:-auto}"

mkdir -p "$OUTPUT_DIR"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
JULIA_SCRIPT="$SCRIPT_DIR/simulate_training.jl"

if [[ ! -f "$JULIA_SCRIPT" ]]; then
    echo "ERROR: Cannot find $JULIA_SCRIPT"
    exit 1
fi

total=$(ls "$CONFIG_DIR"/*.json 2>/dev/null | wc -l | tr -d ' ')
done_count=0
skip_count=0

echo "============================================================"
echo " Generating sweep training data"
echo "   configs:  $CONFIG_DIR/ ($total files)"
echo "   output:   $OUTPUT_DIR/"
echo "   threads:  $JULIA_THREADS"
echo "============================================================"

for config in "$CONFIG_DIR"/*.json; do
    base=$(basename "$config" .json)
    outfile="$OUTPUT_DIR/${base}.npz"

    if [[ -f "$outfile" ]]; then
        skip_count=$((skip_count + 1))
        echo "[SKIP] $base — $outfile exists"
        continue
    fi

    done_count=$((done_count + 1))
    echo ""
    echo "[$done_count/$total] $base"
    julia -t "$JULIA_THREADS" "$JULIA_SCRIPT" "$config" "$outfile"
done

echo ""
echo "============================================================"
echo " Done: $done_count generated, $skip_count skipped"
echo "============================================================"
