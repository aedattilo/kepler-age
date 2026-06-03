#!/usr/bin/env bash
# run_sweep.sh — N_stars sweep + plotting for cluster execution.
#
# USAGE:
#   ./run_sweep.sh                          # Run full sweep then plot
#   ./run_sweep.sh --models 4param 5param   # Run subset of models
#   ./run_sweep.sh --plot-only              # Just re-plot existing results
#
# This script runs train_nstars_sweep.py (Step 1) and plot_nstars_sweep.py
# (Step 2) from run_pipeline.sh as a standalone job suitable for a cluster.
# Write your own SLURM wrapper around this script.
#
# Example SLURM usage:
#   sbatch --cpus-per-task=16 --mem=64G --time=24:00:00 my_sweep.slurm
#   # where my_sweep.slurm calls: ./run_sweep.sh

set -euo pipefail

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

STELLAR=stellarCatalogs/dr25-berger-lu-bouma-merged.csv
COMP=completeness/out20260429_merged_25x25_stack.fits.gz

SWEEP_DIR=sweeps/nstars_sweep
OCC_RATE=1.8
N_STARS_LIST=(500 1000 2000 5000 10000 20000 50000 90000)
SWEEP_MODELS=(2param 3param 4param 5param 6param)
SWEEP_TRAIN_FRACTION=0.50
SWEEP_EPOCHS=1000
N_TEST=100
N_POST=500
DATA_DIR=""  # Pre-generated NPZ directory (from gen_sweep_data.sh)

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

PLOT_ONLY=false
USER_MODELS=()

while [[ $# -gt 0 ]]; do
    case $1 in
        --plot-only)
            PLOT_ONLY=true
            shift
            ;;
        --models)
            shift
            while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do
                USER_MODELS+=("$1")
                shift
            done
            ;;
        --sweep-dir)
            SWEEP_DIR="$2"
            shift 2
            ;;
        --occ-rate)
            OCC_RATE="$2"
            shift 2
            ;;
        --train-fraction)
            SWEEP_TRAIN_FRACTION="$2"
            shift 2
            ;;
        --epochs)
            SWEEP_EPOCHS="$2"
            shift 2
            ;;
        --data-dir)
            DATA_DIR="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1"
            echo "Usage: $0 [--plot-only] [--models M1 M2 ...] [--sweep-dir DIR]"
            echo "          [--occ-rate R] [--train-fraction F] [--epochs N] [--data-dir DIR]"
            exit 1
            ;;
    esac
done

# Use user-specified models if provided, otherwise default
if [[ ${#USER_MODELS[@]} -gt 0 ]]; then
    SWEEP_MODELS=("${USER_MODELS[@]}")
fi

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

export KERAS_BACKEND=tensorflow

# Use SLURM cpu count if available, otherwise detect
if [[ -n "${SLURM_CPUS_PER_TASK:-}" ]]; then
    export SLURM_CPUS_PER_TASK
    echo "Using $SLURM_CPUS_PER_TASK CPUs (from SLURM)"
else
    NCPU=$(python3 -c "import os; print(os.cpu_count())")
    export SLURM_CPUS_PER_TASK=$NCPU
    echo "Using $NCPU CPUs (detected)"
fi

# ---------------------------------------------------------------------------
# Step 1: Sweep
# ---------------------------------------------------------------------------

if [[ "$PLOT_ONLY" == false ]]; then
    echo ""
    echo "============================================================"
    echo " N_stars sweep"
    echo "   models:         ${SWEEP_MODELS[*]}"
    echo "   n_stars:        ${N_STARS_LIST[*]}"
    echo "   occ_rate:       $OCC_RATE"
    echo "   train_fraction: $SWEEP_TRAIN_FRACTION"
    echo "   epochs:         $SWEEP_EPOCHS"
    echo "   output:         $SWEEP_DIR"
    echo "============================================================"

    SWEEP_ARGS=(
        "$STELLAR" "$COMP" "$SWEEP_DIR"
        --occ_rate "$OCC_RATE"
        --n_stars "${N_STARS_LIST[@]}"
        --models "${SWEEP_MODELS[@]}"
        --train_fraction "$SWEEP_TRAIN_FRACTION"
        --epochs "$SWEEP_EPOCHS"
        --n_test "$N_TEST"
        --n_post "$N_POST"
    )
    if [[ -n "$DATA_DIR" ]]; then
        SWEEP_ARGS+=(--data_dir "$DATA_DIR")
    fi

    python train_nstars_sweep.py "${SWEEP_ARGS[@]}"
fi

# ---------------------------------------------------------------------------
# Step 2: Plot
# ---------------------------------------------------------------------------

echo ""
echo "============================================================"
echo " Plotting sweep results"
echo "============================================================"

python plot_nstars_sweep.py "$SWEEP_DIR"

echo ""
echo "============================================================"
echo " Sweep complete. Review plots in $SWEEP_DIR/"
echo "============================================================"
