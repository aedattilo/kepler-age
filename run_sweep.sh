#!/usr/bin/env bash
# run_sweep.sh — Train models + N_stars evaluation sweep + plotting.
#
# Train-once, evaluate-many: trains one model per model variant with variable
# n_stars and occ_rate free, then evaluates recovery at each fixed n_stars.
#
# USAGE:
#   ./run_sweep.sh                          # Run full sweep then plot
#   ./run_sweep.sh --models 4param 5param   # Run subset of models
#   ./run_sweep.sh --plot-only              # Just re-plot existing results

set -euo pipefail

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

STELLAR=stellarCatalogs/dr25-berger-lu-bouma-merged.csv
COMP=completeness/out20260429_merged_25x25_stack.fits.gz

SWEEP_DIR=sweeps/nstars_sweep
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
            echo "          [--train-fraction F] [--epochs N] [--data-dir DIR]"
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
# Step 1: Train each model
# ---------------------------------------------------------------------------

if [[ "$PLOT_ONLY" == false ]]; then
    echo ""
    echo "============================================================"
    echo " N_stars sweep (train-once, evaluate-many)"
    echo "   models:         ${SWEEP_MODELS[*]}"
    echo "   n_stars:        ${N_STARS_LIST[*]}"
    echo "   train_fraction: $SWEEP_TRAIN_FRACTION"
    echo "   epochs:         $SWEEP_EPOCHS"
    echo "   output:         $SWEEP_DIR"
    echo "============================================================"

    for MODEL in "${SWEEP_MODELS[@]}"; do
        MODEL_DIR="$SWEEP_DIR/$MODEL"

        # Skip if model already trained
        if [[ -f "$MODEL_DIR/model.keras" ]]; then
            echo "[SKIP] $MODEL — already trained"
        else
            echo ""
            echo "--- Training $MODEL ---"
            TRAIN_ARGS=(
                "$STELLAR" "$COMP" "$MODEL" "$MODEL_DIR"
                --train_fraction "$SWEEP_TRAIN_FRACTION"
                --epochs "$SWEEP_EPOCHS"
            )
            if [[ -n "$DATA_DIR" ]]; then
                TRAIN_ARGS+=(--data_dir "$DATA_DIR")
            fi
            python train.py "${TRAIN_ARGS[@]}"
        fi

        # Evaluate at each n_stars
        echo ""
        echo "--- Evaluating $MODEL ---"
        python eval_nstars.py \
            "$STELLAR" "$COMP" "$MODEL_DIR" "$SWEEP_DIR" \
            --n_stars "${N_STARS_LIST[@]}" \
            --n_test "$N_TEST" \
            --n_post "$N_POST"
    done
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
