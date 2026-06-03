#!/usr/bin/env bash
# run_pipeline.sh — End-to-end pipeline for exoplanet occurrence rate inference.
#
# USAGE:
#   ./run_pipeline.sh [--step <N>]
#
# Run all steps sequentially.  Use --step N to start from step N (e.g.,
# to resume after the sweep review, run:  ./run_pipeline.sh --step 3).
#
# The ONLY required manual action: after Step 1 (sweep), review the plots
# in $SWEEP_DIR and edit the PROD_MODEL variable below before re-running.
#
# Old/young splits are NOT pre-defined as catalog files.  mc_age_cut.py
# (Step 6) derives them from AGE_COL and AGE_CUT in the master catalog,
# using per-star age posteriors from AGE_POSTERIOR_DIR when available.

set -euo pipefail

# ---------------------------------------------------------------------------
# Configuration — edit these paths and settings before running
# ---------------------------------------------------------------------------

STELLAR=stellarCatalogs/dr25-berger-lu-bouma-merged.csv
COMP=completeness/out20260429_merged_25x25_stack.fits.gz
PLANETS=koiCatalogs/dr25-merged-PCs.csv

# Age column names in the stellar catalog (used for nominal split)
AGE_COL=Age
AGE_ERR_UP=E_Age
AGE_ERR_LO=e_Age
STAR_ID_COL=kepid
PLANET_STAR_ID_COL=kepid
PLANET_RAD_COL=corrected_prad
AGE_CUT=1.0          # Gyr boundary between old and young

# Directory of per-star age posterior .npz files ({star_id}_posteriors.npz).
# Set to "" to fall back to asymmetric Gaussian from AGE_ERR_UP / AGE_ERR_LO.
AGE_POSTERIOR_DIR=""

# Sweep settings
SWEEP_DIR=sweeps/nstars_sweep
OCC_RATE=1.8
N_STARS_LIST="500 1000 2000 5000 10000 20000 50000 90000"
SWEEP_MODELS="2param 3param 4param 5param 6param"
SWEEP_TRAIN_FRACTION=0.50   # fraction of each model's production n_train
SWEEP_EPOCHS=1000

# ── DECISION POINT ────────────────────────────────────────────────────
# After reviewing sweep plots in $SWEEP_DIR, set this to the maximum
# model complexity supported by the smallest real subsample (Berger young).
# Common choices: 3param, 4param.
PROD_MODEL=5param
# ─────────────────────────────────────────────────────────────────────

PROD_PREFIX=runs/production
PROD_EPOCHS=5000
PROD_BATCH=512

SBC_N=500
N_POST=2000
MC_N=200
POWER_N_TRIALS=50

# Power analysis: set these from Step 4 posterior medians after reviewing
# the full-sample inference output.
POWER_FIX_PARAMS="w0=0.7 mu_sn=2.4 occ_rate=1.5"
POWER_PARAM=mu_sn

# ---------------------------------------------------------------------------
# Step selection
# ---------------------------------------------------------------------------

START_STEP=1
while [[ $# -gt 0 ]]; do
    case $1 in
        --step) START_STEP="$2"; shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

run_step() {
    local step_num=$1
    [[ $step_num -ge $START_STEP ]]
}

# ---------------------------------------------------------------------------
# Step 1: N_stars sweep
# ---------------------------------------------------------------------------
if run_step 1; then
    echo ""
    echo "============================================================"
    echo " STEP 1: N_stars sweep (trains ${SWEEP_MODELS} at each n_stars)"
    echo " To parallelize: open 5 terminals and pass --models 2param,"
    echo " --models 3param, etc. to train_nstars_sweep.py directly."
    echo "============================================================"
    # shellcheck disable=SC2086
    python train_nstars_sweep.py \
        "$STELLAR" "$COMP" "$SWEEP_DIR" \
        --occ_rate "$OCC_RATE" \
        --n_stars $N_STARS_LIST \
        --models $SWEEP_MODELS \
        --train_fraction "$SWEEP_TRAIN_FRACTION" \
        --epochs "$SWEEP_EPOCHS"

    echo ""
    echo "============================================================"
    echo " STEP 1 COMPLETE — review plots in $SWEEP_DIR"
    echo " Then edit PROD_MODEL in this script and re-run:"
    echo "   ./run_pipeline.sh --step 2"
    echo "============================================================"
    exit 0
fi

# ---------------------------------------------------------------------------
# Step 2: Plot sweep results
# ---------------------------------------------------------------------------
if run_step 2; then
    echo ""
    echo "=== STEP 2: Plot sweep ==="
    python plot_nstars_sweep.py "$SWEEP_DIR"
    echo "Review: $SWEEP_DIR/nstars_sweep_width68.png"
fi

# ---------------------------------------------------------------------------
# Step 3: Train production model
# ---------------------------------------------------------------------------
if run_step 3; then
    echo ""
    echo "=== STEP 3: Train production model ($PROD_MODEL) ==="
    python occ_model.py \
        "$STELLAR" "$COMP" \
        "$PROD_PREFIX" "$PROD_MODEL" \
        "$PROD_EPOCHS" "$PROD_BATCH"
fi

# Resolve run directory (occ_model.py appends _<model>_<cf>_<dim>_<epochs>)
PROD_DIR=$(ls -d "${PROD_PREFIX}_${PROD_MODEL}"_* 2>/dev/null | sort | tail -1)
if [[ -z "$PROD_DIR" ]]; then
    echo "ERROR: cannot find production run directory under ${PROD_PREFIX}_${PROD_MODEL}_*"
    exit 1
fi
echo "Production model directory: $PROD_DIR"

# ---------------------------------------------------------------------------
# Step 4: SBC validation
# ---------------------------------------------------------------------------
# if run_step 4; then
#     echo ""
#     echo "=== STEP 4: SBC validation ==="
#     python sbc.py "$COMP" "$PROD_DIR" --n_sbc "$SBC_N"
# fi

# ---------------------------------------------------------------------------
# Step 5: Inference — full FGK sample
# ---------------------------------------------------------------------------
if run_step 5; then
    echo ""
    echo "=== STEP 5: Inference — full FGK sample ==="
    python infer.py \
        "$STELLAR" "$COMP" "$PLANETS" "$PROD_DIR" \
        --star_id_col "$STAR_ID_COL" \
        --planet_star_id_col "$PLANET_STAR_ID_COL" \
        --planet_rad_col "$PLANET_RAD_COL" \
        --n_post "$N_POST" \
        --out_dir "$PROD_DIR/infer_full"
fi

# ---------------------------------------------------------------------------
# Step 6: MC age uncertainty — splits old/young internally from AGE_CUT
# ---------------------------------------------------------------------------
if run_step 6; then
    echo ""
    echo "=== STEP 6: MC age uncertainty (old/young split + age posteriors) ==="

    MC_ARGS=(
        "$STELLAR" "$COMP" "$PLANETS" "$PROD_DIR"
        --age_cut "$AGE_CUT"
        --age_col "$AGE_COL"
        --age_err_upper_col "$AGE_ERR_UP"
        --age_err_lower_col "$AGE_ERR_LO"
        --star_id_col "$STAR_ID_COL"
        --planet_star_id_col "$PLANET_STAR_ID_COL"
        --planet_rad_col "$PLANET_RAD_COL"
        --n_mc "$MC_N"
        --n_post 1000
        --out_dir "$PROD_DIR/mc_age"
    )

    if [[ -n "$AGE_POSTERIOR_DIR" ]]; then
        MC_ARGS+=(--age_posterior_dir "$AGE_POSTERIOR_DIR" --posterior_id_col "$STAR_ID_COL")
    fi

    python mc_age_cut.py "${MC_ARGS[@]}"
fi

# ---------------------------------------------------------------------------
# Step 7: Power analysis
# ---------------------------------------------------------------------------
if run_step 7; then
    echo ""
    echo "=== STEP 7: Power analysis ==="
    # shellcheck disable=SC2086
    python power_analysis.py \
        "$COMP" "$PROD_DIR" \
        --fix_params $POWER_FIX_PARAMS \
        --param_name "$POWER_PARAM" \
        --delta_vals 0.02 0.05 0.1 0.15 0.2 0.3 \
        --n_young_vals 500 1000 2000 5000 10000 \
        --n_trials "$POWER_N_TRIALS" \
        --out_dir "$PROD_DIR/power"
fi

echo ""
echo "=== Pipeline complete ==="
