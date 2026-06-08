"""
Compare MCMC and SBI/NPE inference on real data for the 2param and 3param models.

Runs MCMC via mcmc_occ.py, runs SBI via infer.py, then produces:
  - Comparison corner plots (density-normalized, color-coded)
  - Timing comparison
  - Parameter summary table

Usage
-----
    python compare_mcmc_sbi.py

Outputs are saved to runs/mcmc_2param_v4/ and runs/mcmc_3param_v4/.
"""

import os
import subprocess
import sys
import time

import corner
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

STELLAR_FNAME = "stellarCatalogs/dr25-berger-lu-bouma-merged.csv"
COMP_FNAME = "completeness/out20260429_merged_25x25_stack.fits.gz"
PLANET_FNAME = "koiCatalogs/dr25_FGK_PCs_B20_all.csv"

MODELS = ["2param", "3param"]
MCMC_OUTDIRS = {
    "2param": "runs/mcmc_2param_v4",
    "3param": "runs/mcmc_3param_v4",
}
SBI_OUTDIRS = {
    "2param": "runs/infer_2param",
    "3param": "runs/infer_3param",
}
SBI_MODEL_DIRS = {
    "2param": "runs/production/2param",
    "3param": "runs/production/3param",
}

MCMC_KWARGS = "--n_walkers 32 --n_steps 5000 --burn 1000"
SBI_N_POST = 5000


# ---------------------------------------------------------------------------
# Step 1: Run MCMC
# ---------------------------------------------------------------------------

def run_mcmc(model_name):
    outdir = MCMC_OUTDIRS[model_name]
    cmd = (
        f"python mcmc_occ.py {STELLAR_FNAME} {COMP_FNAME} {PLANET_FNAME} {model_name} "
        f"{MCMC_KWARGS} --outdir {outdir} "
        f"--star_id_col kepid --planet_star_id_col kepid_x --planet_rad_col koi_prad"
    )
    print(f"\n{'='*60}")
    print(f"Running MCMC for {model_name}...")
    print(f"{'='*60}")
    t0 = time.time()
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    dt = time.time() - t0
    if result.returncode != 0:
        print(f"MCMC {model_name} FAILED:\n{result.stderr}")
        sys.exit(1)
    print(result.stdout)
    print(f"MCMC {model_name} completed in {dt:.1f}s")
    return dt


# ---------------------------------------------------------------------------
# Step 2: Run SBI inference
# ---------------------------------------------------------------------------

def run_sbi(model_name):
    outdir = SBI_OUTDIRS[model_name]
    model_dir = SBI_MODEL_DIRS[model_name]
    env = os.environ.copy()
    env["KERAS_BACKEND"] = "jax"
    cmd = (
        f"python infer.py {STELLAR_FNAME} {COMP_FNAME} {PLANET_FNAME} {model_dir} "
        f"--star_id_col kepid --planet_star_id_col kepid_x --planet_rad_col koi_prad "
        f"--n_post {SBI_N_POST} --n_ppc 0 --out_dir {outdir}"
    )
    print(f"\n{'='*60}")
    print(f"Running SBI inference for {model_name}...")
    print(f"{'='*60}")
    t0 = time.time()
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, env=env)
    dt = time.time() - t0
    # infer.py exits with error due to n_ppc=0 plotting issue, but samples are saved
    if not os.path.exists(os.path.join(outdir, "posterior_samples.npz")):
        print(f"SBI {model_name} FAILED:\n{result.stderr}")
        sys.exit(1)
    # Print just the posterior summary lines
    for line in result.stdout.splitlines():
        if "Posterior" in line or "Parameter" in line or "---" in line or "  " in line[:3]:
            print(line)
    print(f"SBI {model_name} completed in {dt:.1f}s")
    return dt


# ---------------------------------------------------------------------------
# Step 3: Comparison corner plots
# ---------------------------------------------------------------------------

PARAM_LABELS = {
    "2param": [r"$w_0$", r"$\eta$"],
    "3param": [r"$w_0$", r"$\mu_\mathrm{SN}$", r"$\eta$"],
}


def make_comparison_plot(model_name):
    mcmc_data = np.load(os.path.join(MCMC_OUTDIRS[model_name], "mcmc_samples.npz"))
    sbi_data = np.load(os.path.join(SBI_OUTDIRS[model_name], "posterior_samples.npz"))

    mcmc_samples = mcmc_data["samples"]
    sbi_samples = sbi_data["post_samples"]
    labels = PARAM_LABELS[model_name]

    common = dict(
        plot_density=False,
        plot_datapoints=False,
        fill_contours=False,
        levels=(0.68, 0.95),
        show_titles=False,
        hist_kwargs={"density": True},
    )

    fig = corner.corner(
        mcmc_samples, labels=labels, color="C0",
        quantiles=[0.16, 0.5, 0.84], **common
    )
    corner.corner(
        sbi_samples, fig=fig, color="C1",
        hist_kwargs={"density": True, "color": "C1"},
        plot_density=False, plot_datapoints=False,
        fill_contours=False, levels=(0.68, 0.95), show_titles=False,
    )

    handles = [
        Line2D([], [], color="C0", lw=2, label="MCMC"),
        Line2D([], [], color="C1", lw=2, label="SBI/NPE"),
    ]
    fig.legend(handles=handles, loc="upper right", fontsize=14)
    fig.suptitle(f"{model_name}: MCMC vs SBI", y=1.02)

    out_path = os.path.join(MCMC_OUTDIRS[model_name], "comparison_corner.png")
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")

    return mcmc_samples, sbi_samples


# ---------------------------------------------------------------------------
# Step 4: Summary table
# ---------------------------------------------------------------------------

def print_summary(results, timings):
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")

    print(f"\n{'Model':<10} {'Param':<10} {'MCMC':>10} {'SBI':>10} {'Δ':>10}")
    print("-" * 52)
    for model_name in MODELS:
        mcmc_s, sbi_s = results[model_name]
        labels = PARAM_LABELS[model_name]
        for i, label in enumerate(labels):
            m = np.median(mcmc_s[:, i])
            s = np.median(sbi_s[:, i])
            print(f"{model_name:<10} {label:<10} {m:10.4f} {s:10.4f} {s-m:+10.4f}")

    print(f"\nTiming:")
    print(f"  {'Model':<10} {'MCMC (s)':<12} {'SBI (s)':<12} {'Speedup':<10}")
    print(f"  {'-'*44}")
    for model_name in MODELS:
        t_mcmc, t_sbi = timings[model_name]
        print(f"  {model_name:<10} {t_mcmc:<12.1f} {t_sbi:<12.1f} {t_mcmc/t_sbi:<10.1f}x")

    print(f"\n  Note: SBI time includes model loading + JIT compilation.")
    print(f"  Amortized SBI sampling (after warm-up) is ~1s for 128k samples.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    timings = {}
    results = {}

    for model_name in MODELS:
        t_mcmc = run_mcmc(model_name)
        t_sbi = run_sbi(model_name)
        timings[model_name] = (t_mcmc, t_sbi)

    print(f"\n{'='*60}")
    print("Generating comparison plots...")
    print(f"{'='*60}")
    for model_name in MODELS:
        mcmc_s, sbi_s = make_comparison_plot(model_name)
        results[model_name] = (mcmc_s, sbi_s)

    print_summary(results, timings)
