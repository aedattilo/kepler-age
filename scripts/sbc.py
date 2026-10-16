"""
Simulation-Based Calibration (SBC) for exoplanet occurrence rate models.

Works with any model variant (gap, sandbox, main) by reading config.json
from the run directory.  No hardcoded parameters or priors.

Diagnostics produced:
  recovery.png           True vs inferred scatter (BayesFlow built-in)
  sbc_ranks.png          Rank histograms (should be flat)
  sbc_ecdf.png           Empirical CDF of ranks (should follow diagonal)
  sbc_coverage.png       Coverage probability vs credible level
  sbc_coverage_vs_npl.png  Coverage binned by detected planet count
  sbc_results.npz        Raw posteriors, true params, ranks, n_planets

Usage:
    python sbc.py <comp_fname> <run_dir>
        [--n_sbc 500]
        [--n_posterior 1000]
        [--seed 42]

Example:
    python sbc.py ../../completeness/comp/FGK_stack.fits.gz \\
                  runs/out0404-sobol_main_16_64_300
"""

import argparse
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

if "KERAS_BACKEND" not in os.environ:
    os.environ["KERAS_BACKEND"] = "tensorflow"

num_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
for _var in [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "TF_NUM_INTRAOP_THREADS",
]:
    os.environ[_var] = str(num_cpus)
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf  # noqa: E402
import bayesflow as bf  # noqa: E402
from astropy.io import fits  # noqa: E402

from sbiocc.summary_network import SummaryEncoderDense, SummaryEncoderGap  # noqa: E402
from sbiocc.exoplanet_simulator import ExoplanetSimulator  # noqa: E402

_PAL = ["#3FB8AF", "#7FC7AF", "#DAD8A7", "#FF9E9D", "#FF3D7F"]

_PARAM_DISPLAY = {
    "w0": r"$w_0$",
    "mu_se": r"$\mu_\mathrm{SE}$",
    "mu_sn": r"$\mu_\mathrm{SN}$",
    "sigma_se": r"$\sigma_\mathrm{SE}$",
    "sigma_sn": r"$\sigma_\mathrm{SN}$",
    "occ_rate": r"$\eta$",
}


# ---------------------------------------------------------------------------
# Model loading (same pattern as power_analysis.py / infer.py)
# ---------------------------------------------------------------------------


def load_model_and_sim(run_dir, completeness, c_pers, c_radii):
    """Load config.json, build simulator + workflow, load weights."""
    config_path = os.path.join(run_dir, "config.json")
    if not os.path.exists(config_path):
        sys.exit(f"config.json not found in {run_dir}")
    with open(config_path) as f:
        cfg = json.load(f)

    fixed_params = cfg["fixed_params"]
    cf_depth = cfg["cf_depth"]
    o_dim = cfg["output_dim"]
    summary_cls = cfg["summary_cls"]
    prior_lower = np.array(cfg["prior_lower"])
    prior_upper = np.array(cfg["prior_upper"])
    rp_bin_edges = np.array(cfg["rp_bin_edges"])
    theta_labels = cfg["theta_labels"]
    n_params = len(prior_lower)
    n_stars_total = completeness.shape[0]
    n_stars_min = cfg.get("n_stars_min", 1000)
    planet_shape = len(rp_bin_edges) - 1

    sim = ExoplanetSimulator(
        n_stars_total,
        completeness,
        c_radii,
        c_pers,
        rp_bin_edges,
        **fixed_params,
    )

    summary_kwargs = dict(
        planet_rad_bins=rp_bin_edges,
        comp_rad_bins=c_radii,
        planet_shape=planet_shape,
        comp_shape=(len(c_pers), len(c_radii)),
        output_dim=o_dim,
    )
    summary_net = (
        SummaryEncoderGap(**summary_kwargs)
        if summary_cls == "gap"
        else SummaryEncoderDense(**summary_kwargs)
    )

    adapter = (
        bf.adapters.Adapter()
        .convert_dtype(from_dtype="float64", to_dtype="float32")
        .concatenate(
            ["x_planets", "x_comp", "x_comp_std", "n_stars", "n_planets"],
            into="summary_variables",
        )
        .rename("theta", "inference_variables")
    )

    def _prior():
        return dict(theta=np.random.uniform(prior_lower, prior_upper))

    def _meta():
        log_n = np.random.uniform(np.log(n_stars_min), np.log(n_stars_total))
        n_stars = min(int(np.exp(log_n)), n_stars_total)
        c = np.zeros(n_stars_total, dtype=bool)
        c[np.random.choice(n_stars_total, n_stars, replace=False)] = True
        return dict(context=np.packbits(c))

    def _likelihood(theta, context):
        h, ac, sc, ns = sim(theta, context.flatten())
        return dict(
            x_planets=h.flatten(),
            x_comp=ac.flatten(),
            x_comp_std=sc.flatten(),
            n_stars=ns,
            n_planets=int(h.sum()),
        )

    simulator = bf.make_simulator([_prior, _meta, _likelihood])

    workflow = bf.BasicWorkflow(
        simulator=simulator,
        adapter=adapter,
        inference_network=bf.networks.CouplingFlow(depth=cf_depth, transform="affine"),
        summary_network=summary_net,
        standardize="inference_variables",
    )

    # Build and load weights
    model_path = os.path.join(run_dir, "model.keras")
    if not os.path.exists(model_path):
        sys.exit(f"model.keras not found in {run_dir}")

    avg_c = completeness.mean(axis=0)
    std_c = completeness.std(axis=0)
    dummy = {
        "theta": np.zeros((1, n_params), dtype=np.float64),
        "context": np.packbits(np.zeros(n_stars_total, dtype=bool))[np.newaxis],
        "x_planets": np.zeros((1, planet_shape), dtype=np.float64),
        "x_comp": avg_c.flatten()[np.newaxis].astype(np.float64),
        "x_comp_std": std_c.flatten()[np.newaxis].astype(np.float64),
        "n_stars": np.array([[1.0]]),
        "n_planets": np.array([[0.0]]),
    }
    adapted = workflow.approximator.adapter(dummy, strict=True)
    workflow.approximator.build(
        {k: tf.TensorShape(v.shape) for k, v in adapted.items()}
    )
    workflow.approximator.load_weights(model_path)
    print(f"Loaded weights from {model_path}")

    return (
        workflow,
        simulator,
        sim,
        cfg,
        prior_lower,
        prior_upper,
        theta_labels,
        rp_bin_edges,
    )


# ---------------------------------------------------------------------------
# SBC core
# ---------------------------------------------------------------------------


def run_sbc(workflow, simulator, n_sbc, n_posterior, n_params, seed=42):
    """Run SBC: draw from prior+simulator, collect ranks and posteriors.

    Returns
    -------
    all_true : (n_sbc, n_params)
    all_post : (n_sbc, n_posterior, n_params)
    ranks : (n_sbc, n_params)
    n_planets : (n_sbc,)
    n_stars : (n_sbc,)
    """
    np.random.seed(seed)
    all_true = np.empty((n_sbc, n_params))
    all_post = np.empty((n_sbc, n_posterior, n_params))
    ranks = np.empty((n_sbc, n_params))
    n_planets = np.empty(n_sbc)
    n_stars = np.empty(n_sbc)

    for i in range(n_sbc):
        if i % 50 == 0:
            print(f"  {i}/{n_sbc}", flush=True)

        sim_data = simulator.sample(1)
        theta_true = sim_data["theta"][0]
        all_true[i] = theta_true
        n_planets[i] = float(sim_data["x_planets"][0].sum())
        n_stars[i] = float(np.squeeze(sim_data["n_stars"][0]))

        result = workflow.sample(conditions=sim_data, num_samples=n_posterior)
        posterior = np.array(result["theta"]).reshape(n_posterior, n_params)
        all_post[i] = posterior

        ranks[i] = np.sum(posterior < theta_true[np.newaxis, :], axis=0)

    return all_true, all_post, ranks, n_planets, n_stars


# ---------------------------------------------------------------------------
# Coverage computation
# ---------------------------------------------------------------------------


def compute_coverage(all_true, all_post, levels=None):
    """Compute empirical coverage at each credible level.

    Parameters
    ----------
    all_true : (n_sbc, n_params)
    all_post : (n_sbc, n_posterior, n_params)
    levels : array-like of nominal coverage levels (default: 0.05 to 0.99)

    Returns
    -------
    levels : (n_levels,)
    coverage : (n_levels, n_params) — fraction of SBC sims where truth
               falls inside the nominal credible interval.
    """
    if levels is None:
        levels = np.arange(0.05, 1.0, 0.05)
    levels = np.asarray(levels)
    n_sbc, n_params = all_true.shape
    coverage = np.empty((len(levels), n_params))

    for j in range(n_params):
        for k, level in enumerate(levels):
            alpha = (1 - level) / 2.0
            lo = np.percentile(all_post[:, :, j], 100 * alpha, axis=1)
            hi = np.percentile(all_post[:, :, j], 100 * (1 - alpha), axis=1)
            inside = (all_true[:, j] >= lo) & (all_true[:, j] <= hi)
            coverage[k, j] = inside.mean()

    return levels, coverage


def compute_coverage_vs_nplanets(all_true, all_post, n_planets, n_bins=5, nominal=0.9):
    """Coverage at a fixed nominal level, binned by n_planets.

    Returns
    -------
    bin_centers : (n_bins,)
    bin_coverage : (n_bins, n_params)
    bin_counts : (n_bins,)
    """
    n_sbc, n_params = all_true.shape
    # Create bins with roughly equal counts
    percentiles = np.linspace(0, 100, n_bins + 1)
    bin_edges = np.percentile(n_planets, percentiles)
    bin_edges[-1] += 1  # include the maximum

    bin_centers = np.empty(n_bins)
    bin_coverage = np.empty((n_bins, n_params))
    bin_counts = np.empty(n_bins, dtype=int)

    alpha = (1 - nominal) / 2.0
    for b in range(n_bins):
        mask = (n_planets >= bin_edges[b]) & (n_planets < bin_edges[b + 1])
        bin_counts[b] = mask.sum()
        if bin_counts[b] == 0:
            bin_centers[b] = (bin_edges[b] + bin_edges[b + 1]) / 2
            bin_coverage[b] = np.nan
            continue
        bin_centers[b] = np.median(n_planets[mask])
        for j in range(n_params):
            lo = np.percentile(all_post[mask, :, j], 100 * alpha, axis=1)
            hi = np.percentile(all_post[mask, :, j], 100 * (1 - alpha), axis=1)
            inside = (all_true[mask, j] >= lo) & (all_true[mask, j] <= hi)
            bin_coverage[b, j] = inside.mean()

    return bin_centers, bin_coverage, bin_counts


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def make_plots(
    run_dir, all_true, all_post, ranks, n_planets, n_stars, theta_labels, n_posterior
):
    style_path = os.path.join(os.path.dirname(__file__), "aas.mplstyle")
    if os.path.exists(style_path):
        plt.style.use(style_path)

    n_params = len(theta_labels)
    labels = [_PARAM_DISPLAY.get(lb, lb) for lb in theta_labels]

    # ── BayesFlow recovery plot ──────────────────────────────────────────
    # Repackage into the dict format BayesFlow expects
    estimates = {"theta": all_post}
    targets = {"theta": all_true}
    try:
        fig = bf.diagnostics.recovery(
            estimates=estimates, targets=targets, variable_names=labels
        )
        p = os.path.join(run_dir, "recovery.png")
        fig.savefig(p, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {p}")
    except Exception as e:
        print(f"bf.diagnostics.recovery failed: {e}")

    # ── BayesFlow rank histogram ─────────────────────────────────────────
    try:
        fig = bf.diagnostics.calibration_histogram(
            estimates=estimates, targets=targets, variable_names=labels
        )
        p = os.path.join(run_dir, "sbc_ranks.png")
        fig.savefig(p, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {p}")
    except Exception as e:
        print(f"bf.diagnostics.calibration_histogram failed: {e}")

    # ── BayesFlow ECDF ───────────────────────────────────────────────────
    try:
        fig = bf.diagnostics.calibration_ecdf(
            estimates=estimates, targets=targets, variable_names=labels
        )
        p = os.path.join(run_dir, "sbc_ecdf.png")
        fig.savefig(p, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {p}")
    except Exception as e:
        print(f"bf.diagnostics.calibration_ecdf failed: {e}")

    # ── Coverage plot ────────────────────────────────────────────────────
    levels, coverage = compute_coverage(all_true, all_post)
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Ideal")
    for j in range(n_params):
        ax.plot(
            levels,
            coverage[:, j],
            "-o",
            markersize=3,
            color=_PAL[j % len(_PAL)],
            label=labels[j],
        )
    ax.set_xlabel("Nominal credible level")
    ax.set_ylabel("Empirical coverage")
    ax.set_title("SBC coverage calibration")
    ax.legend(frameon=False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    p = os.path.join(run_dir, "sbc_coverage.png")
    fig.savefig(p)
    plt.close(fig)
    print(f"Saved {p}")

    # Print coverage table
    print("\n── Coverage table ──────────────────────────────────")
    header = f"{'Level':>8s}"
    for lb in labels:
        header += f"  {lb:>12s}"
    print(header)
    for nom in [0.50, 0.68, 0.90, 0.95]:
        idx = np.argmin(np.abs(levels - nom))
        row = f"{levels[idx]:>8.2f}"
        for j in range(n_params):
            row += f"  {coverage[idx, j]:>12.3f}"
        print(row)
    print("────────────────────────────────────────────────────\n")

    # ── Coverage vs n_planets ────────────────────────────────────────────
    bin_centers, bin_cov, bin_counts = compute_coverage_vs_nplanets(
        all_true, all_post, n_planets, n_bins=5, nominal=0.90
    )
    fig, ax = plt.subplots()
    ax.axhline(0.90, color="k", ls="--", lw=0.8, label="Nominal 90%")
    for j in range(n_params):
        ax.plot(
            bin_centers,
            bin_cov[:, j],
            "-o",
            markersize=4,
            color=_PAL[j % len(_PAL)],
            label=labels[j],
        )
    # Annotate bin counts
    for b, (xc, cnt) in enumerate(zip(bin_centers, bin_counts)):
        ax.annotate(
            f"n={cnt}",
            (xc, 0.02),
            fontsize=7,
            ha="center",
            color="gray",
        )
    ax.set_xlabel("Detected planets (per SBC sim)")
    ax.set_ylabel("Empirical 90% coverage")
    ax.set_title("Coverage vs planet count")
    ax.legend(frameon=False)
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    p = os.path.join(run_dir, "sbc_coverage_vs_npl.png")
    fig.savefig(p)
    plt.close(fig)
    print(f"Saved {p}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Simulation-Based Calibration for any model variant.\n"
            "Reads config.json from run_dir to determine model architecture,\n"
            "priors, and fixed parameters automatically."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("comp_fname", help="Completeness FITS cube.")
    parser.add_argument(
        "run_dir",
        help="Trained model directory (contains model.keras, config.json).",
    )
    parser.add_argument(
        "--n_sbc",
        type=int,
        default=500,
        help="Number of SBC simulations (default: 500).",
    )
    parser.add_argument(
        "--n_posterior",
        type=int,
        default=1000,
        help="Posterior draws per SBC simulation (default: 1000).",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Load completeness
    # ------------------------------------------------------------------
    with fits.open(args.comp_fname) as hdul:
        completeness = np.transpose(hdul[0].data, axes=(0, 2, 1))
        hdr = hdul[0].header
        c_pers = np.geomspace(hdr["MINPER"], hdr["MAXPER"], hdr["NPER"])
        c_radii = np.geomspace(hdr["MINRP"], hdr["MAXRP"], hdr["NRP"])
    completeness[completeness < 1e-6] = 1e-6

    # ------------------------------------------------------------------
    # Load model
    # ------------------------------------------------------------------
    (
        workflow,
        simulator,
        sim,
        cfg,
        prior_lower,
        prior_upper,
        theta_labels,
        rp_bin_edges,
    ) = load_model_and_sim(args.run_dir, completeness, c_pers, c_radii)

    n_params = len(prior_lower)
    model_name = cfg.get("model_name", "unknown")
    print(f"\nModel:      {model_name}")
    print(f"Parameters: {theta_labels}")
    print(f"n_params:   {n_params}")
    print(f"n_sbc:      {args.n_sbc}")
    print(f"n_posterior: {args.n_posterior}\n")

    # ------------------------------------------------------------------
    # Run SBC
    # ------------------------------------------------------------------
    print("Running SBC...", flush=True)
    all_true, all_post, ranks, n_planets, n_stars = run_sbc(
        workflow,
        simulator,
        args.n_sbc,
        args.n_posterior,
        n_params,
        seed=args.seed,
    )
    print("SBC complete.\n", flush=True)

    # ------------------------------------------------------------------
    # Save raw results
    # ------------------------------------------------------------------
    npz_path = os.path.join(args.run_dir, "sbc_results.npz")
    np.savez(
        npz_path,
        all_true=all_true,
        all_post=all_post,
        ranks=ranks,
        n_planets=n_planets,
        n_stars=n_stars,
        theta_labels=np.array(theta_labels),
        n_posterior=args.n_posterior,
    )
    print(f"Saved {npz_path}")

    # ------------------------------------------------------------------
    # Plots and diagnostics
    # ------------------------------------------------------------------
    make_plots(
        args.run_dir,
        all_true,
        all_post,
        ranks,
        n_planets,
        n_stars,
        theta_labels,
        args.n_posterior,
    )
    print("\nDone.")


if __name__ == "__main__":
    main()
