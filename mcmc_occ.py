"""
MCMC occurrence rate inference for comparison with the SBI/NPE results.

Computes an explicit Poisson likelihood over the observed planet radius
histogram, then samples the posterior with emcee.  The forward model
matches ExoplanetSimulator: two-component lognormal radius distribution,
Howard+2012 period distribution, per-star detection completeness.

Usage
-----
    python mcmc_occ.py <stellar_fname> <comp_fname> <planet_fname> <model_name>
        [--n_walkers 32] [--n_steps 5000] [--burn 1000]
        [--outdir mcmc_out] [--seed 42]

    # Compare to an existing SBI run:
    python mcmc_occ.py <stellar_fname> <comp_fname> <planet_fname> <model_name>
        --sbi_run_dir runs/production_6param/

Outputs
-------
    <outdir>/mcmc_samples.npz   — posterior samples (n_samples, n_params)
    <outdir>/mcmc_corner.png    — corner plot
    <outdir>/mcmc_traces.png    — walker traces
    <outdir>/comparison_corner.png  — MCMC vs SBI (if --sbi_run_dir given)
"""

import argparse
import json
import os

import corner
import emcee
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erf

from model_configs import MODELS, PRIOR_BOUNDS, DEFAULTS, _PARAM_ORDER

# Re-use the completeness/stellar catalog loaders from occ_model
import occ_model as om


# ---------------------------------------------------------------------------
# Analytic forward model
# ---------------------------------------------------------------------------

# Period grid for numerical integration (matches simulator's geomspace)
_PER_GRID = np.geomspace(1.0, 500.0, 500)


def _lognormal_cdf_bins(bin_edges, mu, sigma):
    """
    CDF of the lognormal radius distribution evaluated at bin edges.

    The parameterisation matches ExoplanetSimulator: log10(R) is Gaussian
    with loc = log10(mu), scale = sqrt(log(1 + (sigma/mu)^2)) / log(10).

    Returns the probability in each bin (len = len(bin_edges) - 1).
    """
    loc = np.log10(mu)
    scale = np.sqrt(np.log(1 + (sigma / mu) ** 2)) / np.log(10)
    # CDF of log10(R) ~ Normal(loc, scale)  at log10(bin_edges)
    z = (np.log10(bin_edges) - loc) / (scale * np.sqrt(2))
    cdf = 0.5 * (1 + erf(z))
    return np.diff(cdf)


def _period_pdf_unnorm(per, component):
    """
    Unnormalised period PDF from Howard+2012: df/d(logP) = P^beta * (1 - exp(-(P/P0)^gamma)).

    Parameters
    ----------
    per : array
        Period values
    component : str
        'se' or 'sn'
    """
    if component == "se":
        beta, gamma, P0 = 0.26, 2.5, 4.10
    else:
        beta, gamma, P0 = 0.17, 1.94, 11.12
    return per**beta * (1 - np.exp(-((per / P0) ** gamma)))


def _period_cdf_bins(bin_edges, component):
    """
    Probability of a planet's period falling in each bin, by numerically
    integrating the Howard+2012 PDF on a fine grid.

    Parameters
    ----------
    bin_edges : array, shape (n_bins + 1,)
        Period bin edges.
    component : str
        'se' or 'sn'

    Returns
    -------
    array, shape (n_bins,)
        Normalised probability per bin.
    """
    # Fine grid spanning the full range
    fine = _PER_GRID
    pdf = _period_pdf_unnorm(fine, component)
    # Cumulative integral (trapezoidal) in log-space
    logp = np.log(fine)
    cum = np.zeros(len(fine))
    cum[1:] = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * np.diff(logp))
    # Interpolate CDF at bin edges, clipping to grid range
    edges_clipped = np.clip(bin_edges, fine[0], fine[-1])
    cdf_at_edges = np.interp(edges_clipped, fine, cum)
    probs = np.diff(cdf_at_edges)
    total = cdf_at_edges[-1] - cdf_at_edges[0]
    if total > 0:
        probs /= total
    return probs


def _comp_radius_bin_edges(c_radii):
    """
    Construct effective radius bin edges for the completeness grid.

    np.digitize(r, c_radii) with clipping maps radii to len(c_radii) bins.
    The edges are: [0, c_radii[0], c_radii[1], ..., c_radii[-1], inf].
    We use 0.0 and a large value as sentinels.
    """
    return np.concatenate([[0.0], c_radii, [1e4]])


def _comp_period_bin_edges(c_pers):
    """Analogous to _comp_radius_bin_edges for periods."""
    return np.concatenate([[0.0], c_pers, [1e6]])


def precompute_sensitivity(completeness, star_mask):
    """
    Sum completeness over selected stars: C[k, r] = sum_i comp[i, k, r].

    This is the total survey sensitivity in each (period, radius) cell
    and only needs to be computed once per stellar subsample.
    """
    return completeness[star_mask].sum(axis=0).astype(np.float64)


def expected_counts(theta_dict, rp_bin_edges, c_radii, c_pers, C_kr):
    """
    Compute the expected number of detected planets in each output radius
    histogram bin, given population parameters and survey sensitivity.

    Parameters
    ----------
    theta_dict : dict
        Keys: w0, mu_se, mu_sn, sigma_se, sigma_sn, occ_rate
    rp_bin_edges : array
        Output histogram bin edges (e.g. geomspace(1, 4, 16))
    c_radii : array
        Completeness grid radius values (used as digitize edges)
    c_pers : array
        Completeness grid period values
    C_kr : array, shape (n_per, n_rad)
        Precomputed sum of completeness over selected stars

    Returns
    -------
    lambda_j : array, shape (n_output_bins,)
        Expected detected count per output radius bin
    """
    w0 = theta_dict["w0"]
    mu_se = theta_dict["mu_se"]
    mu_sn = theta_dict["mu_sn"]
    sigma_se = theta_dict["sigma_se"]
    sigma_sn = theta_dict["sigma_sn"]
    occ_rate = theta_dict["occ_rate"]

    n_per, n_rad = C_kr.shape

    # --- Radius probabilities on the completeness grid ---
    comp_r_edges = _comp_radius_bin_edges(c_radii)
    f_se_r = _lognormal_cdf_bins(comp_r_edges, mu_se, sigma_se)
    f_sn_r = _lognormal_cdf_bins(comp_r_edges, mu_sn, sigma_sn)

    # --- Period probabilities on the completeness grid ---
    comp_p_edges = _comp_period_bin_edges(c_pers)
    g_se_k = _period_cdf_bins(comp_p_edges, "se")
    g_sn_k = _period_cdf_bins(comp_p_edges, "sn")

    # --- Expected detections per completeness cell ---
    # rate[k, r] = occ_rate * C[k,r] * [w0*f_se*g_se + (1-w0)*f_sn*g_sn]
    se_grid = np.outer(g_se_k, f_se_r)  # (n_per, n_rad)
    sn_grid = np.outer(g_sn_k, f_sn_r)
    rate_kr = occ_rate * C_kr * (w0 * se_grid + (1 - w0) * sn_grid)

    # --- Sum over period, then aggregate radius cells into output bins ---
    rate_r = rate_kr.sum(axis=0)  # (n_rad,)

    # Map each completeness radius cell to an output histogram bin.
    # Cell centres (midpoints of the effective edges):
    cell_centres = 0.5 * (comp_r_edges[:-1] + comp_r_edges[1:])
    # Clip the sentinel edges to something sensible for binning
    cell_centres[0] = comp_r_edges[1] * 0.5  # below the grid
    cell_centres[-1] = comp_r_edges[-2] * 1.5  # above the grid

    n_out = len(rp_bin_edges) - 1
    lambda_j = np.zeros(n_out)
    for r_idx in range(n_rad):
        # Which output bin does this completeness cell fall in?
        j = np.searchsorted(rp_bin_edges, cell_centres[r_idx]) - 1
        if 0 <= j < n_out:
            lambda_j[j] += rate_r[r_idx]

    return lambda_j


# ---------------------------------------------------------------------------
# Log-probability functions
# ---------------------------------------------------------------------------


def log_likelihood(lambda_j, observed):
    """Poisson log-likelihood (dropping the constant ln(n!) term)."""
    # Guard against lambda_j <= 0
    lam = np.maximum(lambda_j, 1e-30)
    return np.sum(observed * np.log(lam) - lam)


def log_prior(theta_vec, free_params):
    """Uniform prior on the free parameters."""
    for val, name in zip(theta_vec, free_params):
        lo, hi = PRIOR_BOUNDS[name]
        if val < lo or val > hi:
            return -np.inf
    return 0.0


def make_log_prob(free_params, fixed_params, rp_bin_edges, c_radii, c_pers, C_kr, observed):
    """
    Return a log-probability function for emcee.

    Parameters
    ----------
    free_params : list of str
        Names of the free parameters (in theta ordering)
    fixed_params : dict
        Fixed parameter values (name -> value)
    rp_bin_edges, c_radii, c_pers, C_kr, observed :
        Passed through to expected_counts / log_likelihood
    """

    def log_prob(theta_vec):
        lp = log_prior(theta_vec, free_params)
        if not np.isfinite(lp):
            return -np.inf

        # Build full parameter dict
        theta_dict = dict(fixed_params)
        for name, val in zip(free_params, theta_vec):
            theta_dict[name] = val

        lam = expected_counts(theta_dict, rp_bin_edges, c_radii, c_pers, C_kr)
        ll = log_likelihood(lam, observed)

        if not np.isfinite(ll):
            return -np.inf
        return lp + ll

    return log_prob


# ---------------------------------------------------------------------------
# Observed data: build radius histogram from a planet catalog
# ---------------------------------------------------------------------------


def load_planet_histogram(planet_fname, star_mask, rp_bin_edges, n_stars_total):
    """
    Load planet catalog and build the observed radius histogram for stars
    in star_mask.

    Expects a CSV with columns: kepid (or KIC), koi_prad (planet radius).
    Adjust column names as needed.
    """
    import pandas as pd

    df = pd.read_csv(planet_fname)

    # Try common column name variants
    id_col = None
    for c in ["kepid", "KIC", "kic", "star_id", "kepoi_name"]:
        if c in df.columns:
            id_col = c
            break
    if id_col is None:
        raise ValueError(
            f"Cannot find star ID column in {planet_fname}. "
            f"Available: {list(df.columns)}"
        )

    rad_col = None
    for c in ["koi_prad", "Rp", "rp", "planet_radius", "prad"]:
        if c in df.columns:
            rad_col = c
            break
    if rad_col is None:
        raise ValueError(
            f"Cannot find radius column in {planet_fname}. "
            f"Available: {list(df.columns)}"
        )

    # Filter to stars in the subsample
    # star_mask is a boolean array of length n_stars_total
    # We need to map planet host IDs to indices in the stellar catalog
    # For now, assume the planet catalog has an integer ID that can be
    # checked against the stellar catalog index
    # This is a simplification — in practice you may need a join on KIC ID

    radii = df[rad_col].values
    hist, _ = np.histogram(radii, bins=rp_bin_edges)
    return hist


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_traces(samples, labels, outpath):
    """Plot walker traces for each parameter."""
    n_params = samples.shape[2]
    fig, axes = plt.subplots(n_params, 1, figsize=(10, 2.5 * n_params), sharex=True)
    if n_params == 1:
        axes = [axes]
    for i, ax in enumerate(axes):
        ax.plot(samples[:, :, i], alpha=0.2, color="k", lw=0.5)
        ax.set_ylabel(labels[i])
    axes[-1].set_xlabel("Step")
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def plot_corner(flat_samples, labels, outpath, truths=None):
    """Corner plot of posterior samples."""
    fig = corner.corner(flat_samples, labels=labels, truths=truths, show_titles=True)
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def plot_comparison(mcmc_samples, sbi_samples, labels, outpath):
    """Overlay MCMC and SBI posteriors on the same corner plot."""
    fig = corner.corner(
        mcmc_samples,
        labels=labels,
        color="C0",
        show_titles=False,
        plot_density=False,
        plot_datapoints=False,
        fill_contours=False,
        levels=(0.68, 0.95),
    )
    corner.corner(
        sbi_samples,
        fig=fig,
        color="C1",
        plot_density=False,
        plot_datapoints=False,
        fill_contours=False,
        levels=(0.68, 0.95),
    )
    # Legend
    import matplotlib.lines as mlines

    handles = [
        mlines.Line2D([], [], color="C0", label="MCMC"),
        mlines.Line2D([], [], color="C1", label="SBI/NPE"),
    ]
    fig.legend(handles=handles, loc="upper right", fontsize=14)
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="MCMC occurrence rate inference (comparison with SBI)"
    )
    parser.add_argument("stellar_fname", help="Stellar catalog CSV")
    parser.add_argument("comp_fname", help="Completeness FITS file")
    parser.add_argument("planet_fname", help="Planet catalog CSV")
    parser.add_argument(
        "model_name",
        choices=list(MODELS.keys()),
        help="Model variant (e.g. 4param, 6param)",
    )
    parser.add_argument("--n_walkers", type=int, default=32)
    parser.add_argument("--n_steps", type=int, default=5000)
    parser.add_argument("--burn", type=int, default=1000)
    parser.add_argument("--outdir", default="mcmc_out")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--sbi_run_dir",
        default=None,
        help="Path to an SBI run directory for comparison plots",
    )
    parser.add_argument(
        "--n_stars",
        type=int,
        default=None,
        help="Number of stars to use (random subsample). Default: all.",
    )
    args = parser.parse_args()

    np.random.seed(args.seed)

    # ── Load data ──────────────────────────────────────────────────────
    cfg = MODELS[args.model_name]
    rp_bin_edges = cfg["rp_bin_edges"]
    free_params = cfg["theta_labels"]
    n_params = len(free_params)

    # Fixed parameter values (for parameters not being inferred)
    fixed = {}
    for p in _PARAM_ORDER:
        if p not in free_params:
            fixed[p] = DEFAULTS[p]

    print(f"Model:        {args.model_name}")
    print(f"Free params:  {free_params}")
    print(f"Fixed params: {fixed}")

    n_stars_total = om.load_stars(args.stellar_fname)
    completeness, c_pers, c_radii = om.load_completeness(args.comp_fname)

    # Star selection
    if args.n_stars is not None and args.n_stars < n_stars_total:
        star_mask = np.zeros(n_stars_total, dtype=bool)
        idx = np.random.choice(n_stars_total, args.n_stars, replace=False)
        star_mask[idx] = True
    else:
        star_mask = np.ones(n_stars_total, dtype=bool)
    n_stars_used = int(star_mask.sum())
    print(f"Stars:        {n_stars_used}")

    # Precompute survey sensitivity
    C_kr = precompute_sensitivity(completeness, star_mask)
    print(f"Completeness grid: {C_kr.shape} (period x radius)")

    # Observed planet histogram
    observed = load_planet_histogram(
        args.planet_fname, star_mask, rp_bin_edges, n_stars_total
    )
    print(f"Observed histogram: {observed}  (total={observed.sum()} planets)")

    # ── Build log-probability ──────────────────────────────────────────
    log_prob_fn = make_log_prob(
        free_params, fixed, rp_bin_edges, c_radii, c_pers, C_kr, observed
    )

    # ── Initialise walkers ─────────────────────────────────────────────
    # Start near the centre of the prior
    p0 = np.empty((args.n_walkers, n_params))
    for i, name in enumerate(free_params):
        lo, hi = PRIOR_BOUNDS[name]
        mid = 0.5 * (lo + hi)
        spread = 0.05 * (hi - lo)
        p0[:, i] = mid + spread * np.random.randn(args.n_walkers)

    # ── Run MCMC ───────────────────────────────────────────────────────
    print(f"\nRunning emcee: {args.n_walkers} walkers, {args.n_steps} steps...")
    sampler = emcee.EnsembleSampler(args.n_walkers, n_params, log_prob_fn)
    sampler.run_mcmc(p0, args.n_steps, progress=True)

    # ── Extract samples ────────────────────────────────────────────────
    chain = sampler.get_chain()  # (n_steps, n_walkers, n_params)
    flat = sampler.get_chain(discard=args.burn, flat=True)
    print(f"Posterior samples after burn-in: {flat.shape[0]}")

    # Acceptance fraction
    af = sampler.acceptance_fraction
    print(f"Acceptance fraction: {af.mean():.3f} (range {af.min():.3f}–{af.max():.3f})")

    # Summary statistics
    from model_configs import PARAM_DISPLAY

    labels = [PARAM_DISPLAY.get(p, p) for p in free_params]
    print("\nPosterior summary:")
    for i, name in enumerate(free_params):
        q16, q50, q84 = np.percentile(flat[:, i], [16, 50, 84])
        print(f"  {labels[i]:>20s}: {q50:.4f}  (+{q84-q50:.4f} / -{q50-q16:.4f})")

    # ── Save and plot ──────────────────────────────────────────────────
    os.makedirs(args.outdir, exist_ok=True)

    np.savez(
        os.path.join(args.outdir, "mcmc_samples.npz"),
        samples=flat,
        free_params=free_params,
        labels=labels,
        observed=observed,
        rp_bin_edges=rp_bin_edges,
    )

    plot_traces(chain, labels, os.path.join(args.outdir, "mcmc_traces.png"))
    plot_corner(flat, labels, os.path.join(args.outdir, "mcmc_corner.png"))
    print(f"Saved to {args.outdir}/")

    # ── Optional SBI comparison ────────────────────────────────────────
    if args.sbi_run_dir is not None:
        print(f"\nLoading SBI results from {args.sbi_run_dir}...")
        # Look for recovery_data.npz or infer output
        sbi_npz = os.path.join(args.sbi_run_dir, "recovery_data.npz")
        if os.path.exists(sbi_npz):
            sbi_data = np.load(sbi_npz)
            # Use all posterior samples from all test cases
            sbi_post = sbi_data["post_samples"]  # (n_test, n_post, n_params)
            # Pool all samples for a marginal comparison
            sbi_flat = sbi_post.reshape(-1, n_params)
            plot_comparison(
                flat,
                sbi_flat,
                labels,
                os.path.join(args.outdir, "comparison_corner.png"),
            )
            print(f"Comparison plot saved to {args.outdir}/comparison_corner.png")
        else:
            print(f"No recovery_data.npz found in {args.sbi_run_dir}, skipping comparison.")
