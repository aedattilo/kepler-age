"""
MCMC occurrence rate inference for comparison with the SBI/NPE results.

Computes an explicit Poisson likelihood over the observed planet radius
histogram, then samples the posterior with emcee.  The forward model
matches ExoplanetSimulator: two-component lognormal radius distribution,
Dattilo+2023 period distribution, per-star detection completeness.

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

from sbiocc.model_configs import MODELS, PRIOR_BOUNDS, DEFAULTS, _PARAM_ORDER

# Re-use the completeness/stellar catalog loaders from occ_model
from sbiocc import occ_model as om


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


def _lognormal_cdf_interval(lo, hi, loc_log10, scale_log10):
    """
    Probability that a lognormal variable falls in [lo, hi].

    Parameters
    ----------
    lo, hi : float
        Interval bounds in linear space (must be > 0).
    loc_log10 : float
        Mean of log10(R).
    scale_log10 : float
        Std of log10(R).

    Returns
    -------
    float : P(lo <= R < hi)
    """
    z_lo = (np.log10(max(lo, 1e-30)) - loc_log10) / (scale_log10 * np.sqrt(2))
    z_hi = (np.log10(hi) - loc_log10) / (scale_log10 * np.sqrt(2)) if np.isfinite(hi) else 1e10
    return 0.5 * (erf(z_hi) - erf(z_lo))


def _period_pdf_unnorm(per, component):
    """
    Unnormalised period PDF from Dattilo+2023: df/d(logP) = P^beta * (1 - exp(-(P/P0)^gamma)).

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
    integrating the Dattilo+2023 PDF on a fine grid.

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


def _comp_bin_edges(centres):
    """
    Construct bin edges from the completeness grid values used by np.digitize.

    np.digitize(x, centres) with np.clip(result, 0, len-1) produces exactly
    len(centres) bins.  We reconstruct edges as geometric midpoints between
    consecutive centres, with sentinels at each end, giving len(centres)+1
    edges and len(centres) bins.
    """
    log_c = np.log(centres)
    mids = np.exp(0.5 * (log_c[:-1] + log_c[1:]))
    lo = centres[0] ** 2 / mids[0] if len(mids) > 0 else centres[0] * 0.5
    hi = centres[-1] ** 2 / mids[-1] if len(mids) > 0 else centres[-1] * 2.0
    return np.concatenate([[lo], mids, [hi]])


def precompute_sensitivity(completeness, star_mask):
    """
    Sum completeness over selected stars: C[k, r] = sum_i comp[i, k, r].

    This is the total survey sensitivity in each (period, radius) cell
    and only needs to be computed once per stellar subsample.
    """
    return completeness[star_mask].sum(axis=0).astype(np.float64)


def precompute_sensitivity_sq(completeness, star_mask):
    """
    Sum of squared completeness: C2[k, r] = sum_i comp[i, k, r]^2.

    Used to compute the detection-weighted average completeness per cell,
    which determines the effective measurement noise level.
    """
    comp = completeness[star_mask].astype(np.float64)
    return (comp ** 2).sum(axis=0)


def expected_counts(theta_dict, rp_bin_edges, c_radii, c_pers, C_kr, C2_kr=None,
                    sigma_min=0.02, sigma_max=0.10):
    """
    Compute the expected number of detected planets in each output radius
    histogram bin, given population parameters and survey sensitivity.

    Integrates the lognormal radius PDF over the completeness grid cells
    (matching the simulator's np.digitize binning), then applies a measurement
    noise scatter matrix to account for radius uncertainty before histogramming.

    Parameters
    ----------
    theta_dict : dict
        Keys: w0, mu_se, mu_sn, sigma_se, sigma_sn, occ_rate
    rp_bin_edges : array
        Output histogram bin edges (e.g. geomspace(1, 4, 16))
    c_radii : array
        Completeness grid values used as digitize edges (matching simulator)
    c_pers : array
        Completeness grid period values
    C_kr : array, shape (n_per, n_rad)
        Precomputed sum of completeness over selected stars
    C2_kr : array, shape (n_per, n_rad), optional
        Precomputed sum of squared completeness. If provided, measurement
        noise is applied using detection-weighted effective noise per cell.
    sigma_min : float
        Minimum fractional radius noise (at high completeness)
    sigma_max : float
        Maximum fractional radius noise (at low completeness)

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
    n_out = len(rp_bin_edges) - 1

    # --- Period probabilities on the completeness grid ---
    # Match the simulator's np.digitize(periods, c_pers) clipped to [0, n_per-1]:
    #   cell 0:        P < c_pers[0]
    #   cell k:        c_pers[k-1] <= P < c_pers[k]
    #   cell n_per-1:  P >= c_pers[n_per-2]
    per_cell_lo = np.concatenate([[1.0], c_pers[:-1]])   # period min is 1.0
    per_cell_hi = np.concatenate([c_pers[:-1], [500.0]]) # period max is 500.0
    per_cell_edges = np.concatenate([[1.0], c_pers[:-1], [500.0]])
    g_se_k = _period_cdf_bins(per_cell_edges, "se")
    g_sn_k = _period_cdf_bins(per_cell_edges, "sn")

    # --- Sensitivity summed over period for each radius cell ---
    S_se_r = g_se_k @ C_kr  # (n_rad,)
    S_sn_r = g_sn_k @ C_kr  # (n_rad,)

    # --- Effective radius edges for each completeness cell ---
    # Match the simulator's np.digitize(radii, c_radii) clipped to [0, n_rad-1].
    cell_lo = np.concatenate([[0.0], c_radii[:-1]])
    cell_hi = np.concatenate([c_radii[:-1], [np.inf]])

    # --- Lognormal parameters (log10 space) ---
    loc_se = np.log10(mu_se)
    scale_se = np.sqrt(np.log(1 + (sigma_se / mu_se) ** 2)) / np.log(10)
    loc_sn = np.log10(mu_sn)
    scale_sn = np.sqrt(np.log(1 + (sigma_sn / mu_sn) ** 2)) / np.log(10)

    # --- Compute detection rate per completeness radius cell ---
    # rate_r[r] = occ_rate * P(R_true in cell r) * S_component_r[r]
    # We need the lognormal probability in each cell for SE and SN components.
    p_se_cells = np.array([
        _lognormal_cdf_interval(cell_lo[r], cell_hi[r], loc_se, scale_se)
        for r in range(n_rad)
    ])
    p_sn_cells = np.array([
        _lognormal_cdf_interval(cell_lo[r], cell_hi[r], loc_sn, scale_sn)
        for r in range(n_rad)
    ])

    # Detection rate per cell (summed over period via S_r)
    det_rate_r = occ_rate * (
        w0 * p_se_cells * S_se_r + (1 - w0) * p_sn_cells * S_sn_r
    )  # (n_rad,)

    if C2_kr is None:
        # No noise model: bin detected planets by true radius directly
        # Assign each cell's rate to the output bins it overlaps
        lambda_j = np.zeros(n_out)
        for r in range(n_rad):
            if det_rate_r[r] == 0:
                continue
            for j in range(n_out):
                lo = max(rp_bin_edges[j], cell_lo[r])
                hi = min(rp_bin_edges[j + 1], cell_hi[r])
                if lo >= hi:
                    continue
                # Fraction of cell r's lognormal mass that overlaps bin j
                p_se_overlap = _lognormal_cdf_interval(lo, hi, loc_se, scale_se)
                p_sn_overlap = _lognormal_cdf_interval(lo, hi, loc_sn, scale_sn)
                lambda_j[j] += occ_rate * (
                    w0 * p_se_overlap * S_se_r[r]
                    + (1 - w0) * p_sn_overlap * S_sn_r[r]
                )
        return lambda_j

    # --- With noise: apply scatter matrix ---
    # Effective noise per radius cell: detection-weighted average completeness
    # <p_det>_detected = C2_kr / C_kr, then σ_eff = sigma_min + (sigma_max - sigma_min) * (1 - <p_det>)
    # Average over period (weighted by period PDF × sensitivity)
    S_total_r = w0 * S_se_r + (1 - w0) * S_sn_r
    S2_se_r = g_se_k @ C2_kr  # (n_rad,)
    S2_sn_r = g_sn_k @ C2_kr  # (n_rad,)
    S2_total_r = w0 * S2_se_r + (1 - w0) * S2_sn_r

    # Detection-weighted mean completeness per radius cell
    avg_pdet_r = np.where(S_total_r > 0, S2_total_r / S_total_r, 0.0)
    sigma_noise_r = sigma_min + (sigma_max - sigma_min) * (1 - avg_pdet_r)

    # Representative log-radius for each cell (geometric center)
    cell_center = np.sqrt(
        np.where(cell_lo > 0, cell_lo, rp_bin_edges[0]) *
        np.where(np.isfinite(cell_hi), cell_hi, rp_bin_edges[-1])
    )
    log_center = np.log(cell_center)  # natural log for noise model

    # Scatter matrix: T[r, j] = P(R_obs in output bin j | R_true at cell center r)
    # Noise is Gaussian in log-space: log(R_obs) ~ Normal(log(R_true), sigma_noise)
    log_bin_edges = np.log(rp_bin_edges)
    T = np.zeros((n_rad, n_out))
    for r in range(n_rad):
        if sigma_noise_r[r] < 1e-10:
            # No noise: assign to bin containing the center
            j = np.searchsorted(rp_bin_edges, cell_center[r]) - 1
            if 0 <= j < n_out:
                T[r, j] = 1.0
        else:
            sig = sigma_noise_r[r]
            z_edges = (log_bin_edges - log_center[r]) / sig
            cdf_edges = 0.5 * (1 + erf(z_edges / np.sqrt(2)))
            T[r, :] = np.diff(cdf_edges)

    # Apply scatter: lambda_j = T^T @ det_rate_r
    lambda_j = T.T @ det_rate_r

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


def make_log_prob(free_params, fixed_params, rp_bin_edges, c_radii, c_pers, C_kr, observed,
                  C2_kr=None, sigma_min=0.02, sigma_max=0.10):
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
    C2_kr : array, optional
        Sum of squared completeness for measurement noise model.
    sigma_min, sigma_max : float
        Measurement-noise model, forwarded to expected_counts. These MUST match
        the values the data were generated with (and the SBI model trained on),
        or the posterior is biased -- see ExoplanetSimulator, whose own default
        differs from the 0.10 used here and in gen_sim_config.
    """

    def log_prob(theta_vec):
        lp = log_prior(theta_vec, free_params)
        if not np.isfinite(lp):
            return -np.inf

        # Build full parameter dict
        theta_dict = dict(fixed_params)
        for name, val in zip(free_params, theta_vec):
            theta_dict[name] = val

        lam = expected_counts(
            theta_dict, rp_bin_edges, c_radii, c_pers, C_kr, C2_kr=C2_kr,
            sigma_min=sigma_min, sigma_max=sigma_max,
        )
        ll = log_likelihood(lam, observed)

        if not np.isfinite(ll):
            return -np.inf
        return lp + ll

    return log_prob


# ---------------------------------------------------------------------------
# Observed data: build radius histogram from a planet catalog
# ---------------------------------------------------------------------------


def load_planet_histogram(
    planet_fname, stellar_fname, star_mask, rp_bin_edges, star_id_col, planet_star_id_col,
    planet_rad_col,
):
    """
    Load planet catalog and build the observed radius histogram for stars
    in star_mask.

    Parameters
    ----------
    planet_fname : str
        Path to planet catalog CSV
    stellar_fname : str
        Path to stellar catalog CSV (same one used to build star_mask)
    star_mask : array of bool, shape (n_stars_total,)
        Which stars are in the subsample
    rp_bin_edges : array
        Output histogram bin edges
    star_id_col : str
        Column name for star ID in the stellar catalog
    planet_star_id_col : str
        Column name for host star ID in the planet catalog
    planet_rad_col : str
        Column name for planet radius in the planet catalog
    """
    import pandas as pd

    stars = pd.read_csv(stellar_fname)
    planets = pd.read_csv(planet_fname)

    # Get the star IDs that are in the subsample
    selected_ids = set(stars.loc[star_mask, star_id_col].values)

    # Filter planets to only those around selected stars
    mask = planets[planet_star_id_col].isin(selected_ids)
    radii = planets.loc[mask, planet_rad_col].values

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
    parser.add_argument(
        "--subsample_fname",
        default=None,
        help="CSV/TXT of stellar subsample. Stars are matched by --star_id_col.",
    )
    parser.add_argument("--star_id_col", default="kepid")
    parser.add_argument("--planet_star_id_col", default="kepid")
    parser.add_argument("--planet_rad_col", default="koi_prad")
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
    import pandas as pd
    master_df = pd.read_csv(args.stellar_fname)
    if args.subsample_fname is not None:
        sub_df = pd.read_csv(args.subsample_fname)
        sub_ids = set(sub_df[args.star_id_col].values)
        star_mask = master_df[args.star_id_col].isin(sub_ids).values
        print(f"Subsample:    {args.subsample_fname}")
        print(f"Stars:        {int(star_mask.sum())} (matched from {len(sub_ids)} requested)")
    elif args.n_stars is not None and args.n_stars < n_stars_total:
        star_mask = np.zeros(n_stars_total, dtype=bool)
        idx = np.random.choice(n_stars_total, args.n_stars, replace=False)
        star_mask[idx] = True
        print(f"Stars:        {int(star_mask.sum())} (random subsample)")
    else:
        star_mask = np.ones(n_stars_total, dtype=bool)
        print(f"Stars:        {int(star_mask.sum())}")

    # Precompute survey sensitivity
    C_kr = precompute_sensitivity(completeness, star_mask)
    C2_kr = precompute_sensitivity_sq(completeness, star_mask)
    print(f"Completeness grid: {C_kr.shape} (period x radius)")

    # Observed planet histogram
    observed = load_planet_histogram(
        args.planet_fname, args.stellar_fname, star_mask, rp_bin_edges,
        args.star_id_col, args.planet_star_id_col, args.planet_rad_col,
    )
    print(f"Observed histogram: {observed}  (total={observed.sum()} planets)")

    # ── Build log-probability ──────────────────────────────────────────
    log_prob_fn = make_log_prob(
        free_params, fixed, rp_bin_edges, c_radii, c_pers, C_kr, observed,
        C2_kr=C2_kr,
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
    from sbiocc.model_configs import PARAM_DISPLAY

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
