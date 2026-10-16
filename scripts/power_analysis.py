"""
power_analysis.py — Simulation-based statistical power study.

Answers three questions about detecting old/young population differences:
  1. How many planets are needed to claim a population difference?
  2. How large a shift in a parameter must there be to recover it?
  3. How accurate must ages be (i.e., how much contamination can we tolerate)?

Methodology
-----------
We fix theta_old at measured real-data posterior medians (via --fix_params),
then for each point in a grid of (delta, N_young, f_contam):

  1. Set theta_young = theta_old with the target parameter shifted by +delta
  2. Draw random stellar subsets of size N_young and N_old from the completeness cube
  3. Simulate planet histograms via the forward model (Poisson draws)
  4. If f_contam > 0, contaminate: the observed young histogram becomes
       Poisson((1-f)*expected_young + f*expected_old)
     and similarly for old.  This models age misclassification.
  5. Run NPE inference on both histograms to get posteriors
  6. Compute Z = (median_young - median_old) / sqrt(var_young + var_old)
  7. Detection if |Z| > z_thresh

Power = fraction of n_trials where detection occurs.

IMPORTANT: All free parameters should be fixed to real-data posterior medians
via --fix_params.  The only stochastic variation across trials is:
  - Which stars are selected (affects completeness map)
  - Poisson realization of the planet histogram

Output
------
  power_results.npz     Raw results: Z-scores, n_planets, detection grid
  power_pdet_vs_nyoung.png    Q1: P(detect) vs N_young for each delta
  power_pdet_vs_delta.png     Q2: P(detect) vs delta for each N_young
  power_pdet_vs_fcontam.png   Q3: P(detect) vs f_contam
  power_heatmap.png           2D: P(detect) over (N_young, delta) per f_contam

Usage
-----
    python power_analysis.py <comp_fname> <model_dir>
        --fix_params w0=0.7 mu_se=1.3 mu_sn=2.8 sigma_se=0.3 sigma_sn=0.4 occ_rate=1.5
        [--param_name mu_sn]
        [--delta_vals 0.02 0.05 0.1 0.15 0.2 0.3]
        [--n_young_vals 1000 3000 5000 10000 20000]
        [--n_old 50000]
        [--f_contam_vals 0.0 0.05 0.1 0.2 0.3]
        [--n_trials 50]
        [--n_post 500]
        [--z_thresh 2.0]
        [--out_dir <model_dir>]
        [--seed 42]
"""

import argparse
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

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


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


def load_model_and_sim(model_dir, completeness, c_pers, c_radii, rp_bin_edges):
    """Load config, build simulator, build workflow, load weights."""
    config_path = os.path.join(model_dir, "config.json")
    if not os.path.exists(config_path):
        sys.exit(f"config.json not found in {model_dir}")
    with open(config_path) as f:
        cfg = json.load(f)

    fixed_params = cfg["fixed_params"]
    cf_depth = cfg["cf_depth"]
    o_dim = cfg["output_dim"]
    summary_cls = cfg["summary_cls"]
    prior_lower = np.array(cfg["prior_lower"])
    prior_upper = np.array(cfg["prior_upper"])
    n_params = len(prior_lower)
    n_stars_total = completeness.shape[0]
    planet_shape = len(rp_bin_edges) - 1

    sim = ExoplanetSimulator(
        n_stars_total, completeness, c_radii, c_pers, rp_bin_edges, **fixed_params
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
        return dict(context=np.packbits(np.zeros(n_stars_total, dtype=bool)))

    def _likelihood(theta, context):
        h, ac, sc, ns = sim(theta, context.flatten())
        return dict(
            x_planets=h.flatten(),
            x_comp=ac.flatten(),
            x_comp_std=sc.flatten(),
            n_stars=ns,
            n_planets=int(h.sum()),
        )

    workflow = bf.BasicWorkflow(
        simulator=bf.make_simulator([_prior, _meta, _likelihood]),
        adapter=adapter,
        inference_network=bf.networks.CouplingFlow(depth=cf_depth, transform="affine"),
        summary_network=summary_net,
        standardize="inference_variables",
    )

    model_path = os.path.join(model_dir, "model.keras")
    if not os.path.exists(model_path):
        sys.exit(f"model.keras not found in {model_dir}")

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

    return workflow, sim, cfg, prior_lower, prior_upper, n_params


# ---------------------------------------------------------------------------
# Simulation helpers
# ---------------------------------------------------------------------------


def make_context(indices, n_stars_total):
    """Pack a boolean mask from an array of row indices."""
    c = np.zeros(n_stars_total, dtype=bool)
    c[indices] = True
    return np.packbits(c)


def simulate(sim, theta, indices, n_stars_total):
    """Run simulator for a subset of stars."""
    context = make_context(indices, n_stars_total)
    hist, avg_comp, std_comp, n_stars = sim(theta, context.flatten())
    return hist.flatten().astype(float), avg_comp.flatten(), std_comp.flatten(), n_stars


def mix_histograms(hist_pure, hist_contam, f, rng):
    """Poisson draw from the contamination-mixed expected histogram."""
    expected = (1.0 - f) * hist_pure + f * hist_contam
    return rng.poisson(np.maximum(expected, 0.0)).astype(float)


def build_obs_dict(hist, avg_comp, std_comp, n_stars, n_params, n_stars_total):
    """Assemble the conditions dict for workflow.sample()."""
    return {
        "theta": np.zeros((1, n_params), dtype=np.float64),
        "context": np.packbits(np.zeros(n_stars_total, dtype=bool))[np.newaxis],
        "x_planets": hist[np.newaxis].astype(np.float64),
        "x_comp": avg_comp[np.newaxis].astype(np.float64),
        "x_comp_std": std_comp[np.newaxis].astype(np.float64),
        "n_stars": np.array([[float(n_stars)]]),
        "n_planets": np.array([[float(hist.sum())]]),
    }


def infer(workflow, obs_dict, n_post, n_params):
    """Return posterior samples, shape (n_post, n_params)."""
    result = workflow.sample(conditions=obs_dict, num_samples=n_post)
    return np.array(result["theta"]).reshape(n_post, n_params)


def z_score(samp_old, samp_young, param_idx):
    """(median_young - median_old) / sqrt(var_old + var_young), using MAD for robustness."""
    med_o = np.median(samp_old[:, param_idx])
    med_y = np.median(samp_young[:, param_idx])
    # Use MAD-based scale estimate (robust to outlier posterior draws)
    mad_o = np.median(np.abs(samp_old[:, param_idx] - med_o)) * 1.4826
    mad_y = np.median(np.abs(samp_young[:, param_idx] - med_y)) * 1.4826
    denom = np.sqrt(mad_o**2 + mad_y**2)
    return (med_y - med_o) / denom if denom > 1e-12 else 0.0


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def make_plots(
    out_dir,
    p_detect,
    z_scores_all,
    mean_npl,
    delta_vals,
    n_young_vals,
    f_contam_vals,
    param_name,
    z_thresh,
):
    style_path = os.path.join(os.path.dirname(__file__), "aas.mplstyle")
    if os.path.exists(style_path):
        plt.style.use(style_path)

    # ── Q1: P_detect vs n_young, one curve per delta, at f_contam=0 ──────
    fc0 = 0
    fig, ax = plt.subplots()
    for i_d, delta in enumerate(delta_vals):
        ax.plot(
            n_young_vals,
            p_detect[i_d, :, fc0],
            "-o",
            color=_PAL[i_d % len(_PAL)],
            label=rf"$\Delta$ = {delta:.2f}",
        )
    ax.axhline(0.8, color="gray", ls=":", lw=0.8, label="80%")
    ax.axhline(0.9, color="k", ls="--", lw=0.8, label="90%")
    ax.set_xlabel(r"$N_\mathrm{young}$ stars")
    ax.set_ylabel(r"$P(\mathrm{detect})$")
    ax.set_title(rf"Q1: How many stars?  (shift in {param_name}, $f$=0)")
    ax.legend(frameon=False)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xscale("log")
    fig.tight_layout()
    p = os.path.join(out_dir, "power_pdet_vs_nyoung.png")
    fig.savefig(p)
    plt.close(fig)
    print(f"Saved {p}")

    # ── Q2: P_detect vs delta, one curve per n_young, at f_contam=0 ──────
    fig, ax = plt.subplots()
    for i_ny, n_young in enumerate(n_young_vals):
        ax.plot(
            delta_vals,
            p_detect[:, i_ny, fc0],
            "-o",
            color=_PAL[i_ny % len(_PAL)],
            label=rf"$N_\mathrm{{young}}$ = {n_young:,}",
        )
    ax.axhline(0.8, color="gray", ls=":", lw=0.8, label="80%")
    ax.axhline(0.9, color="k", ls="--", lw=0.8, label="90%")
    ax.set_xlabel(rf"$\Delta${param_name}")
    ax.set_ylabel(r"$P(\mathrm{detect})$")
    ax.set_title(r"Q2: What shift is detectable?  ($f$=0)")
    ax.legend(frameon=False)
    ax.set_ylim(-0.02, 1.05)
    fig.tight_layout()
    p = os.path.join(out_dir, "power_pdet_vs_delta.png")
    fig.savefig(p)
    plt.close(fig)
    print(f"Saved {p}")

    # ── Q3: P_detect vs f_contam, curves per n_young, at middle delta ────
    mid_d = len(delta_vals) // 2
    fig, ax = plt.subplots()
    for i_ny, n_young in enumerate(n_young_vals):
        ax.plot(
            f_contam_vals,
            p_detect[mid_d, i_ny, :],
            "-o",
            color=_PAL[i_ny % len(_PAL)],
            label=rf"$N_\mathrm{{young}}$ = {n_young:,}",
        )
    ax.axhline(0.8, color="gray", ls=":", lw=0.8, label="80%")
    ax.axhline(0.9, color="k", ls="--", lw=0.8, label="90%")
    ax.set_xlabel("Contamination fraction $f$")
    ax.set_ylabel(r"$P(\mathrm{detect})$")
    ax.set_title(
        rf"Q3: Age precision  ($\Delta${param_name} = "
        rf"{delta_vals[mid_d]:.2f}, {z_thresh}$\sigma$)"
    )
    ax.legend(frameon=False)
    ax.set_ylim(-0.02, 1.05)
    fig.tight_layout()
    p = os.path.join(out_dir, "power_pdet_vs_fcontam.png")
    fig.savefig(p)
    plt.close(fig)
    print(f"Saved {p}")

    # ── Heatmap: P_detect(n_young, delta) for each f_contam ──────────────
    n_fc = len(f_contam_vals)
    fig, axes = plt.subplots(1, n_fc, figsize=(3.5 * n_fc, 3.0), squeeze=False)
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "rdgn", ["#FF3D7F", "#DAD8A7", "#3FB8AF"]
    )
    for i_fc, f_contam in enumerate(f_contam_vals):
        ax = axes[0, i_fc]
        data = p_detect[:, :, i_fc]  # (n_delta, n_young)
        im = ax.imshow(
            data,
            origin="lower",
            aspect="auto",
            vmin=0,
            vmax=1,
            cmap=cmap,
            extent=[
                n_young_vals[0],
                n_young_vals[-1],
                delta_vals[0],
                delta_vals[-1],
            ],
        )
        try:
            ax.contour(
                np.array(n_young_vals),
                np.array(delta_vals),
                data,
                levels=[0.8, 0.9],
                colors=["gray", "k"],
                linewidths=[0.8, 1.2],
                linestyles=[":", "--"],
            )
        except Exception:
            pass
        ax.set_xlabel(r"$N_\mathrm{young}$")
        ax.set_ylabel(rf"$\Delta${param_name}")
        ax.set_title(f"$f$ = {f_contam:.2f}")
        plt.colorbar(im, ax=ax, label=r"$P(\mathrm{detect})$")
    fig.suptitle(
        rf"Detection power  ({z_thresh}$\sigma$ threshold)",
        fontsize=10,
    )
    fig.tight_layout()
    p = os.path.join(out_dir, "power_heatmap.png")
    fig.savefig(p)
    plt.close(fig)
    print(f"Saved {p}")

    # ── Diagnostic: empirical Z-score distributions for a few grid points ─
    fig, axes = plt.subplots(
        1,
        min(3, len(delta_vals)),
        figsize=(3.5 * min(3, len(delta_vals)), 3.0),
        squeeze=False,
    )
    i_ny_mid = len(n_young_vals) // 2
    for ax_idx, i_d in enumerate(
        np.linspace(0, len(delta_vals) - 1, min(3, len(delta_vals)), dtype=int)
    ):
        ax = axes[0, ax_idx]
        z_vals = z_scores_all[i_d, i_ny_mid, fc0]
        z_vals = z_vals[np.isfinite(z_vals)]
        if len(z_vals) > 0:
            ax.hist(z_vals, bins=15, density=True, color=_PAL[0], alpha=0.7)
            ax.axvline(z_thresh, color="k", ls="--", lw=1)
            ax.axvline(-z_thresh, color="k", ls="--", lw=1)
        ax.set_xlabel("Z-score")
        ax.set_title(
            rf"$\Delta$ = {delta_vals[i_d]:.2f}, " rf"$N$ = {n_young_vals[i_ny_mid]:,}"
        )
    axes[0, 0].set_ylabel("Density")
    fig.tight_layout()
    p = os.path.join(out_dir, "power_z_distributions.png")
    fig.savefig(p)
    plt.close(fig)
    print(f"Saved {p}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Simulation-based statistical power study.\n\n"
            "IMPORTANT: Use --fix_params to set ALL parameters to measured\n"
            "posterior medians.  Without this, parameters are drawn from the\n"
            "prior each trial, which tests average-case detectability across\n"
            "the parameter space rather than detectability at your actual\n"
            "operating point."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("comp_fname", help="Completeness FITS cube.")
    parser.add_argument(
        "model_dir",
        help="Trained model directory (contains model.keras, config.json).",
    )
    parser.add_argument(
        "--param_name",
        default=None,
        help="Parameter to shift (default: first mu_* in theta_labels).",
    )
    parser.add_argument(
        "--delta_vals",
        nargs="+",
        type=float,
        default=[0.02, 0.05, 0.1, 0.15, 0.2, 0.3],
        help="Shift values (same units as parameter).",
    )
    parser.add_argument(
        "--n_young_vals",
        nargs="+",
        type=int,
        default=[1000, 3000, 5000, 10000, 20000],
        help="Young subsample sizes to test.",
    )
    parser.add_argument(
        "--n_old",
        type=int,
        default=50000,
        help="Fixed old subsample size (default: 50000).",
    )
    parser.add_argument(
        "--f_contam_vals",
        nargs="+",
        type=float,
        default=[0.0, 0.05, 0.1, 0.2, 0.3],
        help="Contamination fractions to test.",
    )
    parser.add_argument(
        "--n_trials",
        type=int,
        default=50,
        help="Trials per grid point (default: 50).",
    )
    parser.add_argument(
        "--n_post",
        type=int,
        default=500,
        help="Posterior draws per inference call (default: 500).",
    )
    parser.add_argument(
        "--z_thresh",
        type=float,
        default=2.0,
        help="Detection threshold in sigma (default: 2.0).",
    )
    parser.add_argument(
        "--fix_params",
        nargs="+",
        default=[],
        metavar="NAME=VALUE",
        help=(
            "Fix parameters to specific values for every trial, "
            "e.g. --fix_params occ_rate=1.5 w0=0.7 mu_sn=2.8.  "
            "Parameters not listed are drawn from the prior."
        ),
    )
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = args.out_dir or args.model_dir
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # ------------------------------------------------------------------
    # Load completeness and model
    # ------------------------------------------------------------------
    with fits.open(args.comp_fname) as hdul:
        completeness = np.transpose(hdul[0].data, axes=(0, 2, 1))
        hdr = hdul[0].header
        c_pers = np.geomspace(hdr["MINPER"], hdr["MAXPER"], hdr["NPER"])
        c_radii = np.geomspace(hdr["MINRP"], hdr["MAXRP"], hdr["NRP"])
    completeness[completeness < 1e-6] = 1e-6
    n_stars_total = completeness.shape[0]

    with open(os.path.join(args.model_dir, "config.json")) as f:
        rp_bin_edges = np.array(json.load(f)["rp_bin_edges"])

    workflow, sim, cfg, prior_lower, prior_upper, n_params = load_model_and_sim(
        args.model_dir, completeness, c_pers, c_radii, rp_bin_edges
    )
    theta_labels = cfg["theta_labels"]

    # ------------------------------------------------------------------
    # Identify target parameter
    # ------------------------------------------------------------------
    if args.param_name is None:
        param_name = next(
            (lb for lb in theta_labels if lb.startswith("mu_")), theta_labels[0]
        )
    else:
        param_name = args.param_name
    if param_name not in theta_labels:
        sys.exit(f"'{param_name}' not in theta_labels {theta_labels}")
    param_idx = theta_labels.index(param_name)

    # ------------------------------------------------------------------
    # Parse --fix_params
    # ------------------------------------------------------------------
    fixed_overrides = {}
    for item in args.fix_params:
        if "=" not in item:
            sys.exit(f"--fix_params: expected NAME=VALUE, got '{item}'")
        name, value = item.split("=", 1)
        if name not in theta_labels:
            sys.exit(f"--fix_params: '{name}' not in theta_labels {theta_labels}")
        fixed_overrides[theta_labels.index(name)] = float(value)

    # Build the fixed theta_old vector
    # Unfixed parameters are drawn once from the prior midpoint (not random)
    theta_old_base = np.array(
        [(prior_lower[i] + prior_upper[i]) / 2.0 for i in range(n_params)]
    )
    for idx, val in fixed_overrides.items():
        theta_old_base[idx] = val

    all_fixed = len(fixed_overrides) == n_params
    if not all_fixed:
        unfixed = [theta_labels[i] for i in range(n_params) if i not in fixed_overrides]
        print(
            f"\nWARNING: Parameters {unfixed} are not fixed.\n"
            f"They will be drawn randomly from the prior each trial.\n"
            f"For a realistic power estimate, fix ALL parameters to\n"
            f"measured posterior medians.\n"
        )

    # ------------------------------------------------------------------
    # Print configuration
    # ------------------------------------------------------------------
    print(f"\nModel parameters : {theta_labels}")
    print(f"Shifting         : {param_name}  (index {param_idx})")
    prior_lo_p = prior_lower[param_idx]
    prior_hi_p = prior_upper[param_idx]
    print(f"Prior range      : [{prior_lo_p:.3f}, {prior_hi_p:.3f}]")
    print(f"n_stars_total    : {n_stars_total}")
    print(f"n_old            : {args.n_old}")
    print("\ntheta_old (base) :")
    for i, name in enumerate(theta_labels):
        src = "FIXED" if i in fixed_overrides else "prior midpoint"
        print(f"  {name:15s} = {theta_old_base[i]:.4f}  ({src})")

    n_old = min(args.n_old, n_stars_total)
    n_delta = len(args.delta_vals)
    n_ny = len(args.n_young_vals)
    n_fc = len(args.f_contam_vals)
    n_grid = n_delta * n_ny * n_fc
    n_infer = n_grid * args.n_trials * 2
    print(
        f"\nGrid: {n_delta} delta x {n_ny} n_young x {n_fc} f_contam"
        f" = {n_grid} points"
    )
    print(f"Trials per point : {args.n_trials}")
    print(f"Total inferences : {n_infer:,}")
    print()

    # ------------------------------------------------------------------
    # Power grid — store per-trial Z-scores for diagnostics
    # ------------------------------------------------------------------
    p_detect = np.full((n_delta, n_ny, n_fc), np.nan)
    mean_npl = np.zeros_like(p_detect)
    # Store all Z-scores: shape (n_delta, n_ny, n_fc, n_trials)
    z_scores_all = np.full((n_delta, n_ny, n_fc, args.n_trials), np.nan)
    npl_all = np.full((n_delta, n_ny, n_fc, args.n_trials), np.nan)

    done = 0
    for i_d, delta in enumerate(args.delta_vals):
        for i_ny, n_young in enumerate(args.n_young_vals):
            if n_young > n_stars_total:
                print(
                    f"  Skipping n_young={n_young} > " f"n_stars_total={n_stars_total}"
                )
                continue

            for i_fc, f_contam in enumerate(args.f_contam_vals):
                detections = []

                for t in range(args.n_trials):
                    # theta_old: start from base, randomize unfixed params
                    theta_old = theta_old_base.copy()
                    if not all_fixed:
                        for i in range(n_params):
                            if i not in fixed_overrides:
                                theta_old[i] = rng.uniform(
                                    prior_lower[i], prior_upper[i]
                                )

                    # theta_young: shift target parameter, clip to prior
                    theta_young = theta_old.copy()
                    theta_young[param_idx] = float(
                        np.clip(
                            theta_old[param_idx] + delta,
                            prior_lower[param_idx],
                            prior_upper[param_idx],
                        )
                    )

                    # Independent random stellar subsets
                    young_idx = rng.choice(n_stars_total, size=n_young, replace=False)
                    old_idx = rng.choice(n_stars_total, size=n_old, replace=False)

                    # Pure simulations
                    hy, ac_y, sc_y, ns_y = simulate(
                        sim, theta_young, young_idx, n_stars_total
                    )
                    ho, ac_o, sc_o, ns_o = simulate(
                        sim, theta_old, old_idx, n_stars_total
                    )

                    # Contamination
                    if f_contam > 0:
                        hy_c, _, _, _ = simulate(
                            sim, theta_old, young_idx, n_stars_total
                        )
                        ho_c, _, _, _ = simulate(
                            sim, theta_young, old_idx, n_stars_total
                        )
                        hist_obs_y = mix_histograms(hy, hy_c, f_contam, rng)
                        hist_obs_o = mix_histograms(ho, ho_c, f_contam, rng)
                    else:
                        hist_obs_y = hy
                        hist_obs_o = ho

                    npl = float(hist_obs_y.sum())
                    npl_all[i_d, i_ny, i_fc, t] = npl

                    # Inference
                    try:
                        obs_y = build_obs_dict(
                            hist_obs_y,
                            ac_y,
                            sc_y,
                            ns_y,
                            n_params,
                            n_stars_total,
                        )
                        obs_o = build_obs_dict(
                            hist_obs_o,
                            ac_o,
                            sc_o,
                            ns_o,
                            n_params,
                            n_stars_total,
                        )
                        samp_y = infer(workflow, obs_y, args.n_post, n_params)
                        samp_o = infer(workflow, obs_o, args.n_post, n_params)
                        Z = z_score(samp_o, samp_y, param_idx)
                        z_scores_all[i_d, i_ny, i_fc, t] = Z
                        detections.append(abs(Z) > args.z_thresh)
                    except Exception as e:
                        print(f"    inference failed (trial {t}): {e}")
                        detections.append(False)

                p_detect[i_d, i_ny, i_fc] = float(np.mean(detections))
                mean_npl[i_d, i_ny, i_fc] = float(np.nanmean(npl_all[i_d, i_ny, i_fc]))
                done += 1
                print(
                    f"  [{done:3d}/{n_grid}]"
                    f"  d={delta:.2f}"
                    f"  N_y={n_young:6d}"
                    f"  f={f_contam:.2f}"
                    f"  P_det={p_detect[i_d, i_ny, i_fc]:.2f}"
                    f"  <n_pl>={mean_npl[i_d, i_ny, i_fc]:.0f}",
                    flush=True,
                )

    # ------------------------------------------------------------------
    # Save raw results
    # ------------------------------------------------------------------
    npz_path = os.path.join(out_dir, "power_results.npz")
    np.savez(
        npz_path,
        p_detect=p_detect,
        z_scores=z_scores_all,
        n_planets=npl_all,
        mean_npl_young=mean_npl,
        delta_vals=np.array(args.delta_vals),
        n_young_vals=np.array(args.n_young_vals),
        f_contam_vals=np.array(args.f_contam_vals),
        param_name=param_name,
        z_thresh=args.z_thresh,
        n_trials=args.n_trials,
        n_post=args.n_post,
        n_old=n_old,
        theta_old_base=theta_old_base,
        theta_labels=np.array(theta_labels),
        fixed_overrides_idx=np.array(list(fixed_overrides.keys())),
        fixed_overrides_val=np.array(list(fixed_overrides.values())),
    )
    print(f"\nSaved {npz_path}")

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------
    make_plots(
        out_dir,
        p_detect,
        z_scores_all,
        mean_npl,
        args.delta_vals,
        args.n_young_vals,
        args.f_contam_vals,
        param_name,
        args.z_thresh,
    )
    print("\nDone.")


if __name__ == "__main__":
    main()
