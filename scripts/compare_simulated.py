"""
MCMC vs SBI comparison on simulated data with known ground truth.

Generates a synthetic planet population from a specified (or random) theta
vector, then runs both MCMC and SBI inference and produces a comparison
corner plot with the true values marked.

Usage
-----
    # Random theta from the prior, 10000 stars:
    python compare_simulated.py <stellar_fname> <comp_fname> <model_dir> 5param
        --n_stars 10000

    # Specific theta values:
    python compare_simulated.py <stellar_fname> <comp_fname> <model_dir> 5param
        --n_stars 10000 --theta 0.4 1.3 2.5 0.3 0.2

    # Multiple n_stars values:
    python compare_simulated.py <stellar_fname> <comp_fname> <model_dir> 5param
        --n_stars 1000 5000 20000 80000

    # Against a deep ensemble instead of a single trained model (the --ensemble
    # flag is optional; an ensemble model_dir is auto-detected):
    python compare_simulated.py <stellar_fname> <comp_fname> runs/ensemble/5param
        5param --ensemble --n_stars 85000

Outputs
-------
    <outdir>/                      — runs/simulated_<model>, or
                                     runs/simulated_ensemble/<model> for an
                                     ensemble, so the two never mix
        simulated_comparison.png   — corner plot with MCMC, SBI, and truth
        simulated_results.npz      — all samples + true theta
        summary.txt                — parameter comparison table
"""

import argparse
import glob
import json
import os
import sys
import time

# Backend config — must be set before any TF/BayesFlow imports
num_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
os.environ["OMP_NUM_THREADS"] = str(num_cpus)
os.environ["MKL_NUM_THREADS"] = str(num_cpus)
os.environ["OPENBLAS_NUM_THREADS"] = str(num_cpus)
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

if "KERAS_BACKEND" not in os.environ:
    os.environ["KERAS_BACKEND"] = "jax"

import corner  # noqa: E402
import emcee  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
import bayesflow as bf  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from sbiocc.model_configs import MODELS, PRIOR_BOUNDS, DEFAULTS, _PARAM_ORDER, PARAM_DISPLAY  # noqa: E402
from sbiocc import occ_model as om  # noqa: E402
from sbiocc.exoplanet_simulator import ExoplanetSimulator  # noqa: E402
from sbiocc.mcmc_occ import (  # noqa: E402
    make_log_prob,
    precompute_sensitivity,
    precompute_sensitivity_sq,
)
from sbiocc.summary_network import SummaryEncoderDense, SummaryEncoderGap  # noqa: E402
from sbiocc.ensemble import load_ensemble  # noqa: E402


def is_ensemble_dir(model_dir):
    """True if model_dir is a train_ensemble.py output (manifest or member_* dirs)."""
    return os.path.exists(os.path.join(model_dir, "ensemble.json")) or bool(
        glob.glob(os.path.join(model_dir, "member_*"))
    )


def trained_sigma_max(model_dir, default=0.10):
    """sigma_max the model was trained with, from its config.

    The measurement-noise scale has to be identical in three places -- the
    simulator that generates the observation, the MCMC likelihood, and the
    trained network -- or MCMC and SBI agree with each other while both miss the
    truth. ExoplanetSimulator's own default (0.30) is NOT the value the training
    data use (gen_sim_config writes 0.10), so it must be read from the config
    rather than left to fall through.
    """
    for cand in (
        os.path.join(model_dir, "config.json"),
        os.path.join(model_dir, "member_00", "config.json"),
    ):
        if os.path.exists(cand):
            with open(cand) as fh:
                return json.load(fh).get("fixed_params", {}).get(
                    "sigma_max", default
                )
    return default


# ─── Simulate data ───────────────────────────────────────────────────


def simulate_observation(sim, theta_vec, n_stars_total, n_stars):
    """Run the simulator with a given theta and random star subsample.

    Returns (planet_hist, avg_comp, std_comp, context, n_stars_actual, n_planets).
    """
    c = np.zeros(n_stars_total, dtype=bool)
    idx = np.random.choice(n_stars_total, n_stars, replace=False)
    c[idx] = True
    context = np.packbits(c)

    planet_hist, avg_comp, std_comp, n_stars_actual = sim(theta_vec, context.flatten())
    n_planets = int(planet_hist.sum())
    return planet_hist, avg_comp, std_comp, context, n_stars_actual, n_planets, c


# ─── MCMC inference ──────────────────────────────────────────────────


def run_mcmc(
    observed, star_mask, completeness, c_radii, c_pers, rp_bin_edges,
    free_params, fixed, n_walkers=32, n_steps=5000, burn=1000, sigma_max=0.10,
):
    """Run emcee MCMC and return flat posterior samples."""
    C_kr = precompute_sensitivity(completeness, star_mask)
    C2_kr = precompute_sensitivity_sq(completeness, star_mask)

    log_prob_fn = make_log_prob(
        free_params, fixed, rp_bin_edges, c_radii, c_pers, C_kr, observed,
        C2_kr=C2_kr, sigma_max=sigma_max,
    )

    n_params = len(free_params)
    p0 = np.empty((n_walkers, n_params))
    for i, name in enumerate(free_params):
        lo, hi = PRIOR_BOUNDS[name]
        mid = 0.5 * (lo + hi)
        spread = 0.05 * (hi - lo)
        p0[:, i] = mid + spread * np.random.randn(n_walkers)

    sampler = emcee.EnsembleSampler(n_walkers, n_params, log_prob_fn)
    sampler.run_mcmc(p0, n_steps, progress=True)

    flat = sampler.get_chain(discard=burn, flat=True)
    af = sampler.acceptance_fraction
    print(f"  Acceptance: {af.mean():.3f} ({af.min():.3f}–{af.max():.3f})")
    return flat


# ─── SBI inference ───────────────────────────────────────────────────


def load_sbi_workflow(model_dir, completeness, c_radii, c_pers, n_stars_total):
    """Load trained BayesFlow model. Returns (workflow, cfg)."""
    config_path = os.path.join(model_dir, "config.json")
    model_path = os.path.join(model_dir, "model.keras")
    with open(config_path) as f:
        cfg = json.load(f)

    rp_bin_edges = np.array(cfg["rp_bin_edges"])
    prior_lower = np.array(cfg["prior_lower"])
    prior_upper = np.array(cfg["prior_upper"])

    sim = ExoplanetSimulator(
        n_stars_total, completeness, c_radii, c_pers, rp_bin_edges,
        **cfg["fixed_params"],
    )

    prior_fn = om.make_prior_fn(prior_lower, prior_upper)
    meta_fn = om.make_meta_fn(n_stars_total, 1000, n_stars_total)
    likelihood_fn = om.make_likelihood_fn(sim)
    simulator = bf.make_simulator([prior_fn, meta_fn, likelihood_fn])

    adapter = (
        bf.adapters.Adapter()
        .convert_dtype(from_dtype="float64", to_dtype="float32")
        .concatenate(
            ["x_planets", "x_comp", "x_comp_std", "n_stars", "n_planets"],
            into="summary_variables",
        )
        .rename("theta", "inference_variables")
    )

    comp_shape = (len(c_pers), len(c_radii))
    planet_shape = len(rp_bin_edges) - 1
    summary_kwargs = dict(
        planet_rad_bins=rp_bin_edges,
        comp_rad_bins=c_radii,
        planet_shape=planet_shape,
        comp_shape=comp_shape,
        output_dim=cfg["output_dim"],
    )
    if cfg.get("summary_cls", "dense") == "gap":
        summary_net = SummaryEncoderGap(**summary_kwargs)
    else:
        summary_net = SummaryEncoderDense(**summary_kwargs)

    inference_net = bf.networks.CouplingFlow(depth=cfg["cf_depth"], transform="affine")

    workflow = bf.BasicWorkflow(
        simulator=simulator,
        adapter=adapter,
        inference_network=inference_net,
        summary_network=summary_net,
        standardize="inference_variables",
    )

    n_params = len(prior_lower)
    avg_c = completeness.mean(axis=0)
    std_c = completeness.std(axis=0)
    _dummy = {
        "theta": np.zeros((1, n_params), dtype=np.float64),
        "context": np.packbits(np.zeros(n_stars_total, dtype=bool))[np.newaxis],
        "x_planets": np.zeros((1, planet_shape), dtype=np.float64),
        "x_comp": avg_c.flatten()[np.newaxis].astype(np.float64),
        "x_comp_std": std_c.flatten()[np.newaxis].astype(np.float64),
        "n_stars": np.array([[1.0]]),
        "n_planets": np.array([[0.0]]),
    }
    adapted = workflow.approximator.adapter(_dummy, strict=True)
    workflow.approximator.build(
        {k: tf.TensorShape(v.shape) for k, v in adapted.items()}
    )
    workflow.approximator.load_weights(model_path)

    return workflow, cfg


def run_sbi(workflow, planet_hist, avg_comp, std_comp, context, n_stars, n_params,
            n_post=5000):
    """Run SBI posterior sampling. Returns posterior samples (n_post, n_params)."""
    n_planets = int(planet_hist.sum())
    observation = {
        "theta": np.zeros((1, n_params), dtype=np.float64),
        "context": context[np.newaxis],
        "x_planets": planet_hist.flatten()[np.newaxis].astype(np.float64),
        "x_comp": avg_comp.flatten()[np.newaxis].astype(np.float64),
        "x_comp_std": std_comp.flatten()[np.newaxis].astype(np.float64),
        "n_stars": np.array([[float(n_stars)]]),
        "n_planets": np.array([[float(n_planets)]]),
    }
    result = workflow.sample(conditions=observation, num_samples=n_post)
    return np.array(result["theta"]).reshape(n_post, n_params)


# ─── Plotting ────────────────────────────────────────────────────────


_COLOR_MCMC = "#E64B35"
_COLOR_SBI = "#3C5488"


def run_ppc(post_samples, sim, context, n_ppc=200):
    """Draw n_ppc simulated histograms from posterior draws."""
    n_post = len(post_samples)
    indices = np.random.choice(n_post, size=n_ppc, replace=(n_ppc > n_post))
    hists = []
    for idx in indices:
        hist, _, _, _ = sim(post_samples[idx], context.flatten())
        hists.append(hist.flatten())
    return np.array(hists)


def plot_ppc_comparison(
    observed_hist, mcmc_ppc, sbi_ppc, rp_bin_edges, title, outpath,
):
    """PPC plot: observed histogram vs MCMC and SBI posterior predictive bands."""

    def _step(vals):
        x = np.concatenate(
            [[rp_bin_edges[0]], np.repeat(rp_bin_edges[1:-1], 2), [rp_bin_edges[-1]]]
        )
        y = np.repeat(vals, 2)
        return x, y

    x_step, _ = _step(observed_hist)

    fig, ax = plt.subplots(figsize=(7, 4))

    for ppc, color, label in [
        (mcmc_ppc, _COLOR_MCMC, "MCMC"),
        (sbi_ppc, _COLOR_SBI, "SBI"),
    ]:
        lo68 = np.percentile(ppc, 16, axis=0)
        hi68 = np.percentile(ppc, 84, axis=0)
        lo95 = np.percentile(ppc, 2.5, axis=0)
        hi95 = np.percentile(ppc, 97.5, axis=0)
        med = np.median(ppc, axis=0)

        ax.fill_between(
            x_step, _step(lo95)[1], _step(hi95)[1],
            alpha=0.12, color=color,
        )
        ax.fill_between(
            x_step, _step(lo68)[1], _step(hi68)[1],
            alpha=0.25, color=color, label=f"{label} 68%",
        )
        ax.plot(x_step, _step(med)[1], color=color, lw=1.5, ls="--")

    ax.step(
        rp_bin_edges,
        np.append(observed_hist, observed_hist[-1]),
        where="post", color="k", lw=2.0, label="Observed",
    )
    ax.set_xscale("log")
    ax.set_xlabel(r"Planet radius ($R_\oplus$)")
    ax.set_ylabel("Count")
    ax.legend(frameon=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(outpath, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved {outpath}")


def plot_comparison(mcmc_samples, sbi_samples, true_theta, labels, title, outpath):
    """Corner plot with MCMC (red), SBI (blue), and truth (black lines)."""
    n_params = len(labels)

    common = dict(
        plot_density=False,
        plot_datapoints=False,
        fill_contours=False,
        levels=(0.68, 0.95),
        show_titles=False,
        label_kwargs={"fontsize": 13},
    )

    fig = corner.corner(
        mcmc_samples, labels=labels, color=_COLOR_MCMC,
        hist_kwargs={"density": True, "linewidth": 1.8},
        contour_kwargs={"linewidths": 1.8, "colors": [_COLOR_MCMC]},
        **common,
    )
    corner.corner(
        sbi_samples, fig=fig, color=_COLOR_SBI,
        hist_kwargs={"density": True, "color": _COLOR_SBI, "linewidth": 1.8},
        contour_kwargs={"linewidths": 1.8, "colors": [_COLOR_SBI]},
        **common,
    )

    axes = np.array(fig.axes).reshape(n_params, n_params)

    for i in range(n_params):
        for j in range(n_params):
            ax = axes[i, j]
            if j > i:
                ax.set_visible(False)
                continue
            if j < i:
                ax.axvline(true_theta[j], color="k", ls="--", lw=1.2)
                ax.axhline(true_theta[i], color="k", ls="--", lw=1.2)
            elif j == i:
                # Draw quantile lines manually (corner's quantiles= adds text)
                for q in [0.16, 0.5, 0.84]:
                    ax.axvline(
                        np.percentile(mcmc_samples[:, i], 100 * q),
                        color=_COLOR_MCMC, ls="--", lw=1.2, alpha=0.7,
                    )
                    ax.axvline(
                        np.percentile(sbi_samples[:, i], 100 * q),
                        color=_COLOR_SBI, ls="--", lw=1.2, alpha=0.7,
                    )
                ax.axvline(true_theta[i], color="k", ls="--", lw=1.2)

                mcmc_mean = np.mean(mcmc_samples[:, i])
                mcmc_std = np.std(mcmc_samples[:, i])
                sbi_mean = np.mean(sbi_samples[:, i])
                sbi_std = np.std(sbi_samples[:, i])
                ax.set_title(
                    f"MCMC: ${mcmc_mean:.3f} \\pm {mcmc_std:.3f}$\n"
                    f"SBI: ${sbi_mean:.3f} \\pm {sbi_std:.3f}$",
                    fontsize=9, pad=12,
                )

            ax.tick_params(direction="in", which="both", labelsize=10)
            ax.tick_params(axis="x", labeltop=False)
            ax.tick_params(axis="y", labelright=False)
            ax.xaxis.set_major_locator(plt.MaxNLocator(4, prune="both"))
            if j < i:
                ax.yaxis.set_major_locator(plt.MaxNLocator(4, prune="both"))

    fig.subplots_adjust(hspace=0.1, wspace=0.1)

    handles = [
        Line2D([], [], color=_COLOR_MCMC, lw=2.5, label="MCMC"),
        Line2D([], [], color=_COLOR_SBI, lw=2.5, label="SBI/NPE"),
        Line2D([], [], color="k", ls="--", lw=2, label="Truth"),
    ]
    fig.legend(
        handles=handles, fontsize=12,
        loc="upper right", bbox_to_anchor=(0.98, 0.98),
        frameon=True, framealpha=0.9, edgecolor="none",
    )
    fig.suptitle(title, y=1.08, fontsize=11)
    fig.savefig(outpath, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved {outpath}")


# ─── Main ────────────────────────────────────────────────────────────


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="MCMC vs SBI comparison on simulated data"
    )
    parser.add_argument("stellar_fname", help="Stellar catalog CSV")
    parser.add_argument("comp_fname", help="Completeness FITS file")
    parser.add_argument("model_dir", help="Trained model directory (model.keras + config.json)")
    parser.add_argument(
        "model_name", choices=list(MODELS.keys()),
        help="Model variant (e.g. 5param, 6param)",
    )
    parser.add_argument(
        "--n_stars", type=int, nargs="+", default=[10000],
        help="Number of stars (can specify multiple for a sweep)",
    )
    parser.add_argument(
        "--theta", type=float, nargs="+", default=None,
        help="True parameter values (must match number of free params). "
             "If not provided, drawn randomly from the prior.",
    )
    parser.add_argument(
        "--outdir",
        default=None,
        help="Output directory (default: runs/simulated_<model>, or "
        "runs/simulated_ensemble/<model> for an ensemble)",
    )
    parser.add_argument(
        "--ensemble",
        action="store_true",
        help="Treat model_dir as a train_ensemble.py output and sample the pooled "
        "mixture posterior. Auto-detected when model_dir holds ensemble.json or "
        "member_* subdirectories.",
    )
    parser.add_argument(
        "--sigma_max",
        type=float,
        default=None,
        help="Measurement-noise scale for the simulator and the MCMC "
        "likelihood. Defaults to the value the model was trained with, read "
        "from its config; override only to test sensitivity to it.",
    )
    parser.add_argument("--n_walkers", type=int, default=32)
    parser.add_argument("--n_steps", type=int, default=5000)
    parser.add_argument("--burn", type=int, default=1000)
    parser.add_argument(
        "--n_post",
        type=int,
        default=100000,
        help="SBI posterior samples (match the MCMC chain length for like-for-like "
        "contour resolution: n_walkers * (n_steps - burn))",
    )
    parser.add_argument("--n_ppc", type=int, default=200, help="PPC forward simulations")
    parser.add_argument(
        "--seed", type=int, nargs="+", default=[42],
        help="Random seed(s). Multiple seeds run independent realizations.",
    )
    args = parser.parse_args()

    # ── Model config ──────────────────────────────────────────────────
    cfg = MODELS[args.model_name]
    rp_bin_edges = cfg["rp_bin_edges"]
    free_params = cfg["theta_labels"]
    n_params = len(free_params)

    fixed = {}
    for p in _PARAM_ORDER:
        if p not in free_params:
            fixed[p] = DEFAULTS[p]

    # ── True theta ────────────────────────────────────────────────────
    if args.theta is not None:
        if len(args.theta) != n_params:
            sys.exit(
                f"Expected {n_params} theta values for {args.model_name} "
                f"({free_params}), got {len(args.theta)}"
            )
        true_theta = np.array(args.theta)
    else:
        prior_lower = np.array([PRIOR_BOUNDS[p][0] for p in free_params])
        prior_upper = np.array([PRIOR_BOUNDS[p][1] for p in free_params])
        true_theta = np.random.uniform(prior_lower, prior_upper)

    print(f"Model:       {args.model_name}")
    print(f"Free params: {free_params}")
    print(f"Fixed:       {fixed}")
    print(f"True theta:  {dict(zip(free_params, true_theta))}")

    # ── Load data ─────────────────────────────────────────────────────
    completeness, c_pers, c_radii = om.load_completeness(args.comp_fname)
    n_stars_total = completeness.shape[0]
    print(f"Completeness cube: {completeness.shape} ({n_stars_total} stars)")

    # Measurement-noise scale, taken from the trained model so the simulator,
    # the MCMC likelihood, and the network all assume the same value.
    sigma_max = (
        args.sigma_max
        if args.sigma_max is not None
        else trained_sigma_max(args.model_dir)
    )
    print(f"sigma_max:   {sigma_max} (from {args.model_dir}/config.json)")

    # Build simulator with fixed params (ExoplanetSimulator expects fixed_<name> kwargs)
    sim = ExoplanetSimulator(
        n_stars_total, completeness, c_radii, c_pers, rp_bin_edges,
        sigma_max=sigma_max,
        **{f"fixed_{k}": v for k, v in fixed.items()},
    )

    # ── Load SBI model (single run, or the pooled deep ensemble) ──────
    use_ensemble = args.ensemble or is_ensemble_dir(args.model_dir)
    if use_ensemble and not is_ensemble_dir(args.model_dir):
        sys.exit(f"--ensemble given but no members found under {args.model_dir!r}")

    if use_ensemble:
        print(f"\nLoading SBI ensemble from {args.model_dir}...")
        workflow, _, train_cfg = load_ensemble(
            args.model_dir, completeness, c_radii, c_pers, n_stars_total,
        )
        print(f"SBI ensemble loaded ({len(workflow.members)} members).")
    else:
        print(f"\nLoading SBI model from {args.model_dir}...")
        workflow, train_cfg = load_sbi_workflow(
            args.model_dir, completeness, c_radii, c_pers, n_stars_total,
        )
        print("SBI model loaded.")

    # ── Output directory ──────────────────────────────────────────────
    # Ensemble results go to a parallel root (mirroring runs/production vs
    # runs/ensemble) so they never mix with single-run ones.
    outdir = args.outdir or (
        os.path.join("runs/simulated_ensemble", args.model_name)
        if use_ensemble
        else f"runs/simulated_{args.model_name}"
    )
    os.makedirs(outdir, exist_ok=True)

    labels = [PARAM_DISPLAY.get(p, p) for p in free_params]

    # ── Run for each seed × n_stars ─────────────────────────────────
    for seed in args.seed:
        for n_stars in args.n_stars:
            if n_stars > n_stars_total:
                print(f"\n[SKIP] n_stars={n_stars} > n_stars_total={n_stars_total}")
                continue

            np.random.seed(seed)

            print(f"\n{'='*60}")
            print(f"n_stars = {n_stars}  seed = {seed}")
            print(f"{'='*60}")

            # Simulate
            planet_hist, avg_comp, std_comp, context, n_stars_actual, n_planets, star_mask = (
                simulate_observation(sim, true_theta, n_stars_total, n_stars)
            )
            print(f"Simulated: {n_planets} planets detected")
            print(f"Histogram: {planet_hist.flatten()}")

            # MCMC
            print(f"\nRunning MCMC ({args.n_walkers} walkers, {args.n_steps} steps)...")
            t0 = time.time()
            mcmc_samples = run_mcmc(
                planet_hist.flatten(), star_mask, completeness, c_radii, c_pers,
                rp_bin_edges, free_params, fixed,
                n_walkers=args.n_walkers, n_steps=args.n_steps, burn=args.burn,
                sigma_max=sigma_max,
            )
            t_mcmc = time.time() - t0
            print(f"MCMC: {mcmc_samples.shape[0]} samples in {t_mcmc:.1f}s")

            # SBI
            print(f"\nRunning SBI ({args.n_post} posterior samples)...")
            t0 = time.time()
            sbi_samples = run_sbi(
                workflow, planet_hist, avg_comp, std_comp, context,
                n_stars_actual, n_params, n_post=args.n_post,
            )
            t_sbi = time.time() - t0
            print(f"SBI: {sbi_samples.shape[0]} samples in {t_sbi:.1f}s")

            # Summary
            print(f"\n{'Param':>15s}  {'True':>8s}  {'MCMC':>8s}  {'SBI':>8s}")
            print("  " + "-" * 42)
            for k, name in enumerate(free_params):
                m = np.median(mcmc_samples[:, k])
                s = np.median(sbi_samples[:, k])
                print(f"  {labels[k]:>13s}  {true_theta[k]:8.4f}  {m:8.4f}  {s:8.4f}")

            # Save
            plot_dir = os.path.join(outdir, "comp_plot")
            os.makedirs(plot_dir, exist_ok=True)

            tag = f"{n_stars:05d}_seed{seed}"
            np.savez(
                os.path.join(plot_dir, f"{n_stars:05d}_{seed}.npz"),
                true_theta=true_theta,
                free_params=free_params,
                mcmc_samples=mcmc_samples,
                sbi_samples=sbi_samples,
                planet_hist=planet_hist,
                n_stars=n_stars_actual,
                n_planets=n_planets,
                seed=seed,
                ensemble=use_ensemble,
                n_members=len(workflow.members) if use_ensemble else 1,
                sigma_max=sigma_max,
            )

            # Plot
            title = (
                f"{args.model_name}  n_stars={n_stars_actual}  "
                f"n_planets={n_planets}  seed={seed}\n"
                + "  ".join(
                    f"{labels[k]}={true_theta[k]:.3f}" for k in range(n_params)
                )
            )
            plot_comparison(
                mcmc_samples, sbi_samples, true_theta, labels, title,
                os.path.join(plot_dir, f"{n_stars:05d}_{seed}.png"),
            )

            # PPC
            if args.n_ppc > 0:
                print(f"\nRunning PPC ({args.n_ppc} draws each)...", flush=True)
                mcmc_ppc = run_ppc(mcmc_samples, sim, context, args.n_ppc)
                sbi_ppc = run_ppc(sbi_samples, sim, context, args.n_ppc)
                plot_ppc_comparison(
                    planet_hist.flatten(), mcmc_ppc, sbi_ppc, rp_bin_edges,
                    title=f"PPC — {args.model_name}  n_stars={n_stars_actual}  seed={seed}",
                    outpath=os.path.join(plot_dir, f"{n_stars:05d}_{seed}_ppc.png"),
                )

            print(
                f"\nTiming: MCMC={t_mcmc:.1f}s  SBI={t_sbi:.1f}s  "
                f"speedup={t_mcmc/t_sbi:.1f}x"
            )

    print("\nDone.")
