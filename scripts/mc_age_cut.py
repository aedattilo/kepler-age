"""
Monte Carlo propagation of stellar age uncertainty through the inference.

For each MC draw, every star's age is perturbed and the sample is split into
old (age > cut) and young (age < cut).  Inference is run on both halves.
The model is loaded once.

Two age-sampling modes
----------------------
1. **Posterior files** (preferred): supply --age_posterior_dir pointing to a
   directory of per-star .npz files, each named ``{star_id}_posteriors.npz``
   and containing arrays ``age_x`` and ``age_y`` (x-axis and unnormalised
   density of the age posterior PDF).  Ages are drawn via inverse-CDF sampling
   of the normalised posterior.  Stars whose posterior file is missing fall
   back to the asymmetric Gaussian (mode 2).

2. **Asymmetric Gaussian** (fallback / default): uses --age_err_upper_col and
   --age_err_lower_col from the stellar catalog.

Usage
-----
    # With posterior files:
    python mc_age_cut.py <stellar_fname> <comp_fname> <planet_fname> <model_dir>
        --age_cut 4.0
        --age_col Age
        --age_posterior_dir /path/to/posteriors
        --posterior_id_col KIC
        --star_id_col KIC
        ...

    # With asymmetric Gaussian (original mode):
    python mc_age_cut.py <stellar_fname> <comp_fname> <planet_fname> <model_dir>
        --age_cut 4.0
        --age_col Age
        --age_err_upper_col E_Age
        --age_err_lower_col e_Age
        --star_id_col KIC
        ...

Outputs (all suffixed _old or _young)
-------
mc_samples_old.npz / mc_samples_young.npz
mc_posteriors_old.png / mc_posteriors_young.png   violin of posterior medians
mc_corner_old.png / mc_corner_young.png           nominal vs MC-pooled
mc_comparison_corner.png                          old vs young overlaid
mc_nstars_nplanets.png                            n_stars vs n_planets per draw
"""

import argparse
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import corner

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

from sbiocc.summary_network import SummaryEncoderDense, SummaryEncoderGap  # noqa: E402
from sbiocc.exoplanet_simulator import ExoplanetSimulator  # noqa: E402
from infer import build_observation, load_completeness  # noqa: E402

_NPG = ["#E64B35", "#4DBBD5", "#00A087", "#3C5488"]
_COL_OLD = _NPG[0]  # red
_COL_YOUNG = _NPG[2]  # green


# ---------------------------------------------------------------------------
# Age perturbation — asymmetric Gaussian (original mode)
# ---------------------------------------------------------------------------


def perturb_ages(df, age_col, upper_col, lower_col, rng):
    """Draw one perturbed age per star using an asymmetric Gaussian.

    Treats upper_col as the +1-sigma extent and lower_col as the -1-sigma
    extent.  A standard normal draw u determines which half to use:
      u > 0  →  age + sigma_upper * |u|
      u < 0  →  age - sigma_lower * |u|
    This preserves the skew encoded in the asymmetric error bars rather than
    collapsing them to a single averaged sigma.
    """
    ages = df[age_col].values.astype(float)
    sigma_up = np.abs(df[upper_col].values.astype(float))
    sigma_lo = np.abs(df[lower_col].values.astype(float))
    u = rng.standard_normal(len(ages))
    delta = np.where(u > 0, sigma_up, sigma_lo) * np.abs(u)
    perturbed = ages + np.sign(u) * delta
    return np.maximum(perturbed, 0.0)  # ages must be non-negative


# ---------------------------------------------------------------------------
# Age perturbation — posterior file mode
# ---------------------------------------------------------------------------


def load_age_posteriors(posterior_dir, star_ids):
    """Load per-star age posterior .npz files from *posterior_dir*.

    Each file is expected to be named ``{star_id}_posteriors.npz`` and contain
    arrays ``age_x`` and ``age_y`` (x-axis and unnormalised density of the age
    posterior PDF).

    Parameters
    ----------
    posterior_dir : str
        Directory containing the per-star .npz files.
    star_ids : sequence
        Star IDs to look up.  Each ID is converted to a string for the filename.

    Returns
    -------
    dict : {star_id (original type) -> (age_x, age_y)} for every file found.
    """
    posteriors = {}
    n_missing = 0
    for sid in star_ids:
        fpath = os.path.join(posterior_dir, f"{sid}_posteriors.npz")
        if not os.path.exists(fpath):
            n_missing += 1
            continue
        d = np.load(fpath)
        posteriors[sid] = (d["age_x"], d["age_y"])
    n_found = len(posteriors)
    print(
        f"Age posteriors: loaded {n_found} files, {n_missing} missing "
        f"(will use Gaussian fallback for missing stars)."
    )
    return posteriors


def _sample_from_posterior_cdf(age_x, age_y, rng):
    """Draw one age sample from a tabulated 1-D posterior via inverse CDF.

    Parameters
    ----------
    age_x : 1-D array — age axis values (need not be uniformly spaced)
    age_y : 1-D array — unnormalised density values (must be non-negative)
    rng   : numpy Generator

    Returns
    -------
    float — sampled age
    """
    # Normalise to a proper PDF and integrate to get the CDF
    y = np.maximum(age_y, 0.0)
    cdf = np.cumsum(y)
    if cdf[-1] == 0:
        # Degenerate PDF (all zeros) — return midpoint of support
        return float(0.5 * (age_x[0] + age_x[-1]))
    cdf = cdf / cdf[-1]
    # Inverse-CDF: draw a uniform and interpolate
    u = rng.uniform()
    return float(np.interp(u, cdf, age_x))


def perturb_ages_from_posteriors(
    df,
    star_id_col,
    posteriors,
    rng,
    fallback_age_col=None,
    fallback_upper_col=None,
    fallback_lower_col=None,
):
    """Draw one age per star using the full posterior PDF where available.

    Stars whose posterior file was not found fall back to an asymmetric
    Gaussian draw (requires *fallback_age_col*, *fallback_upper_col*, and
    *fallback_lower_col* to be set) or keep the nominal age if no fallback
    columns are provided.

    Parameters
    ----------
    df               : DataFrame — full stellar catalog
    star_id_col      : str — column in *df* whose values match keys in *posteriors*
    posteriors       : dict returned by :func:`load_age_posteriors`
    rng              : numpy Generator
    fallback_*       : column names for the Gaussian fallback (optional)

    Returns
    -------
    numpy array of perturbed ages, length = len(df), non-negative.
    """
    star_ids = df[star_id_col].values
    sampled = np.empty(len(df))

    has_fallback = (
        fallback_age_col is not None
        and fallback_upper_col is not None
        and fallback_lower_col is not None
        and fallback_age_col in df.columns
        and fallback_upper_col in df.columns
        and fallback_lower_col in df.columns
    )

    for i, sid in enumerate(star_ids):
        if sid in posteriors:
            age_x, age_y = posteriors[sid]
            sampled[i] = _sample_from_posterior_cdf(age_x, age_y, rng)
        elif has_fallback:
            age = float(df[fallback_age_col].iloc[i])
            sig_up = abs(float(df[fallback_upper_col].iloc[i]))
            sig_lo = abs(float(df[fallback_lower_col].iloc[i]))
            u = rng.standard_normal()
            delta = (sig_up if u > 0 else sig_lo) * abs(u)
            sampled[i] = max(age + np.sign(u) * delta, 0.0)
        else:
            # No posterior and no fallback: keep nominal age
            sampled[i] = (
                float(df[fallback_age_col].iloc[i]) if fallback_age_col else 0.0
            )

    return np.maximum(sampled, 0.0)


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------


def _corner_kwargs(theta_labels, show_titles=True):
    return dict(
        labels=theta_labels,
        label_kwargs={"fontsize": 10},
        title_kwargs={"fontsize": 9},
        quantiles=[0.16, 0.5, 0.84],
        show_titles=show_titles,
    )


def plot_mc_posteriors(
    mc_medians,
    mc_lo68,
    mc_hi68,
    nominal_med,
    nominal_lo,
    nominal_hi,
    theta_labels,
    out_path,
    title="",
):
    """Violin of posterior medians across MC draws; nominal as reference point."""
    n_params = len(theta_labels)
    fig, axes = plt.subplots(1, n_params, figsize=(4 * n_params, 4), squeeze=False)
    for k, (ax, label) in enumerate(zip(axes[0], theta_labels)):
        col = _NPG[k % len(_NPG)]
        parts = ax.violinplot(
            mc_medians[:, k], positions=[0], showmedians=True, showextrema=True
        )
        for pc in parts["bodies"]:
            pc.set_facecolor(col)
            pc.set_alpha(0.5)
        for key in ("cmedians", "cmaxes", "cmins", "cbars"):
            parts[key].set_color(col)
        ax.errorbar(
            [0],
            [nominal_med[k]],
            yerr=[[nominal_med[k] - nominal_lo[k]], [nominal_hi[k] - nominal_med[k]]],
            fmt="D",
            color="#333333",
            capsize=5,
            zorder=5,
            label="Nominal",
        )
        ax.set_xticks([0])
        ax.set_xticklabels([label])
        ax.set_ylabel("Parameter value")
        if k == 0:
            ax.legend(frameon=False, fontsize=9)
    if title:
        fig.suptitle(title, fontsize=10, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_mc_corner(
    nominal_samples, mc_all_samples, theta_labels, out_path, color, title=""
):
    """Nominal posterior (filled) vs MC-pooled posterior (step outline)."""
    if nominal_samples.shape[1] == 1:
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.hist(
            nominal_samples[:, 0],
            bins=50,
            color=color,
            alpha=0.7,
            histtype="stepfilled",
            edgecolor="none",
            label="Nominal",
            density=True,
        )
        ax.hist(
            mc_all_samples[:, 0],
            bins=50,
            color=color,
            histtype="step",
            linestyle="--",
            label="MC pooled",
            density=True,
        )
        ax.set_xlabel(theta_labels[0])
        ax.set_ylabel("Density")
        ax.legend(frameon=False)
        ax.set_title(title or "Nominal vs MC-pooled")
        fig.tight_layout()
    else:
        from matplotlib.lines import Line2D

        fig = corner.corner(
            nominal_samples,
            color=color,
            hist_kwargs={"histtype": "stepfilled", "alpha": 0.6},
            **_corner_kwargs(theta_labels, show_titles=True),
        )
        corner.corner(
            mc_all_samples,
            color=color,
            fig=fig,
            hist_kwargs={"histtype": "step", "linestyle": "--"},
            **_corner_kwargs(theta_labels, show_titles=False),
        )
        handles = [
            Line2D([0], [0], color=color, lw=2, label="Nominal"),
            Line2D([0], [0], color=color, lw=2, ls="--", label="MC pooled"),
        ]
        fig.legend(handles=handles, loc="upper right", frameon=False, fontsize=10)
        if title:
            fig.suptitle(title, fontsize=9, y=1.01)
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_comparison_corner(
    samples_old, samples_young, theta_labels, out_path, title=""
):
    """Old (red, filled) vs young (green, step outline) corner plot."""
    if samples_old.shape[1] == 1:
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.hist(
            samples_old[:, 0],
            bins=50,
            color=_COL_OLD,
            alpha=0.6,
            histtype="stepfilled",
            edgecolor="none",
            label="Old",
            density=True,
        )
        ax.hist(
            samples_young[:, 0],
            bins=50,
            color=_COL_YOUNG,
            histtype="step",
            label="Young",
            density=True,
        )
        ax.set_xlabel(theta_labels[0])
        ax.set_ylabel("Density")
        ax.legend(frameon=False)
        ax.set_title(title or "Old vs young posterior")
        fig.tight_layout()
    else:
        from matplotlib.lines import Line2D

        fig = corner.corner(
            samples_old,
            color=_COL_OLD,
            hist_kwargs={"histtype": "stepfilled", "alpha": 0.5},
            **_corner_kwargs(theta_labels, show_titles=True),
        )
        corner.corner(
            samples_young,
            color=_COL_YOUNG,
            fig=fig,
            hist_kwargs={"histtype": "step"},
            **_corner_kwargs(theta_labels, show_titles=False),
        )
        handles = [
            Line2D([0], [0], color=_COL_OLD, lw=2, label="Old"),
            Line2D([0], [0], color=_COL_YOUNG, lw=2, label="Young"),
        ]
        fig.legend(handles=handles, loc="upper right", frameon=False, fontsize=10)
        if title:
            fig.suptitle(title, fontsize=9, y=1.01)
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_nstars_nplanets(
    n_stars_old, n_planets_old, n_stars_young, n_planets_young, out_path, title=""
):
    """Side-by-side corner plots of (n_stars, n_planets) for old and young."""
    fig = plt.figure(figsize=(12, 5))
    gs = fig.add_gridspec(2, 4, hspace=0.35, wspace=0.35)

    for col_off, nst, npl, color, label in [
        (0, n_stars_old, n_planets_old, _COL_OLD, "Old"),
        (2, n_stars_young, n_planets_young, _COL_YOUNG, "Young"),
    ]:
        ax_top = fig.add_subplot(gs[0, col_off])  # histogram of n_stars
        ax_scat = fig.add_subplot(gs[1, col_off])  # scatter
        ax_right = fig.add_subplot(gs[1, col_off + 1])  # histogram of n_planets
        fig.add_subplot(gs[0, col_off + 1]).set_visible(False)  # blank

        # N stars histogram (top-left)
        ax_top.hist(nst, bins=20, color=color, alpha=0.7, edgecolor="none")
        ax_top.set_xlabel("N stars")
        ax_top.set_ylabel("Count")
        ax_top.set_title(
            f"{label}\nN stars: {nst.mean():.0f} ± {nst.std():.0f}", fontsize=9
        )

        # Scatter (bottom-left)
        ax_scat.scatter(nst, npl, color=color, s=12, alpha=0.6)
        ax_scat.set_xlabel("N stars")
        ax_scat.set_ylabel("N planets")

        # N planets histogram (bottom-right, horizontal)
        ax_right.hist(
            npl,
            bins=20,
            color=color,
            alpha=0.7,
            edgecolor="none",
            orientation="horizontal",
        )
        ax_right.set_xlabel("Count")
        ax_right.set_ylabel("N planets")
        ax_right.set_title(f"N planets: {npl.mean():.0f} ± {npl.std():.0f}", fontsize=9)

    if title:
        fig.suptitle(title, fontsize=9, y=1.01)
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="MC age-cut uncertainty propagation — runs both old and young."
    )
    parser.add_argument("stellar_fname")
    parser.add_argument("comp_fname")
    parser.add_argument("planet_fname")
    parser.add_argument("model_dir")
    parser.add_argument(
        "--age_cut",
        type=float,
        required=True,
        help="Age boundary in same units as age_col.",
    )
    parser.add_argument("--age_col", default="Age")
    parser.add_argument(
        "--age_err_upper_col",
        default="E_Age",
        help="Upper age uncertainty column (Gaussian fallback).",
    )
    parser.add_argument(
        "--age_err_lower_col",
        default="e_Age",
        help="Lower age uncertainty column (Gaussian fallback).",
    )
    parser.add_argument(
        "--age_posterior_dir",
        default=None,
        help=(
            "Directory of per-star age posterior .npz files named "
            "{star_id}_posteriors.npz, each with arrays 'age_x' and 'age_y'. "
            "When supplied, ages are drawn via inverse-CDF sampling of the "
            "posterior PDF.  Stars without a posterior file fall back to the "
            "asymmetric Gaussian if --age_err_upper_col / --age_err_lower_col "
            "are present."
        ),
    )
    parser.add_argument(
        "--posterior_id_col",
        default=None,
        help=(
            "Column in the stellar catalog whose values match the star IDs "
            "used in posterior filenames (default: same as --star_id_col)."
        ),
    )
    parser.add_argument(
        "--teff_min",
        type=float,
        default=None,
        help="Minimum effective temperature (teff column). Stars below this are excluded.",
    )
    parser.add_argument("--star_id_col", default="KIC")
    parser.add_argument("--planet_star_id_col", default=None)
    parser.add_argument("--planet_rad_col", default="corrected_prad")
    parser.add_argument(
        "--planet_label_col",
        default=None,
        help="Column in planet file to filter on (e.g. koi_disposition).",
    )
    parser.add_argument(
        "--planet_label_val",
        default="PC",
        help="Keep only rows where planet_label_col equals this value (default: PC).",
    )
    parser.add_argument("--n_mc", type=int, default=200)
    parser.add_argument("--n_post", type=int, default=1000)
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.planet_star_id_col is None:
        args.planet_star_id_col = args.star_id_col
    if args.posterior_id_col is None:
        args.posterior_id_col = args.star_id_col
    out_dir = args.out_dir or args.model_dir
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # ------------------------------------------------------------------
    # Load config
    # ------------------------------------------------------------------
    config_path = os.path.join(args.model_dir, "config.json")
    if not os.path.exists(config_path):
        sys.exit(f"config.json not found in {args.model_dir}.")
    with open(config_path) as f:
        cfg = json.load(f)

    rp_bin_edges = np.array(cfg["rp_bin_edges"])
    theta_labels = cfg["theta_labels"]
    fixed_params = cfg["fixed_params"]
    cf_depth = cfg["cf_depth"]
    o_dim = cfg["output_dim"]
    summary_cls = cfg["summary_cls"]
    model_name = cfg["model_name"]
    prior_lower = np.array(cfg["prior_lower"])
    prior_upper = np.array(cfg["prior_upper"])
    n_params = len(prior_lower)

    print(f"Model:    {model_name}  |  Parameters: {theta_labels}")
    print(f"Age cut:  {args.age_col} < {args.age_cut} → young,  ≥ {args.age_cut} → old")
    if args.teff_min is not None:
        print(f"Teff cut: teff ≥ {args.teff_min} K")

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    master_df = pd.read_csv(args.stellar_fname, low_memory=False)
    completeness, c_pers, c_radii = load_completeness(args.comp_fname)
    n_stars_total = len(master_df)
    planet_df = pd.read_csv(args.planet_fname, low_memory=False)
    if args.planet_label_col is not None:
        if args.planet_label_col not in planet_df.columns:
            sys.exit(
                f"Column '{args.planet_label_col}' not found in planet file.\n"
                f"Available columns: {list(planet_df.columns)}"
            )
        n_before = len(planet_df)
        planet_df = planet_df[
            planet_df[args.planet_label_col] == args.planet_label_val
        ].copy()
        print(
            f"Planet label filter: kept {len(planet_df)}/{n_before} rows "
            f"where {args.planet_label_col} == '{args.planet_label_val}'"
        )
    print(
        f"Master catalog: {n_stars_total} stars  |  Completeness: {completeness.shape}"
    )

    if args.age_col not in master_df.columns:
        sys.exit(f"Column '{args.age_col}' not found in stellar catalog.")

    # When using posterior files, error columns are optional (used as fallback).
    # Without posterior files, error columns are required.
    use_posteriors = args.age_posterior_dir is not None
    if not use_posteriors:
        for col in [args.age_err_upper_col, args.age_err_lower_col]:
            if col not in master_df.columns:
                sys.exit(
                    f"Column '{col}' not found in stellar catalog. "
                    "Provide --age_posterior_dir or check column names."
                )

    # Load per-star age posteriors if a directory is provided
    age_posteriors: dict = {}
    if use_posteriors:
        if not os.path.isdir(args.age_posterior_dir):
            sys.exit(f"--age_posterior_dir not found: {args.age_posterior_dir}")
        star_ids = master_df[args.posterior_id_col].values
        age_posteriors = load_age_posteriors(args.age_posterior_dir, star_ids)

    if args.teff_min is not None:
        if "teff" not in master_df.columns:
            sys.exit("Column 'teff' not found in stellar catalog.")
        n_before = len(master_df)
        master_df = master_df[master_df["teff"] >= args.teff_min].copy()
        print(
            f"Teff cut: kept {len(master_df)}/{n_before} stars with teff ≥ {args.teff_min} K"
        )

    # ------------------------------------------------------------------
    # Build simulator + workflow (loaded once)
    # ------------------------------------------------------------------
    sim = ExoplanetSimulator(
        n_stars_total, completeness, c_radii, c_pers, rp_bin_edges, **fixed_params
    )
    planet_shape = len(rp_bin_edges) - 1
    comp_shape = (len(c_pers), len(c_radii))
    summary_kwargs = dict(
        planet_rad_bins=rp_bin_edges,
        comp_rad_bins=c_radii,
        planet_shape=planet_shape,
        comp_shape=comp_shape,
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
    inference_net = bf.networks.CouplingFlow(depth=cf_depth, transform="affine")

    def _dummy_prior():
        return dict(theta=np.random.uniform(prior_lower, prior_upper))

    def _dummy_meta():
        return dict(context=np.packbits(np.zeros(n_stars_total, dtype=bool)))

    def _dummy_likelihood(theta, context):
        h, ac, sc, ns = sim(theta, context.flatten())
        return dict(
            x_planets=h.flatten(),
            x_comp=ac.flatten(),
            x_comp_std=sc.flatten(),
            n_stars=ns,
            n_planets=int(h.sum()),
        )

    workflow = bf.BasicWorkflow(
        simulator=bf.make_simulator([_dummy_prior, _dummy_meta, _dummy_likelihood]),
        adapter=adapter,
        inference_network=inference_net,
        summary_network=summary_net,
        standardize="inference_variables",
    )

    model_path = os.path.join(args.model_dir, "model.keras")
    if not os.path.exists(model_path):
        sys.exit(f"model.keras not found in {args.model_dir}")

    avg_comp_dummy = np.mean(completeness, axis=0)
    std_comp_dummy = np.std(completeness, axis=0)
    _dummy_batch = {
        "theta": np.zeros((1, n_params), dtype=np.float64),
        "context": np.packbits(np.zeros(n_stars_total, dtype=bool))[np.newaxis],
        "x_planets": np.zeros((1, planet_shape), dtype=np.float64),
        "x_comp": avg_comp_dummy.flatten()[np.newaxis].astype(np.float64),
        "x_comp_std": std_comp_dummy.flatten()[np.newaxis].astype(np.float64),
        "n_stars": np.array([[1.0]]),
        "n_planets": np.array([[0.0]]),
    }
    adapted = workflow.approximator.adapter(_dummy_batch, strict=True)
    workflow.approximator.build(
        {k: tf.TensorShape(v.shape) for k, v in adapted.items()}
    )
    workflow.approximator.load_weights(model_path)
    print(f"Loaded weights from {model_path}")

    # ------------------------------------------------------------------
    # Helper: build observation + sample posterior for one stellar subset
    # ------------------------------------------------------------------
    def _run_one(stellar_sub):
        if len(stellar_sub) == 0:
            return None, 0, 0
        comp_sub = completeness[stellar_sub.index.values]
        planet_hist, avg_comp, std_comp, n_stars, context = build_observation(
            stellar_sub,
            planet_df,
            comp_sub,
            n_stars_total,
            rp_bin_edges,
            args.star_id_col,
            args.planet_rad_col,
            args.planet_star_id_col,
        )
        obs = {
            "theta": np.zeros((1, n_params), dtype=np.float64),
            "context": context[np.newaxis],
            "x_planets": planet_hist.flatten()[np.newaxis].astype(np.float64),
            "x_comp": avg_comp.flatten()[np.newaxis].astype(np.float64),
            "x_comp_std": std_comp.flatten()[np.newaxis].astype(np.float64),
            "n_stars": np.array([[float(n_stars)]]),
            "n_planets": np.array([[float(planet_hist.sum())]]),
        }
        result = workflow.sample(conditions=obs, num_samples=args.n_post)
        samples = np.array(result["theta"]).reshape(args.n_post, n_params)
        return samples, int(n_stars), int(planet_hist.sum())

    def _split(ages):
        young_mask = ages < args.age_cut
        return master_df[young_mask], master_df[~young_mask]

    # ------------------------------------------------------------------
    # Nominal inference (unperturbed ages)
    # ------------------------------------------------------------------
    print("\nNominal inference (unperturbed ages)...", flush=True)
    nominal_ages = master_df[args.age_col].values.astype(float)
    nom_young_df, nom_old_df = _split(nominal_ages)
    nom_samples_young, nom_nst_y, nom_npl_y = _run_one(nom_young_df)
    nom_samples_old, nom_nst_o, nom_npl_o = _run_one(nom_old_df)
    print(f"  Young: {nom_nst_y} stars, {nom_npl_y} planets")
    print(f"  Old:   {nom_nst_o} stars, {nom_npl_o} planets")

    if nom_samples_young is None or nom_samples_old is None:
        sys.exit("Nominal subsample is empty for one side — check --age_cut.")

    # ------------------------------------------------------------------
    # MC loop
    # ------------------------------------------------------------------
    print(f"\nRunning {args.n_mc} MC draws...", flush=True)
    mc_old, mc_young = [], []
    mc_nst_old, mc_npl_old = [], []
    mc_nst_young, mc_npl_young = [], []

    for i in range(args.n_mc):
        if i % 20 == 0:
            print(f"  draw {i}/{args.n_mc}...", flush=True)
        if use_posteriors:
            perturbed = perturb_ages_from_posteriors(
                master_df,
                args.posterior_id_col,
                age_posteriors,
                rng,
                fallback_age_col=args.age_col,
                fallback_upper_col=args.age_err_upper_col,
                fallback_lower_col=args.age_err_lower_col,
            )
        else:
            perturbed = perturb_ages(
                master_df,
                args.age_col,
                args.age_err_upper_col,
                args.age_err_lower_col,
                rng,
            )
        young_df, old_df = _split(perturbed)

        s_old, nst_o, npl_o = _run_one(old_df)
        s_young, nst_y, npl_y = _run_one(young_df)

        if s_old is not None:
            mc_old.append(s_old)
            mc_nst_old.append(nst_o)
            mc_npl_old.append(npl_o)
        if s_young is not None:
            mc_young.append(s_young)
            mc_nst_young.append(nst_y)
            mc_npl_young.append(npl_y)

    mc_old = np.stack(mc_old)  # (n_mc, n_post, n_params)
    mc_young = np.stack(mc_young)
    mc_nst_old = np.array(mc_nst_old)
    mc_npl_old = np.array(mc_npl_old)
    mc_nst_young = np.array(mc_nst_young)
    mc_npl_young = np.array(mc_npl_young)
    print(f"Completed {len(mc_old)} draws.")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    for side, mc_s, nom_s, nst, npl in [
        ("old", mc_old, nom_samples_old, mc_nst_old, mc_npl_old),
        ("young", mc_young, nom_samples_young, mc_nst_young, mc_npl_young),
    ]:
        mc_med = np.median(mc_s, axis=1)
        nom_med = np.median(nom_s, axis=0)
        nom_lo = np.percentile(nom_s, 16, axis=0)
        nom_hi = np.percentile(nom_s, 84, axis=0)
        print(
            f"\n{side.upper()}  n_stars={nst.mean():.0f}±{nst.std():.0f}  "
            f"n_planets={npl.mean():.1f}±{npl.std():.1f}"
        )
        print(
            f"  {'':15s}  {'nominal 50%':>12}  {'nominal 68%':>14}  "
            f"{'MC median':>10}  {'MC spread':>10}"
        )
        for k, label in enumerate(theta_labels):
            nm = nom_med[k]
            nl = nom_med[k] - nom_lo[k]
            nh = nom_hi[k] - nom_med[k]
            mm = np.median(mc_med[:, k])
            ms = mc_med[:, k].std()
            print(
                f"  {label:15s}  {nm:12.4f}  -{nl:.4f}/+{nh:.4f}  {mm:10.4f}  {ms:10.4f}"
            )

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    for side, mc_s, nom_s, nst, npl, nom_nst, nom_npl in [
        ("old", mc_old, nom_samples_old, mc_nst_old, mc_npl_old, nom_nst_o, nom_npl_o),
        (
            "young",
            mc_young,
            nom_samples_young,
            mc_nst_young,
            mc_npl_young,
            nom_nst_y,
            nom_npl_y,
        ),
    ]:
        path = os.path.join(out_dir, f"mc_samples_{side}.npz")
        np.savez(
            path,
            mc_samples=mc_s,
            nominal_samples=nom_s,
            theta_labels=theta_labels,
            mc_n_stars=nst,
            mc_n_planets=npl,
            nominal_n_stars=nom_nst,
            nominal_n_planets=nom_npl,
            age_cut=args.age_cut,
        )
        print(f"Saved {path}")

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------
    teff_str = f"  teff≥{args.teff_min:.0f}" if args.teff_min is not None else ""
    base_title = f"{model_name}  age_cut={args.age_cut}{teff_str}  n_mc={len(mc_old)}"

    for side, mc_s, nom_s, col in [
        ("old", mc_old, nom_samples_old, _COL_OLD),
        ("young", mc_young, nom_samples_young, _COL_YOUNG),
    ]:
        mc_med = np.median(mc_s, axis=1)
        mc_lo = np.percentile(mc_s, 16, axis=1)
        mc_hi = np.percentile(mc_s, 84, axis=1)
        nom_med = np.median(nom_s, axis=0)
        nom_lo = np.percentile(nom_s, 16, axis=0)
        nom_hi = np.percentile(nom_s, 84, axis=0)

        plot_mc_posteriors(
            mc_med,
            mc_lo,
            mc_hi,
            nom_med,
            nom_lo,
            nom_hi,
            theta_labels,
            os.path.join(out_dir, f"mc_posteriors_{side}.png"),
            title=f"{base_title}  [{side}]",
        )
        plot_mc_corner(
            nom_s,
            mc_s.reshape(-1, n_params),
            theta_labels,
            os.path.join(out_dir, f"mc_corner_{side}.png"),
            color=col,
            title=f"{base_title}  [{side}]",
        )

    plot_comparison_corner(
        nom_samples_old,
        nom_samples_young,
        theta_labels,
        os.path.join(out_dir, "mc_comparison_corner_nominal.png"),
        title=f"{base_title}  [nominal]",
    )
    plot_comparison_corner(
        mc_old.reshape(-1, n_params),
        mc_young.reshape(-1, n_params),
        theta_labels,
        os.path.join(out_dir, "mc_comparison_corner_mc.png"),
        title=f"{base_title}  [MC pooled]",
    )

    plot_nstars_nplanets(
        mc_nst_old,
        mc_npl_old,
        mc_nst_young,
        mc_npl_young,
        os.path.join(out_dir, "mc_nstars_nplanets.png"),
        title=base_title,
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
