"""
Run inference on real planet/star data using a trained BayesFlow model.

Usage
-----
    python infer.py <stellar_fname> <comp_fname> <planet_fname> <model_dir>
                    [--star_id_col KIC]
                    [--planet_rad_col koi_prad]
                    [--subsample_fname path/to/subsample.csv]
                    [--subsample_id_col KIC]
                    [--n_post 2000]
                    [--n_ppc 500]
                    [--out_dir <model_dir>]

Positional arguments
--------------------
stellar_fname   CSV of master stellar catalog (same file used for training).
comp_fname      FITS completeness cube (same file used for training).
planet_fname    CSV of detected planets.  Must have a column that identifies
                the host star (matched against the stellar catalog).
model_dir       Directory produced by train.py (contains model.keras and
                config.json).

Optional arguments
------------------
--star_id_col       Column name for the stellar ID in stellar_fname (default: KIC).
--planet_rad_col    Column name for planet radius in planet_fname (default: koi_prad).
--subsample_fname   CSV of the stellar subsample to analyse.  If omitted, the full
                    stellar catalog is used.
--subsample_id_col  Column for the stellar ID in subsample_fname (default: KIC).
--n_post            Number of posterior draws (default: 2000).
--n_ppc             Number of PPC forward simulations (default: 500).
--out_dir           Directory to write output files (default: model_dir).

Outputs
-------
posterior_samples.npz   Raw posterior draws, shape (n_post, n_params).
posterior.png           Histogram / corner plot of the posterior.
ppc.png                 Posterior predictive check — observed histogram vs
                        simulated band.
"""

import argparse
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import corner
from astropy.io import fits

# ---------------------------------------------------------------------------
# Thread / backend configuration (must come before keras/tensorflow imports)
# ---------------------------------------------------------------------------
num_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))

os.environ["OMP_NUM_THREADS"] = str(num_cpus)
os.environ["MKL_NUM_THREADS"] = str(num_cpus)
os.environ["OPENBLAS_NUM_THREADS"] = str(num_cpus)
os.environ["VECLIB_MAXIMUM_THREADS"] = str(num_cpus)
os.environ["NUMEXPR_NUM_THREADS"] = str(num_cpus)
os.environ["TF_NUM_INTRAOP_THREADS"] = str(num_cpus)
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

if "KERAS_BACKEND" not in os.environ:
    os.environ["KERAS_BACKEND"] = "tensorflow"

import tensorflow as tf  # noqa: E402
import bayesflow as bf  # noqa: E402

from sbiocc.summary_network import SummaryEncoderDense, SummaryEncoderGap  # noqa: E402
from sbiocc.exoplanet_simulator import ExoplanetSimulator  # noqa: E402

_NPG = ["#E64B35", "#4DBBD5", "#00A087", "#3C5488"]


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------


def load_completeness(comp_fname: str):
    hdulist = fits.open(comp_fname)
    probtot = np.transpose(hdulist[0].data, axes=(0, 2, 1))
    hdr = hdulist[0].header
    c_pers = np.geomspace(hdr["MINPER"], hdr["MAXPER"], hdr["NPER"])
    c_radii = np.geomspace(hdr["MINRP"], hdr["MAXRP"], hdr["NRP"])
    probtot[probtot < 1e-6] = 1e-6
    return probtot, c_pers, c_radii


def build_observation(
    stellar_df: pd.DataFrame,
    planet_df: pd.DataFrame,
    comp_sub: np.ndarray,
    n_stars_total: int,
    rp_bin_edges: np.ndarray,
    star_id_col: str,
    planet_rad_col: str,
    planet_star_id_col: str,
):
    """Build the summary vector for the observed subsample.

    Parameters
    ----------
    comp_sub      : completeness rows for the subsample only, shape (n_sub, n_per, n_rp)
    n_stars_total : total rows in the master catalog (= full completeness cube size)

    Returns
    -------
    planet_hist : ndarray, shape (n_bins,)
    avg_comp    : ndarray, shape (n_per, n_rp)  — mean completeness over subsample
    std_comp    : ndarray, shape (n_per, n_rp)  — std of completeness over subsample
    n_stars     : int
    context     : ndarray of uint8, packed boolean mask over full catalog
    """
    star_ids_in_sample = set(stellar_df[star_id_col].astype(str))
    n_stars = len(stellar_df)

    # Average completeness computed over the subsample rows
    avg_comp = np.mean(comp_sub, axis=0)
    std_comp = np.std(comp_sub, axis=0)

    # Planet radii for planets whose host is in the subsample
    mask = planet_df[planet_star_id_col].astype(str).isin(star_ids_in_sample)
    radii = planet_df.loc[mask, planet_rad_col].dropna().values.astype(float)

    planet_hist, _ = np.histogram(radii, bins=rp_bin_edges)

    # Build context mask over the full master catalog (size = n_stars_total)
    master_positions = stellar_df.index.values  # row positions in master_df
    c = np.zeros(n_stars_total, dtype=bool)
    c[master_positions] = True
    context = np.packbits(c)

    return planet_hist, avg_comp, std_comp, n_stars, context


# ---------------------------------------------------------------------------
# Posterior plotting
# ---------------------------------------------------------------------------


def plot_posterior(
    post_samples: np.ndarray,
    theta_labels: list,
    out_path: str,
    title: str = "",
) -> None:
    n_params = post_samples.shape[1]
    if n_params == 1:
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.hist(
            post_samples[:, 0], bins=50, color=_NPG[0], alpha=0.85, edgecolor="none"
        )
        ax.set_xlabel(theta_labels[0])
        ax.set_ylabel("Count")
        ax.set_title(title or "Posterior")
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
    else:
        fig = corner.corner(
            post_samples,
            labels=theta_labels,
            show_titles=True,
            title_kwargs={"fontsize": 10},
            label_kwargs={"fontsize": 10},
            quantiles=[0.16, 0.5, 0.84],
        )
        if title:
            fig.suptitle(title, fontsize=9, y=1.01)
        fig.savefig(out_path, bbox_inches="tight", dpi=150)
        plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Posterior predictive check
# ---------------------------------------------------------------------------


def run_ppc(
    post_samples: np.ndarray,
    sim: ExoplanetSimulator,
    context: np.ndarray,
    n_ppc: int,
) -> np.ndarray:
    """Draw n_ppc simulated histograms from the posterior predictive.

    Randomly selects n_ppc posterior draws, runs the simulator for each,
    and returns the array of simulated histograms.

    Returns
    -------
    ppc_hists : ndarray, shape (n_ppc, n_bins)
    """
    n_post = len(post_samples)
    indices = np.random.choice(n_post, size=n_ppc, replace=(n_ppc > n_post))
    ppc_hists = []
    for k, idx in enumerate(indices):
        if k % 50 == 0:
            print(f"  PPC {k}/{n_ppc}...", flush=True)
        theta = post_samples[idx]
        hist, _, _, _ = sim(theta, context.flatten())
        ppc_hists.append(hist.flatten())
    return np.array(ppc_hists)


def plot_ppc(
    planet_hist: np.ndarray,
    ppc_hists: np.ndarray,
    rp_bin_edges: np.ndarray,
    out_path: str,
    title: str = "",
) -> None:
    lo68 = np.percentile(ppc_hists, 16, axis=0)
    hi68 = np.percentile(ppc_hists, 84, axis=0)
    lo95 = np.percentile(ppc_hists, 2.5, axis=0)
    hi95 = np.percentile(ppc_hists, 97.5, axis=0)
    med = np.median(ppc_hists, axis=0)

    # Expand each per-bin array to step-function format so fill_between produces
    # horizontal bars rather than a diagonal smear between bin centres.
    def _step(vals):
        x = np.concatenate(
            [[rp_bin_edges[0]], np.repeat(rp_bin_edges[1:-1], 2), [rp_bin_edges[-1]]]
        )
        y = np.repeat(vals, 2)
        return x, y

    x_step, _ = _step(med)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.fill_between(
        x_step,
        _step(lo95)[1],
        _step(hi95)[1],
        alpha=0.18,
        color=_NPG[1],
        label="95% PPC",
    )
    ax.fill_between(
        x_step,
        _step(lo68)[1],
        _step(hi68)[1],
        alpha=0.40,
        color=_NPG[1],
        label="68% PPC",
    )
    ax.plot(x_step, _step(med)[1], color=_NPG[1], lw=1.8, label="PPC median")
    ax.step(
        rp_bin_edges,
        np.append(planet_hist, planet_hist[-1]),
        where="post",
        color=_NPG[0],
        lw=2.0,
        label="Observed",
    )
    ax.set_xscale("log")
    ax.set_xlabel(r"Planet radius ($R_\oplus$)")
    ax.set_ylabel("Count")
    ax.legend(frameon=False)
    ax.set_title(title or "Posterior predictive check")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Two-sample comparison plots
# ---------------------------------------------------------------------------


def plot_comparison_corner(
    samples1: np.ndarray,
    samples2: np.ndarray,
    theta_labels: list,
    label1: str,
    label2: str,
    out_path: str,
    title: str = "",
) -> None:
    """Overlay two posteriors on the same corner plot."""
    color1, color2 = _NPG[0], _NPG[2]
    kwargs = dict(
        labels=theta_labels,
        label_kwargs={"fontsize": 10},
        quantiles=[0.16, 0.5, 0.84],
        show_titles=False,
    )
    if samples1.shape[1] == 1:
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.hist(
            samples1[:, 0],
            bins=50,
            color=color1,
            alpha=0.6,
            edgecolor="none",
            label=label1,
        )
        ax.hist(
            samples2[:, 0],
            bins=50,
            color=color2,
            alpha=0.6,
            edgecolor="none",
            label=label2,
        )
        ax.set_xlabel(theta_labels[0])
        ax.set_ylabel("Count")
        ax.legend(frameon=False)
        ax.set_title(title or "Posterior comparison")
        fig.tight_layout()
    else:
        fig = corner.corner(samples1, color=color1, **kwargs)
        corner.corner(samples2, color=color2, fig=fig, **kwargs)
        # manual legend via proxy artists
        from matplotlib.lines import Line2D

        handles = [
            Line2D([0], [0], color=color1, lw=2, label=label1),
            Line2D([0], [0], color=color2, lw=2, label=label2),
        ]
        fig.legend(handles=handles, loc="upper right", frameon=False, fontsize=10)
        if title:
            fig.suptitle(title, fontsize=9, y=1.01)
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_comparison_ppc(
    hist1: np.ndarray,
    hist2: np.ndarray,
    ppc1: np.ndarray,
    ppc2: np.ndarray,
    rp_bin_edges: np.ndarray,
    label1: str,
    label2: str,
    out_path: str,
    title: str = "",
) -> None:
    """Two observed histograms + two PPC bands on one axes."""
    color1, color2 = _NPG[0], _NPG[2]

    def _step(vals):
        x = np.concatenate(
            [[rp_bin_edges[0]], np.repeat(rp_bin_edges[1:-1], 2), [rp_bin_edges[-1]]]
        )
        y = np.repeat(vals, 2)
        return x, y

    def _ppc_band(ppc_hists, color, label_prefix):
        lo68 = np.percentile(ppc_hists, 16, axis=0)
        hi68 = np.percentile(ppc_hists, 84, axis=0)
        med = np.median(ppc_hists, axis=0)
        x, _ = _step(med)
        ax.fill_between(
            x,
            _step(lo68)[1],
            _step(hi68)[1],
            alpha=0.25,
            color=color,
            label=f"{label_prefix} 68% PPC",
        )
        ax.plot(x, _step(med)[1], color=color, lw=1.4, ls="--")

    fig, ax = plt.subplots(figsize=(7, 4))
    _ppc_band(ppc1, color1, label1)
    _ppc_band(ppc2, color2, label2)
    ax.step(
        rp_bin_edges,
        np.append(hist1, hist1[-1]),
        where="post",
        color=color1,
        lw=2.0,
        label=f"{label1} observed",
    )
    ax.step(
        rp_bin_edges,
        np.append(hist2, hist2[-1]),
        where="post",
        color=color2,
        lw=2.0,
        label=f"{label2} observed",
    )
    ax.set_xscale("log")
    ax.set_xlabel(r"Planet radius ($R_\oplus$)")
    ax.set_ylabel("Count")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(title or "PPC comparison")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Inference on real planet data.")
    parser.add_argument("stellar_fname")
    parser.add_argument("comp_fname")
    parser.add_argument("planet_fname")
    parser.add_argument("model_dir")
    parser.add_argument("--star_id_col", default="KIC")
    parser.add_argument("--planet_rad_col", default="koi_prad")
    parser.add_argument(
        "--planet_star_id_col",
        default=None,
        help="Column in planet CSV that identifies the host star "
        "(default: same as --star_id_col).",
    )
    parser.add_argument("--subsample_fname", default=None)
    parser.add_argument(
        "--subsample_id_col",
        default=None,
        help="Stellar ID column in subsample_fname "
        "(default: same as --star_id_col).",
    )
    parser.add_argument("--n_post", type=int, default=2000)
    parser.add_argument("--n_ppc", type=int, default=500)
    parser.add_argument("--out_dir", default=None)
    # --- second sample (optional) ---
    parser.add_argument(
        "--subsample_fname2",
        default=None,
        help="Second stellar subsample CSV for comparison.",
    )
    parser.add_argument(
        "--planet_fname2",
        default=None,
        help="Planet CSV for sample 2 (default: same as planet_fname).",
    )
    parser.add_argument(
        "--planet_star_id_col2",
        default=None,
        help="Host star ID column in planet_fname2 "
        "(default: same as --planet_star_id_col).",
    )
    parser.add_argument("--label1", default="Sample 1")
    parser.add_argument("--label2", default="Sample 2")
    args = parser.parse_args()

    if args.planet_star_id_col is None:
        args.planet_star_id_col = args.star_id_col
    if args.subsample_id_col is None:
        args.subsample_id_col = args.star_id_col
    if args.planet_star_id_col2 is None:
        args.planet_star_id_col2 = args.planet_star_id_col
    if args.planet_fname2 is None:
        args.planet_fname2 = args.planet_fname
    out_dir = args.out_dir or args.model_dir
    os.makedirs(out_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Load config saved by train.py
    # ------------------------------------------------------------------
    config_path = os.path.join(args.model_dir, "config.json")
    if not os.path.exists(config_path):
        sys.exit(
            f"config.json not found in {args.model_dir}. "
            "Re-run train.py with the latest code to generate it."
        )
    with open(config_path) as f:
        cfg = json.load(f)

    rp_bin_edges = np.array(cfg["rp_bin_edges"])
    theta_labels = cfg["theta_labels"]
    fixed_params = cfg["fixed_params"]
    cf_depth = cfg["cf_depth"]
    o_dim = cfg["output_dim"]
    summary_cls = cfg["summary_cls"]
    model_name = cfg["model_name"]

    print(f"Model:        {model_name}")
    print(f"Parameters:   {theta_labels}")
    print(f"Fixed params: {fixed_params}")

    # ------------------------------------------------------------------
    # Load stellar catalog and completeness
    # ------------------------------------------------------------------
    master_df = pd.read_csv(args.stellar_fname)
    completeness, c_pers, c_radii = load_completeness(args.comp_fname)
    n_stars_total = len(master_df)
    print(f"Master catalog: {n_stars_total} stars")
    print(f"Completeness cube: {completeness.shape}")

    # ------------------------------------------------------------------
    # Select subsample
    # ------------------------------------------------------------------
    if args.subsample_fname is not None:
        sub_df = pd.read_csv(args.subsample_fname)
        sub_ids = set(sub_df[args.subsample_id_col].astype(str))
        stellar_df = master_df[
            master_df[args.star_id_col].astype(str).isin(sub_ids)
        ].copy()
        # completeness rows matching the subsample
        comp_sub = completeness[stellar_df.index.values]
        print(
            f"Subsample: {len(stellar_df)} stars (matched from {len(sub_df)} requested)"
        )
    else:
        stellar_df = master_df.copy()
        comp_sub = completeness
        print("Using full master catalog as subsample.")

    n_stars = len(stellar_df)
    if n_stars == 0:
        sys.exit("No stars matched. Check --star_id_col and --subsample_id_col.")

    # ------------------------------------------------------------------
    # Build observation
    # ------------------------------------------------------------------
    planet_df = pd.read_csv(args.planet_fname)
    planet_hist, avg_comp, std_comp, n_stars_out, context = build_observation(
        stellar_df,
        planet_df,
        comp_sub,
        n_stars_total,
        rp_bin_edges,
        args.star_id_col,
        args.planet_rad_col,
        args.planet_star_id_col,
    )

    n_planets = int(planet_hist.sum())
    print(f"N stars in sample:    {n_stars_out}")
    print(f"N detected planets:   {n_planets}")
    print(f"Planet histogram:     {planet_hist}")

    # ------------------------------------------------------------------
    # Build simulator (needed for PPC and context mask)
    # ------------------------------------------------------------------
    sim = ExoplanetSimulator(
        n_stars_total,
        completeness,
        c_radii,
        c_pers,
        rp_bin_edges,
        **fixed_params,
    )

    # ------------------------------------------------------------------
    # Rebuild workflow and load trained weights
    # ------------------------------------------------------------------
    planet_shape = len(rp_bin_edges) - 1
    comp_shape = (len(c_pers), len(c_radii))
    summary_kwargs = dict(
        planet_rad_bins=rp_bin_edges,
        comp_rad_bins=c_radii,
        planet_shape=planet_shape,
        comp_shape=comp_shape,
        output_dim=o_dim,
    )
    if summary_cls == "gap":
        summary_net = SummaryEncoderGap(**summary_kwargs)
    else:
        summary_net = SummaryEncoderDense(**summary_kwargs)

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

    # We need a minimal simulator for BasicWorkflow; the prior_fn is only used
    # for shape inference, not for sampling during infer.py.
    prior_lower = np.array(cfg["prior_lower"])
    prior_upper = np.array(cfg["prior_upper"])

    def _dummy_prior():
        return dict(theta=np.random.uniform(prior_lower, prior_upper))

    def _dummy_meta():
        c = np.zeros(n_stars_total, dtype=bool)
        c[stellar_df.index.values] = True
        return dict(context=np.packbits(c))

    def _dummy_likelihood(theta, context):
        h, ac, sc, ns = sim(theta, context.flatten())
        return dict(
            x_planets=h.flatten(),
            x_comp=ac.flatten(),
            x_comp_std=sc.flatten(),
            n_stars=ns,
            n_planets=int(h.sum()),
        )

    dummy_simulator = bf.make_simulator([_dummy_prior, _dummy_meta, _dummy_likelihood])

    workflow = bf.BasicWorkflow(
        simulator=dummy_simulator,
        adapter=adapter,
        inference_network=inference_net,
        summary_network=summary_net,
        standardize="inference_variables",
    )

    # Warm up the workflow (builds weights) then load saved model
    model_path = os.path.join(args.model_dir, "model.keras")
    if not os.path.exists(model_path):
        sys.exit(f"model.keras not found in {args.model_dir}")

    # Build the Keras model before loading weights.
    # Run the adapter with strict=True to get adapted shapes, then call
    # approximator.build() explicitly so Keras knows the summary_variables
    # shape before load_weights is called.
    _dummy_batch = {
        "theta": np.zeros((1, len(prior_lower)), dtype=np.float64),
        "context": np.packbits(np.zeros(n_stars_total, dtype=bool))[np.newaxis],
        "x_planets": np.zeros((1, planet_shape), dtype=np.float64),
        "x_comp": avg_comp.flatten()[np.newaxis].astype(np.float64),
        "x_comp_std": std_comp.flatten()[np.newaxis].astype(np.float64),
        "n_stars": np.array([[float(n_stars_out)]]),
        "n_planets": np.array([[float(n_planets)]]),
    }
    adapted = workflow.approximator.adapter(_dummy_batch, strict=True)
    workflow.approximator.build(
        {k: tf.TensorShape(v.shape) for k, v in adapted.items()}
    )
    workflow.approximator.load_weights(model_path)
    print(f"Loaded weights from {model_path}")

    # ------------------------------------------------------------------
    # Run posterior inference
    # ------------------------------------------------------------------
    observation = {
        "theta": np.zeros((1, len(prior_lower)), dtype=np.float64),  # placeholder
        "context": context[np.newaxis],
        "x_planets": planet_hist.flatten()[np.newaxis].astype(np.float64),
        "x_comp": avg_comp.flatten()[np.newaxis].astype(np.float64),
        "x_comp_std": std_comp.flatten()[np.newaxis].astype(np.float64),
        "n_stars": np.array([[float(n_stars_out)]]),
        "n_planets": np.array([[float(n_planets)]]),
    }

    print(f"Sampling {args.n_post} posterior draws...", flush=True)
    result = workflow.sample(conditions=observation, num_samples=args.n_post)
    post_samples = np.array(result["theta"]).reshape(args.n_post, len(prior_lower))

    # ------------------------------------------------------------------
    # Summary statistics
    # ------------------------------------------------------------------
    print("\nPosterior summary:")
    print(f"  {'Parameter':15s}  {'16%':>8}  {'50%':>8}  {'84%':>8}")
    print("  " + "-" * 45)
    for k, label in enumerate(theta_labels):
        lo, med, hi = np.percentile(post_samples[:, k], [16, 50, 84])
        print(f"  {label:15s}  {lo:8.4f}  {med:8.4f}  {hi:8.4f}")

    # ------------------------------------------------------------------
    # Save samples
    # ------------------------------------------------------------------
    npz_path = os.path.join(out_dir, "posterior_samples.npz")
    np.savez(
        npz_path,
        post_samples=post_samples,
        theta_labels=theta_labels,
        planet_hist=planet_hist,
        rp_bin_edges=rp_bin_edges,
        n_stars=n_stars_out,
        n_planets=n_planets,
    )
    print(f"Saved {npz_path}")

    # ------------------------------------------------------------------
    # Posterior plot
    # ------------------------------------------------------------------
    title = f"{model_name}  n_stars={n_stars_out}  n_planets={n_planets}"
    plot_posterior(
        post_samples,
        theta_labels,
        os.path.join(out_dir, "posterior.png"),
        title=title,
    )

    # ------------------------------------------------------------------
    # Posterior predictive check
    # ------------------------------------------------------------------
    # For the PPC we need the context over the full master catalog so the
    # simulator selects the right completeness rows.
    c_full = np.zeros(n_stars_total, dtype=bool)
    c_full[stellar_df.index.values] = True
    context_ppc = np.packbits(c_full)

    print(f"\nRunning {args.n_ppc} PPC simulations...", flush=True)
    ppc_hists = run_ppc(post_samples, sim, context_ppc, args.n_ppc)

    plot_ppc(
        planet_hist,
        ppc_hists,
        rp_bin_edges,
        os.path.join(out_dir, "ppc.png"),
        title=title,
    )

    # ------------------------------------------------------------------
    # Optional second sample + comparison plots
    # ------------------------------------------------------------------
    if args.subsample_fname2 is not None:
        print(f"\n--- Processing second sample ({args.label2}) ---", flush=True)

        sub_df2 = pd.read_csv(args.subsample_fname2, low_memory=False)
        sub_ids2 = set(sub_df2[args.subsample_id_col].astype(str))
        stellar_df2 = master_df[
            master_df[args.star_id_col].astype(str).isin(sub_ids2)
        ].copy()
        comp_sub2 = completeness[stellar_df2.index.values]
        print(
            f"Sample 2: {len(stellar_df2)} stars matched from {len(sub_df2)} requested"
        )

        if len(stellar_df2) == 0:
            print("WARNING: no stars matched for sample 2 — skipping comparison.")
        else:
            planet_df2 = pd.read_csv(args.planet_fname2, low_memory=False)
            planet_hist2, avg_comp2, std_comp2, n_stars2, context2 = build_observation(
                stellar_df2,
                planet_df2,
                comp_sub2,
                n_stars_total,
                rp_bin_edges,
                args.star_id_col,
                args.planet_rad_col,
                args.planet_star_id_col2,
            )
            n_planets2 = int(planet_hist2.sum())
            print(f"N stars: {n_stars2}  N planets: {n_planets2}")
            print(f"Planet histogram: {planet_hist2}")

            obs2 = {
                "theta": np.zeros((1, len(prior_lower)), dtype=np.float64),
                "context": context2[np.newaxis],
                "x_planets": planet_hist2.flatten()[np.newaxis].astype(np.float64),
                "x_comp": avg_comp2.flatten()[np.newaxis].astype(np.float64),
                "x_comp_std": std_comp2.flatten()[np.newaxis].astype(np.float64),
                "n_stars": np.array([[float(n_stars2)]]),
                "n_planets": np.array([[float(n_planets2)]]),
            }
            print(f"Sampling {args.n_post} posterior draws for sample 2...", flush=True)
            result2 = workflow.sample(conditions=obs2, num_samples=args.n_post)
            post_samples2 = np.array(result2["theta"]).reshape(
                args.n_post, len(prior_lower)
            )

            print(f"\nPosterior summary ({args.label2}):")
            print(f"  {'Parameter':15s}  {'16%':>8}  {'50%':>8}  {'84%':>8}")
            print("  " + "-" * 45)
            for k, label in enumerate(theta_labels):
                lo, med, hi = np.percentile(post_samples2[:, k], [16, 50, 84])
                print(f"  {label:15s}  {lo:8.4f}  {med:8.4f}  {hi:8.4f}")

            np.savez(
                os.path.join(out_dir, "posterior_samples_2.npz"),
                post_samples=post_samples2,
                theta_labels=theta_labels,
                planet_hist=planet_hist2,
                rp_bin_edges=rp_bin_edges,
                n_stars=n_stars2,
                n_planets=n_planets2,
            )

            comp_title = (
                f"{model_name}  "
                f"{args.label1}: n={n_stars_out} ({n_planets} planets)  "
                f"{args.label2}: n={n_stars2} ({n_planets2} planets)"
            )
            plot_comparison_corner(
                post_samples,
                post_samples2,
                theta_labels,
                args.label1,
                args.label2,
                os.path.join(out_dir, "comparison_corner.png"),
                title=comp_title,
            )

            # PPC for sample 2
            c2_full = np.zeros(n_stars_total, dtype=bool)
            c2_full[stellar_df2.index.values] = True
            print(f"Running {args.n_ppc} PPC simulations for sample 2...", flush=True)
            ppc_hists2 = run_ppc(post_samples2, sim, np.packbits(c2_full), args.n_ppc)

            plot_comparison_ppc(
                planet_hist,
                planet_hist2,
                ppc_hists,
                ppc_hists2,
                rp_bin_edges,
                args.label1,
                args.label2,
                os.path.join(out_dir, "comparison_ppc.png"),
                title=comp_title,
            )

    print("\nDone.")


if __name__ == "__main__":
    main()
