"""
Train a BayesFlow NPE model for exoplanet occurrence rate inference.

Three model variants share this file; the variant is selected via CLI:

  gap     — infers w0 (SE fraction) only; all other params fixed.
            Optimised for small stellar samples (~100 detected planets).
  sandbox — infers mu_se, mu_sn (peak locations); all other params fixed.
            Optimised for small stellar samples.
  main    — infers all 6 params: w0, mu_se, mu_sn, sigma_se, sigma_sn,
            occ_rate.  Optimised for large stellar samples (>10k stars).

Usage:
    python occ_model.py <stellar_fname> <comp_fname> <prefix> <model>
                        [epochs=300] [batch=4096]

Output:
    runs/<prefix>_<model>_<cf_depth>_<output_dim>_<epochs>/
        model.keras   checkpoints/   tb/   loss.png   post_dists.png
"""

import json
import os
import sys
import pickle
import datetime
from multiprocessing import get_context
from typing import Any, Callable, Dict

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import corner
from astropy.io import fits
from scipy.stats import qmc

# ---------------------------------------------------------------------------
# Thread / backend configuration (must come before keras/tensorflow imports)
# ---------------------------------------------------------------------------
num_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", 10))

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

import keras  # noqa: E402
import bayesflow as bf  # noqa: E402

from summary_network import SummaryEncoderDense, SummaryEncoderGap  # noqa: E402
from exoplanet_simulator import ExoplanetSimulator  # noqa: E402
from helper_funcs import get_theta  # noqa: E402, F401

# ---------------------------------------------------------------------------
# Parallel simulation worker (must be module-level for pickle)
# ---------------------------------------------------------------------------

_w_sim: Any = None
_w_n_stars_total: int = 0
_w_n_stars_min: int = 0
_w_n_stars_max: int = 0


def _worker_init(
    sim: Any, n_stars_total: int, n_stars_min: int, n_stars_max: int
) -> None:
    """Set per-process worker state and re-seed RNG so workers diverge."""
    np.random.seed()
    global _w_sim, _w_n_stars_total, _w_n_stars_min, _w_n_stars_max
    _w_sim = sim
    _w_n_stars_total = n_stars_total
    _w_n_stars_min = n_stars_min
    _w_n_stars_max = n_stars_max


def _simulate_one_impl(
    theta: np.ndarray, sim: Any, n_stars_total: int, n_stars_min: int, n_stars_max: int
) -> Dict[str, Any]:
    log_n = np.random.uniform(np.log(n_stars_min), np.log(n_stars_max))
    n_stars = min(int(np.exp(log_n)), n_stars_total)
    c = np.zeros(n_stars_total, dtype=bool)
    c[np.random.choice(n_stars_total, n_stars, replace=False)] = True
    context = np.packbits(c)
    planet_hist, avg_comp, std_comp, n_stars_out = sim(theta, context.flatten())
    return {
        "theta": theta,
        "context": context,
        "x_planets": planet_hist.flatten(),
        "x_comp": avg_comp.flatten(),
        "x_comp_std": std_comp.flatten(),
        "n_stars": n_stars_out,
        "n_planets": int(planet_hist.sum()),
    }


def _simulate_one(theta: np.ndarray) -> Dict[str, Any]:
    """Worker entry point — uses globals set by _worker_init."""
    return _simulate_one_impl(
        theta, _w_sim, _w_n_stars_total, _w_n_stars_min, _w_n_stars_max
    )


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_stars(stellar_fname: str) -> int:
    return len(pd.read_csv(stellar_fname, delimiter=","))


def load_completeness(comp_fname: str):
    hdulist = fits.open(comp_fname)
    probtot = np.transpose(hdulist[0].data, axes=(0, 2, 1))
    hdr = hdulist[0].header
    c_pers = np.geomspace(hdr["MINPER"], hdr["MAXPER"], hdr["NPER"])
    c_radii = np.geomspace(hdr["MINRP"], hdr["MAXRP"], hdr["NRP"])
    # probtot[probtot < 1e-6] = 1e-6
    return probtot, c_pers, c_radii


# ---------------------------------------------------------------------------
# BayesFlow function factories
# ---------------------------------------------------------------------------


def make_prior_fn(prior_lower: np.ndarray, prior_upper: np.ndarray) -> Callable:
    def prior_fn():
        return dict(theta=np.random.uniform(prior_lower, prior_upper))

    return prior_fn


def make_meta_fn(n_stars_total: int, n_stars_min: int, n_stars_max: int) -> Callable:
    """Return a meta_fn that draws n_stars log-uniformly from [n_stars_min, n_stars_max]."""

    def meta_fn():
        log_n = np.random.uniform(np.log(n_stars_min), np.log(n_stars_max))
        n_stars = min(int(np.exp(log_n)), n_stars_total)
        c = np.zeros(n_stars_total, dtype=bool)
        c[np.random.choice(n_stars_total, n_stars, replace=False)] = True
        return dict(context=np.packbits(c))

    return meta_fn


def make_likelihood_fn(sim: ExoplanetSimulator) -> Callable:
    def likelihood_fn(theta, context):
        if not hasattr(theta, "shape"):
            theta = np.array(theta)
        planet_hist, avg_comp, std_comp, n_stars = sim(theta, context.flatten())
        return dict(
            x_planets=planet_hist.flatten(),
            x_comp=avg_comp.flatten(),
            x_comp_std=std_comp.flatten(),
            n_stars=n_stars,
            n_planets=int(planet_hist.sum()),
        )

    return likelihood_fn


# ---------------------------------------------------------------------------
# Training data generation
# ---------------------------------------------------------------------------


def simulate_sobol(
    prior_lower: np.ndarray,
    prior_upper: np.ndarray,
    sim: ExoplanetSimulator,
    n_stars_min: int,
    n_stars_max: int,
    n_samples: int,
    n_repeats: int = 1,
    n_cpus: int = 1,
) -> Dict[str, np.ndarray]:
    """Sobol-sampled training data. n_samples must be a power of 2.

    When n_cpus > 1 the simulations are parallelised across worker processes
    using fork (Linux/macOS).  Each worker receives a copy of sim at pool
    creation time; subsequent tasks send only the theta vector (~8 bytes).
    """
    sampler = qmc.Sobol(d=len(prior_lower), scramble=True)
    thetas = qmc.scale(sampler.random(n_samples), prior_lower, prior_upper)
    if n_repeats > 1:
        thetas = np.repeat(thetas, n_repeats, axis=0)

    n_total = len(thetas)

    if n_cpus > 1:
        chunksize = max(1, n_total // (n_cpus * 20))
        ctx = get_context("fork")
        with ctx.Pool(
            processes=n_cpus,
            initializer=_worker_init,
            initargs=(sim, sim.n_stars_total, n_stars_min, n_stars_max),
        ) as pool:
            rows = pool.map(_simulate_one, thetas, chunksize=chunksize)
    else:
        rows = []
        for i, theta in enumerate(thetas):
            if i % 10_000 == 0:
                print(f"  simulating {i}/{n_total}...", flush=True)
            rows.append(
                _simulate_one_impl(
                    theta, sim, sim.n_stars_total, n_stars_min, n_stars_max
                )
            )

    return {
        "theta": np.stack([r["theta"] for r in rows]).astype(np.float64),
        "context": np.stack([r["context"] for r in rows]),
        "x_planets": np.stack([r["x_planets"] for r in rows]).astype(np.float64),
        "x_comp": np.stack([r["x_comp"] for r in rows]).astype(np.float64),
        "x_comp_std": np.stack([r["x_comp_std"] for r in rows]).astype(np.float64),
        "n_stars": np.array([r["n_stars"] for r in rows], dtype=np.float64).reshape(
            -1, 1
        ),
        "n_planets": np.array([r["n_planets"] for r in rows], dtype=np.float64).reshape(
            -1, 1
        ),
    }


# ---------------------------------------------------------------------------
# Diagnostics and plotting
# ---------------------------------------------------------------------------

_NPG = ["#E64B35", "#4DBBD5", "#00A087", "#3C5488"]


def bhattacharyya_overlap(
    mu_se: float, mu_sn: float, sigma_se: float, sigma_sn: float
) -> float:
    """Bhattacharyya coefficient between the SE and SN log-Gaussian radius distributions."""
    mu1, mu2 = np.log10(mu_se), np.log10(mu_sn)
    s1 = np.sqrt(np.log1p((sigma_se / mu_se) ** 2)) / np.log(10)
    s2 = np.sqrt(np.log1p((sigma_sn / mu_sn) ** 2)) / np.log(10)
    return float(
        np.sqrt(2 * s1 * s2 / (s1**2 + s2**2))
        * np.exp(-0.25 * (mu1 - mu2) ** 2 / (s1**2 + s2**2))
    )


def _bc_from_theta(theta: np.ndarray, sim: ExoplanetSimulator) -> float:
    """Compute BC for one theta vector, filling fixed params from sim._fixed."""
    it = iter(theta)
    p = {
        k: (sim._fixed[k] if sim._fixed[k] is not None else next(it))
        for k in ["w0", "mu_se", "mu_sn", "sigma_se", "sigma_sn", "occ_rate"]
    }
    return bhattacharyya_overlap(p["mu_se"], p["mu_sn"], p["sigma_se"], p["sigma_sn"])


def run_recovery(
    workflow: Any,
    sim: ExoplanetSimulator,
    prior_lower: np.ndarray,
    prior_upper: np.ndarray,
    meta_fn: Callable,
    n_test: int,
    n_post: int,
) -> tuple:
    """Draw random thetas from the prior, simulate, collect posteriors.

    Returns (true_theta, post_samples, n_planets_arr, n_stars_arr) with shapes
    (n_test, n_params), (n_test, n_post, n_params), (n_test,), (n_test,).
    """
    n_params = len(prior_lower)
    true_theta = np.empty((n_test, n_params))
    post_samples = np.empty((n_test, n_post, n_params))
    n_planets_arr = np.empty(n_test)
    n_stars_arr = np.empty(n_test)

    for i in range(n_test):
        if i % 20 == 0:
            print(f"  recovery {i}/{n_test}...", flush=True)
        theta = np.random.uniform(prior_lower, prior_upper)
        context = meta_fn()["context"]
        planet_hist, avg_comp, std_comp, n_stars = sim(theta, context.flatten())

        single = {
            "theta": theta[np.newaxis].astype(np.float64),
            "context": context[np.newaxis],
            "x_planets": planet_hist.flatten()[np.newaxis].astype(np.float64),
            "x_comp": avg_comp.flatten()[np.newaxis].astype(np.float64),
            "x_comp_std": std_comp.flatten()[np.newaxis].astype(np.float64),
            "n_stars": np.array([[float(n_stars)]]),
            "n_planets": np.array([[float(planet_hist.sum())]]),
        }
        result = workflow.sample(conditions=single, num_samples=n_post)
        true_theta[i] = theta
        post_samples[i] = np.array(result["theta"]).reshape(n_post, n_params)
        n_planets_arr[i] = float(planet_hist.sum())
        n_stars_arr[i] = float(n_stars)

    return true_theta, post_samples, n_planets_arr, n_stars_arr


def run_diagnostics(
    sim: ExoplanetSimulator,
    true_theta: np.ndarray,
    context_all: np.ndarray,
    cfg: Dict[str, Any],
    run_dir: str,
    n_diag: int = 5,
) -> None:
    """Print SE/SN planet count table and save a radius histogram figure."""
    rp_bin_edges = cfg["rp_bin_edges"]
    theta_labels = cfg["theta_labels"]
    indices = np.linspace(0, len(true_theta) - 1, n_diag, dtype=int)

    width = 88
    print(f"\n{'─'*width}", flush=True)
    print(f"{'Diagnostics: SE/SN planet counts':^{width}}", flush=True)
    print(f"{'─'*width}", flush=True)
    header = (
        f"  {'theta':30s}  {'n_true_SE':>9}  {'n_true_SN':>9}"
        f"  {'n_obs_SE':>8}  {'n_obs_SN':>8}  {'BC':>6}"
    )
    print(header, flush=True)
    print("  " + "─" * (width - 2), flush=True)

    hists = []
    theta_strs = []

    for idx in indices:
        theta = true_theta[idx]
        planet_hist, _, _, _ = sim(theta, context_all.flatten())
        hists.append(planet_hist)
        label = "[" + ", ".join(f"{v:.2f}" for v in theta) + "]"
        theta_strs.append(label)

        d = sim.last_diag
        n_true_sn = d["n_true"] - d["n_true_se"]
        n_obs_sn = d["n_obs"] - d["n_obs_se"]
        row = (
            f"  {label:30s}  {d['n_true_se']:9d}  {n_true_sn:9d}"
            f"  {d['n_obs_se']:8d}  {n_obs_sn:8d}  {_bc_from_theta(theta, sim):6.3f}"
        )
        print(row, flush=True)

    print("  " + "─" * (width - 2), flush=True)

    occ_label = f"{sim.occ_rate:.3f}" if sim.occ_rate is not None else "inferred"
    fig, ax = plt.subplots(figsize=(7, 4))
    for hist, label in zip(hists, theta_strs):
        ax.stairs(hist, rp_bin_edges, label=label, lw=4, alpha=0.3)
    ax.set_xscale("log")
    ax.set_xlabel(r"Planet radius ($R_\oplus$)")
    ax.set_ylabel("Observed planet count")
    ax.set_title(
        f"Observed radius distributions — {cfg.get('model_name', '')}  occ_rate={occ_label}"
    )
    ax.legend(title=", ".join(theta_labels), fontsize=7)
    fig.tight_layout()
    path = os.path.join(run_dir, "diag_radius_hist.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}", flush=True)


def plot_nstars_nplanets(
    run_dir: str,
    n_stars_arr: np.ndarray,
    n_planets_arr: np.ndarray,
    post_samples: np.ndarray,
    param_labels: list,
    title: str,
) -> None:
    """Scatter of n_stars vs n_planets, coloured by posterior 68% CI width."""
    n_params = post_samples.shape[2]
    ci_widths = np.percentile(post_samples, 84, axis=1) - np.percentile(
        post_samples, 16, axis=1
    )  # (n_test, n_params)

    ncols = n_params
    fig, axes = plt.subplots(
        1, ncols + 1, figsize=(5 * (ncols + 1), 4.5), squeeze=False
    )

    # Left panel: n_stars vs n_planets, no colouring
    ax = axes[0, 0]
    ax.scatter(n_stars_arr, n_planets_arr, color=_NPG[0], s=18, alpha=0.7)
    ax.set_xlabel("N stars")
    ax.set_ylabel("N observed planets")
    ax.set_title("Stars vs planets per test sim")

    # One panel per parameter: same scatter coloured by CI width
    for k, label in enumerate(param_labels):
        ax = axes[0, k + 1]
        sc = ax.scatter(
            n_stars_arr,
            n_planets_arr,
            c=ci_widths[:, k],
            cmap="viridis_r",
            s=18,
            alpha=0.9,
        )
        plt.colorbar(sc, ax=ax, label=f"68% CI width ({label})")
        ax.set_xlabel("N stars")
        ax.set_ylabel("N observed planets")
        ax.set_title(f"CI width — {label}")

    fig.suptitle(title, fontsize=10, y=1.02)
    fig.tight_layout()
    path = os.path.join(run_dir, "nstars_nplanets.png")
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved {path}", flush=True)


def plot_bc_recovery(
    run_dir: str,
    true_theta: np.ndarray,
    post_samples: np.ndarray,
    sim: ExoplanetSimulator,
    title: str,
) -> None:
    """True vs inferred Bhattacharyya coefficient, with 68%/95% CI from the posterior."""
    true_bc = np.array([_bc_from_theta(t, sim) for t in true_theta])
    bc_post = np.array(
        [
            [_bc_from_theta(s, sim) for s in post_samples[i]]
            for i in range(len(true_theta))
        ]
    )  # (n_test, n_post)

    bc_median = np.median(bc_post, axis=1)
    lo68 = np.percentile(bc_post, 16, axis=1)
    hi68 = np.percentile(bc_post, 84, axis=1)
    lo95 = np.percentile(bc_post, 2.5, axis=1)
    hi95 = np.percentile(bc_post, 97.5, axis=1)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    col = _NPG[2]
    lim_lo = min(true_bc.min(), bc_median.min())
    lim_hi = max(true_bc.max(), bc_median.max())
    pad = (lim_hi - lim_lo) * 0.05
    lim = (lim_lo - pad, lim_hi + pad)

    ax.errorbar(
        true_bc,
        bc_median,
        yerr=[bc_median - lo95, hi95 - bc_median],
        fmt="none",
        ecolor=col,
        alpha=0.25,
        elinewidth=1.0,
        capsize=0,
    )
    ax.errorbar(
        true_bc,
        bc_median,
        yerr=[bc_median - lo68, hi68 - bc_median],
        fmt="none",
        ecolor=col,
        alpha=0.65,
        elinewidth=2.5,
        capsize=0,
    )
    ax.scatter(true_bc, bc_median, color=col, s=18, zorder=3)
    ax.plot(lim, lim, color="#333333", lw=1.2, ls="--", alpha=0.7)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xlabel("True BC")
    ax.set_ylabel("Inferred BC")
    ax.set_title("Bhattacharyya coefficient")
    ax.set_aspect("equal")

    fig.suptitle(title, fontsize=10, y=1.02)
    fig.tight_layout()
    path = os.path.join(run_dir, "bc_recovery.png")
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved {path}", flush=True)


def plot_recovery(
    run_dir: str,
    true_theta: np.ndarray,
    post_samples: np.ndarray,
    param_labels: list,
    title: str,
) -> None:
    """True vs posterior-median scatter with 68% and 95% CI error bars."""
    n_params = post_samples.shape[2]
    post_median = np.median(post_samples, axis=1)
    lo68 = np.percentile(post_samples, 16, axis=1)
    hi68 = np.percentile(post_samples, 84, axis=1)
    lo95 = np.percentile(post_samples, 2.5, axis=1)
    hi95 = np.percentile(post_samples, 97.5, axis=1)

    fig, axes = plt.subplots(1, n_params, figsize=(5 * n_params, 4.5), squeeze=False)
    for k, (ax, label) in enumerate(zip(axes[0], param_labels)):
        col = _NPG[k % len(_NPG)]
        lo = true_theta[:, k].min()
        hi = true_theta[:, k].max()
        pad = (hi - lo) * 0.05
        lim = (lo - pad, hi + pad)
        ax.errorbar(
            true_theta[:, k],
            post_median[:, k],
            yerr=[post_median[:, k] - lo95[:, k], hi95[:, k] - post_median[:, k]],
            fmt="none",
            ecolor=col,
            alpha=0.25,
            elinewidth=1.0,
            capsize=0,
        )
        ax.errorbar(
            true_theta[:, k],
            post_median[:, k],
            yerr=[post_median[:, k] - lo68[:, k], hi68[:, k] - post_median[:, k]],
            fmt="none",
            ecolor=col,
            alpha=0.65,
            elinewidth=2.5,
            capsize=0,
        )
        ax.scatter(true_theta[:, k], post_median[:, k], color=col, s=18, zorder=3)
        ax.plot(lim, lim, color="#333333", lw=1.2, ls="--", alpha=0.7)
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_xlabel(f"True {label}")
        ax.set_ylabel(f"Inferred {label}")
        ax.set_aspect("equal")
        ax.set_title(label)

    fig.suptitle(title, fontsize=10, y=1.02)
    fig.tight_layout()
    path = os.path.join(run_dir, "recovery.png")
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved {path}", flush=True)


def plot_sbc_ranks(
    run_dir: str,
    true_theta: np.ndarray,
    post_samples: np.ndarray,
    param_labels: list,
    title: str,
) -> None:
    """Rank histograms — should be flat if the posterior is well-calibrated."""
    n_test, n_post, n_params = post_samples.shape
    ranks = np.sum(post_samples < true_theta[:, np.newaxis, :], axis=1)

    n_bins = min(20, n_test // 5)
    expected = n_test / n_bins
    rng = np.random.default_rng(0)
    lo = np.percentile(rng.binomial(n_test, 1 / n_bins, (5000, n_bins)), 0.5, axis=0)
    hi = np.percentile(rng.binomial(n_test, 1 / n_bins, (5000, n_bins)), 99.5, axis=0)

    fig, axes = plt.subplots(1, n_params, figsize=(5 * n_params, 4), squeeze=False)
    for k, (ax, label) in enumerate(zip(axes[0], param_labels)):
        ax.hist(
            ranks[:, k],
            bins=n_bins,
            range=(0, n_post),
            color=_NPG[k % len(_NPG)],
            alpha=0.85,
            edgecolor="none",
        )
        ax.axhline(expected, color="#333333", lw=1.2, ls="--", alpha=0.7)
        ax.axhspan(lo[0], hi[0], color="#cccccc", alpha=0.4)
        ax.set_xlabel(f"Rank of true {label}")
        ax.set_title(label)
        if k == 0:
            ax.set_ylabel("Count")

    fig.suptitle(f"SBC ranks — {title}", fontsize=10, y=1.02)
    fig.tight_layout()
    path = os.path.join(run_dir, "sbc_ranks.png")
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved {path}", flush=True)


def plot_sbc_ecdf(
    run_dir: str,
    true_theta: np.ndarray,
    post_samples: np.ndarray,
    param_labels: list,
    title: str,
) -> None:
    """Rank ECDFs — should follow the diagonal if the posterior is well-calibrated."""
    n_test, n_post, n_params = post_samples.shape
    ranks = np.sum(post_samples < true_theta[:, np.newaxis, :], axis=1)
    x_uniform = np.linspace(0, 1, 200)

    rng = np.random.default_rng(0)
    sim_counts = rng.binomial(n_test, x_uniform[np.newaxis, :], (5000, len(x_uniform)))
    ci_lo = np.percentile(sim_counts / n_test, 0.5, axis=0)
    ci_hi = np.percentile(sim_counts / n_test, 99.5, axis=0)

    fig, axes = plt.subplots(1, n_params, figsize=(5 * n_params, 4), squeeze=False)
    for k, (ax, label) in enumerate(zip(axes[0], param_labels)):
        r_norm = np.sort(ranks[:, k] / n_post)
        ecdf_y = np.arange(1, n_test + 1) / n_test
        ax.fill_between(x_uniform, ci_lo, ci_hi, color="#cccccc", alpha=0.4)
        ax.plot(r_norm, ecdf_y, color=_NPG[k % len(_NPG)], lw=1.8)
        ax.plot(x_uniform, x_uniform, color="#333333", lw=1.2, ls="--", alpha=0.7)
        ax.set_xlabel(f"Normalised rank — {label}")
        ax.set_title(label)
        if k == 0:
            ax.set_ylabel("Cumulative fraction")

    fig.suptitle(f"SBC ECDF — {title}", fontsize=10, y=1.02)
    fig.tight_layout()
    path = os.path.join(run_dir, "sbc_ecdf.png")
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved {path}", flush=True)


def plot_pairs(
    run_dir: str,
    true_theta: np.ndarray,
    post_samples: np.ndarray,
    param_labels: list,
    title: str,
    n_cases: int = 4,
) -> None:
    """Corner plots for representative test cases; histogram grid for 1-param models."""
    n_test, n_post, n_params = post_samples.shape
    indices = np.linspace(0, n_test - 1, n_cases, dtype=int)

    if n_params == 1:
        ncols = 2
        nrows = (n_cases + 1) // 2
        fig, axes = plt.subplots(nrows, ncols, figsize=(8, 3.5 * nrows), squeeze=False)
        for i, idx in enumerate(indices):
            ax = axes[i // ncols, i % ncols]
            samps = post_samples[idx, :, 0]
            ax.hist(samps, bins=30, color=_NPG[0], alpha=0.8, edgecolor="none")
            ax.axvline(
                true_theta[idx, 0], color="#333333", lw=1.5, ls="--", label="True"
            )
            ax.axvline(np.median(samps), color=_NPG[1], lw=1.5, ls="-", label="Median")
            ax.set_xlabel(param_labels[0])
            ax.set_ylabel("Count")
            ax.set_title(f"Test case {idx}")
            if i == 0:
                ax.legend(frameon=False, fontsize=9)
        fig.suptitle(f"Posterior — {title}", fontsize=9, y=1.01)
        fig.tight_layout()
        path = os.path.join(run_dir, "pairs_00.png")
        fig.savefig(path, bbox_inches="tight", dpi=150)
        plt.close(fig)
        print(f"Saved {path}", flush=True)
        return

    for i, idx in enumerate(indices):
        fig = corner.corner(
            post_samples[idx],
            labels=param_labels,
            truths=true_theta[idx],
            truth_color="#E64B35",
            show_titles=True,
            title_kwargs={"fontsize": 10},
            label_kwargs={"fontsize": 10},
            quantiles=[0.16, 0.5, 0.84],
        )
        fig.suptitle(f"{title}\ntest case {idx}", fontsize=9, y=1.01)
        path = os.path.join(run_dir, f"pairs_{i:02d}.png")
        fig.savefig(path, bbox_inches="tight", dpi=150)
        plt.close(fig)
        print(f"Saved {path}", flush=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    stellar_fname = sys.argv[1]
    comp_fname = sys.argv[2]
    f_pre = sys.argv[3]
    model_name = sys.argv[4]
    epochs = int(sys.argv[5]) if len(sys.argv) > 5 else 300
    batch = int(sys.argv[6]) if len(sys.argv) > 6 else 4096

    # ------------------------------------------------------------------
    # Model configurations
    # Parameter order in theta follows _PARAM_NAMES in exoplanet_simulator:
    #   w0, mu_se, mu_sn, sigma_se, sigma_sn, occ_rate  (non-fixed only)
    #
    # n_stars_min / n_stars_max define the log-uniform training range.
    # fixed_occ_rate for gap/sandbox should be set to the expected rate
    # for your target sample (default 1.0 planet per star).
    # ------------------------------------------------------------------
    MODELS: Dict[str, Any] = {
        "gap": {
            "prior_lower": np.array([0.05, 0.1]),
            "prior_upper": np.array([0.95, 2.5]),
            "theta_labels": ["w0", "occ_rate"],
            "fixed_params": {
                "sigma_max": 0.10,
                "fixed_mu_se": 1.3,
                "fixed_mu_sn": 2.4,
                "fixed_sigma_se": 0.25,
                "fixed_sigma_sn": 0.5,
            },
            "n_stars_min": 1_000,
            "n_stars_max": 85_000,
            "cf_depth": 4,
            "output_dim": 16,
            "summary_cls": "gap",
            "rp_bin_edges": np.array([1.0, 1.8, 4.0]),
            "n_train": 131_072,
            "n_val": 16_384,
        },
        "sandbox": {
            "prior_lower": np.array([0.8, 1.8, 0.1]),
            "prior_upper": np.array([1.8, 3.5, 2.5]),
            "theta_labels": ["mu_se", "mu_sn", "occ_rate"],
            "fixed_params": {
                "sigma_max": 0.10,
                "fixed_w0": 0.5,
                "fixed_sigma_se": 0.25,
                "fixed_sigma_sn": 0.5,
            },
            "n_stars_min": 1_000,
            "n_stars_max": 85_000,
            "cf_depth": 6,
            "output_dim": 24,
            "summary_cls": "dense",
            "rp_bin_edges": np.geomspace(1.0, 4.0, 16),
            "n_train": 131_072,
            "n_val": 16_384,
        },
        "main": {
            "prior_lower": np.array([0.05, 0.8, 1.8, 0.05, 0.05, 0.1]),
            "prior_upper": np.array([0.95, 1.8, 3.5, 0.75, 0.75, 2.5]),
            "theta_labels": [
                "w0",
                "mu_se",
                "mu_sn",
                "sigma_se",
                "sigma_sn",
                "occ_rate",
            ],
            "fixed_params": {},
            "n_stars_min": 10_000,
            "n_stars_max": None,  # set to n_stars_total below
            "cf_depth": 16,
            "output_dim": 64,
            "summary_cls": "dense",
            "rp_bin_edges": np.geomspace(1.0, 4.0, 16),
            "n_train": 524288,
            "n_val": 32768,
        },
    }

    if model_name not in MODELS:
        raise ValueError(f"Unknown model '{model_name}'. Choose from: {list(MODELS)}")

    cfg = MODELS[model_name]
    cf_depth = cfg["cf_depth"]
    o_dim = cfg["output_dim"]
    f_out = f"{f_pre}_{model_name}_{cf_depth}_{o_dim}_{epochs}"
    run_dir = os.path.expanduser(f_out)
    # pkl files live in the parent of f_pre so different runs share them
    pkl_dir = os.path.dirname(os.path.expanduser(f_pre)) or "."

    print(f"STELLAR CATALOG:     {stellar_fname}")
    print(f"COMPLETENESS FILE:   {comp_fname}")
    print(f"MODEL:               {model_name}")
    print(f"RUN DIRECTORY:       {run_dir}")
    print(f"COUPLING FLOW DEPTH: {cf_depth}")
    print(f"OUTPUT DIMENSION:    {o_dim}")
    print(f"MAX EPOCHS:          {epochs}")
    print(f"BATCH SIZE:          {batch}")
    print(f"N_TRAIN:             {cfg['n_train']}")
    print(f"N_VAL:               {cfg['n_val']}")

    os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "tb"), exist_ok=True)

    # ------------------------------------------------------------------
    # Save config so infer.py can reconstruct the simulator without CLI flags
    # ------------------------------------------------------------------
    config_to_save = {
        "model_name": model_name,
        "rp_bin_edges": cfg["rp_bin_edges"].tolist(),
        "fixed_params": cfg["fixed_params"],
        "theta_labels": cfg["theta_labels"],
        "prior_lower": cfg["prior_lower"].tolist(),
        "prior_upper": cfg["prior_upper"].tolist(),
        "cf_depth": cf_depth,
        "output_dim": o_dim,
        "summary_cls": cfg["summary_cls"],
    }
    with open(os.path.join(run_dir, "config.json"), "w") as _f:
        json.dump(config_to_save, _f, indent=2)
    print(f"Saved config.json to {run_dir}", flush=True)

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    n_stars_total = load_stars(stellar_fname)
    completeness, c_pers, c_radii = load_completeness(comp_fname)
    print(f"N_STARS_TOTAL:     {n_stars_total}", flush=True)

    if cfg["n_stars_max"] is None:
        cfg["n_stars_max"] = n_stars_total

    # ------------------------------------------------------------------
    # Build simulator and BayesFlow functions
    # ------------------------------------------------------------------
    rp_bin_edges = cfg["rp_bin_edges"]

    sim = ExoplanetSimulator(
        n_stars_total,
        completeness,
        c_radii,
        c_pers,
        rp_bin_edges,
        **cfg["fixed_params"],
    )

    prior_fn = make_prior_fn(cfg["prior_lower"], cfg["prior_upper"])
    meta_fn = make_meta_fn(n_stars_total, cfg["n_stars_min"], cfg["n_stars_max"])
    likelihood_fn = make_likelihood_fn(sim)

    simulator = bf.make_simulator([prior_fn, meta_fn, likelihood_fn])
    print("CREATED SIMULATOR.", flush=True)

    adapter = (
        bf.adapters.Adapter()
        .convert_dtype(from_dtype="float64", to_dtype="float32")
        .concatenate(
            ["x_planets", "x_comp", "x_comp_std", "n_stars", "n_planets"],
            into="summary_variables",
        )
        .rename("theta", "inference_variables")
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
    if cfg["summary_cls"] == "gap":
        summary_net = SummaryEncoderGap(**summary_kwargs)
    else:
        summary_net = SummaryEncoderDense(**summary_kwargs)

    inference_net = bf.networks.CouplingFlow(depth=cf_depth, transform="affine")

    workflow = bf.BasicWorkflow(
        simulator=simulator,
        adapter=adapter,
        inference_network=inference_net,
        summary_network=summary_net,
        standardize="inference_variables",
        checkpoint_filepath=os.path.join(run_dir, "checkpoints", "model.keras"),
    )
    print("CREATED WORKFLOW.", flush=True)

    # ------------------------------------------------------------------
    # Training data (load pkl if exists, else generate and save)
    # ------------------------------------------------------------------
    train_pkl = os.path.join(pkl_dir, f"training_{model_name}.pkl")
    val_pkl = os.path.join(pkl_dir, f"validation_{model_name}.pkl")

    if os.path.exists(train_pkl):
        print(f"Loading training data from {train_pkl}...", flush=True)
        with open(train_pkl, "rb") as f:
            training_data = pickle.load(f)
    else:
        print(f"Simulating training data ({cfg['n_train']} unique × 2)...", flush=True)
        training_data = simulate_sobol(
            cfg["prior_lower"],
            cfg["prior_upper"],
            sim,
            cfg["n_stars_min"],
            cfg["n_stars_max"],
            n_samples=cfg["n_train"] // 2,
            n_repeats=2,
            n_cpus=num_cpus,
        )
        with open(train_pkl, "wb") as f:  # type: ignore[assignment]
            pickle.dump(training_data, f)
        print(f"Saved {train_pkl}", flush=True)

    if os.path.exists(val_pkl):
        print(f"Loading validation data from {val_pkl}...", flush=True)
        with open(val_pkl, "rb") as f:
            validation_data = pickle.load(f)
    else:
        print(f"Simulating validation data ({cfg['n_val']})...", flush=True)
        validation_data = simulate_sobol(
            cfg["prior_lower"],
            cfg["prior_upper"],
            sim,
            cfg["n_stars_min"],
            cfg["n_stars_max"],
            n_samples=cfg["n_val"],
            n_repeats=1,
            n_cpus=num_cpus,
        )
        with open(val_pkl, "wb") as f:  # type: ignore[assignment]
            pickle.dump(validation_data, f)
        print(f"Saved {val_pkl}", flush=True)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    print("****** TRAINING ******", flush=True)

    log_dir = os.path.join(
        run_dir, "tb", datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    callbacks = [
        keras.callbacks.TensorBoard(
            log_dir=log_dir, histogram_freq=1, update_freq="epoch"
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=50, min_delta=0.0001, restore_best_weights=True
        ),
    ]

    history = workflow.fit_offline(
        data=training_data,
        epochs=epochs,
        batch_size=batch,
        shuffle=True,
        validation_data=validation_data,
        validation_steps=100,
        validation_freq=2,
        callbacks=callbacks,
        verbose=2,
    )

    print("****** COMPLETED TRAINING ******", flush=True)
    workflow.approximator.save(os.path.join(run_dir, "model.keras"))
    print("****** SAVED MODEL ******", flush=True)

    # ------------------------------------------------------------------
    # Loss curve
    # ------------------------------------------------------------------
    n_train_steps = len(history.history["loss"])
    n_val_steps = len(history.history["val_loss"])
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(history.history["loss"], label="Training")
    ax.plot(
        np.linspace(0, n_train_steps, num=n_val_steps),
        history.history["val_loss"],
        label="Validation",
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(f_out)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "loss.png"))
    plt.close(fig)

    # ------------------------------------------------------------------
    # Recovery + diagnostics
    # ------------------------------------------------------------------
    print("****** RUNNING RECOVERY ******", flush=True)

    # Fixed context using all stars — used for the radius histogram diagnostic
    context_all = np.packbits(np.ones(n_stars_total, dtype=bool))

    n_recovery = 200
    n_post = 1000

    true_theta, post_samples, n_planets_arr, n_stars_arr = run_recovery(
        workflow,
        sim,
        cfg["prior_lower"],
        cfg["prior_upper"],
        meta_fn,
        n_recovery,
        n_post,
    )

    np.savez(
        os.path.join(run_dir, "recovery_data.npz"),
        true_theta=true_theta,
        post_samples=post_samples,
        n_planets=n_planets_arr,
        n_stars=n_stars_arr,
    )
    print("Saved recovery_data.npz", flush=True)

    occ_label = f"{sim.occ_rate:.3f}" if sim.occ_rate is not None else "inferred"
    title = (
        f"{f_out}  occ_rate={occ_label}  "
        f"n_planets=[{int(n_planets_arr.min())}, {int(n_planets_arr.max())}]  "
        f"median={int(np.median(n_planets_arr))}"
    )

    cfg["model_name"] = model_name
    run_diagnostics(sim, true_theta, context_all, cfg, run_dir)
    plot_nstars_nplanets(
        run_dir, n_stars_arr, n_planets_arr, post_samples, cfg["theta_labels"], title
    )
    plot_recovery(run_dir, true_theta, post_samples, cfg["theta_labels"], title)
    plot_bc_recovery(run_dir, true_theta, post_samples, sim, title)
    plot_sbc_ranks(run_dir, true_theta, post_samples, cfg["theta_labels"], title)
    plot_sbc_ecdf(run_dir, true_theta, post_samples, cfg["theta_labels"], title)
    plot_pairs(run_dir, true_theta, post_samples, cfg["theta_labels"], title)
