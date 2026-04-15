"""
Simulation-Based Calibration (SBC) for the exoplanet occurrence rate model.

SBC checks whether the trained posterior is well-calibrated: if the model says
"the true value has a 90% chance of falling in this range", is that actually true
90% of the time across many test simulations?

The test: for each of N_SBC simulations drawn fresh from the prior + simulator,
compute the rank of the true parameter within the posterior samples. If the
posterior is correct, these ranks should be uniformly distributed.

Usage:
    python sbc.py <stellar_fname> <comp_fname> <run_dir> [n_sbc=500] [n_posterior=1000]

Example:
    python sbc.py ../../completeness/test_stars.txt \\
                  ../../completeness/comp/out20260112_FGK_sample_stack.fits.gz \\
                  runs/out0404-sobol_16_32_1000

Output:
    <run_dir>/sbc_ranks.png   — rank histograms (should be flat)
    <run_dir>/sbc_ecdf.png    — empirical CDF of ranks (should be diagonal)
"""

import sys
import os

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import keras

from astropy.io import fits

if "KERAS_BACKEND" not in os.environ:
    os.environ["KERAS_BACKEND"] = "tensorflow"

import bayesflow as bf  # noqa: E402

from summary_network import SummaryEncoderDense  # noqa: E402
from exoplanet_simulator import ExoplanetSimulator  # noqa: E402

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
NPG = ["#E64B35", "#4DBBD5", "#00A087", "#3C5488"]
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
    }
)

# ---------------------------------------------------------------------------
# CLI args
# ---------------------------------------------------------------------------
stellar_fname = sys.argv[1]
comp_fname = sys.argv[2]
run_dir = sys.argv[3]
n_sbc = int(sys.argv[4]) if len(sys.argv) > 4 else 500
n_posterior = int(sys.argv[5]) if len(sys.argv) > 5 else 1000

model_path = os.path.join(run_dir, "model.keras")
print(f"Loading model from: {model_path}")
print(f"SBC simulations:    {n_sbc}")
print(f"Posterior samples:  {n_posterior}")

# ---------------------------------------------------------------------------
# Load stellar catalog and completeness (same as occ_model.py)
# ---------------------------------------------------------------------------
stars = pd.read_csv(stellar_fname, delimiter=",")
n_stars_total = len(stars)
print(f"Stellar catalog: {n_stars_total} stars")

hdulist = fits.open(comp_fname)
cumulative_array = hdulist[0].data
probtot_FGK = np.transpose(cumulative_array, axes=(0, 2, 1))
prihdr = hdulist[0].header
c_pers = np.geomspace(prihdr["MINPER"], prihdr["MAXPER"], prihdr["NPER"])
c_radii = np.geomspace(prihdr["MINRP"], prihdr["MAXRP"], prihdr["NRP"])

rp_bin_edges = np.geomspace(1.0, 4.0, 17)
planet_shape = 16
comp_shape = (len(c_pers), len(c_radii))

# ---------------------------------------------------------------------------
# Rebuild simulator and BayesFlow components (identical to occ_model.py)
# ---------------------------------------------------------------------------
exoplanet_sim = ExoplanetSimulator(
    n_stars_total,
    probtot_FGK,
    c_radii,
    c_pers,
    rp_bin_edges,
    fixed_w0=0.5,
    fixed_occ_rate=25.0,
)

PRIOR_LOWER = np.array([1.0, 2.2, 0.5, 0.5])
PRIOR_UPPER = np.array([1.5, 3.0, 1.5, 1.5])


def prior_fn():
    return dict(theta=np.random.uniform(PRIOR_LOWER, PRIOR_UPPER))


def meta_fn():
    n_stars = np.random.randint(1_000, n_stars_total)
    c = np.zeros(n_stars_total, dtype=bool)
    c[np.random.choice(n_stars_total, n_stars, replace=False)] = True
    return dict(context=np.packbits(c))


def likelihood_fn(theta, context):
    if not hasattr(theta, "shape"):
        theta = np.array(theta)
    planet_hist, avg_comp, std_comp, n_stars = exoplanet_sim(theta, context.flatten())
    return dict(
        x_planets=planet_hist.flatten(),
        x_comp=avg_comp.flatten(),
        x_comp_std=std_comp.flatten(),
        n_stars=n_stars,
        n_planets=int(planet_hist.sum()),
    )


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

summary_net = SummaryEncoderDense(
    planet_rad_bins=rp_bin_edges,
    comp_rad_bins=c_radii,
    planet_shape=planet_shape,
    comp_shape=comp_shape,
    output_dim=32,
)

inference_net = bf.networks.CouplingFlow(depth=16, transform="affine")

workflow = bf.BasicWorkflow(
    simulator=simulator,
    adapter=adapter,
    inference_network=inference_net,
    summary_network=summary_net,
    standardize="inference_variables",
)

# Load trained weights
print("Loading trained model weights...", flush=True)
workflow.approximator = keras.saving.load_model(model_path)
print("Done.", flush=True)

# ---------------------------------------------------------------------------
# Run SBC
# ---------------------------------------------------------------------------
param_labels = [
    r"$\mu_\mathrm{SE}$",
    r"$\mu_\mathrm{SN}$",
    r"$\sigma_\mathrm{SE}$",
    r"$\sigma_\mathrm{SN}$",
]
n_params = len(param_labels)

ranks = np.empty((n_sbc, n_params))

print(f"Running SBC ({n_sbc} simulations)...", flush=True)
for i in range(n_sbc):
    if i % 50 == 0:
        print(f"  {i}/{n_sbc}", flush=True)

    # Draw one simulation from prior + simulator
    sim = simulator.sample(1)
    theta_true = sim["theta"][0]  # (4,)

    # Get posterior samples
    single = {k: v[0:1] for k, v in sim.items()}
    result = workflow.sample(conditions=single, num_samples=n_posterior)
    posterior = result["theta"]  # (n_posterior, 4)

    # Rank: how many posterior samples are below the true value
    ranks[i] = np.sum(posterior < theta_true[np.newaxis, :], axis=0)

print("SBC complete.", flush=True)

# Save ranks for later inspection
ranks_path = os.path.join(run_dir, "sbc_ranks.npy")
np.save(ranks_path, ranks)
print(f"Saved ranks to {ranks_path}")

# ---------------------------------------------------------------------------
# Figure 1: Rank histograms
# ---------------------------------------------------------------------------
n_bins = 20
expected = n_sbc / n_bins  # expected count per bin if uniform

fig, axes = plt.subplots(1, n_params, figsize=(14, 4), sharey=False)
for i, (ax, label) in enumerate(zip(axes, param_labels)):
    ax.hist(
        ranks[:, i],
        bins=n_bins,
        range=(0, n_posterior),
        color=NPG[i],
        alpha=0.85,
        edgecolor="none",
    )
    ax.axhline(
        expected, color="#333333", lw=1.2, ls="--", alpha=0.7, label="Uniform expected"
    )
    # 99% confidence envelope for uniform distribution (binomial)
    lo = np.percentile(
        np.random.binomial(n_sbc, 1 / n_bins, (5000, n_bins)), 0.5, axis=0
    )
    hi = np.percentile(
        np.random.binomial(n_sbc, 1 / n_bins, (5000, n_bins)), 99.5, axis=0
    )
    ax.axhspan(lo[0], hi[0], color="#cccccc", alpha=0.4, label="99% CI")
    ax.set_xlabel(f"Rank of true {label}\namong {n_posterior} posterior samples")
    ax.set_title(label)
    if i == 0:
        ax.set_ylabel("Count")
        ax.legend(frameon=False, fontsize=9)

fig.suptitle(
    f"SBC Rank Histograms — {n_sbc} test simulations\n{run_dir}", fontsize=11, y=1.02
)
fig.tight_layout()
out1 = os.path.join(run_dir, "sbc_ranks.png")
fig.savefig(out1, bbox_inches="tight", dpi=150)
print(f"Saved {out1}")

# ---------------------------------------------------------------------------
# Figure 2: ECDF of ranks (should follow the diagonal)
# ---------------------------------------------------------------------------
fig2, axes2 = plt.subplots(1, n_params, figsize=(14, 4), sharey=True)
x_uniform = np.linspace(0, 1, 200)

for i, (ax, label) in enumerate(zip(axes2, param_labels)):
    # Normalize ranks to [0, 1]
    r_norm = np.sort(ranks[:, i] / n_posterior)
    ecdf_y = np.arange(1, n_sbc + 1) / n_sbc
    ax.plot(r_norm, ecdf_y, color=NPG[i], lw=1.8, label="Observed ECDF")
    ax.plot(
        x_uniform,
        x_uniform,
        color="#333333",
        lw=1.2,
        ls="--",
        alpha=0.7,
        label="Ideal (uniform)",
    )
    ax.set_xlabel(f"Normalized rank\n{label}")
    ax.set_title(label)
    if i == 0:
        ax.set_ylabel("Cumulative fraction")
        ax.legend(frameon=False, fontsize=9)

fig2.suptitle(
    f"SBC Rank ECDFs — {n_sbc} test simulations\n{run_dir}", fontsize=11, y=1.02
)
fig2.tight_layout()
out2 = os.path.join(run_dir, "sbc_ecdf.png")
fig2.savefig(out2, bbox_inches="tight", dpi=150)
print(f"Saved {out2}")

plt.show()
