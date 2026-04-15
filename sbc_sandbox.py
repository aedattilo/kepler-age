"""
SBC for the 2-parameter sandbox model (mu_se, mu_sn).

Usage:
    python sbc_sandbox.py <stellar_fname> <comp_fname> <run_dir> [n_sbc=500] [n_posterior=1000]
"""

import sys
import os

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import keras
from astropy.io import fits

if "KERAS_BACKEND" not in os.environ:
    os.environ["KERAS_BACKEND"] = "tensorflow"

import bayesflow as bf

from summary_network import (  # noqa: F401 — required for keras deserialization
    SummaryEncoderDense,
)
from exoplanet_simulator import ExoplanetSimulator

# ---------------------------------------------------------------------------
# CLI args
# ---------------------------------------------------------------------------
stellar_fname = sys.argv[1]
comp_fname = sys.argv[2]
run_dir = sys.argv[3]
n_sbc = int(sys.argv[4]) if len(sys.argv) > 4 else 500
n_posterior = int(sys.argv[5]) if len(sys.argv) > 5 else 1000

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
stars = pd.read_csv(stellar_fname, delimiter=",")
n_stars_total = len(stars)


def load_completeness(comp_fname):

    hdulist = fits.open(comp_fname)
    cumulative_array = hdulist[0].data
    probtot_FGK = np.transpose(cumulative_array, axes=(0, 2, 1))
    prihdr = hdulist[0].header
    min_comp_period = prihdr["MINPER"]
    max_comp_period = prihdr["MAXPER"]
    n_comp_period = prihdr["NPER"]
    min_comp_rp = prihdr["MINRP"]
    max_comp_rp = prihdr["MAXRP"]
    n_comp_rp = prihdr["NRP"]

    c_pers = np.geomspace(min_comp_period, max_comp_period, n_comp_period)
    c_radii = np.geomspace(min_comp_rp, max_comp_rp, n_comp_rp)

    return probtot_FGK, c_pers, c_radii


probtot_FGK, c_pers, c_radii = load_completeness(comp_fname)

rp_bin_edges = np.geomspace(1.0, 4.0, 17)
planet_shape = len(rp_bin_edges) - 1
comp_shape = (len(c_pers), len(c_radii))

PRIOR_LOWER = np.array([1.0, 2.2])
PRIOR_UPPER = np.array([1.5, 3.0])
param_labels = [r"$\mu_\mathrm{SE}$", r"$\mu_\mathrm{SN}$"]
n_params = len(param_labels)

# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------
exoplanet_sim = ExoplanetSimulator(
    n_stars_total,
    probtot_FGK,
    c_radii,
    c_pers,
    rp_bin_edges,
    sigma_max=0.10,
    fixed_w0=0.5,
    fixed_sigma_se=0.25,
    fixed_sigma_sn=0.5,
    fixed_occ_rate=25.0,
)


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

print("Loading model...", flush=True)
approximator = keras.saving.load_model(os.path.join(run_dir, "model.keras"))

# ---------------------------------------------------------------------------
# Collect posterior samples
# ---------------------------------------------------------------------------
all_post = np.empty((n_sbc, n_posterior, n_params))
all_true = np.empty((n_sbc, n_params))

print(f"Running {n_sbc} SBC simulations...", flush=True)
for i in range(n_sbc):
    if i % 50 == 0:
        print(f"  {i}/{n_sbc}", flush=True)
    sim = simulator.sample(1)
    all_true[i] = sim["theta"][0]
    result = approximator.sample(conditions=sim, num_samples=n_posterior)
    all_post[i] = np.array(result["theta"]).reshape(n_posterior, n_params)

print("Done.", flush=True)

# np.save(os.path.join(run_dir, "sbc_posterior_samples.npy"), all_post)
# np.save(os.path.join(run_dir, "sbc_true_params.npy"), all_true)

simulator = bf.make_simulator([prior_fn, meta_fn, likelihood_fn])
print(simulator)


def get_trained_model(fname):
    approximator = keras.saving.load_model(fname)
    return approximator


print("Loading model...", flush=True)
a = get_trained_model(os.path.join(run_dir, "model.keras"))
print(a.summary())

# ---------------------------------------------------------------------------
# Collect posterior samples
# ---------------------------------------------------------------------------
# test = simulator.sample(10)
# posterior_samples = perform_inference(test, workflow, 1000)
# samps = approximator.estimate(conditions=test, num_samples=1_000)

# all_post = np.empty((n_sbc, n_posterior, n_params))
# all_true = np.empty((n_sbc, n_params))

# print(f"Running {n_sbc} SBC simulations...", flush=True)
# for i in range(n_sbc):
#     if i % 50 == 0:
#         print(f"  {i}/{n_sbc}", flush=True)
#     # sim = simulator.sample(1)
#     all_true[i] = sim["theta"][0]
#     result = approximator.sample(conditions=sim, num_samples=n_posterior)
#     all_post[i] = np.array(result["theta"]).reshape(n_posterior, n_params)

# print("Done.", flush=True)

# Set the number of posterior draws you want to get
num_samples = 2_000

# Simulate validation data (unseen during training)
val_sims = simulator.sample(200)
print(val_sims)

# Obtain num_samples samples of the parameter posterior for every validation dataset
post_draws = a.sample(conditions=val_sims, num_samples=num_samples)
print(post_draws)

# post_draws is a dictionary of draws with one element per named parameters
# post_draws.keys()

for i in range(20):
    f = bf.diagnostics.plots.pairs_posterior(
        estimates=post_draws,
        targets=val_sims,
        dataset_id=i,
        # variable_names=par_names,
    )
    plt.show()

# np.save(os.path.join(run_dir, "sbc_posterior_samples.npy"), all_post)
# np.save(os.path.join(run_dir, "sbc_true_params.npy"), all_true)

# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
fig = bf.diagnostics.recovery(
    estimates=post_draws, targets=val_sims, variable_names=param_labels
)
fig.savefig(os.path.join(run_dir, "recovery.png"), dpi=150, bbox_inches="tight")
print("Saved recovery.png")
plt.close(fig)

fig = bf.diagnostics.calibration_histogram(
    estimates=post_draws, targets=val_sims, variable_names=param_labels
)
fig.savefig(os.path.join(run_dir, "sbc_ranks.png"), dpi=150, bbox_inches="tight")
print("Saved sbc_ranks.png")
plt.close(fig)

fig = bf.diagnostics.calibration_ecdf(
    estimates=post_draws, targets=val_sims, variable_names=param_labels
)
fig.savefig(os.path.join(run_dir, "sbc_ecdf.png"), dpi=150, bbox_inches="tight")
print("Saved sbc_ecdf.png")
plt.close(fig)

plt.show()
