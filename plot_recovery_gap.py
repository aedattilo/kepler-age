"""
Recovery plot for the 1-parameter gap ratio model.

Draws N test simulations from the prior + simulator, infers posteriors with
the trained model, and plots true w0 vs posterior median with 68% and 95% CI.

Usage:
    python plot_recovery_gap.py <stellar_fname> <comp_fname> <run_dir>
        [n_test=100] [n_posterior=1000]

Example:
    python plot_recovery_gap.py ../../completeness/test_stars.txt \\
                                ../../completeness/comp/out20260112_FGK_sample_stack.fits.gz \\
                                runs/out0404-gap_4_8_500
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

from summary_network import SummaryEncoderGap  # noqa: E402
from exoplanet_simulator import ExoplanetSimulator  # noqa: E402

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

stellar_fname = sys.argv[1]
comp_fname = sys.argv[2]
run_dir = sys.argv[3]
n_test = int(sys.argv[4]) if len(sys.argv) > 4 else 100
n_posterior = int(sys.argv[5]) if len(sys.argv) > 5 else 1000
cf_depth = int(sys.argv[6]) if len(sys.argv) > 6 else 4
output_dim = int(sys.argv[7]) if len(sys.argv) > 7 else 8

model_path = os.path.join(run_dir, "model.keras")

stars = pd.read_csv(stellar_fname, delimiter=",")
n_stars_total = len(stars)

hdulist = fits.open(comp_fname)
probtot_FGK = np.transpose(hdulist[0].data, axes=(0, 2, 1))
prihdr = hdulist[0].header
c_pers = np.geomspace(prihdr["MINPER"], prihdr["MAXPER"], prihdr["NPER"])
c_radii = np.geomspace(prihdr["MINRP"], prihdr["MAXRP"], prihdr["NRP"])

rp_bin_edges = np.array([1.0, 1.8, 4.0])
planet_shape = len(rp_bin_edges) - 1
comp_shape = (len(c_pers), len(c_radii))
n_params = 1

exoplanet_sim = ExoplanetSimulator(
    n_stars_total,
    probtot_FGK,
    c_radii,
    c_pers,
    rp_bin_edges,
    sigma_max=0.10,
    fixed_mu_se=1.3,
    fixed_mu_sn=2.4,
    fixed_sigma_se=0.25,
    fixed_sigma_sn=0.5,
    fixed_occ_rate=25.0,
)

PRIOR_LOWER = np.array([0.3])
PRIOR_UPPER = np.array([0.95])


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

summary_net = SummaryEncoderGap(
    planet_rad_bins=rp_bin_edges,
    comp_rad_bins=c_radii,
    planet_shape=planet_shape,
    comp_shape=comp_shape,
    output_dim=output_dim,
)
inference_net = bf.networks.CouplingFlow(depth=cf_depth, transform="affine")
workflow = bf.BasicWorkflow(
    simulator=simulator,
    adapter=adapter,
    inference_network=inference_net,
    summary_network=summary_net,
    standardize="inference_variables",
)

print("Loading model...", flush=True)
workflow.approximator = keras.saving.load_model(model_path)

# ---------------------------------------------------------------------------
# Run inference on N test cases
# ---------------------------------------------------------------------------
true_vals = np.empty(n_test)
post_median = np.empty(n_test)
post_lo68 = np.empty(n_test)
post_hi68 = np.empty(n_test)
post_lo95 = np.empty(n_test)
post_hi95 = np.empty(n_test)

print(f"Running {n_test} test cases...", flush=True)
for i in range(n_test):
    if i % 20 == 0:
        print(f"  {i}/{n_test}", flush=True)
    sim = simulator.sample(1)
    true_vals[i] = sim["theta"][0, 0]
    single = {k: v[0:1] for k, v in sim.items()}
    result = workflow.sample(conditions=single, num_samples=n_posterior)
    samples = np.array(result["theta"]).reshape(n_posterior, n_params)[:, 0]
    post_median[i] = np.median(samples)
    post_lo68[i] = np.percentile(samples, 16)
    post_hi68[i] = np.percentile(samples, 84)
    post_lo95[i] = np.percentile(samples, 2.5)
    post_hi95[i] = np.percentile(samples, 97.5)

print("Done.", flush=True)

# ---------------------------------------------------------------------------
# Recovery plot
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 5))

lim = (PRIOR_LOWER[0], PRIOR_UPPER[0])

# 95% CI error bars (thin)
ax.errorbar(
    true_vals,
    post_median,
    yerr=[post_median - post_lo95, post_hi95 - post_median],
    fmt="none",
    ecolor="#E64B35",
    alpha=0.25,
    elinewidth=1.0,
    capsize=0,
    label="95% CI",
)
# 68% CI error bars (thick)
ax.errorbar(
    true_vals,
    post_median,
    yerr=[post_median - post_lo68, post_hi68 - post_median],
    fmt="none",
    ecolor="#E64B35",
    alpha=0.6,
    elinewidth=2.5,
    capsize=0,
    label="68% CI",
)
# posterior median points
ax.scatter(
    true_vals, post_median, color="#E64B35", s=18, zorder=3, label="Posterior median"
)
# 1:1 line
ax.plot(lim, lim, color="#333333", lw=1.2, ls="--", alpha=0.7, label="Ideal (1:1)")

ax.set_xlim(*lim)
ax.set_ylim(*lim)
ax.set_xlabel(r"True $w_0$")
ax.set_ylabel(r"Inferred $w_0$")
ax.set_title(f"Recovery — {n_test} test simulations\n{run_dir}")
ax.legend(frameon=False, fontsize=9)
ax.set_aspect("equal")

plt.tight_layout()
out = os.path.join(run_dir, "recovery.png")
fig.savefig(out, bbox_inches="tight", dpi=150)
print(f"Saved {out}")
plt.show()
