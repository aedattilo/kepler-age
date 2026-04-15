"""
Check SE fraction in true vs observed populations for 3 sample thetas.

Usage:
    python check_se_fraction.py <stellar_fname> <comp_fname>
"""

import sys
import os
import numpy as np
import pandas as pd
from astropy.io import fits
import matplotlib.pyplot as plt

if "KERAS_BACKEND" not in os.environ:
    os.environ["KERAS_BACKEND"] = "tensorflow"

from exoplanet_simulator import ExoplanetSimulator

stellar_fname = sys.argv[1]
comp_fname    = sys.argv[2]

stars = pd.read_csv(stellar_fname, delimiter=",")
n_stars_total = len(stars)

hdulist = fits.open(comp_fname)
probtot = np.transpose(hdulist[0].data, axes=(0,2,1))
prihdr  = hdulist[0].header
c_pers  = np.geomspace(prihdr["MINPER"], prihdr["MAXPER"], prihdr["NPER"])
c_radii = np.geomspace(prihdr["MINRP"],  prihdr["MAXRP"],  prihdr["NRP"])

rp_bin_edges = np.geomspace(1.0, 4.0, 16)
context = np.packbits(np.ones(n_stars_total, dtype=bool))

# plt.figure()
# plt.imshow(probtot[0], origin="lower")
# plt.show()

# 3 sample thetas: [mu_se, mu_sn, sigma_se, sigma_sn]
thetas = [
    np.array([1.3, 2.5, 0.1, 0.5]),   # typical
    np.array([1.3, 2.5, 0.1, 0.1]),   # narrow, small means
    np.array([1.3, 2.5, 1.0, 1.0]),   # wide, large means
]

n_trials = 2  # average over multiple draws to reduce noise

print(f"{'theta':40s}  {'frac_se_true':>13}  {'n_obs_se':>8}  {'n_obs_sn':>8}  {'n_true':>7}  {'n_obs':>6}")
print("-" * 90)

for theta in thetas:
    sim = ExoplanetSimulator(
        n_stars_total, probtot, c_radii, c_pers, rp_bin_edges,
        fixed_w0=0.5, fixed_occ_rate=10.0,
    )


    frac_true_vals, n_obs_se_vals, n_obs_sn_vals, n_true_vals, n_obs_vals = [], [], [], [], []
    for _ in range(n_trials):
        rp, c, _, _ = sim(theta, context)

        plt.figure()
        plt.stairs(rp, rp_bin_edges)
        plt.xscale('log')

        # plt.figure()
        # plt.plot(c.sum(axis=1))
        plt.show()

        d = sim.last_diag
        frac_true_vals.append(d["frac_se_true"])
        n_obs_se_vals.append(d["n_obs_se"])
        n_obs_sn_vals.append(d["n_obs"] - d["n_obs_se"])
        n_true_vals.append(d["n_true"])
        n_obs_vals.append(d["n_obs"])

    label = f"mu_se={theta[0]:.1f} mu_sn={theta[1]:.1f} sig_se={theta[2]:.1f} sig_sn={theta[3]:.1f}"
    print(
        f"{label:40s}  {np.mean(frac_true_vals):13.3f}  {np.mean(n_obs_se_vals):8.0f}"
        f"  {np.mean(n_obs_sn_vals):8.0f}  {np.mean(n_true_vals):7.0f}  {np.mean(n_obs_vals):6.0f}"
    )
