"""
Inspect a BayesFlow training .pkl file produced by occ_model.py.

Usage:
    python look_at_training.py training.pkl
"""

import sys
import pickle

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ---------------------------------------------------------------------------
# Nature Publishing Group color palette
# ---------------------------------------------------------------------------
NPG = [
    "#E64B35",  # red
    "#4DBBD5",  # blue
    "#00A087",  # teal
    "#3C5488",  # dark blue
    "#F39B7F",  # salmon
    "#8491B4",  # lavender
    "#91D1C2",  # light teal
    "#DC0000",  # bright red
    "#7E6148",  # brown
    "#B09C85",  # tan
]

# ---------------------------------------------------------------------------
# Matplotlib style
# ---------------------------------------------------------------------------
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 11,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "figure.dpi": 150,
    }
)

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
fname = sys.argv[1]
with open(fname, "rb") as f:
    data = pickle.load(f)

theta = data["theta"]            # (N, 4)
x_planets = data["x_planets"]   # (N, 16)
n_stars = data["n_stars"].flatten()
n_planets = data["n_planets"].flatten()
N = len(theta)

print(f"Loaded {N:,} samples from '{fname}'")
for k, v in data.items():
    print(f"  {k:12s}  shape={v.shape}  dtype={v.dtype}")

# ---------------------------------------------------------------------------
# Planet radius bin edges (fixed in occ_model.py)
# ---------------------------------------------------------------------------
rp_bin_edges = np.geomspace(1.0, 4.0, 17)
rp_bin_centers = 0.5 * (rp_bin_edges[:-1] + rp_bin_edges[1:])

# ---------------------------------------------------------------------------
# Figure 1: Parameter and scalar distributions
# ---------------------------------------------------------------------------
param_labels = [r"$\mu_\mathrm{SE}$", r"$\mu_\mathrm{SN}$",
                r"$\sigma_\mathrm{SE}$", r"$\sigma_\mathrm{SN}$"]
prior_lower = [1.0, 2.2, 0.5, 0.5]
prior_upper = [1.5, 3.0, 1.5, 1.5]

fig1, axes1 = plt.subplots(2, 3, figsize=(13, 7))
axes1 = axes1.flatten()

for i in range(4):
    ax = axes1[i]
    ax.hist(theta[:, i], bins=80, color=NPG[i], alpha=0.88, edgecolor="none")
    for bound in (prior_lower[i], prior_upper[i]):
        ax.axvline(bound, color="#333333", lw=1.2, ls="--", alpha=0.6)
    ax.set_xlabel(param_labels[i], fontsize=12)
    ax.set_ylabel("Count")
    ax.set_title(param_labels[i], fontsize=12)

ax = axes1[4]
ax.hist(n_stars, bins=80, color=NPG[4], alpha=0.88, edgecolor="none")
ax.set_xlabel(r"$n_\mathrm{stars}$ per subsample", fontsize=11)
ax.set_ylabel("Count")
ax.set_title("Stars per subsample")

ax = axes1[5]
ax.hist(n_planets, bins=80, color=NPG[5], alpha=0.88, edgecolor="none")
ax.set_xlabel(r"$n_\mathrm{planets}$ detected", fontsize=11)
ax.set_ylabel("Count")
ax.set_title("Detected planets per subsample")

fig1.suptitle(f"{fname}  —  {N:,} samples", fontsize=12, y=1.01)
fig1.tight_layout()
out1 = fname.replace(".pkl", "_params.png")
fig1.savefig(out1, bbox_inches="tight", dpi=150)
print(f"Saved {out1}")

# ---------------------------------------------------------------------------
# Figure 2: Observed vs intrinsic for 9 random simulations (3x3 grid)
# ---------------------------------------------------------------------------
from scipy.stats import norm  # noqa: E402

W0 = 0.75       # hardcoded in simulator
OCC_RATE = 25.0  # hardcoded in simulator


def intrinsic_counts(theta, n_stars, rp_bin_edges):
    """Expected planet counts per bin from the intrinsic mixture, ignoring completeness."""
    mu_se, mu_sn, sigma_se, sigma_sn = theta
    centers = 0.5 * (rp_bin_edges[:-1] + rp_bin_edges[1:])
    dlog = np.diff(np.log10(rp_bin_edges))

    pdf_se = norm.pdf(
        np.log10(centers),
        loc=np.log10(mu_se),
        scale=np.log10(1 + (sigma_se / mu_se) ** 2),
    )
    pdf_sn = norm.pdf(
        np.log10(centers),
        loc=np.log10(mu_sn),
        scale=np.log10(1 + (sigma_sn / mu_sn) ** 2),
    )
    return n_stars * OCC_RATE * (W0 * pdf_se + (1 - W0) * pdf_sn) * dlog


rng = np.random.default_rng(42)
idx9 = rng.choice(N, 9, replace=False)

fig2, axes2 = plt.subplots(3, 3, figsize=(13, 10), sharex=True)
axes2 = axes2.flatten()

for plot_i, sim_i in enumerate(idx9):
    ax = axes2[plot_i]
    th = theta[sim_i]
    ns = int(n_stars[sim_i])
    obs = x_planets[sim_i]
    intr = intrinsic_counts(th, ns, rp_bin_edges)

    # Scale intrinsic to same total as observed so shapes are directly comparable
    scale = obs.sum() / intr.sum() if intr.sum() > 0 else 1.0
    intr_scaled = intr * scale

    ax.stairs(obs, rp_bin_edges, color=NPG[0], lw=1.8, label="Observed")
    ax.stairs(intr_scaled, rp_bin_edges, color=NPG[1], lw=1.8, ls="--", label="Intrinsic (rescaled)")

    # Mark peak radii
    for mu, color in [(th[0], NPG[2]), (th[1], NPG[3])]:
        ax.axvline(mu, color=color, lw=0.9, ls=":", alpha=0.8)

    ax.set_xscale("log")
    ax.set_xticks([1.0, 1.5, 2.0, 3.0, 4.0])
    ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax.tick_params(labelsize=8)
    ax.set_title(
        rf"$\mu$=({th[0]:.2f}, {th[1]:.2f})  $\sigma$=({th[2]:.2f}, {th[3]:.2f})"
        f"\n$n_*$={ns:,}",
        fontsize=8,
    )

    if plot_i % 3 == 0:
        ax.set_ylabel("Planets per bin", fontsize=9)
    if plot_i >= 6:
        ax.set_xlabel(r"$R_p$ ($R_\oplus$)", fontsize=9)

axes2[0].legend(frameon=False, fontsize=9)
fig2.suptitle(
    f"Observed vs intrinsic  —  9 random simulations from {fname}", fontsize=11
)
fig2.tight_layout()
out2 = fname.replace(".pkl", "_planets.png")
fig2.savefig(out2, bbox_inches="tight", dpi=150)
print(f"Saved {out2}")

plt.show()
