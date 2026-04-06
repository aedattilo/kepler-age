"""
Plot goodness-of-fit vs mean observed planets for all three model variants.

Loads recovery_data.npz files written by train_occ_rate_sweep.py and computes
a chosen metric from the full posterior samples.  The x-axis is the mean number
of detected planets across test simulations at each occ_rate.

Usage:
    python plot_occ_rate_sweep.py <sweep_dir> [metric=width68]

Metrics:
    width68   median width of the 68% credible interval (posterior precision)
    rmse      RMS error of posterior median vs true value
    ci68      fraction of true values inside the 68% CI (calibration)

Output:
    <sweep_dir>/occ_rate_sweep_<metric>.png
"""

import sys
import os
import glob

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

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
sweep_dir = sys.argv[1]
metric = sys.argv[2] if len(sys.argv) > 2 else "width68"

VALID_METRICS = ("width68", "rmse", "ci68")
if metric not in VALID_METRICS:
    raise ValueError(f"metric must be one of {VALID_METRICS}, got '{metric}'")

METRIC_LABELS = {
    "width68": "Median 68% CI width",
    "rmse": "RMSE (posterior median vs true)",
    "ci68": "Fraction within 68% CI",
}

MODEL_ORDER = ["gap", "sandbox", "main"]
MODEL_LABELS = {
    "gap": "1-param (gap: $w_0$)",
    "sandbox": r"2-param (sandbox: $\mu_\mathrm{SE}, \mu_\mathrm{SN}$)",
    "main": r"4-param (main: $\mu, \sigma$ for SE+SN)",
}
COLORS = {"gap": "#E64B35", "sandbox": "#4DBBD5", "main": "#3C5488"}


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------


def compute_metric(metric_name, true_theta, post_samples):
    """
    Compute a scalar goodness-of-fit metric, averaged over parameters and test sims.

    Parameters
    ----------
    true_theta   : (n_test, n_params)
    post_samples : (n_test, n_posterior, n_params)

    Returns
    -------
    float
    """
    n_test, n_posterior, n_params = post_samples.shape

    if metric_name == "width68":
        lo = np.percentile(post_samples, 16, axis=1)  # (n_test, n_params)
        hi = np.percentile(post_samples, 84, axis=1)
        width = hi - lo  # (n_test, n_params)
        # Normalise each parameter by its prior range so models are comparable
        prior_range = true_theta.max(axis=0) - true_theta.min(axis=0)
        prior_range = np.where(prior_range > 0, prior_range, 1.0)
        return float(np.mean(width / prior_range))

    elif metric_name == "rmse":
        median = np.median(post_samples, axis=1)  # (n_test, n_params)
        residuals = median - true_theta
        prior_range = true_theta.max(axis=0) - true_theta.min(axis=0)
        prior_range = np.where(prior_range > 0, prior_range, 1.0)
        return float(np.sqrt(np.mean((residuals / prior_range) ** 2)))

    elif metric_name == "ci68":
        lo = np.percentile(post_samples, 16, axis=1)
        hi = np.percentile(post_samples, 84, axis=1)
        inside = (true_theta >= lo) & (true_theta <= hi)
        return float(np.mean(inside))

    raise ValueError(f"Unknown metric: {metric_name}")


# ---------------------------------------------------------------------------
# Discover and load all recovery files
# ---------------------------------------------------------------------------
pattern = os.path.join(sweep_dir, "*", "recovery_data.npz")
npz_files = sorted(glob.glob(pattern))

if not npz_files:
    raise FileNotFoundError(f"No recovery_data.npz found under {sweep_dir}")

print(f"Found {len(npz_files)} recovery files.")

# Group by model name
records: dict = {m: [] for m in MODEL_ORDER}

for fpath in npz_files:
    dirname = os.path.basename(os.path.dirname(fpath))
    # dirname format: "{model}_{occ_rate:.3f}"
    for model_name in MODEL_ORDER:
        if dirname.startswith(model_name + "_"):
            data = np.load(fpath)
            true_theta = data["true_theta"]  # (n_test, n_params)
            post_samples = data["post_samples"]  # (n_test, n_posterior, n_params)
            n_planets = data["n_planets"]  # (n_test,)
            occ_rate = float(data["occ_rate"])

            val = compute_metric(metric, true_theta, post_samples)
            mean_n_planets = float(np.mean(n_planets))

            records[model_name].append((mean_n_planets, val, occ_rate))
            break

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5))

for model_name in MODEL_ORDER:
    pts = sorted(records[model_name])  # sort by mean n_planets
    if not pts:
        continue
    x = [p[0] for p in pts]
    y = [p[1] for p in pts]
    ax.plot(
        x,
        y,
        "o-",
        color=COLORS[model_name],
        lw=2,
        ms=7,
        label=MODEL_LABELS[model_name],
    )

if metric == "ci68":
    ax.axhline(0.68, color="#888888", lw=1.2, ls="--", alpha=0.7, label="Ideal (0.68)")

ax.set_xlabel("Mean observed planets per test simulation")
ax.set_ylabel(METRIC_LABELS[metric])
ax.set_title(f"Model comparison — {metric}\n{sweep_dir}")
ax.legend(frameon=False, fontsize=9)
ax.set_xscale("log")

plt.tight_layout()
out = os.path.join(sweep_dir, f"occ_rate_sweep_{metric}.png")
fig.savefig(out, bbox_inches="tight", dpi=150)
print(f"Saved {out}")
plt.show()
