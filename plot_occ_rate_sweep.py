"""
Plot diagnostics for all runs produced by train_occ_rate_sweep.py.

For each run directory, saves:
    recovery.png       — true vs posterior-median scatter with 68%/95% CI
    sbc_ranks.png      — rank histograms (should be flat)
    sbc_ecdf.png       — rank ECDF (should follow the diagonal)
    pairs.png          — joint posterior scatter for 4 test cases (multi-param only)

Also saves a summary comparison plot across all runs:
    <sweep_dir>/occ_rate_sweep_<metric>.png

Usage:
    python plot_occ_rate_sweep.py <sweep_dir> [metric=width68]

Metrics:
    width68   median width of the 68% credible interval (posterior precision)
    rmse      RMS error of posterior median vs true value
    ci68      fraction of true values inside the 68% CI (calibration)
"""

import sys
import os
import glob

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import corner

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

NPG = ["#E64B35", "#4DBBD5", "#00A087", "#3C5488"]

# ---------------------------------------------------------------------------
# CLI args
# ---------------------------------------------------------------------------
sweep_dir = sys.argv[1]
metric = sys.argv[2] if len(sys.argv) > 2 else "width68"

VALID_METRICS = ("width68", "rmse", "ci68")
if metric not in VALID_METRICS:
    raise ValueError(f"metric must be one of {VALID_METRICS}, got '{metric}'")

METRIC_LABELS = {
    "width68": "Median 68% CI width (normalised)",
    "rmse": "RMSE (posterior median vs true, normalised)",
    "ci68": "Fraction within 68% CI",
}

MODEL_ORDER = ["gap", "sandbox", "main"]
MODEL_LABELS = {
    "gap": "1-param (gap: $w_0$)",
    "sandbox": r"2-param (sandbox: $\mu_\mathrm{SE}, \mu_\mathrm{SN}$)",
    "main": r"4-param (main: $\mu, \sigma$ for SE+SN)",
}
PARAM_LABELS = {
    "gap": [r"$w_0$"],
    "sandbox": [r"$\mu_\mathrm{SE}$", r"$\mu_\mathrm{SN}$"],
    "main": [
        r"$\mu_\mathrm{SE}$",
        r"$\mu_\mathrm{SN}$",
        r"$\sigma_\mathrm{SE}$",
        r"$\sigma_\mathrm{SN}$",
    ],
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
        width = hi - lo
        prior_range = true_theta.max(axis=0) - true_theta.min(axis=0)
        prior_range = np.where(prior_range > 0, prior_range, 1.0)
        return float(np.mean(width / prior_range))

    elif metric_name == "rmse":
        median = np.median(post_samples, axis=1)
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
# Per-run diagnostic plots
# ---------------------------------------------------------------------------


def plot_recovery(run_dir, true_theta, post_samples, param_labels, title):
    """True vs posterior-median scatter with 68% and 95% CI error bars."""
    n_test, n_posterior, n_params = post_samples.shape
    post_median = np.median(post_samples, axis=1)
    lo68 = np.percentile(post_samples, 16, axis=1)
    hi68 = np.percentile(post_samples, 84, axis=1)
    lo95 = np.percentile(post_samples, 2.5, axis=1)
    hi95 = np.percentile(post_samples, 97.5, axis=1)

    fig, axes = plt.subplots(1, n_params, figsize=(5 * n_params, 4.5), squeeze=False)
    for k, (ax, label) in enumerate(zip(axes[0], param_labels)):
        col = NPG[k % len(NPG)]
        lim = (true_theta[:, k].min(), true_theta[:, k].max())
        pad = (lim[1] - lim[0]) * 0.05
        lim = (lim[0] - pad, lim[1] + pad)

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
    out = os.path.join(run_dir, "recovery.png")
    fig.savefig(out, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Saved {out}")


def plot_sbc_ranks(run_dir, true_theta, post_samples, param_labels, title):
    """Rank histograms — should be flat if posterior is well-calibrated."""
    n_test, n_posterior, n_params = post_samples.shape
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
            range=(0, n_posterior),
            color=NPG[k % len(NPG)],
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
    out = os.path.join(run_dir, "sbc_ranks.png")
    fig.savefig(out, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Saved {out}")


def plot_sbc_ecdf(run_dir, true_theta, post_samples, param_labels, title):
    """Rank ECDFs — should follow the diagonal if posterior is well-calibrated."""
    n_test, n_posterior, n_params = post_samples.shape
    ranks = np.sum(post_samples < true_theta[:, np.newaxis, :], axis=1)
    x_uniform = np.linspace(0, 1, 200)

    rng = np.random.default_rng(0)
    sim_counts = rng.binomial(n_test, x_uniform[np.newaxis, :], (5000, len(x_uniform)))
    ci_lo = np.percentile(sim_counts / n_test, 0.5, axis=0)
    ci_hi = np.percentile(sim_counts / n_test, 99.5, axis=0)

    fig, axes = plt.subplots(1, n_params, figsize=(5 * n_params, 4), squeeze=False)
    for k, (ax, label) in enumerate(zip(axes[0], param_labels)):
        r_norm = np.sort(ranks[:, k] / n_posterior)
        ecdf_y = np.arange(1, n_test + 1) / n_test
        ax.fill_between(x_uniform, ci_lo, ci_hi, color="#cccccc", alpha=0.4)
        ax.plot(r_norm, ecdf_y, color=NPG[k % len(NPG)], lw=1.8)
        ax.plot(x_uniform, x_uniform, color="#333333", lw=1.2, ls="--", alpha=0.7)
        ax.set_xlabel(f"Normalised rank\n{label}")
        ax.set_title(label)
        if k == 0:
            ax.set_ylabel("Cumulative fraction")

    fig.suptitle(f"SBC ECDF — {title}", fontsize=10, y=1.02)
    fig.tight_layout()
    out = os.path.join(run_dir, "sbc_ecdf.png")
    fig.savefig(out, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Saved {out}")


def plot_pairs(run_dir, true_theta, post_samples, param_labels, title, n_cases=4):
    """
    Corner plots for a few representative test cases (multi-param only).
    Skipped for 1-parameter models.
    """
    n_test, n_posterior, n_params = post_samples.shape
    indices = np.linspace(0, n_test - 1, n_cases, dtype=int)

    if n_params == 1:
        # For 1-param models: grid of posterior histograms, one per test case
        ncols = 2
        nrows = (n_cases + 1) // 2
        fig, axes = plt.subplots(nrows, ncols, figsize=(8, 3.5 * nrows), squeeze=False)
        for i, idx in enumerate(indices):
            ax = axes[i // ncols, i % ncols]
            samps = post_samples[idx, :, 0]
            ax.hist(samps, bins=30, color=NPG[0], alpha=0.8, edgecolor="none")
            ax.axvline(
                true_theta[idx, 0], color="#333333", lw=1.5, ls="--", label="True"
            )
            ax.axvline(np.median(samps), color=NPG[1], lw=1.5, ls="-", label="Median")
            ax.set_xlabel(param_labels[0])
            ax.set_ylabel("Count")
            ax.set_title(f"Test case {idx}")
            if i == 0:
                ax.legend(frameon=False, fontsize=9)
        fig.suptitle(f"Posterior — {title}", fontsize=9, y=1.01)
        fig.tight_layout()
        out = os.path.join(run_dir, "pairs_00.png")
        fig.savefig(out, bbox_inches="tight", dpi=150)
        plt.close(fig)
        print(f"  Saved {out}")
        return

    for i, idx in enumerate(indices):
        samps = post_samples[idx]  # (n_posterior, n_params)
        truths = true_theta[idx]

        fig = corner.corner(
            samps,
            labels=param_labels,
            truths=truths,
            truth_color="#E64B35",
            show_titles=True,
            title_kwargs={"fontsize": 10},
            label_kwargs={"fontsize": 10},
            quantiles=[0.16, 0.5, 0.84],
        )
        fig.suptitle(f"{title}\ntest case {idx}", fontsize=9, y=1.01)
        out = os.path.join(run_dir, f"pairs_{i:02d}.png")
        fig.savefig(out, bbox_inches="tight", dpi=150)
        plt.close(fig)
        print(f"  Saved {out}")


# ---------------------------------------------------------------------------
# Discover and load all recovery files
# ---------------------------------------------------------------------------
pattern = os.path.join(sweep_dir, "*", "recovery_data.npz")
npz_files = sorted(glob.glob(pattern))

if not npz_files:
    raise FileNotFoundError(f"No recovery_data.npz found under {sweep_dir}")

print(f"Found {len(npz_files)} recovery files.")

records: dict = {m: [] for m in MODEL_ORDER}

for fpath in npz_files:
    run_dir = os.path.dirname(fpath)
    dirname = os.path.basename(run_dir)

    for model_name in MODEL_ORDER:
        if not dirname.startswith(model_name + "_"):
            continue

        data = np.load(fpath)
        true_theta = data["true_theta"]  # (n_test, n_params)
        post_samples = data["post_samples"]  # (n_test, n_posterior, n_params)
        n_planets = data["n_planets"]  # (n_test,)
        occ_rate = float(data["occ_rate"])
        mean_n_planets = float(np.mean(n_planets))

        param_labels = PARAM_LABELS[model_name]
        title = f"{MODEL_LABELS[model_name]}\nocc_rate={occ_rate:.3f}  "
        title += f"mean n_planets={mean_n_planets:.0f}"

        print(f"\n{dirname}")
        plot_recovery(run_dir, true_theta, post_samples, param_labels, title)
        plot_sbc_ranks(run_dir, true_theta, post_samples, param_labels, title)
        plot_sbc_ecdf(run_dir, true_theta, post_samples, param_labels, title)
        plot_pairs(run_dir, true_theta, post_samples, param_labels, title)

        val = compute_metric(metric, true_theta, post_samples)
        records[model_name].append((mean_n_planets, val, occ_rate))
        break

# ---------------------------------------------------------------------------
# Summary comparison plot
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5))

for model_name in MODEL_ORDER:
    pts = sorted(records[model_name])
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
print(f"\nSaved {out}")
plt.show()
