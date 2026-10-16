"""
Plot diagnostics for all runs produced by eval_nstars.py.

For each run directory, saves per-run diagnostic plots (if not already present):
    recovery.png    — true vs posterior-median scatter with 68%/95% CI
    sbc_ecdf.png    — rank ECDF (should follow the diagonal)

Also saves a summary comparison plot across all runs:
    <sweep_dir>/nstars_sweep_<metric>.png

The X-axis is n_stars (log scale). Each model variant gets one curve.
Vertical dashed lines mark the actual stellar sample sizes from the
Berger, Bouma, and (optionally) Lu catalogs, so you can read off which
model complexity is appropriate for each dataset.

Usage
-----
    python plot_nstars_sweep.py <sweep_dir> [--metric width68]
        [--n_old 85000] [--n_young 3000] [--n_bouma 15000] [--n_lu 500]

Metrics
-------
    width68   median width of the 68% credible interval (posterior precision)
    rmse      RMS error of posterior median vs true value (normalised)
    ci68      fraction of true values inside the 68% CI (calibration)
"""

import argparse
import glob
import os

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

from sbiocc.model_configs import MODEL_ORDER, MODEL_LABELS, COLORS, PARAM_DISPLAY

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

VALID_METRICS = ("width68", "rmse", "ci68")

METRIC_LABELS = {
    "width68": "Median 68% CI width \n(normalised by prior range)",
    "rmse": "RMSE — posterior median vs true (normalised)",
    "ci68": "Empirical 68% coverage (ideal = 0.68)",
}

# Real sample sizes to annotate (defaults; can be overridden via CLI)
REAL_SAMPLES = {
    "Berger old": (85_000, "#3C5488", "--"),
    "Berger young": (3_000, "#E64B35", "--"),
    "Bouma": (15_000, "#00A087", ":"),
}


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------


def compute_metric(
    metric_name: str, true_theta: np.ndarray, post_samples: np.ndarray
) -> float:
    """
    Scalar goodness-of-fit metric, averaged over parameters and test sims.

    Parameters
    ----------
    true_theta   : (n_test, n_params)
    post_samples : (n_test, n_posterior, n_params)
    """
    prior_range = true_theta.max(axis=0) - true_theta.min(axis=0)
    prior_range = np.where(prior_range > 0, prior_range, 1.0)

    if metric_name == "width68":
        lo = np.percentile(post_samples, 16, axis=1)
        hi = np.percentile(post_samples, 84, axis=1)
        return float(np.mean((hi - lo) / prior_range))

    if metric_name == "rmse":
        median = np.median(post_samples, axis=1)
        residuals = (median - true_theta) / prior_range
        return float(np.sqrt(np.mean(residuals**2)))

    if metric_name == "ci68":
        lo = np.percentile(post_samples, 16, axis=1)
        hi = np.percentile(post_samples, 84, axis=1)
        inside = (true_theta >= lo) & (true_theta <= hi)
        return float(np.mean(inside))

    raise ValueError(f"Unknown metric: {metric_name!r}")


def compute_per_param_metric(
    metric_name: str, true_theta: np.ndarray, post_samples: np.ndarray
) -> np.ndarray:
    """Return a metric value per parameter (shape: n_params)."""
    n_params = true_theta.shape[1]
    prior_range = true_theta.max(axis=0) - true_theta.min(axis=0)
    prior_range = np.where(prior_range > 0, prior_range, 1.0)
    out = np.empty(n_params)

    for k in range(n_params):
        tt = true_theta[:, k : k + 1]
        ps = post_samples[:, :, k : k + 1]
        out[k] = compute_metric(metric_name, tt, ps)

    return out


# ---------------------------------------------------------------------------
# Per-run diagnostic plots (re-generate if not already present)
# ---------------------------------------------------------------------------

NPG = ["#E64B35", "#4DBBD5", "#00A087", "#3C5488"]


def _maybe_plot_recovery(run_dir, true_theta, post_samples, param_labels, title):
    out = os.path.join(run_dir, "recovery.png")
    if os.path.exists(out):
        return
    n_params = post_samples.shape[2]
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
    fig.savefig(out, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Saved {out}")


def _maybe_plot_sbc_ecdf(run_dir, true_theta, post_samples, param_labels, title):
    out = os.path.join(run_dir, "sbc_ecdf.png")
    if os.path.exists(out):
        return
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
    fig.savefig(out, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Saved {out}")


# ---------------------------------------------------------------------------
# Summary plots
# ---------------------------------------------------------------------------


def _plot_summary_single(
    sweep_dir: str,
    records: dict,
    metric: str,
    real_samples: dict,
    xaxis: str,
) -> None:
    """One curve per model variant. xaxis is 'nstars', 'nplanets', or 'both'."""
    fig, ax = plt.subplots(figsize=(9, 5))

    for model_name in MODEL_ORDER:
        pts = sorted(records[model_name])  # sorted by n_stars
        if not pts:
            continue
        x_nstars = np.array([p[0] for p in pts])
        x_npl = np.array([p[2] for p in pts])
        y = np.array([p[1] for p in pts])

        x = x_nstars if xaxis == "nstars" else x_npl
        ax.plot(
            x,
            y,
            "o-",
            color=COLORS[model_name],
            lw=2,
            ms=7,
            label=MODEL_LABELS[model_name],
        )

    if xaxis == "nstars":
        for label, (n_stars, color, ls) in real_samples.items():
            ax.axvline(n_stars, color=color, lw=1.5, ls=ls, alpha=0.8)
            ax.text(
                n_stars * 1.05,
                ax.get_ylim()[1] * 0.95,
                label,
                color=color,
                fontsize=9,
                va="top",
            )

    if metric == "ci68":
        ax.axhline(
            0.68, color="#888888", lw=1.2, ls="--", alpha=0.7, label="Ideal (0.68)"
        )

    if xaxis == "nstars":
        ax.set_xlabel("Stellar sample size $N_\\star$")
        suffix = "_nstars"
        ax.set_title(f"Recovery quality vs. stellar sample size — {metric}")
    elif xaxis == "nplanets":
        ax.set_xlabel("Mean number of detected planets")
        suffix = "_nplanets"
        ax.set_title(f"Recovery quality vs. planet count — {metric}")
    else:  # both
        ax.set_xlabel("Stellar sample size $N_\\star$")
        suffix = ""
        ax.set_title(f"Recovery quality vs. sample size — {metric}")
        # Add secondary x-axis for n_planets
        ax2 = ax.twiny()
        for model_name in MODEL_ORDER:
            pts = sorted(records[model_name])
            if not pts:
                continue
            x_npl = np.array([p[2] for p in pts])
            y = np.array([p[1] for p in pts])
            ax2.plot(x_npl, y, alpha=0)  # invisible, just to set axis limits
        ax2.set_xscale("log")
        ax2.set_xlabel("Mean number of detected planets")

        for label, (n_stars, color, ls) in real_samples.items():
            ax.axvline(n_stars, color=color, lw=1.5, ls=ls, alpha=0.8)
            ax.text(
                n_stars * 1.05,
                ax.get_ylim()[1] * 0.95,
                label,
                color=color,
                fontsize=9,
                va="top",
            )

    ax.set_ylabel(METRIC_LABELS[metric])
    ax.set_xscale("log")
    ax.legend(frameon=False, fontsize=9, loc="upper right")

    fig.tight_layout()
    out = os.path.join(sweep_dir, f"nstars_sweep_{metric}{suffix}.png")
    fig.savefig(out, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def plot_summary(
    sweep_dir: str,
    records: dict,
    metric: str,
    real_samples: dict,
) -> None:
    """Generate three summary plots: vs n_stars, vs n_planets, and dual-axis."""
    _plot_summary_single(sweep_dir, records, metric, real_samples, "nstars")
    _plot_summary_single(sweep_dir, records, metric, real_samples, "nplanets")
    _plot_summary_single(sweep_dir, records, metric, real_samples, "both")


def _plot_per_param_single(
    sweep_dir: str,
    records_per_param: dict,
    metric: str,
    real_samples: dict,
    xaxis: str,
) -> None:
    """One subplot per free parameter. xaxis is 'nstars', 'nplanets', or 'both'."""
    all_params: list = []
    for model_name in MODEL_ORDER:
        for param in records_per_param.get(model_name, {}).keys():
            if param not in all_params:
                all_params.append(param)

    if not all_params:
        return

    ncols = min(len(all_params), 3)
    nrows = (len(all_params) + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(6 * ncols, 4.5 * nrows), squeeze=False
    )

    for idx, param in enumerate(all_params):
        ax = axes[idx // ncols][idx % ncols]
        for model_name in MODEL_ORDER:
            param_data = records_per_param.get(model_name, {}).get(param)
            if not param_data:
                continue
            pts = sorted(param_data)
            x_nstars = np.array([p[0] for p in pts])
            x_npl = np.array([p[2] for p in pts])
            y = np.array([p[1] for p in pts])

            x = x_nstars if xaxis == "nstars" else x_npl
            ax.plot(
                x,
                y,
                "o-",
                color=COLORS[model_name],
                lw=1.8,
                ms=6,
                label=MODEL_LABELS[model_name],
            )

            if xaxis == "both":
                ax2 = ax.twiny()
                ax2.plot(x_npl, y, alpha=0)
                ax2.set_xscale("log")
                if idx < ncols:
                    ax2.set_xlabel("Mean $N_{\\rm planets}$")
                else:
                    ax2.set_xticklabels([])

        if xaxis == "nstars" or xaxis == "both":
            for label, (n_stars, color, ls) in real_samples.items():
                ax.axvline(n_stars, color=color, lw=1.2, ls=ls, alpha=0.7)

        if metric == "ci68":
            ax.axhline(0.68, color="#888888", lw=1.0, ls="--", alpha=0.6)

        if xaxis == "nstars" or xaxis == "both":
            ax.set_xlabel("$N_\\star$")
        else:
            ax.set_xlabel("Mean $N_{\\rm planets}$")
        ax.set_ylabel(METRIC_LABELS[metric])
        ax.set_title(PARAM_DISPLAY.get(param, param))
        ax.set_xscale("log")
        if idx == 0:
            ax.legend(frameon=False, fontsize=8)

    for idx in range(len(all_params), nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    if xaxis == "nstars":
        suffix = "_nstars"
    elif xaxis == "nplanets":
        suffix = "_nplanets"
    else:
        suffix = ""

    fig.suptitle(f"Per-parameter recovery — {metric}", fontsize=12)
    fig.tight_layout()
    out = os.path.join(sweep_dir, f"nstars_sweep_{metric}_per_param{suffix}.png")
    fig.savefig(out, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def plot_per_param_summary(
    sweep_dir: str,
    records_per_param: dict,
    metric: str,
    real_samples: dict,
) -> None:
    """Generate three per-param plots: vs n_stars, vs n_planets, and dual-axis."""
    _plot_per_param_single(sweep_dir, records_per_param, metric, real_samples, "nstars")
    _plot_per_param_single(
        sweep_dir, records_per_param, metric, real_samples, "nplanets"
    )
    _plot_per_param_single(sweep_dir, records_per_param, metric, real_samples, "both")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot n_stars sweep results.")
    parser.add_argument("sweep_dir", help="Directory produced by eval_nstars.py")
    parser.add_argument("--metric", default="width68", choices=VALID_METRICS)
    parser.add_argument(
        "--n_old",
        type=int,
        default=85_000,
        help="N_stars for Berger old subsample annotation",
    )
    parser.add_argument(
        "--n_young",
        type=int,
        default=3_000,
        help="N_stars for Berger young subsample annotation",
    )
    parser.add_argument(
        "--n_bouma",
        type=int,
        default=15_000,
        help="N_stars for Bouma annotation (0 to disable)",
    )
    parser.add_argument(
        "--n_lu", type=int, default=0, help="N_stars for Lu annotation (0 to disable)"
    )
    args = parser.parse_args()

    # Build real-sample annotation dict
    real_samples: dict = {}
    if args.n_old:
        real_samples["Berger old"] = (args.n_old, "#3C5488", "--")
    if args.n_young:
        real_samples["Berger young"] = (args.n_young, "#E64B35", "--")
    if args.n_bouma:
        real_samples["Bouma"] = (args.n_bouma, "#00A087", ":")
    if args.n_lu:
        real_samples["Lu"] = (args.n_lu, "#F39B7F", ":")

    # Discover recovery files
    pattern = os.path.join(args.sweep_dir, "*", "recovery_data.npz")
    npz_files = sorted(glob.glob(pattern))

    if not npz_files:
        raise FileNotFoundError(f"No recovery_data.npz found under {args.sweep_dir}")

    print(f"Found {len(npz_files)} recovery files.")

    # Records: model_name → list of (n_stars_val, metric_value)
    records: dict = {m: [] for m in MODEL_ORDER}
    # Per-parameter records: model_name → {param_name: [(n_stars, metric_value)]}
    records_per_param: dict = {m: {} for m in MODEL_ORDER}

    for fpath in sorted(npz_files):
        run_dir = os.path.dirname(fpath)
        dirname = os.path.basename(run_dir)

        matched_model = None
        for model_name in MODEL_ORDER:
            if dirname.startswith(model_name + "_"):
                matched_model = model_name
                break

        if matched_model is None:
            print(f"  [SKIP] unrecognised directory name: {dirname}")
            continue

        data = np.load(fpath)
        true_theta = data["true_theta"]
        post_samples = data["post_samples"]
        n_planets = data["n_planets"]
        n_stars_val = int(data["n_stars_val"]) if "n_stars_val" in data else None

        # Infer n_stars from directory name if not stored
        if n_stars_val is None:
            try:
                n_stars_val = int(dirname.split("_")[-1])
            except ValueError:
                n_stars_val = int(np.mean(n_planets))

        mean_n_planets = float(np.mean(n_planets))

        # Load theta_labels from config.json if present
        config_path = os.path.join(run_dir, "config.json")
        if os.path.exists(config_path):
            import json

            with open(config_path) as _f:
                cfg = json.load(_f)
            raw_labels = cfg["theta_labels"]
            param_labels = [PARAM_DISPLAY.get(p, p) for p in raw_labels]
        else:
            n_params = true_theta.shape[1]
            param_labels = [f"param_{k}" for k in range(n_params)]
            raw_labels = param_labels

        title = (
            f"{MODEL_LABELS[matched_model]}  n_stars={n_stars_val}"
            + f"  mean_npl={mean_n_planets:.0f}"
        )

        print(f"\n{dirname}")
        _maybe_plot_recovery(run_dir, true_theta, post_samples, param_labels, title)
        _maybe_plot_sbc_ecdf(run_dir, true_theta, post_samples, param_labels, title)

        val = compute_metric(args.metric, true_theta, post_samples)
        records[matched_model].append((n_stars_val, val, mean_n_planets))

        # Per-parameter records
        per_param = compute_per_param_metric(args.metric, true_theta, post_samples)
        for k, pname in enumerate(raw_labels):
            records_per_param[matched_model].setdefault(pname, [])
            records_per_param[matched_model][pname].append(
                (n_stars_val, float(per_param[k]), mean_n_planets)
            )

    plot_summary(args.sweep_dir, records, args.metric, real_samples)
    plot_per_param_summary(args.sweep_dir, records_per_param, args.metric, real_samples)

    print("\nDone.")
