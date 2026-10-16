"""
Generate paper sweep figures: recovery metrics vs n_stars across all models.

Discovers recovery_data.npz files under <prod_dir>/*/eval/*_NNNNN/, computes
goodness-of-fit metrics, and produces:
    paper/figures/fig_sweep_{metric}.pdf            (one curve per model)
    paper/figures/fig_sweep_{metric}_per_param.pdf  (one subplot per parameter)

Companion numbers are written to paper/metrics/sweep_{metric}_{model}.txt, one
file per model (no n_stars suffix -- these figures span the whole sweep).

Usage:
    # default sweep figure over runs/production:
    python plot_sweep.py

    # a different metric, or the ensemble evals:
    python plot_sweep.py --metric ci68
    python plot_sweep.py --metric rmse --prod_dir runs/ensemble

Options:
    --metric    Metric to plot: width68, rmse, or ci68 (default: width68).
    --prod_dir  Root holding <run>/eval/ (default: runs/production).
    --fig_dir   Output directory (default: paper/figures).
    --out       Explicit output path for the aggregate figure.
    --out_per_param  Explicit output path for the per-parameter figure.
"""

import argparse
import glob
import json
import os
from typing import Dict, Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from sbiocc.model_configs import MODEL_ORDER, MODEL_LABELS, COLORS, PARAM_DISPLAY, MARKERS, LINES
from plot_nstars_sweep import compute_metric, compute_per_param_metric, METRIC_LABELS
from sbiocc import paper_metrics as pm

VALID_METRICS = ("width68", "rmse", "ci68")

# Real sample sizes to annotate
REAL_SAMPLES = {
    "Kepler old": (81_000, "darkgray", ":"),
    "Kepler young": (2_000, "darkgray", ":"),
    "PLATO Prime": (15_000, "darkgray", ":"),
}


def write_sweep_metrics(model, metric, pts, per_param, param_names, ensemble):
    """Write the aggregate and per-parameter metric at each n_stars -- i.e. the
    numbers behind both sweep figures, for one model."""
    by_nstars = {n: [n, npl, val] for n, val, npl in pts}
    for name in param_names:
        for n, val, _ in per_param.get(name, []):
            by_nstars.setdefault(n, [n, float("nan"), float("nan")]).append(val)

    cols = "".join(f"{p:>12}" for p in param_names)
    rows = [f"{'n_stars':>9} {'mean_npl':>10} {'all_params':>12}{cols}"]
    for n in sorted(by_nstars):
        vals = by_nstars[n]
        rest = "".join(f"{v:12.4f}" for v in vals[3:])
        rows.append(f"{vals[0]:9d} {vals[1]:10.1f} {vals[2]:12.4f}{rest}")

    path = pm.metrics_path(f"sweep_{metric}", model, None, ensemble)
    hdr = pm.header(
        f"Sweep: {METRIC_LABELS[metric]} vs stellar sample size",
        model,
        None,
        ensemble,
        extra=[f"metric  : {metric}", f"n_points: {len(by_nstars)}"],
    )
    pm.write(path, hdr, "\n".join(rows))


def discover_runs(prod_dir: str) -> list:
    """Find all recovery_data.npz files and parse model name + n_stars."""
    pattern = os.path.join(prod_dir, "*", "eval", "*", "recovery_data.npz")
    npz_files = sorted(glob.glob(pattern))

    runs = []
    for fpath in npz_files:
        run_dir = os.path.dirname(fpath)
        dirname = os.path.basename(run_dir)  # e.g. "2param_05000"
        # Parent structure: {prod_dir}/{model_dir}/eval/{dirname}/
        model_dir = os.path.basename(os.path.dirname(os.path.dirname(run_dir)))

        matched_model = None
        for model_name in MODEL_ORDER:
            if dirname.startswith(model_name + "_") and model_dir == model_name:
                matched_model = model_name
                break
        if matched_model is None:
            print(f"  [SKIP] {model_dir}/eval/{dirname}")
            continue

        runs.append((fpath, run_dir, matched_model))

    return runs


def load_run(fpath: str, run_dir: str) -> tuple:
    """Load one recovery_data.npz and its config."""
    data = np.load(fpath)
    true_theta = data["true_theta"]
    post_samples = data["post_samples"]
    n_planets = data["n_planets"]
    n_stars_val = int(data["n_stars_val"]) if "n_stars_val" in data else None

    if n_stars_val is None:
        dirname = os.path.basename(run_dir)
        try:
            n_stars_val = int(dirname.split("_")[-1])
        except ValueError:
            n_stars_val = 0

    mean_n_planets = float(np.mean(n_planets))

    # Load parameter labels from config.json
    config_path = os.path.join(run_dir, "config.json")
    if os.path.exists(config_path):
        with open(config_path) as f:
            cfg = json.load(f)
        raw_labels = cfg["theta_labels"]
    else:
        n_params = true_theta.shape[1]
        raw_labels = [f"param_{k}" for k in range(n_params)]

    return true_theta, post_samples, n_stars_val, mean_n_planets, raw_labels


def plot_aggregate(
    fig_dir: str, records: dict, metric: str, out: Optional[str] = None
) -> None:
    """Sweep plot: metric vs n_stars, with mean n_planets on top x-axis."""
    fig, ax = plt.subplots(figsize=(9, 5))
    # Set the scale before anything reads the limits: the twin axis below copies
    # them, and switching to log afterwards would rescale ax but not the twin.
    ax.set_xscale("log")

    # Collect all (n_stars, mean_npl) pairs for the top-axis mapping
    all_nstars = []
    all_npl = []

    for model_name in MODEL_ORDER:
        pts = sorted(records.get(model_name, []))
        if not pts:
            continue
        x = np.array([p[0] for p in pts])
        y_metric = np.array([p[1] for p in pts])
        npl = np.array([p[2] for p in pts])

        ax.plot(
            x,
            y_metric,
            color=COLORS[model_name],
            ls=LINES[model_name],
            lw=2,
            alpha=0.7,
        )
        ax.scatter(
            x,
            y_metric,
            color=COLORS[model_name],
            marker=MARKERS[model_name],
            lw=2,
            s=30,
            label=MODEL_LABELS[model_name],
            # ec='k',
            zorder=15
        )
        all_nstars.extend(x.tolist())
        all_npl.extend(npl.tolist())

    # Annotate real sample sizes
    for label, (n_stars, color, ls) in REAL_SAMPLES.items():
        ax.axvline(n_stars, color=color, lw=1.5, ls=ls, alpha=0.8)
        ax.text(
            n_stars * 1.05,
            ax.get_ylim()[1] * 0.95,
            label,
            color=color,
            fontsize=10,
            va="top",
        )

    if metric == "ci68":
        ax.axhline(
            0.68, color="#888888", lw=1.2, ls="--", alpha=0.7, label="Ideal (0.68)"
        )

    ax.set_xlabel(r"Stellar sample size $N_\star$")
    ax.set_ylabel(METRIC_LABELS[metric])
    ax.legend(frameon=False, fontsize=9, loc="upper right")

    # Secondary top x-axis: mean detected planets. Built last, so ax's limits
    # are final -- the ticks sit directly above the data points they label.
    # Labels come from the model with the most eval points; mean_npl at a given
    # n_stars varies only a few percent between models.
    if all_nstars:
        best_model = max(MODEL_ORDER, key=lambda m: len(records.get(m, [])))
        best_pts = sorted(records[best_model])
        tick_nstars = np.array([p[0] for p in best_pts])
        tick_npl = np.array([p[2] for p in best_pts])

        ax2 = ax.twiny()
        ax2.set_xscale("log")
        ax2.set_xlim(ax.get_xlim())
        ax2.set_xticks(tick_nstars)
        ax2.set_xticklabels([f"{n:.0f}" for n in tick_npl])
        ax2.xaxis.set_minor_locator(mticker.NullLocator())
        ax2.set_xlabel("Mean detected planets")

    fig.tight_layout()
    out = out or os.path.join(fig_dir, f"fig_sweep_{metric}.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def plot_per_param(
    fig_dir: str, records_per_param: dict, metric: str, out: Optional[str] = None
) -> None:
    """One subplot per parameter, one curve per model."""
    all_params = []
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
            x = np.array([p[0] for p in pts])
            y = np.array([p[1] for p in pts])

            ax.plot(
                x,
                y,
                "o-",
                color=COLORS[model_name],
                lw=1.8,
                ms=6,
                label=MODEL_LABELS[model_name],
            )

        for label, (n_stars, color, ls) in REAL_SAMPLES.items():
            ax.axvline(n_stars, color=color, lw=1.2, ls=ls, alpha=0.7)

        if metric == "ci68":
            ax.axhline(0.68, color="#888888", lw=1.0, ls="--", alpha=0.6)

        ax.set_xscale("log")
        ax.set_xlabel(r"$N_\star$")
        ax.set_ylabel(METRIC_LABELS[metric])
        ax.set_title(PARAM_DISPLAY.get(param, param))
        if idx == 0:
            ax.legend(frameon=False, fontsize=8)

    for idx in range(len(all_params), nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    fig.tight_layout()
    out = out or os.path.join(fig_dir, f"fig_sweep_{metric}_per_param.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate sweep figures for the paper."
    )
    parser.add_argument(
        "--metric",
        default="width68",
        choices=VALID_METRICS,
        help="Metric to plot (default: width68).",
    )
    parser.add_argument("--prod_dir", default="runs/ensemble")
    parser.add_argument("--fig_dir", default="paper/figures")
    parser.add_argument(
        "--out", default=None, help="Explicit output path for the aggregate figure."
    )
    parser.add_argument(
        "--out_per_param",
        default=None,
        help="Explicit output path for the per-parameter figure.",
    )
    args = parser.parse_args()

    if os.path.exists("aas.mplstyle"):
        plt.style.use("aas.mplstyle")

    os.makedirs(args.fig_dir, exist_ok=True)

    runs = discover_runs(args.prod_dir)
    if not runs:
        raise FileNotFoundError(
            f"No recovery_data.npz found under {args.prod_dir}/*/eval/*/"
        )
    print(f"Found {len(runs)} recovery files.")

    records: Dict[str, list] = {m: [] for m in MODEL_ORDER}
    records_per_param: Dict[str, dict] = {m: {} for m in MODEL_ORDER}
    param_order: Dict[str, list] = {}
    eval_dirs: Dict[str, str] = {}

    for fpath, run_dir, model_name in runs:
        true_theta, post_samples, n_stars_val, mean_npl, raw_labels = load_run(
            fpath, run_dir
        )

        val = compute_metric(args.metric, true_theta, post_samples)
        records[model_name].append((n_stars_val, val, mean_npl))
        param_order.setdefault(model_name, raw_labels)
        eval_dirs.setdefault(model_name, run_dir)

        per_param = compute_per_param_metric(args.metric, true_theta, post_samples)
        for k, pname in enumerate(raw_labels):
            records_per_param[model_name].setdefault(pname, [])
            records_per_param[model_name][pname].append(
                (n_stars_val, float(per_param[k]), mean_npl)
            )

        print(
            f"  {model_name:8s}  n*={n_stars_val:6d}  "
            f"mean_npl={mean_npl:6.0f}  {args.metric}={val:.4f}"
        )

    for model_name in MODEL_ORDER:
        if not records[model_name]:
            continue
        write_sweep_metrics(
            model_name,
            args.metric,
            records[model_name],
            records_per_param[model_name],
            param_order[model_name],
            pm.is_ensemble(eval_dirs[model_name]),
        )

    plot_aggregate(args.fig_dir, records, args.metric, args.out)
    plot_per_param(args.fig_dir, records_per_param, args.metric, args.out_per_param)


if __name__ == "__main__":
    main()
