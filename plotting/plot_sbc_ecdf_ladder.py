"""
Generate paper SBC ECDF-difference figures for the model-complexity ladder.

Plots the *difference* between each parameter's rank ECDF and the diagonal
(uniform CDF), so a well-calibrated posterior shows a flat band around zero
rather than a diagonal line. Panel layout, CLI, and output-naming conventions
mirror plot_recovery_ladder.py.

Produces (default trio):
    paper/figures/fig_sbc_ecdf_2param.pdf        (w0, eta at N=2,000 and 85,000)
    paper/figures/fig_sbc_ecdf_4param_85000.pdf  (4 free params at N=85,000)
    paper/figures/fig_sbc_ecdf_6param_85000.pdf  (6 free params at N=85,000)

Usage:
    # regenerate the default paper trio (2param, 4param@85k, 6param@85k):
    python plot_sbc_ecdf_ladder.py

    # one model at one or more sample sizes:
    python plot_sbc_ecdf_ladder.py --model 3param --n_stars 85000
    python plot_sbc_ecdf_ladder.py --model 2param --n_stars 2000 85000
    python plot_sbc_ecdf_ladder.py --model 3param --n_stars 85000 \
        --prod_dir runs/ensemble --run 3param   # also works on ensemble evals

Options:
    --model     Model name; omit to regenerate the default paper trio.
    --n_stars   One or more eval sample sizes (multiple -> one column each).
    --run       Run subdir under --prod_dir (default: same as --model).
    --prod_dir  Root holding <run>/eval/ (default: runs/production).
    --fig_dir   Output directory (default: paper/figures).
    --ncols     Columns for the single-size tiled grid (default: near-square).
    --out       Explicit output path (default: fig_sbc_ecdf_<model>[_<N>].pdf).
"""

import argparse
import json
import os
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

from sbiocc.model_configs import MODELS, PARAM_DISPLAY
from sbiocc import paper_metrics as pm

COLOR = "#3C5488"


def write_sbc_metrics(ranks, n_post, param_names, model, nstars, ensemble):
    """Write max |ECDF - diagonal| per parameter (calibration-error summary)."""
    n_test = ranks.shape[0]
    x_uniform = np.linspace(0, 1, 200)

    rows = [f"{'parameter':12s} {'max|ECDF-diag|':>15}"]
    for k, name in enumerate(param_names):
        r_norm = np.sort(ranks[:, k] / n_post)
        ecdf_vals = np.searchsorted(r_norm, x_uniform, side="right") / n_test
        max_dev = float(np.max(np.abs(ecdf_vals - x_uniform)))
        rows.append(f"{name:12s} {max_dev:15.4f}")

    path = pm.metrics_path("sbc_ecdf", model, nstars, ensemble)
    hdr = pm.header(
        "SBC calibration: max deviation of rank ECDF from the diagonal",
        model,
        nstars,
        ensemble,
        extra=[f"n_test  : {n_test}", f"n_post  : {n_post}"],
    )
    pm.write(path, hdr, "\n".join(rows))


def load_eval(prod_dir: str, run: str, model: str, n_stars: int) -> dict:
    eval_dir = os.path.join(prod_dir, run, "eval", f"{model}_{n_stars:05d}")
    data = np.load(os.path.join(eval_dir, "recovery_data.npz"))
    cfg_path = os.path.join(eval_dir, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            param_labels = json.load(f)["theta_labels"]
    else:
        # Fall back to the model definition (e.g. older ensemble evals that
        # predate config.json); label order matches the eval's column order.
        param_labels = MODELS[model]["theta_labels"]
    true_theta = data["true_theta"]
    post_samples = data["post_samples"]
    ranks = np.sum(post_samples < true_theta[:, np.newaxis, :], axis=1)
    return {
        "ranks": ranks,
        "n_post": post_samples.shape[1],
        "param_names": param_labels,
        "labels": [PARAM_DISPLAY.get(p, p) for p in param_labels],
    }


def draw_panel(ax, ev: dict, k: int) -> None:
    ranks, n_post = ev["ranks"], ev["n_post"]
    n_test = ranks.shape[0]
    x_uniform = np.linspace(0, 1, 200)

    rng = np.random.default_rng(0)
    sim_counts = rng.binomial(n_test, x_uniform[np.newaxis, :], (5000, len(x_uniform)))
    ci_lo_99 = np.percentile(sim_counts / n_test, 0.5, axis=0) - x_uniform
    ci_hi_99 = np.percentile(sim_counts / n_test, 99.5, axis=0) - x_uniform

    ci_lo_95 = np.percentile(sim_counts / n_test, 5., axis=0) - x_uniform
    ci_hi_95 = np.percentile(sim_counts / n_test, 95., axis=0) - x_uniform

    r_norm = np.sort(ranks[:, k] / n_post)
    ecdf_vals = np.searchsorted(r_norm, x_uniform, side="right") / n_test
    diff = ecdf_vals - x_uniform

    ax.fill_between(x_uniform, ci_lo_99, ci_hi_99, color="#cccccc", alpha=0.4)
    ax.fill_between(x_uniform, ci_lo_95, ci_hi_95, color="#cccccc", alpha=0.6)
    ax.axhline(0.0, color="#333333", lw=1.2, ls="--", alpha=0.7, zorder=15)
    ax.plot(x_uniform, diff, color=COLOR, lw=1.8, zorder=3)

    ax.set_xlabel("Normalised rank")
    ax.set_ylabel(r"$\Delta$ ECDF")
    ax.set_title(ev["labels"][k])
    ax.set_xlim(0, 1)


def make_figure(
    prod_dir: str,
    fig_dir: str,
    model: str,
    sizes: Sequence[int],
    run: Optional[str] = None,
    ncols: Optional[int] = None,
    out: Optional[str] = None,
) -> None:
    """SBC ECDF-difference figure for one model at one or more stellar-sample
    sizes.

    Multiple sizes -> parameters (rows) x sizes (columns), one column per
    N_star (as in the 2-param paper figure). A single size -> the parameters
    tiled in a near-square grid (as in the 4-/6-param figures).
    """
    run = run or model
    sizes = list(sizes)
    evs = [load_eval(prod_dir, run, model, ns) for ns in sizes]
    n_params = len(evs[0]["param_names"])

    for ev, ns in zip(evs, sizes):
        eval_dir = os.path.join(prod_dir, run, "eval", f"{model}_{ns:05d}")
        write_sbc_metrics(
            ev["ranks"],
            ev["n_post"],
            ev["param_names"],
            model,
            ns,
            pm.is_ensemble(eval_dir),
        )

    if len(sizes) > 1:
        fig, axes = plt.subplots(
            n_params,
            len(sizes),
            figsize=(3.5 * len(sizes), 3.5 * n_params),
            squeeze=False,
        )

        for j, (ev, ns) in enumerate(zip(evs, sizes)):
            for k in range(n_params):
                draw_panel(axes[k, j], ev, k)
            axes[0, j].set_title(rf"$N_\star = {ns:,}$")

        default_name = f"fig_sbc_ecdf_{model}.pdf"
    else:
        ev, ns = evs[0], sizes[0]
        ncols = ncols or int(np.ceil(np.sqrt(n_params)))
        nrows = int(np.ceil(n_params / ncols))

        fig, axes = plt.subplots(
            nrows, ncols, figsize=(4.0 * ncols, 4.0 * nrows), squeeze=False
        )
        axes_flat = axes.ravel()

        for k in range(n_params):
            draw_panel(axes_flat[k], ev, k)
        for k in range(n_params, nrows * ncols):
            axes_flat[k].set_visible(False)

        default_name = f"fig_sbc_ecdf_{model}_{ns}.pdf"

    fig.tight_layout()
    out = out or os.path.join(fig_dir, default_name)
    fig.savefig(out, bbox_inches="tight")
    print(f"wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate SBC ECDF-difference figures for the paper."
    )
    parser.add_argument(
        "--model", default=None, help="Model name; omit to regenerate the default trio."
    )
    parser.add_argument(
        "--n_stars",
        type=int,
        nargs="+",
        default=None,
        help="One or more eval sample sizes (default: 85000).",
    )
    parser.add_argument(
        "--run", default=None, help="Run subdir under --prod_dir (default: = model)."
    )
    parser.add_argument("--prod_dir", default="runs/ensemble")
    parser.add_argument("--fig_dir", default="paper/figures")
    parser.add_argument(
        "--ncols",
        type=int,
        default=None,
        help="Columns for the single-size grid (default: square).",
    )
    parser.add_argument("--out", default=None, help="Explicit output path.")
    args = parser.parse_args()

    if os.path.exists("aas.mplstyle"):
        plt.style.use("aas.mplstyle")

    os.makedirs(args.fig_dir, exist_ok=True)

    if args.model:
        make_figure(
            args.prod_dir,
            args.fig_dir,
            args.model,
            args.n_stars or [85000],
            run=args.run,
            ncols=args.ncols,
            out=args.out,
        )
    else:
        # Default paper trio (mirrors plot_recovery_ladder.py's trio).
        make_figure(args.prod_dir, args.fig_dir, "2param", (2000, 85000))
        make_figure(args.prod_dir, args.fig_dir, "4param", (85000,))
        make_figure(args.prod_dir, args.fig_dir, "6param", (85000,))


if __name__ == "__main__":
    main()
