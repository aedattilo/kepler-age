"""
Generate paper recovery figures for the model-complexity ladder.

Produces:
    paper/figures/fig_recovery_2param.pdf        (w0, eta at N=2,000 and 85,000)
    paper/figures/fig_recovery_4param_85000.pdf  (4 free params at N=85,000)
    paper/figures/fig_recovery_6param_85000.pdf  (6 free params at N=85,000)

The "core" (colored) region and its per-parameter bounds are defined by
Expects evals run with `eval_nstars.py --core_prior`, i.e. thetas already drawn
from the trustworthy core region, so every test point is plotted the same way
and no points are greyed out. Running it against a full-prior eval still works
but then silently includes the prior edges -- the printed true_min/true_max in
the metrics file are the tell.

Usage:
    # regenerate the default paper trio (2param, 4param@85k, 6param@85k):
    python plot_recovery_ladder.py

    # one model at one or more sample sizes:
    python plot_recovery_ladder.py --model 3param --n_stars 85000
    python plot_recovery_ladder.py --model 2param --n_stars 2000 85000
    python plot_recovery_ladder.py --model 3param --n_stars 85000 \
        --prod_dir runs/ensemble --run 3param   # also works on ensemble evals

Options:
    --model     Model name; omit to regenerate the default paper trio.
    --n_stars   One or more eval sample sizes (multiple -> one column each).
    --run       Run subdir under --prod_dir (default: same as --model).
    --prod_dir  Root holding <run>/eval/ (default: runs/production).
    --fig_dir   Output directory (default: paper/figures).
    --ncols     Columns for the single-size tiled grid (default: near-square).
    --out       Explicit output path (default: fig_recovery_<model>[_<N>].pdf).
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


def write_recovery_metrics(ev, model, nstars, ensemble, core_prior=None):
    """Write R (Pearson) and NRMSE (RMSE / std(true)) per parameter over every
    test point -- i.e. Table tab:recovery. No core filtering: the eval is
    expected to have drawn its thetas from the core prior already."""
    tt, med = ev["true_theta"], ev["post_median"]

    rows = [f"{'parameter':12s} {'R':>9} {'NRMSE':>9} "
            f"{'true_min':>10} {'true_max':>10}"]
    for k, name in enumerate(ev["param_names"]):
        t, m = tt[:, k], med[:, k]
        r = float(np.corrcoef(t, m)[0, 1])
        nrmse = float(np.sqrt(np.mean((m - t) ** 2)) / np.std(t))
        rows.append(
            f"{name:12s} {r:9.3f} {nrmse:9.3f} {t.min():10.4g} {t.max():10.4g}"
        )

    extra = [f"n_test  : {len(tt)}"]
    if core_prior is not None:
        extra.append(f"prior   : {'core' if core_prior else 'full'}")
    path = pm.metrics_path("recovery", model, nstars, ensemble)
    hdr = pm.header(
        "Parameter recovery: Pearson R and NRMSE (RMSE / std of true values)",
        model, nstars, ensemble, extra=extra,
    )
    pm.write(path, hdr, "\n".join(rows))

def load_eval(prod_dir: str, run: str, model: str, n_stars: int) -> dict:
    eval_dir = os.path.join(prod_dir, run, "eval", f"{model}_{n_stars:05d}")
    data = np.load(os.path.join(eval_dir, "recovery_data.npz"))
    cfg_path = os.path.join(eval_dir, "config.json")
    core_prior = None
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            eval_cfg = json.load(f)
        param_labels = eval_cfg["theta_labels"]
        core_prior = eval_cfg.get("core_prior")
    else:
        # Fall back to the model definition (e.g. older ensemble evals that
        # predate config.json); label order matches the eval's column order.
        param_labels = MODELS[model]["theta_labels"]
    post_samples = data["post_samples"]
    return {
        "true_theta": data["true_theta"],
        "post_median": np.median(post_samples, axis=1),
        "lo68": np.percentile(post_samples, 15.865, axis=1),
        "hi68": np.percentile(post_samples, 84.135, axis=1),
        "lo95": np.percentile(post_samples, 2.275, axis=1),
        "hi95": np.percentile(post_samples, 97.725, axis=1),
        "param_names": param_labels,
        "labels": [PARAM_DISPLAY.get(p, p) for p in param_labels],
        "core_prior": core_prior,
    }


def _plot_subset(n: int, n_plot: Optional[int], seed: int = 0) -> np.ndarray:
    """Indices of the tests to draw. Capping this equalises point density
    across models, which otherwise varies with how much of the sweep each
    model's core retains."""
    if not n_plot or n_plot >= n:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, n_plot, replace=False))


def draw_panel(ax, ev: dict, k: int, sel: np.ndarray) -> None:
    """One true-vs-inferred panel. `sel` indexes the subset of tests to draw
    (shared across panels so every panel shows the same simulations).

    Every point is drawn the same way: the eval is expected to have been run
    with eval_nstars.py --core_prior, so the thetas already lie in the
    trustworthy region and there is nothing to grey out."""
    tt, med = ev["true_theta"], ev["post_median"]
    lo, hi = tt[:, k].min(), tt[:, k].max()
    pad = (hi - lo) * 0.05
    lim = (lo - pad, hi + pad)

    yerr68 = np.vstack([med[sel, k] - ev["lo68"][sel, k],
                        ev["hi68"][sel, k] - med[sel, k]])
    ax.errorbar(tt[sel, k], med[sel, k], yerr=yerr68,
                fmt="none", ecolor=COLOR, alpha=0.45,
                elinewidth=1.2, capsize=0, zorder=2)
    ax.scatter(tt[sel, k], med[sel, k], color=COLOR, s=16, zorder=3, alpha=0.75)

    ax.plot(lim, lim, color="#333333", lw=1.2, ls="--", alpha=0.7, zorder=15)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    label = ev["labels"][k]
    ax.set_xlabel(f"True {label}")
    ax.set_ylabel(f"Inferred {label}")
    ax.set_aspect("equal")

def make_figure(
    prod_dir: str,
    fig_dir: str,
    model: str,
    sizes: Sequence[int],
    run: Optional[str] = None,
    ncols: Optional[int] = None,
    out: Optional[str] = None,
    n_plot: Optional[int] = None,
) -> None:
    """Recovery figure for one model at one or more stellar-sample sizes.

    Multiple sizes -> parameters (rows) x sizes (columns), one column per
    N_star (as in the 2-param paper figure). A single size -> the parameters
    tiled in a near-square grid (as in the 4-/6-param figures).

    `n_plot` caps how many test points are drawn per panel so ink density is
    comparable across models; the same subset is used in every panel.
    """
    run = run or model
    sizes = list(sizes)
    evs = [load_eval(prod_dir, run, model, ns) for ns in sizes]
    sels = [_plot_subset(len(ev["true_theta"]), n_plot) for ev in evs]
    n_params = evs[0]["true_theta"].shape[1]

    for ev, ns in zip(evs, sizes):
        eval_dir = os.path.join(prod_dir, run, "eval", f"{model}_{ns:05d}")
        write_recovery_metrics(
            ev, model, ns, pm.is_ensemble(eval_dir), ev["core_prior"]
        )

    if len(sizes) > 1:
        fig, axes = plt.subplots(n_params, len(sizes),
                                figsize=(3.5 * len(sizes), 3.5 * n_params),
                                squeeze=False)

        for j, (ev, sel, ns) in enumerate(zip(evs, sels, sizes)):
            for k in range(n_params):
                draw_panel(axes[k, j], ev, k, sel)
            axes[0, j].set_title(rf"$N_\star = {ns:,}$")

        default_name = f"fig_recovery_{model}.pdf"
    else:
        ev, sel, ns = evs[0], sels[0], sizes[0]
        ncols = ncols or int(np.ceil(np.sqrt(n_params)))
        nrows = int(np.ceil(n_params / ncols))

        fig, axes = plt.subplots(nrows, ncols,
                                figsize=(4.0 * ncols, 4.0 * nrows),
                                squeeze=False)
        axes_flat = axes.ravel()

        for k in range(n_params):
            draw_panel(axes_flat[k], ev, k, sel)
        for k in range(n_params, nrows * ncols):
            axes_flat[k].set_visible(False)

        default_name = f"fig_recovery_{model}_{ns}.pdf"

    fig.tight_layout()
    out = out or os.path.join(fig_dir, default_name)
    fig.savefig(out, bbox_inches="tight")
    print(f"wrote {out}")

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate recovery figures for the paper."
    )
    parser.add_argument("--model", default=None,
                        help="Model name; omit to regenerate the default trio.")
    parser.add_argument("--n_stars", type=int, nargs="+", default=None,
                        help="One or more eval sample sizes (default: 85000).")
    parser.add_argument("--run", default=None,
                        help="Run subdir under --prod_dir (default: = model).")
    parser.add_argument("--prod_dir", default="runs/ensemble")
    parser.add_argument("--fig_dir", default="paper/figures")
    parser.add_argument("--ncols", type=int, default=None,
                        help="Columns for the single-size grid (default: square).")
    parser.add_argument("--out", default=None, help="Explicit output path.")
    parser.add_argument("--n_plot", type=int, default=250,
                        help="Max test points drawn per panel, so density is "
                             "comparable across models (0 = draw all).")
    args = parser.parse_args()

    if os.path.exists("aas.mplstyle"):
        plt.style.use("aas.mplstyle")

    os.makedirs(args.fig_dir, exist_ok=True)

    kw = dict(n_plot=args.n_plot)
    if args.model:
        make_figure(args.prod_dir, args.fig_dir, args.model,
                    args.n_stars or [85000], run=args.run,
                    ncols=args.ncols, out=args.out, **kw)
    else:
        # Default paper trio (exact original filenames).
        make_figure(args.prod_dir, args.fig_dir, "2param", (2000, 85000), **kw)
        make_figure(args.prod_dir, args.fig_dir, "4param", (85000,), **kw)
        make_figure(args.prod_dir, args.fig_dir, "6param", (85000,), **kw)


if __name__ == "__main__":
    main()
