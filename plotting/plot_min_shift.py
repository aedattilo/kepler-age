"""
Minimum-detectable-shift grid for the Survey Requirements section.

Produces three renderings of the same grid, delta_min(N_young, N_old) for one
parameter:
    paper/figures/fig_min_shift_nstars.pdf     axes in stellar sample size
    paper/figures/fig_min_shift_nplanets.pdf   axes in mean detected planets
    paper/figures/fig_min_shift_combined.pdf   both, as "N_star (N_planets)"

Data-driven (no power-law fit, matching plot_recovery_ladder.py): sigma = w68/2
is measured directly at each evaluated n_stars, and the 3-sigma criterion
    delta_min = 3 * sqrt(sigma_young^2 + sigma_old^2)
is evaluated for every pair of evaluated sample sizes. Cells are annotated with
delta_min; dotted lines mark the fiducial young/old operating point.

The young (x) axis can come from a separate young-star sweep produced by
eval_nstars_young.py, since the young population has a slightly different
completeness and so cannot be read off the regular sweep. Without
--young_prod_dir both axes use the same sweep and the grid is symmetric.

Usage:
    python plot_min_shift.py                          # default: 4param / mu_sn
    python plot_min_shift.py --model 3param --param mu_sn
    python plot_min_shift.py --model 3param --prod_dir runs/ensemble --run 3param
    python plot_min_shift.py --young_prod_dir runs/young   # young x axis

Options:
    --model     Model whose recovery sweep to use (default: 4param).
    --param     Parameter to shift (default: mu_sn).
    --run       Run subdir under --prod_dir (default: same as --model).
    --prod_dir  Root holding <run>/eval/ (default: runs/production).
    --young_prod_dir  Root holding the young sweep for the x axis (optional).
    --young_run       Run subdir under --young_prod_dir (default: same as --run).
    --fig_dir   Output directory (default: paper/figures).
    --young     Fiducial young N_star for the operating-point marker (default 2000).
    --old       Fiducial old N_star for the operating-point marker (default 85000).
    --out       Explicit output path (default: <fig_dir>/fig_min_shift.pdf).
"""

import argparse
import glob
import json
import os
import re

import matplotlib.pyplot as plt
import numpy as np

from sbiocc.model_configs import MODELS, PARAM_DISPLAY


def eval_labels(eval_dir: str, model: str) -> list:
    """theta_labels for an eval dir: from config.json, else the model definition
    (older ensemble evals predate config.json; label order matches the columns)."""
    cfg_path = os.path.join(eval_dir, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            return json.load(f)["theta_labels"]
    return MODELS[model]["theta_labels"]


def load_sweep(prod_dir: str, run: str, model: str, param: str) -> tuple:
    """Measured w68 and mean detected planets for `param` across every evaluated
    n_stars under <prod_dir>/<run>/eval/<model>_*, sorted ascending in N."""
    dirs = sorted(glob.glob(os.path.join(prod_dir, run, "eval", f"{model}_*")))
    Ns, w68s, planets = [], [], []
    for d in dirs:
        m = re.search(r"_(\d+)$", os.path.basename(d))
        if not m:
            continue
        data = np.load(os.path.join(d, "recovery_data.npz"))
        k = eval_labels(d, model).index(param)
        post = data["post_samples"][:, :, k]
        lo = np.percentile(post, 15.865, axis=1)
        hi = np.percentile(post, 84.135, axis=1)
        Ns.append(int(m.group(1)))
        w68s.append(float(np.mean(hi - lo)))
        planets.append(float(data["n_planets"].mean()))
    if not Ns:
        raise SystemExit(
            f"no evals matched {os.path.join(prod_dir, run, 'eval', model + '_*')}"
        )
    order = np.argsort(Ns)
    return np.array(Ns)[order], np.array(w68s)[order], np.array(planets)[order]


def shift_label(param: str) -> str:
    """Colorbar label, adding R_earth units for radius-like parameters."""
    disp = PARAM_DISPLAY.get(param, param)  # already $-delimited
    if param.startswith(("mu_", "sigma_")):
        # return rf"minimum detectable {disp} shift ($R_\oplus$)"
        shift = "\Delta\,\,\,\mu_{SN, old} - \mu_{SN, young}"
        return rf"detectable ${shift}$ ($R_\oplus$)"
    if param == "w0":
        shift = r"\Delta\,\,\,w_{0, old} - w_{0, young}"
        return rf"detectable ${shift}$"
    return rf"minimum detectable {disp} shift"


def make_min_shift_grid(
    sizes_x: np.ndarray,
    w68_x: np.ndarray,
    sizes_y: np.ndarray,
    w68_y: np.ndarray,
    param: str,
    out: str,
    young: float,
    old: float,
    xlabel: str,
    ylabel: str,
    tick_labels_x: list,
    tick_labels_y: list,
    tick_fontsize: float = None,
    figsize: tuple = (7.5, 5.0),
) -> None:
    """delta_min grid. The x (young) and y (old) axes take separate sweeps, so
    the young axis can come from a young-star evaluation with its own
    completeness; pass the same arrays twice for a single-population grid."""
    sig_x, sig_y = w68_x / 2.0, w68_y / 2.0
    D = 3.0 * np.sqrt(sig_y[:, None] ** 2 + sig_x[None, :] ** 2)  # [i_old, j_young]
    lp_x, lp_y = np.log10(sizes_x), np.log10(sizes_y)
    mid = 0.5 * (D.min() + D.max())

    fig, ax = plt.subplots(figsize=figsize)
    mesh = ax.pcolormesh(lp_x, lp_y, D, cmap="viridis", shading="nearest")

    # `shading="nearest"` builds cell edges as pairwise log-midpoints, so on a
    # non-uniform (log) grid a cell's true rendered center drifts away from
    # its nominal coordinate `lp[i]`. Recover the actual edges pcolormesh used
    # and re-derive centers from those, so ticks/labels land in the middle of
    # each cell rather than at the (off-center) nominal grid value.
    coords = mesh.get_coordinates()
    x_edges, y_edges = coords[0, :, 0], coords[:, 0, 1]
    centers_x = 0.5 * (x_edges[:-1] + x_edges[1:])
    centers_y = 0.5 * (y_edges[:-1] + y_edges[1:])

    tick_kw = {} if tick_fontsize is None else {"fontsize": tick_fontsize}
    ax.set_xticks(centers_x, tick_labels_x, **tick_kw)
    ax.set_yticks(centers_y, tick_labels_y, **tick_kw)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    for i in range(len(sizes_y)):
        for j in range(len(sizes_x)):
            ax.text(
                centers_x[j],
                centers_y[i],
                f"{D[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=9,
                # Relative to the grid's own range, so the switch from white to
                # black text tracks viridis whatever the parameter's units.
                color="white" if D[i, j] < mid else "black",
                zorder=10,
            )

    ax.axhline(np.log10(old), color="#E64B35", ls="--", lw=2, alpha=0.7)
    ax.axvline(np.log10(young), color="#E64B35", ls="--", lw=2, alpha=0.7)

    cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    cbar.set_label(shift_label(param), fontsize=10)
    cbar.ax.tick_params(labelsize=10) 

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def _add_suffix(path: str, suffix: str) -> str:
    """Insert `suffix` before the file extension: foo.pdf -> foo_suffix.pdf."""
    root, ext = os.path.splitext(path)
    return f"{root}_{suffix}{ext}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Minimum-detectable-shift grid figure."
    )
    parser.add_argument("--model", default="4param")
    parser.add_argument("--param", default="mu_sn")
    parser.add_argument(
        "--run", default=None, help="Run subdir under --prod_dir (default: = model)."
    )
    parser.add_argument("--prod_dir", default="runs/production")
    parser.add_argument(
        "--young_prod_dir",
        default=None,
        help="Root holding the young-star sweep from eval_nstars_young.py "
        "(e.g. runs/young). Without it both axes use --prod_dir.",
    )
    parser.add_argument(
        "--young_run",
        default=None,
        help="Run subdir under --young_prod_dir (default: same as --run).",
    )
    parser.add_argument("--fig_dir", default="paper/figures")
    parser.add_argument("--young", type=int, default=2000)
    parser.add_argument("--old", type=int, default=85000)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if os.path.exists("aas.mplstyle"):
        plt.style.use("aas.mplstyle")
    os.makedirs(args.fig_dir, exist_ok=True)

    run = args.run or args.model
    N, w68, planets = load_sweep(args.prod_dir, run, args.model, args.param)
    out = args.out or os.path.join(args.fig_dir, "fig_min_shift.pdf")

    # The young axis takes its own sweep when one is given (young stars have a
    # slightly different completeness, so the regular sweep cannot supply it);
    # otherwise both axes come from the same sweep, as before.
    if args.young_prod_dir:
        young_run = args.young_run or run
        Ny, w68y, planets_y = load_sweep(
            args.young_prod_dir, young_run, args.model, args.param
        )
        print(f"young axis: {args.young_prod_dir}/{young_run} ({len(Ny)} sizes)")
    else:
        Ny, w68y, planets_y = N, w68, planets

    # N_star axes.
    out_nstars = _add_suffix(out, "nstars")
    make_min_shift_grid(
        Ny,
        w68y,
        N,
        w68,
        args.param,
        out_nstars,
        args.young,
        args.old,
        xlabel=r"young sample size (N$_\star$)",
        ylabel=r"old sample size (N$_\star$)",
        tick_labels_x=[f"{n / 1000:g}k" for n in Ny],
        tick_labels_y=[f"{n / 1000:g}k" for n in N],
    )

    # Equivalent detected-planets axes (same sweep points, relabeled).
    young_planets = float(np.interp(args.young, Ny, planets_y))
    old_planets = float(np.interp(args.old, N, planets))
    out_nplanets = _add_suffix(out, "nplanets")
    make_min_shift_grid(
        planets_y,
        w68y,
        planets,
        w68,
        args.param,
        out_nplanets,
        young_planets,
        old_planets,
        xlabel=r"young sample size (N$_{planets}$)",
        ylabel=r"old sample size (N$_{planets}$)",
        tick_labels_x=[f"{p:.0f}" for p in planets_y],
        tick_labels_y=[f"{p:.0f}" for p in planets],
    )

    # Combined axes: N_star geometry (the two grids differ only in labelling),
    # with each tick carrying the equivalent detected-planet count underneath.
    # One figure instead of the pair above, for when both scales are wanted at
    # once. N_star sets the cell positions because it is the quantity a survey
    # actually chooses; N_planets is what sets the information content.
    out_combined = _add_suffix(out, "combined")
    make_min_shift_grid(
        Ny,
        w68y,
        N,
        w68,
        args.param,
        out_combined,
        args.young,
        args.old,
        xlabel=r"young sample size $\binom {N_{\star}}{\langle N_{planets}\rangle}$",
        ylabel=r"old sample size $\binom {N_{\star}}{\langle N_{planets}\rangle}$",
        tick_labels_x=[f"{n / 1000:g}k\n({p:.0f})" for n, p in zip(Ny, planets_y)],
        tick_labels_y=[f"{n / 1000:g}k\n({p:.0f})" for n, p in zip(N, planets)],
        tick_fontsize=9,
        # Wider than the single-scale grids: the two-line ticks need the room,
        # and the right-hand columns are the narrowest on a log axis.
        figsize=(6.4, 4),
    )


if __name__ == "__main__":
    main()
