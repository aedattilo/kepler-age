"""
Two-panel minimum-detectable-shift figure for the Survey Requirements section.

Produces:
    paper/figures/fig_min_shift_pair.pdf

The w0 (2param) and mu_sn (4param) versions of the delta_min(N_young, N_old) grid
side by side, laid out like fig_contamination.pdf (w0 left, mu_sn right). Each
panel is computed exactly as plot_min_shift.py computes its single grid: sigma =
w68/2 measured at each evaluated n_stars (no fit), and

    delta_min = 3 * sqrt(sigma_young^2 + sigma_old^2)

for every pair of evaluated sample sizes, with the young (x) axis from the
young-star sweep (eval_nstars_young.py) and the old (y) axis from the
full-catalog sweep. Ticks carry N_star with the mean detected-planet count
underneath, as in fig_min_shift_combined.pdf. Dashed lines mark the fiducial
young/old operating point.

Each panel also writes a companion metrics file,
paper/metrics/min_shift_{model}[_ensemble].txt, with the full grid, the value at
the operating point, and the 3*sigma_old floor.

Usage:
    python plot_min_shift_pair.py                       # default w0 + mu_sn figure
    python plot_min_shift_pair.py --prod_dir runs/production

Options:
    --prod_dir        Root holding <model>/eval/ for the old axis (default runs/ensemble).
    --young_prod_dir  Root holding <model>/eval/ for the young axis (default runs/young).
    --fig_dir         Output directory (default: paper/figures).
    --young           Fiducial young N_star for the operating-point marker (default 2000).
    --old             Fiducial old N_star for the operating-point marker (default 85000).
    --out             Explicit output path (default: <fig_dir>/fig_min_shift_pair.pdf).
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from sbiocc import paper_metrics as pm
from sbiocc.model_configs import PARAM_DISPLAY
from plot_min_shift import load_sweep, shift_label

# Default figure: (param, model), in the same order as fig_contamination.pdf.
PANELS_DEFAULT = [
    ("w0", "2param"),
    ("mu_sn", "4param"),
]
OPERATING_COLOR = "#E64B35"


def delta_min_grid(w68_young: np.ndarray, w68_old: np.ndarray) -> np.ndarray:
    """3-sigma detectable shift for every (old, young) pair; shape [i_old, j_young]."""
    sig_y, sig_o = w68_young / 2.0, w68_old / 2.0
    return 3.0 * np.sqrt(sig_o[:, None] ** 2 + sig_y[None, :] ** 2)


def draw_panel(ax, fig, prod_dir, young_prod_dir, model, param, young, old,
               show_ylabel=False):
    """One delta_min grid on `ax`, with its own colorbar. Returns the sweeps used."""
    N, w68, planets = load_sweep(prod_dir, model, model, param)
    Ny, w68y, planets_y = load_sweep(young_prod_dir, model, model, param)
    D = delta_min_grid(w68y, w68)
    lp_x, lp_y = np.log10(Ny), np.log10(N)
    mid = 0.5 * (D.min() + D.max())

    mesh = ax.pcolormesh(lp_x, lp_y, D, cmap="viridis", shading="nearest")

    # Ticks at the rendered cell centres: on a log grid, shading="nearest" puts
    # the edges at pairwise log-midpoints, so a cell's centre drifts from its
    # nominal coordinate (same correction as plot_min_shift.make_min_shift_grid).
    coords = mesh.get_coordinates()
    x_edges, y_edges = coords[0, :, 0], coords[:, 0, 1]
    cx = 0.5 * (x_edges[:-1] + x_edges[1:])
    cy = 0.5 * (y_edges[:-1] + y_edges[1:])
    ax.set_xticks(cx, [f"{n / 1000:g}k\n({p:.0f})" for n, p in zip(Ny, planets_y)],
                  fontsize=8)
    ax.set_yticks(cy, [f"{n / 1000:g}k\n({p:.0f})" for n, p in zip(N, planets)],
                  fontsize=8)

    for i in range(len(N)):
        for j in range(len(Ny)):
            ax.text(cx[j], cy[i], f"{D[i, j]:.2f}", ha="center", va="center",
                    fontsize=8, color="white" if D[i, j] < mid else "black", zorder=10)

    ax.axhline(np.log10(old), color=OPERATING_COLOR, ls="--", lw=2, alpha=0.7)
    ax.axvline(np.log10(young), color=OPERATING_COLOR, ls="--", lw=2, alpha=0.7)

    label = r"young sample size $\binom{N_{\star}}{\langle N_{planets}\rangle}$"
    ax.set_xlabel(label, fontsize=10)
    if show_ylabel:
        ax.set_ylabel(label.replace("young", "old"), fontsize=10)
    ax.set_title(PARAM_DISPLAY.get(param, param))

    cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    cbar.set_label(shift_label(param), fontsize=10)
    cbar.ax.tick_params(labelsize=9)
    return N, w68, planets, Ny, w68y, planets_y, D


def write_min_shift_metrics(prod_dir, young_prod_dir, model, param, young, old, sweeps):
    """Companion metrics: the full grid, the operating-point value, and the floor."""
    N, w68, planets, Ny, w68y, planets_y, D = sweeps
    ensemble = pm.is_ensemble(os.path.join(prod_dir, model, "eval", f"{model}_{int(N[-1]):05d}"))
    unit = " R_earth" if param.startswith(("mu_", "sigma_")) else ""

    rows = [f"{'N_old':>7} {'pl_old':>7} | " + " ".join(f"{int(n):>7d}" for n in Ny)
            + "   <- N_young",
            f"{'':>7} {'':>7} | " + " ".join(f"{p:>7.0f}" for p in planets_y)
            + "   <- planets_young",
            "-" * (18 + 8 * len(Ny))]
    for i in range(len(N)):
        rows.append(f"{int(N[i]):>7d} {planets[i]:>7.0f} | "
                    + " ".join(f"{D[i, j]:>7.3f}" for j in range(len(Ny))))

    extra = [
        f"parameter        : {param}{unit}",
        "criterion        : delta_min = 3*sqrt(sigma_young^2 + sigma_old^2), sigma = w68/2",
        f"old axis         : {prod_dir}/{model}/eval  (full catalog)",
        f"young axis       : {young_prod_dir}/{model}/eval  (young-star sweep)",
    ]
    if young in Ny and old in N:
        i, j = list(N).index(old), list(Ny).index(young)
        extra.append(f"operating point  : young {young} / old {old} -> "
                     f"delta_min = {D[i, j]:.3f}{unit}")
        extra.append(f"floor (old only) : 3*sigma_old at {old} = "
                     f"{3 * w68[i] / 2:.3f}{unit}")
    path = pm.metrics_path("min_shift", model, ensemble=ensemble)
    hdr = pm.header(f"Minimum detectable shift in {param}{unit}", model,
                    ensemble=ensemble, extra=extra)
    pm.write(path, hdr, "\n".join(rows))


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-panel minimum-detectable-shift figure.")
    parser.add_argument("--prod_dir", default="runs/ensemble")
    parser.add_argument("--young_prod_dir", default="runs/young")
    parser.add_argument("--fig_dir", default="paper/figures")
    parser.add_argument("--young", type=int, default=2000)
    parser.add_argument("--old", type=int, default=85000)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if os.path.exists("aas.mplstyle"):
        plt.style.use("aas.mplstyle")
    os.makedirs(args.fig_dir, exist_ok=True)

    panels = PANELS_DEFAULT
    fig, axes = plt.subplots(1, len(panels), figsize=(6.0 * len(panels), 4.2), squeeze=False)
    for k, (param, model) in enumerate(panels):
        sweeps = draw_panel(axes[0, k], fig, args.prod_dir, args.young_prod_dir, model, param,
                            args.young, args.old, show_ylabel=(k == 0))
        write_min_shift_metrics(args.prod_dir, args.young_prod_dir, model, param,
                                args.young, args.old, sweeps)

    fig.tight_layout()
    out = args.out or os.path.join(args.fig_dir, "fig_min_shift_pair.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
