"""Bias violin figure across three stellar-population sizes.

Same layout as plot_violin_17k.py -- one row per parameter, model variants along
x, residuals (inferred median - true) as violins -- but with three sample sizes
per model instead of two, and every violin drawn as a right-pointing half.

Default sizes are 2,000 / 15,000 (PLATO prime) / 85,000 (Kepler). Note that
15,000 was only evaluated under runs/ensemble; runs/production has 17,000
instead, so --prod_dir defaults to runs/ensemble. A model is skipped at a given
size when it has no eval there, or when that size falls below the n_stars_min
the model was trained on (the production 6param was trained only on
N_star >= 80k, the ensemble members on >= 1k).

Writes paper/figures/fig_<style>_nstars_3sizes.pdf and a companion metrics file.
--style box swaps the half violins for box plots in the same slots; both styles
share the metrics file, whose median/w68/iqr columns are style-independent.

Usage:
    python plot_violin_nstars3.py
    python plot_violin_nstars3.py --style box
    python plot_violin_nstars3.py --prod_dir runs/production --n_stars 2000 17000 85000
"""

import argparse
import json
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from sbiocc import paper_metrics as pm

if os.path.exists("aas.mplstyle"):
    plt.style.use("aas.mplstyle")

MODEL_NAMES = ["2param", "3param", "4param", "5param", "6param"]
DEFAULT_SIZES = [2000, 15000, 85000]

ALL_PARAMS = ["w0", "occ_rate", "mu_sn", "mu_se", "sigma_sn", "sigma_se"]
DISPLAY_LABELS = {
    "w0": r"$w_0$",
    "mu_se": r"$\mu_\mathrm{SE}$",
    "mu_sn": r"$\mu_\mathrm{SN}$",
    "sigma_se": r"$\sigma_\mathrm{SE}$",
    "sigma_sn": r"$\sigma_\mathrm{SN}$",
    "occ_rate": r"$\eta$",
}
YLIMS = {
    "w0": (-0.5, 0.5),
    "mu_se": (-0.5, 0.5),
    "mu_sn": (-0.5, 0.5),
    "sigma_se": (-0.5, 0.5),
    "sigma_sn": (-0.5, 0.5),
    "occ_rate": (-1.25, 1.25),
}
# Endpoints keep plot_violin_17k.py's two colours; the middle size sits between.
SIZE_COLORS = ["#7FC7AF", "#FDB863", "#FF3D7F"]

# Half-violin geometry: three right-pointing violins per model slot, centred.
VIOLIN_WIDTH = 0.26
VIOLIN_STEP = 0.28

with open("model_configs.json") as f:
    _cfg = json.load(f)
FREE_PARAMS = {m: _cfg["models"][m]["free_params"] for m in MODEL_NAMES}


def trained_n_stars_min(prod_dir, model):
    """n_stars_min the model was trained on, from the run config (or a member's
    config for an ensemble). Returns 0 when no config is found."""
    for rel in (
        os.path.join(prod_dir, model, "config.json"),
        os.path.join(prod_dir, model, "member_00", "config.json"),
    ):
        if os.path.exists(rel):
            with open(rel) as fh:
                return json.load(fh).get("n_stars_min") or 0
    return 0


def load_residuals(prod_dir, model_name, n_stars):
    """Inferred median - true, or None when the eval is absent."""
    npz = os.path.join(
        prod_dir, model_name, "eval", f"{model_name}_{n_stars:05d}",
        "recovery_data.npz",
    )
    if not os.path.exists(npz):
        return None
    d = np.load(npz)
    return np.median(d["post_samples"], axis=1) - d["true_theta"]


def half_violin(ax, data, pos, color, width=VIOLIN_WIDTH):
    """Right-pointing half violin whose flat edge sits at `pos`."""
    if data is None or len(data) < 5:
        return
    vp = ax.violinplot(
        data, positions=[pos], showextrema=False, showmedians=False, widths=width * 2
    )
    for body in vp["bodies"]:
        verts = body.get_paths()[0].vertices
        verts[:, 0] = np.clip(verts[:, 0], pos, np.inf)
        body.set_facecolor(color)
        body.set_edgecolor("black")
        body.set_linewidth(0.5)
        body.set_alpha(0.75)
    med = np.median(data)
    ax.plot([pos, pos + width * 0.6], [med, med], color="black", lw=1.2)


def box(ax, data, pos, color, width=VIOLIN_WIDTH):
    """Box plot occupying the same slot a half violin would.

    Centred on the violin's visual mass (pos..pos+width) so the two styles put
    each size in the same place."""
    if data is None or len(data) < 5:
        return
    bp = ax.boxplot(
        data,
        positions=[pos + width / 2],
        widths=width * 0.85,
        patch_artist=True,
        showfliers=True,
        manage_ticks=False,
        medianprops=dict(color="black", lw=1.2),
        whiskerprops=dict(color="black", lw=0.8),
        capprops=dict(color="black", lw=0.8),
        flierprops=dict(
            marker="o", markersize=2, markerfacecolor="0.4",
            markeredgecolor="none", alpha=0.3,
        ),
    )
    for patch in bp["boxes"]:
        patch.set_facecolor(color)
        patch.set_edgecolor("black")
        patch.set_linewidth(0.5)
        patch.set_alpha(0.75)


def write_violin_metrics(residuals, models, sizes, prod_dir):
    """Median residual and 68% width per (model, size, parameter)."""
    rows = [
        f"{'model':10s} {'n_stars':>8} {'parameter':12s} "
        f"{'median':>9} {'w68':>9} {'iqr':>9} {'n_test':>7}"
    ]
    for model in models:
        for ns in sizes:
            res = residuals.get((model, ns))
            if res is None:
                continue
            for k, param in enumerate(FREE_PARAMS[model]):
                col = res[:, k]
                w68 = float(
                    np.percentile(col, 84.135) - np.percentile(col, 15.865)
                )
                iqr = float(np.percentile(col, 75) - np.percentile(col, 25))
                rows.append(
                    f"{model:10s} {ns:8d} {param:12s} "
                    f"{np.median(col):9.4f} {w68:9.4f} {iqr:9.4f} {len(col):7d}"
                )
    path = pm.metrics_path("violin_nstars_3sizes", "ladder")
    hdr = pm.header(
        "Residual (inferred median - true) per model, sample size, and parameter",
        "ladder",
        extra=[
            f"prod_dir : {prod_dir}",
            f"n_stars  : {', '.join(str(s) for s in sizes)}",
            "w68      : 84.135th - 15.865th percentile of the residual",
            "iqr      : 75th - 25th percentile (the box in --style box)",
        ],
    )
    pm.write(path, hdr, "\n".join(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prod_dir", default="runs/ensemble",
                    help="Root holding <model>/eval/ (default: runs/ensemble, "
                         "the only tree with a 15,000-star eval).")
    ap.add_argument("--n_stars", type=int, nargs="+", default=DEFAULT_SIZES,
                    help="Sample sizes, low to high (default: 2000 15000 85000).")
    ap.add_argument("--fig_dir", default="paper/figures")
    ap.add_argument("--style", choices=("violin", "box"), default="violin",
                    help="Right-pointing half violins (default) or box plots; "
                         "output is fig_<style>_nstars_3sizes.pdf.")
    ap.add_argument("--out", default=None, help="Explicit output path.")
    args = ap.parse_args()

    sizes = list(args.n_stars)
    if len(sizes) > len(SIZE_COLORS):
        raise SystemExit(f"at most {len(SIZE_COLORS)} sizes are supported")

    residuals, models = {}, []
    for m in MODEL_NAMES:
        n_min = trained_n_stars_min(args.prod_dir, m)
        found = False
        for ns in sizes:
            if ns < n_min:
                print(f"  [skip] {m} @ {ns}: below trained n_stars_min={n_min}")
                continue
            res = load_residuals(args.prod_dir, m, ns)
            if res is None:
                print(f"  [skip] {m} @ {ns}: no eval under {args.prod_dir}")
                continue
            residuals[(m, ns)] = res
            found = True
        if found:
            models.append(m)
    if not models:
        raise SystemExit(f"no evals found under {args.prod_dir}")
    print(f"models: {', '.join(models)}")

    # Centre the group of half-violins on the model's x position.
    span = (len(sizes) - 1) * VIOLIN_STEP + VIOLIN_WIDTH
    offsets = [-span / 2 + i * VIOLIN_STEP for i in range(len(sizes))]

    x_positions = np.arange(len(models))
    fig, axes = plt.subplots(
        len(ALL_PARAMS), 1, figsize=(8, 2.5 * len(ALL_PARAMS)), sharex=True
    )

    for row, param in enumerate(ALL_PARAMS):
        ax = axes[row]
        ax.axhline(0, color="#333333", lw=1.0, ls="--", alpha=0.5)
        for j, model in enumerate(models):
            free = FREE_PARAMS[model]
            if param not in free:
                continue
            k = free.index(param)
            draw = half_violin if args.style == "violin" else box
            for i, ns in enumerate(sizes):
                res = residuals.get((model, ns))
                draw(
                    ax,
                    None if res is None else res[:, k],
                    x_positions[j] + offsets[i],
                    SIZE_COLORS[i],
                )
        ax.set_ylabel(DISPLAY_LABELS[param], fontsize=13)
        ax.set_ylim(YLIMS[param])
        ax.set_xlim(-0.5, len(models) - 0.5)

    axes[-1].set_xticks(x_positions)
    axes[-1].set_xticklabels(models, fontsize=11)
    axes[-1].minorticks_off()
    legend_elements = [
        Patch(facecolor=SIZE_COLORS[i], edgecolor="black", linewidth=0.5,
              alpha=0.75, label=f"$n_\\star = {ns:,}$")
        for i, ns in enumerate(sizes)
    ]
    axes[-1].legend(
        handles=legend_elements, loc="upper left", fontsize=10, framealpha=0.9
    )

    write_violin_metrics(residuals, models, sizes, args.prod_dir)

    os.makedirs(args.fig_dir, exist_ok=True)
    out = args.out or os.path.join(
        args.fig_dir, f"fig_{args.style}_nstars_3sizes.pdf"
    )
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
