"""Exploratory violin figure: residuals at N_star = 17,000 (PLATO prime sample)
vs N_star = 85,000 (Kepler), for each free parameter and model variant.

Mirrors violin_nstars.ipynb but with the low sample size set to 17,000. The
6-parameter model is trained only on N_star >= 80k, so its 17k half is skipped.
Writes paper/figures/fig_violin_nstars_17000.pdf. Not yet used in the text.
"""

import json
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

if os.path.exists("aas.mplstyle"):
    plt.style.use("aas.mplstyle")

PROD_DIR = "runs/production"
MODEL_NAMES = ["2param", "3param", "4param", "5param", "6param"]
N_STARS_LO = 17000
N_STARS_HI = 85000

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
COLOR_LO = "#7FC7AF"
COLOR_HI = "#FF3D7F"

with open("model_configs.json") as f:
    _cfg = json.load(f)
FREE_PARAMS = {m: _cfg["models"][m]["free_params"] for m in MODEL_NAMES}


def load_residuals(model_name, n_stars):
    npz = os.path.join(
        PROD_DIR, model_name, "eval", f"{model_name}_{n_stars:05d}", "recovery_data.npz"
    )
    if not os.path.exists(npz):
        print(f"  missing: {npz}")
        return None
    d = np.load(npz)
    return np.median(d["post_samples"], axis=1) - d["true_theta"]


def half_violin(ax, data, pos, color, side="left", width=0.35):
    if data is None or len(data) < 5:
        return
    vp = ax.violinplot(
        data, positions=[pos], showextrema=False, showmedians=False, widths=width * 2
    )
    for body in vp["bodies"]:
        verts = body.get_paths()[0].vertices
        if side == "left":
            verts[:, 0] = np.clip(verts[:, 0], -np.inf, pos)
        else:
            verts[:, 0] = np.clip(verts[:, 0], pos, np.inf)
        body.set_facecolor(color)
        body.set_edgecolor("black")
        body.set_linewidth(0.5)
        body.set_alpha(0.75)
    med = np.median(data)
    if side == "left":
        ax.plot([pos - width * 0.6, pos], [med, med], color="black", lw=1.2)
    else:
        ax.plot([pos, pos + width * 0.6], [med, med], color="black", lw=1.2)


def main():
    residuals = {}
    for m in MODEL_NAMES:
        residuals[(m, N_STARS_LO)] = load_residuals(m, N_STARS_LO)
        residuals[(m, N_STARS_HI)] = load_residuals(m, N_STARS_HI)

    x_positions = np.arange(len(MODEL_NAMES))
    fig, axes = plt.subplots(
        len(ALL_PARAMS), 1, figsize=(8, 2.5 * len(ALL_PARAMS)), sharex=True
    )

    for row, param in enumerate(ALL_PARAMS):
        ax = axes[row]
        ax.axhline(0, color="#333333", lw=1.0, ls="--", alpha=0.5)
        for j, model in enumerate(MODEL_NAMES):
            free = FREE_PARAMS[model]
            if param not in free:
                continue
            k = free.index(param)
            # Low N_star (left half) — skipped for 6-param (trained only on N* >= 80k)
            if model != "6param":
                res_lo = residuals[(model, N_STARS_LO)]
                half_violin(
                    ax,
                    None if res_lo is None else res_lo[:, k],
                    x_positions[j],
                    COLOR_LO,
                    side="left",
                )
            res_hi = residuals[(model, N_STARS_HI)]
            half_violin(
                ax,
                None if res_hi is None else res_hi[:, k],
                x_positions[j],
                COLOR_HI,
                side="right",
            )
        ax.set_ylabel(DISPLAY_LABELS[param], fontsize=13)
        ax.set_ylim(YLIMS[param])
        ax.set_xlim(-0.5, len(MODEL_NAMES) - 0.5)

    axes[-1].set_xticks(x_positions)
    axes[-1].set_xticklabels(MODEL_NAMES, fontsize=11)
    axes[-1].minorticks_off()
    legend_elements = [
        Patch(
            facecolor=COLOR_LO,
            edgecolor="black",
            linewidth=0.5,
            alpha=0.75,
            label=f"$n_\\star = {N_STARS_LO:,}$",
        ),
        Patch(
            facecolor=COLOR_HI,
            edgecolor="black",
            linewidth=0.5,
            alpha=0.75,
            label=f"$n_\\star = {N_STARS_HI:,}$",
        ),
    ]
    axes[-1].legend(
        handles=legend_elements, loc="upper left", fontsize=10, framealpha=0.9
    )

    os.makedirs("paper/figures", exist_ok=True)
    out = "paper/figures/fig_violin_nstars_17000.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
