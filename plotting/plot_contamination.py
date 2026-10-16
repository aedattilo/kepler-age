"""
Age-contamination requirement figure for the Survey Requirements section.

Produces:
    paper/figures/fig_contamination.pdf

One panel per parameter; within a panel, one curve per fiducial shift delta.
Each curve is the detected-planet sample size a young subsample must reach to
still detect a shift delta at 3 sigma once age contamination dilutes it to
(1-f)*delta. The young and old samples SCALE TOGETHER: the old subsample is held
at --ratio times the young star count (the Kepler young/old split, ~42:1), so
sigma_old shrinks with sigma_young rather than sitting at a fixed floor:

    (1-f)*delta = 3*sqrt(sigma_young^2 + sigma_old^2),   sigma = w68/2

with sigma = (A/2) * planets^b a power-law fit of the measured w68 vs mean
detected planets, and planets_old = ratio * planets_young (so
sigma_old = sigma_young * ratio^b). Solving for the young planet count,

    planets_young = [ (1-f)*delta / (3 * (A/2) * sqrt(1 + ratio^{2b})) ]^{1/b},

which diverges only as f -> 1 (young and old become the same population). There
is no finite contamination ceiling once both samples grow together; a smaller
shift simply costs ~delta^{1/b} (roughly delta^-2) more planets at every f.

Usage:
    python plot_contamination.py                          # default 2-panel figure
    python plot_contamination.py --param mu_sn --model 4param --delta 0.6 0.2
    python plot_contamination.py --param mu_sn --prod_dir runs/ensemble --run 3param

Options:
    --param     Single-panel override (default: the mu_sn + w0 two-panel figure).
    --model     Model for the single-panel override (default: 4param).
    --delta     Shift value(s) for the single-panel override.
    --ratio     Old/young star-count ratio (default 42, the Kepler split).
    --run       Run subdir under --prod_dir (default: same as model).
    --prod_dir  Root holding <run>/eval/ (default: runs/production).
    --fig_dir   Output directory (default: paper/figures).
    --out       Explicit output path (default: <fig_dir>/fig_contamination.pdf).
"""

import argparse
import glob
import json
import os
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from sbiocc.model_configs import MODELS, PARAM_DISPLAY
from sbiocc import paper_metrics as pm

# Default figure: (param, model, [delta values]). w0 is dimensionless, so its
# deltas are in mixture-weight units; mu_sn deltas are in R_earth.
PANELS_DEFAULT = [
    ("w0", "2param", [0.25, 0.1]),
    ("mu_sn", "4param", [0.6, 0.2]),
]
# One color per panel (keyed by param), not per delta -- all curves in a panel
# share the same color; delta is instead distinguished by linestyle.
PARAM_COLORS = {"mu_sn": "#3C5488", "w0": "#E64B35"}
DEFAULT_COLOR = "tab:blue"


def eval_labels(eval_dir: str, model: str) -> list:
    """theta_labels for an eval dir: from config.json, else the model definition
    (older ensemble evals predate config.json; label order matches the columns)."""
    cfg_path = os.path.join(eval_dir, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            return json.load(f)["theta_labels"]
    return MODELS[model]["theta_labels"]


def load_sweep(prod_dir: str, run: str, model: str, param: str) -> tuple:
    """Measured w68 and detected-planet counts for `param` across every evaluated
    n_stars under <prod_dir>/<run>/eval/<model>_*, sorted ascending in N. Returns
    (N, w68, planets_mean, planets_lo, planets_hi) where lo/hi are the 16th/84th
    percentiles of the per-sim detected-planet count (the spread over test sims)."""
    dirs = sorted(glob.glob(os.path.join(prod_dir, run, "eval", f"{model}_*")))
    Ns, w68s, planets, plo, phi = [], [], [], [], []
    for d in dirs:
        m = re.search(r"_(\d+)$", os.path.basename(d))
        if not m:
            continue
        data = np.load(os.path.join(d, "recovery_data.npz"))
        k = eval_labels(d, model).index(param)
        post = data["post_samples"][:, :, k]
        lo = np.percentile(post, 15.865, axis=1)
        hi = np.percentile(post, 84.135, axis=1)
        npl = data["n_planets"]
        Ns.append(int(m.group(1)))
        w68s.append(float(np.mean(hi - lo)))
        planets.append(float(npl.mean()))
        plo.append(float(np.percentile(npl, 15.865)))
        phi.append(float(np.percentile(npl, 84.135)))
    if not Ns:
        raise SystemExit(
            f"no evals matched {os.path.join(prod_dir, run, 'eval', model + '_*')}"
        )
    order = np.argsort(Ns)
    return (
        np.array(Ns)[order],
        np.array(w68s)[order],
        np.array(planets)[order],
        np.array(plo)[order],
        np.array(phi)[order],
    )


def w68_vs_planets(w68: np.ndarray, planets: np.ndarray) -> tuple:
    """Power-law fit w68 = A * planets**b (used to invert sigma -> planet count)."""
    b, a = np.polyfit(np.log(planets), np.log(w68), 1)
    return np.exp(a), b


def required_planets(f, delta, A, b, ratio):
    """Young detected planets needed so (1-f)*delta is a 3-sigma detection when
    the old sample scales with the young one (planets_old = ratio*planets_young,
    so sigma_old = sigma_young * ratio^b). Diverges only as f -> 1."""
    factor = np.sqrt(1.0 + ratio ** (2.0 * b))
    sig_y = (1.0 - f) * delta / (3.0 * factor)  # required young sigma
    return (2.0 * sig_y / A) ** (1.0 / b)  # sigma = (A/2) planets^b


def write_contamination_metrics(prod_dir, run, model, param, deltas, ratio):
    """Companion metrics: for each delta, the required young detected-planet
    count vs contamination f, plus the corresponding young and total star counts
    (total = young * (1 + ratio); young stars = planets / detection rate)."""
    N, w68, planets, _plo, _phi = load_sweep(prod_dir, run, model, param)
    A, b = w68_vs_planets(w68, planets)
    rate = float(np.mean(planets / N))  # detected planets per star
    p_max = float(planets.max())  # edge of the measured range
    ensemble = pm.is_ensemble(
        os.path.join(prod_dir, run, "eval", f"{model}_{int(N[-1]):05d}")
    )
    unit = " R_earth" if param.startswith(("mu_", "sigma_")) else ""

    fvals = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
    rows = [
        f"{'delta':>8} {'f':>5} {'young_planets':>14} "
        f"{'young_stars':>13} {'total_stars':>13}  note"
    ]
    for delta in deltas:
        Py = required_planets(fvals, delta, A, b, ratio)
        ys = Py / rate
        for f, p, y in zip(fvals, Py, ys):
            note = "extrap" if p > p_max else ""
            rows.append(
                f"{delta:>8g} {f:>5.2f} {p:>14.4g} "
                f"{y:>13.4g} {y * (1 + ratio):>13.4g}  {note}"
            )

    path = pm.metrics_path("contamination", model, ensemble=ensemble)
    hdr = pm.header(
        f"Age-contamination requirement for {param}{unit}",
        model,
        ensemble=ensemble,
        extra=[
            f"parameter        : {param}",
            f"deltas           : {list(deltas)}{unit}",
            f"old/young ratio  : {ratio:g}  (old scales with young)",
            f"detection rate   : {rate:.4g} planets/star",
            f"w68 fit          : {A:.4g} * planets^{b:.4g}  (through the 3sigma points)",
            f"sweep N_star     : {int(N[0])}..{int(N[-1])}",
            f"measured max     : {p_max:.0f} planets; 'extrap' rows extend the fit",
        ],
    )
    pm.write(path, hdr, "\n".join(rows))


def draw_panel(ax, prod_dir, run, model, param, deltas, ratio, show_ylabel=False):
    N, w68, planets, plo, phi = load_sweep(prod_dir, run, model, param)
    A, b = w68_vs_planets(w68, planets)
    factor = np.sqrt(1.0 + ratio ** (2.0 * b))
    sig = w68 / 2.0  # measured sigma at each evaluated sample size
    yerr = np.vstack([planets - plo, phi - planets])  # 16-84% planet spread
    unit = r"\,R_\oplus" if param.startswith(("mu_", "sigma_")) else ""

    color = PARAM_COLORS.get(param, DEFAULT_COLOR)
    delta_min = min(deltas)

    fg = np.linspace(0.0, 0.95, 400)
    for delta in deltas:
        # Smaller delta is dashed so the two curves in a panel (same color) are
        # still distinguishable.
        ls = "--" if delta == delta_min else "-"

        # Measured 3-sigma points: the contamination at which each *evaluated*
        # sample hits exactly 3 sigma. No fit -- straight from the measured w68.
        # Error bars show the 16-84% spread in detected planets over the test sims.
        f_pts = 1.0 - 3.0 * sig * factor / delta
        ok = (f_pts > 0.0) & (f_pts < 1.0)
        ax.errorbar(
            f_pts[ok],
            planets[ok],
            yerr=yerr[:, ok],
            fmt="o",
            color=color,
            ms=5,
            zorder=5,
            capsize=2,
            elinewidth=1.0,
        )

        # Power-law curve through those points.
        Pc = required_planets(fg, delta, A, b, ratio)
        ax.plot(fg, Pc, color=color, lw=2.0, ls=ls)

    # reference: detected planets available in the real ~2k young sample
    # p_young = float(np.interp(2000, N, planets))
    # ax.axhline(p_young, color="0.5", ls=":", lw=1.0)
    # ax.text(0.02, p_young * 1.15, "Kepler young (~2k stars)", color="0.4", fontsize=8)

    ax.set_yscale("log")
    ax.set_ylim(10, 100_000)
    ax.set_xlim(0, 0.95)
    ax.set_xlabel(r"age contamination fraction $f$", fontsize=10)
    param_sym = PARAM_DISPLAY.get(param, param).strip("$")
    handles = [
        Line2D([], [], color=color, lw=2.0, ls="--" if d == delta_min else "-")
        for d in deltas
    ]
    labels = [rf"$\Delta {param_sym} = {d}{unit}$" for d in deltas]
    if show_ylabel:
        ax.set_ylabel("required detected young planets", fontsize=10)
    #     handles += [
    #         Line2D([], [], color="0.3", marker="o", ls="", label="measured $3\\sigma$"),
    #         Line2D([], [], color="0.3", lw=2.0, ls="--", label="extrapolated"),
    #     ]
    #     labels += ["measured $3\\sigma$", "extrapolated"]
    ax.set_title(PARAM_DISPLAY.get(param, param))
    ax.legend(handles, labels, frameon=False, fontsize=10)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Age-contamination requirement figure."
    )
    parser.add_argument("--param", default=None, help="Single-panel override.")
    parser.add_argument("--model", default="4param")
    parser.add_argument("--delta", type=float, nargs="+", default=[0.6, 0.2])
    parser.add_argument(
        "--ratio",
        type=float,
        default=42.0,
        help="Old/young star-count ratio; old scales with young (default 42).",
    )
    parser.add_argument(
        "--run", default=None, help="Run subdir under --prod_dir (default: = model)."
    )
    parser.add_argument("--prod_dir", default="runs/ensemble")
    parser.add_argument("--fig_dir", default="paper/figures")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if os.path.exists("aas.mplstyle"):
        plt.style.use("aas.mplstyle")
    os.makedirs(args.fig_dir, exist_ok=True)

    if args.param:
        panels = [(args.param, args.model, args.delta)]
    else:
        panels = PANELS_DEFAULT

    fig, axes = plt.subplots(
        1, len(panels), figsize=(4.0 * len(panels), 3.6), squeeze=False, sharey=True
    )
    for i, (param, model, deltas) in enumerate(panels):
        run = args.run or model
        draw_panel(
            axes[0, i],
            args.prod_dir,
            run,
            model,
            param,
            deltas,
            args.ratio,
            show_ylabel=(i == 0),
        )
        write_contamination_metrics(
            args.prod_dir, run, model, param, deltas, args.ratio
        )

    fig.tight_layout()
    out = args.out or os.path.join(args.fig_dir, "fig_contamination.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
