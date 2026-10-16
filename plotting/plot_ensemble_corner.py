"""
Corner plot of per-member posteriors for a single observation.

Same idea as the MCMC-vs-SBI comparison corners (plot_mcmc_comparison.py /
compare_simulated.py), but the overlaid distributions are the individual
ensemble members instead of MCMC vs SBI. It visualizes member-to-member
disagreement (the epistemic spread the pooled ensemble captures) on one dataset.

A single observation is simulated at a fixed/drawn theta and n_stars; each
member is then sampled on that observation, and (optionally) the pooled ensemble
is overlaid. Truth is marked, since the observation is synthetic.

Usage
-----
    python plot_ensemble_corner.py <stellar_fname> <comp_fname> <ensemble_dir>
        [--n_stars 85000] [--theta w0 mu_sn occ_rate ...] [--n_post 2000]
        [--no_pooled] [--seed 0] [--out PATH.pdf]
"""

import argparse
import os

import numpy as np

# Thread / backend config (match eval_nstars.py) before keras/tf import.
num_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
for _v in [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "TF_NUM_INTRAOP_THREADS",
]:
    os.environ[_v] = str(num_cpus)
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
if "KERAS_BACKEND" not in os.environ:
    os.environ["KERAS_BACKEND"] = "tensorflow"

import matplotlib.pyplot as plt  # noqa: E402
import corner  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from sbiocc.ensemble import load_ensemble  # noqa: E402
from sbiocc import occ_model as om  # noqa: E402

REPO = os.path.dirname(os.path.abspath(__file__))
if os.path.exists(os.path.join(REPO, "aas.mplstyle")):
    plt.style.use(os.path.join(REPO, "aas.mplstyle"))

PARAM_DISPLAY = {
    "w0": r"$w_0$",
    "mu_se": r"$\mu_\mathrm{SE}$",
    "mu_sn": r"$\mu_\mathrm{SN}$",
    "sigma_se": r"$\sigma_\mathrm{SE}$",
    "sigma_sn": r"$\sigma_\mathrm{SN}$",
    "occ_rate": r"$\eta$",
}

# Distinct colors for members; pooled ensemble drawn in heavy black.
MEMBER_COLORS = [
    "#E64B35",
    "#4DBBD5",
    "#00A087",
    "#3C5488",
    "#F39B7F",
    "#8491B4",
    "#91D1C2",
    "#DC0000",
    "#7E6148",
    "#B09C85",
]
C_POOLED = "#000000"


def build_observation(sim, theta, n_stars_total, n_stars, n_params):
    """Simulate one observation; return the conditions dict for .sample()."""
    meta_fn = om.make_meta_fn(n_stars_total, n_stars, n_stars)
    context = meta_fn()["context"]
    hist, avg_comp, std_comp, ns = sim(theta, context.flatten())
    obs = {
        "theta": np.zeros((1, n_params), dtype=np.float64),
        "context": context[np.newaxis],
        "x_planets": hist.flatten()[np.newaxis].astype(np.float64),
        "x_comp": avg_comp.flatten()[np.newaxis].astype(np.float64),
        "x_comp_std": std_comp.flatten()[np.newaxis].astype(np.float64),
        "n_stars": np.array([[float(ns)]]),
        "n_planets": np.array([[float(hist.sum())]]),
    }
    return obs, int(hist.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stellar_fname")
    ap.add_argument("comp_fname")
    ap.add_argument("ensemble_dir", help="train_ensemble.py output dir")
    ap.add_argument("--n_stars", type=int, default=85000)
    ap.add_argument(
        "--theta",
        type=float,
        nargs="+",
        default=None,
        help="True theta (len = n_params). Default: drawn from the prior.",
    )
    ap.add_argument("--n_post", type=int, default=2000)
    ap.add_argument(
        "--no_pooled", action="store_true", help="Do not overlay the pooled ensemble."
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)

    n_stars_total = om.load_stars(args.stellar_fname)
    completeness, c_pers, c_radii = om.load_completeness(args.comp_fname)
    ens, sim, cfg = load_ensemble(
        args.ensemble_dir, completeness, c_radii, c_pers, n_stars_total
    )
    labels = cfg["theta_labels"]
    disp = [PARAM_DISPLAY.get(p, p) for p in labels]
    prior_lower = np.array(cfg["prior_lower"])
    prior_upper = np.array(cfg["prior_upper"])
    n_params = len(labels)

    if args.theta is not None:
        if len(args.theta) != n_params:
            raise SystemExit(f"--theta needs {n_params} values ({labels})")
        theta = np.array(args.theta, dtype=float)
    else:
        theta = rng.uniform(prior_lower, prior_upper)
    print(f"Model {cfg['model_name']}  n_params={n_params}  labels={labels}")
    print(f"True theta: {dict(zip(labels, np.round(theta, 3)))}")

    obs, n_pl = build_observation(sim, theta, n_stars_total, args.n_stars, n_params)
    print(f"Observation: n_stars={args.n_stars}  n_planets={n_pl}", flush=True)

    # Per-member posteriors on the SAME observation.
    member_samples = []
    for m, w in enumerate(ens.members):
        r = w.sample(conditions=obs, num_samples=args.n_post)
        member_samples.append(np.array(r["theta"]).reshape(args.n_post, n_params))
        print(f"  sampled member {m}", flush=True)
    pooled = None if args.no_pooled else ens.sample(obs, args.n_post)["theta"]

    # ---- overlaid corner ----
    common = dict(
        labels=disp,
        plot_density=False,
        plot_datapoints=False,
        fill_contours=False,
        levels=(0.68, 0.95),
        show_titles=False,
        label_kwargs={"fontsize": 12},
    )
    fig = None
    for m, s in enumerate(member_samples):
        c = MEMBER_COLORS[m % len(MEMBER_COLORS)]
        fig = corner.corner(
            s,
            fig=fig,
            color=c,
            hist_kwargs={"density": True, "color": c, "linewidth": 1.2},
            contour_kwargs={"linewidths": 1.2, "colors": [c]},
            **common,
        )
    if pooled is not None:
        corner.corner(
            pooled,
            fig=fig,
            color=C_POOLED,
            hist_kwargs={"density": True, "color": C_POOLED, "linewidth": 2.0},
            contour_kwargs={"linewidths": 2.0, "colors": [C_POOLED]},
            **common,
        )

    # truth lines
    axes = np.array(fig.axes).reshape(n_params, n_params)
    for i in range(n_params):
        for j in range(n_params):
            ax = axes[i, j]
            if j > i:
                ax.set_visible(False)
                continue
            if j < i:
                ax.axvline(theta[j], color="k", ls="--", lw=1.0)
                ax.axhline(theta[i], color="k", ls="--", lw=1.0)
            else:
                ax.axvline(theta[i], color="k", ls="--", lw=1.0)
            ax.tick_params(direction="in", which="both", labelsize=9)

    handles = [
        Line2D(
            [],
            [],
            color=MEMBER_COLORS[m % len(MEMBER_COLORS)],
            lw=2.0,
            label=f"member {m}",
        )
        for m in range(len(member_samples))
    ]
    if pooled is not None:
        handles.append(
            Line2D([], [], color=C_POOLED, lw=2.4, label="ensemble (pooled)")
        )
    handles.append(Line2D([], [], color="k", ls="--", lw=1.6, label="truth"))
    fig.legend(
        handles=handles,
        fontsize=11,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.98),
        frameon=False,
    )
    fig.suptitle(
        f"{cfg['model_name']} ensemble members  "
        f"($N_\\star$={args.n_stars}, {n_pl} planets)",
        fontsize=11,
    )

    out = args.out or os.path.join(
        args.ensemble_dir, f"ensemble_corner_{args.n_stars:05d}.pdf"
    )
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out[:-4] + ".png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
