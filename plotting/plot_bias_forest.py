"""Bias and calibration summary for the model-complexity ladder.

Replaces the residual violin/box figures for the bias argument. Those plot the
residual *distribution*, whose width is 4-20x the bias, so the bias is an
invisible offset inside a large blob. Here the bias is normalised by the
posterior width, which makes it readable and puts parameters with different
units on one dimensionless axis.

Two panels, sharing one row per (model, parameter):

  left   bias / prior range -- accuracy. Points are the mean residual
                           (inferred median - true) divided by the width of the
                           prior sampled; error bars are its standard error.
                           Dimensionless, and the denominator is independent of
                           N_star, so improvement with sample size shows up as
                           improvement. (--normalize sigma divides by the
                           posterior sigma instead: that measures the bias
                           against the uncertainty you would quote, but its
                           denominator shrinks faster than the bias does, so the
                           most accurate runs plot as the most biased.)
  right  std(z)         -- calibration, z = (inferred - true) / sigma_post.
                           1.0 is perfectly calibrated, >1 overconfident.

Together these are the numeric summary of what the SBC ECDF figures show
graphically: the ECDF gives the shape of the rank distribution, these give its
location and width.

Writes paper/figures/fig_bias_forest.pdf (--panels bias, the left panel alone)
or fig_bias_calibration.pdf (--panels both, the default), plus a companion
metrics file.

Usage:
    python plot_bias_forest.py
    python plot_bias_forest.py --panels bias
    python plot_bias_forest.py --prod_dir runs/production --n_stars 2000 17000 85000
"""

import argparse
import json
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

from sbiocc.model_configs import MODELS, PARAM_DISPLAY, PRIOR_BOUNDS
from sbiocc import paper_metrics as pm

if os.path.exists("aas.mplstyle"):
    plt.style.use("aas.mplstyle")

MODEL_NAMES = ["2param", "3param", "4param", "5param", "6param"]
DEFAULT_SIZES = [2000, 15000, 85000]
# Same three colours as the violin figure, so the set reads together.
SIZE_COLORS = ["#7FC7AF", "#FDB863", "#FF3D7F"]

ROW_STEP = 0.24          # vertical offset between the three sizes within a row
CALIB_BAND = 0.1         # std(z) band around 1.0

# Normalisation for the bias panel.
#
# "prior" divides by the width of the prior the eval sampled. It is
# dimensionless (so parameters with different units share an axis) and its
# denominator does not depend on N_star, so the panel shows accuracy improving
# with sample size, which is what actually happens.
#
# "sigma" divides by the posterior sigma. That answers a different question --
# is the bias small compared with the uncertainty you would quote? -- but the
# denominator shrinks with N_star faster than the bias does, so the most
# accurate runs plot as the most biased. Use it only when that is the intended
# question, and label it as such.
NORMALIZERS = {
    "prior": {
        "key": "bias_prior", "err": "se_prior", "band": 0.01,
        "label": r"bias  /  prior range",
    },
    "sigma": {
        "key": "bias_sigma", "err": "se_sigma", "band": 0.1,
        "label": r"bias  /  $\sigma_\mathrm{post}$   (vs. quoted uncertainty)",
    },
}


def trained_n_stars_min(prod_dir, model):
    """n_stars_min the model was trained on (0 when no config is found)."""
    for rel in (
        os.path.join(prod_dir, model, "config.json"),
        os.path.join(prod_dir, model, "member_00", "config.json"),
    ):
        if os.path.exists(rel):
            with open(rel) as fh:
                return json.load(fh).get("n_stars_min") or 0
    return 0


def load_stats(prod_dir, model, n_stars):
    """Per-parameter bias/sigma, its standard error, and std(z).

    Returns (param_names, dict) or None when the eval is absent.
    """
    eval_dir = os.path.join(prod_dir, model, "eval", f"{model}_{n_stars:05d}")
    npz = os.path.join(eval_dir, "recovery_data.npz")
    if not os.path.exists(npz):
        return None
    d = np.load(npz)
    post, tt = d["post_samples"], d["true_theta"]

    cfg_path = os.path.join(eval_dir, "config.json")
    prior_lo = prior_hi = None
    if os.path.exists(cfg_path):
        with open(cfg_path) as fh:
            eval_cfg = json.load(fh)
        names = eval_cfg["theta_labels"]
        prior_lo, prior_hi = eval_cfg.get("prior_lower"), eval_cfg.get("prior_upper")
    else:
        names = MODELS[model]["theta_labels"]

    med = np.median(post, axis=1)
    # Per-test posterior sigma from the 68% interval.
    sig = (
        np.percentile(post, 84.135, axis=1) - np.percentile(post, 15.865, axis=1)
    ) / 2.0
    res = med - tt
    n = len(res)

    out = {}
    for k, name in enumerate(names):
        sigma_typ = float(np.median(sig[:, k]))
        bias = float(res[:, k].mean())
        se = float(res[:, k].std(ddof=1) / np.sqrt(n))
        z = res[:, k] / sig[:, k]
        std_z = float(z.std(ddof=1))
        # Prior width from the eval's own config, so it follows whichever prior
        # the eval sampled (full or --core_prior); PRIOR_BOUNDS as a fallback.
        if prior_lo is not None and prior_hi is not None:
            width = float(prior_hi[k]) - float(prior_lo[k])
        else:
            width = PRIOR_BOUNDS[name][1] - PRIOR_BOUNDS[name][0]
        out[name] = {
            "bias_prior": bias / width,
            "se_prior": se / width,
            "prior_width": width,
            "bias_sigma": bias / sigma_typ,
            "se_sigma": se / sigma_typ,
            "std_z": std_z,
            # Standard error of a standard deviation, large-n approximation.
            "se_std_z": std_z / np.sqrt(2.0 * (n - 1)),
            "sigma": sigma_typ,
            "n_test": n,
        }
    return names, out


def collect(prod_dir, sizes):
    """Build the row list and the per-(model, size) stats."""
    stats, rows = {}, []
    for model in MODEL_NAMES:
        n_min = trained_n_stars_min(prod_dir, model)
        names_seen, any_size = None, False
        for ns in sizes:
            if ns < n_min:
                print(f"  [skip] {model} @ {ns}: below trained n_stars_min={n_min}")
                continue
            got = load_stats(prod_dir, model, ns)
            if got is None:
                print(f"  [skip] {model} @ {ns}: no eval under {prod_dir}")
                continue
            names, per_param = got
            stats[(model, ns)] = per_param
            names_seen = names_seen or names
            any_size = True
        if any_size:
            for name in names_seen:
                rows.append((model, name))
    return rows, stats


def draw_forest(ax, rows, stats, sizes, key, err_key, ref, band):
    """One forest panel: a point per (row, size) with error bars."""
    ax.axvspan(ref - band, ref + band, color="0.5", alpha=0.10, lw=0, zorder=0)
    ax.axvline(ref, color="#333333", lw=1.0, ls="--", alpha=0.7, zorder=1)

    offsets = [(i - (len(sizes) - 1) / 2) * ROW_STEP for i in range(len(sizes))]
    for r, (model, name) in enumerate(rows):
        y = -r
        for i, ns in enumerate(sizes):
            per_param = stats.get((model, ns))
            if per_param is None or name not in per_param:
                continue
            s = per_param[name]
            ax.errorbar(
                s[key], y + offsets[i], xerr=s[err_key],
                fmt="o", ms=4.5, color=SIZE_COLORS[i], ecolor=SIZE_COLORS[i],
                elinewidth=1.4, capsize=2, zorder=3,
            )
    ax.set_ylim(-len(rows) + 0.5, 0.5 + ROW_STEP)


def annotate_groups(ax, rows):
    """Separator lines between models, with the model name over each group."""
    blend = blended_transform_factory(ax.transAxes, ax.transData)
    start = 0
    for r in range(len(rows) + 1):
        if r == len(rows) or (r > 0 and rows[r][0] != rows[start][0]):
            ax.text(
                0.015, -start + 0.42, rows[start][0],
                transform=blend, fontsize=9, color="0.35",
                fontweight="bold", va="bottom", ha="left", zorder=5,
            )
            if r < len(rows):
                ax.axhline(-r + 0.5 + ROW_STEP / 2, color="0.85", lw=0.8, zorder=0)
            start = r


def write_bias_metrics(rows, stats, sizes, prod_dir):
    out = [
        f"{'model':10s} {'n_stars':>8} {'parameter':12s} "
        f"{'bias':>10} {'bias/prior':>11} {'bias/sig':>9} {'std_z':>8} "
        f"{'sigma':>9} {'n_test':>7}"
    ]
    for model, name in rows:
        for ns in sizes:
            per_param = stats.get((model, ns))
            if per_param is None or name not in per_param:
                continue
            s = per_param[name]
            out.append(
                f"{model:10s} {ns:8d} {name:12s} "
                f"{s['bias_prior'] * s['prior_width']:10.5f} "
                f"{s['bias_prior']:11.5f} {s['bias_sigma']:9.3f} "
                f"{s['std_z']:8.3f} {s['sigma']:9.4g} {s['n_test']:7d}"
            )
    path = pm.metrics_path("bias_calibration", "ladder")
    hdr = pm.header(
        "Bias (in posterior sigma) and calibration std(z) per model, size, "
        "and parameter",
        "ladder",
        extra=[
            f"prod_dir : {prod_dir}",
            f"n_stars  : {', '.join(str(s) for s in sizes)}",
            "bias     : mean(inferred median - true), in parameter units",
            "bias/prior : bias / width of the prior the eval sampled",
            "bias/sig : bias / median posterior sigma. NOTE the denominator",
            "           shrinks with n_stars faster than the bias does, so this",
            "           column rises with n_stars even as accuracy improves;",
            "           read it as significance, not as accuracy.",
            "sigma    : median posterior sigma, from the 68% interval half-width",
            "std_z    : std of (inferred - true)/sigma_post; 1 = calibrated,",
            "           >1 overconfident, <1 conservative",
        ],
    )
    pm.write(path, hdr, "\n".join(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prod_dir", default="runs/ensemble",
                    help="Root holding <model>/eval/ (default: runs/ensemble).")
    ap.add_argument("--n_stars", type=int, nargs="+", default=DEFAULT_SIZES,
                    help="Sample sizes, low to high (default: 2000 15000 85000).")
    ap.add_argument("--panels", choices=("both", "bias"), default="both",
                    help="'both' = bias + calibration (fig_bias_calibration.pdf); "
                         "'bias' = the bias panel alone (fig_bias_forest.pdf).")
    ap.add_argument("--normalize", choices=tuple(NORMALIZERS), default="prior",
                    help="Divide the bias by the prior range (default) or by "
                         "the posterior sigma. See NORMALIZERS: the sigma "
                         "denominator shrinks with N_star, so it makes the most "
                         "accurate runs look the most biased.")
    ap.add_argument("--fig_dir", default="paper/figures")
    ap.add_argument("--out", default=None, help="Explicit output path.")
    args = ap.parse_args()

    sizes = list(args.n_stars)
    if len(sizes) > len(SIZE_COLORS):
        raise SystemExit(f"at most {len(SIZE_COLORS)} sizes are supported")

    rows, stats = collect(args.prod_dir, sizes)
    if not rows:
        raise SystemExit(f"no evals found under {args.prod_dir}")
    print(f"{len(rows)} rows over {len({m for m, _ in rows})} models")

    ncols = 2 if args.panels == "both" else 1
    fig, axes = plt.subplots(
        1, ncols, figsize=(5.2 * ncols, 0.42 * len(rows) + 1.6),
        sharey=True, squeeze=False,
    )
    axes = axes[0]

    norm = NORMALIZERS[args.normalize]
    draw_forest(axes[0], rows, stats, sizes, norm["key"], norm["err"],
                ref=0.0, band=norm["band"])
    axes[0].set_xlabel(norm["label"])
    axes[0].set_yticks([-r for r in range(len(rows))])
    axes[0].set_yticklabels(
        [PARAM_DISPLAY.get(n, n) for _, n in rows], fontsize=12
    )
    annotate_groups(axes[0], rows)

    if ncols == 2:
        draw_forest(axes[1], rows, stats, sizes, "std_z", "se_std_z",
                    ref=1.0, band=CALIB_BAND)
        axes[1].set_xlabel(r"$\mathrm{std}$   (1 = calibrated)")

    handles = [
        Line2D([], [], color=SIZE_COLORS[i], marker="o", ls="", ms=5,
               label=f"$N_\\star = {ns:,}$")
        for i, ns in enumerate(sizes)
    ]
    # Below the panels: the left panel's lower-left corner holds the largest
    # negative bias bars, so an in-axes legend collides with them.
    fig.legend(handles=handles, loc="lower center", ncol=len(sizes),
               fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, -0.012 - 0.35 / len(rows)))

    write_bias_metrics(rows, stats, sizes, args.prod_dir)

    fig.tight_layout()
    os.makedirs(args.fig_dir, exist_ok=True)
    name = "fig_bias_calibration.pdf" if ncols == 2 else "fig_bias_forest.pdf"
    out = args.out or os.path.join(args.fig_dir, name)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
