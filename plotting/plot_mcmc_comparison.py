"""Post-process MCMC vs SBI comparison runs into paper corner-plot PDFs.

For each requested model it:
- computes per-seed and aggregate agreement stats (mean/width ratios, z-scores),
- checks the integrated autocorrelation time (chain length > 50 tau),
- writes a representative-seed corner plot to paper/figures/,
- writes the full diagnostic set, with GOOD/FAIR/POOR verdicts against the
  thresholds in TAU_BANDS / Z_BANDS / WIDTH_BANDS, to paper/metrics/.

The representative seed is the one whose posterior means sit closest to the
true values (bias_sig, see write_mcmc_metrics); the diagnostics cover all seeds.

The 2- and 4-parameter figures carry per-parameter MCMC and SBI mean +/- sigma
titles above the marginals (as in compare_simulated.plot_comparison); the
6-parameter figure omits them to stay legible with six parameters.

Reads runs/simulated_<model>/comp_plot by default; pass
`--comp_root runs/simulated_ensemble` to build the same figures from the pooled
deep-ensemble posteriors instead. Whether a run is ensembled is read back from
the npz and tags the metrics filename via paper_metrics.metrics_path.
"""

import argparse
import glob
import os

import numpy as np
import emcee.autocorr
import matplotlib.pyplot as plt
import corner
from matplotlib.lines import Line2D

from sbiocc import paper_metrics as pm


# Pass/fail bands for the three diagnostics, as (good, fair) thresholds.
# chain/tau: the usual emcee guidance is >50 independent samples per walker.
# max|z|:    MCMC and SBI posterior means differ by <0.5 combined sigma.
# width:     SBI/MCMC posterior width; >1 means SBI is conservatively broad.
TAU_BANDS = (50.0, 20.0)
Z_BANDS = (0.5, 1.0)
WIDTH_BANDS = (0.10, 0.25)  # |ratio - 1|


def _verdict(value, good, fair, larger_is_better=False):
    """GOOD / FAIR / POOR against two thresholds."""
    if larger_is_better:
        return "GOOD" if value >= good else ("FAIR" if value >= fair else "POOR")
    return "GOOD" if value <= good else ("FAIR" if value <= fair else "POOR")


def _seed_verdict(s, nsteps_kept):
    """Per-seed verdicts for (convergence, agreement, width)."""
    return (
        _verdict(nsteps_kept / s["tau"].max(), *TAU_BANDS, larger_is_better=True),
        _verdict(np.abs(s["z"]).max(), *Z_BANDS),
        _verdict(np.abs(s["ratio"] - 1).max(), *WIDTH_BANDS),
    )


def write_mcmc_metrics(
    model,
    n_stars,
    all_stats,
    taus,
    nsteps_kept,
    rep_idx,
    labels,
    tt,
    mc,
    sb,
    ensemble=False,
):
    """Write the full MCMC-vs-SBI diagnostic set: per-seed chain convergence,
    per-seed agreement with verdicts, the aggregate summary, and the
    per-parameter posteriors at the representative (plotted) seed."""
    rep = all_stats[rep_idx]
    Z = np.array([s["z"] for s in all_stats])
    R = np.array([s["ratio"] for s in all_stats])
    min_chain_tau = nsteps_kept / taus.max()
    mean_absz = np.abs(Z).mean()
    max_absz = np.abs(Z).max()
    mean_ratio = R.mean()

    sec = []

    sec.append(
        f"[1] Chain convergence  ({N_WALKERS} walkers x {nsteps_kept} kept steps)\n"
        f"{'seed':>5} {'max_tau':>9} {'chain/tau':>10} {'verdict':>9}"
    )
    for s in all_stats:
        ct = nsteps_kept / s["tau"].max()
        sec.append(
            f"{s['seed']:5d} {s['tau'].max():9.1f} {ct:10.0f} "
            f"{_verdict(ct, *TAU_BANDS, larger_is_better=True):>9}"
        )
    sec.append(
        f"criterion: chain/tau >= {TAU_BANDS[0]:.0f} GOOD, "
        f">= {TAU_BANDS[1]:.0f} FAIR, else POOR"
    )

    sec.append(
        "\n[2] Per-seed MCMC vs SBI agreement\n"
        f"{'seed':>5} {'n_planets':>10} {'max|z|':>8} {'z_verdict':>10} "
        f"{'ratio_min':>10} {'ratio_max':>10} {'w_verdict':>10} {'bias_sig':>9}"
    )
    for s in all_stats:
        _, zv, wv = _seed_verdict(s, nsteps_kept)
        sec.append(
            f"{s['seed']:5d} {s['n_planets']:10d} {np.abs(s['z']).max():8.3f} "
            f"{zv:>10} {s['ratio'].min():10.3f} {s['ratio'].max():10.3f} "
            f"{wv:>10} {s['bias']:9.2f}"
        )
    sec.append(
        f"z = (MCMC_mean - SBI_mean) / sqrt(MCMC_std^2 + SBI_std^2); "
        f"|z| <= {Z_BANDS[0]} GOOD, <= {Z_BANDS[1]} FAIR, else POOR"
    )
    sec.append(
        f"ratio = SBI_std / MCMC_std; |ratio - 1| <= {WIDTH_BANDS[0]} GOOD, "
        f"<= {WIDTH_BANDS[1]} FAIR, else POOR"
    )
    sec.append(
        "bias_sig = mean over parameters and over MCMC/SBI of "
        "|posterior_mean - truth| / posterior_std"
    )

    sec.append(
        f"\n[3] Aggregate over {len(all_stats)} seeds\n"
        f"{'statistic':28s} {'value':>9} {'verdict':>9}"
    )
    for name, val, dec, verdict in [
        ("mean |z|", mean_absz, 3, _verdict(mean_absz, *Z_BANDS)),
        ("max |z|", max_absz, 3, _verdict(max_absz, *Z_BANDS)),
        (
            "mean width ratio SBI/MCMC",
            mean_ratio,
            3,
            _verdict(abs(mean_ratio - 1), *WIDTH_BANDS),
        ),
        (
            "min chain/tau",
            min_chain_tau,
            0,
            _verdict(min_chain_tau, *TAU_BANDS, larger_is_better=True),
        ),
    ]:
        sec.append(f"{name:28s} {val:9.{dec}f} {verdict:>9}")

    sec.append(
        f"\n[4] Representative seed {rep['seed']} "
        f"(smallest bias_sig = {rep['bias']:.2f}) posteriors\n"
        f"{'parameter':12s} {'true':>9} {'MCMC_mean':>10} {'MCMC_std':>10} "
        f"{'SBI_mean':>10} {'SBI_std':>10} {'z':>8}"
    )
    for k, name in enumerate(labels):
        sec.append(
            f"{name:12s} {float(tt[k]):9.4f} "
            f"{mc[:, k].mean():10.4f} {mc[:, k].std():10.4f} "
            f"{sb[:, k].mean():10.4f} {sb[:, k].std():10.4f} {rep['z'][k]:8.3f}"
        )

    path = pm.metrics_path("mcmc_comparison", model, n_stars, ensemble=ensemble)
    hdr = pm.header(
        "MCMC vs SBI comparison: chain diagnostics, agreement, and the "
        "representative-seed posteriors",
        model,
        n_stars,
        ensemble=ensemble,
        extra=[
            f"SBI posterior       : "
            f"{'pooled deep ensemble' if ensemble else 'single trained model'}",
            f"seeds compared      : {len(all_stats)}",
            f"representative seed : {rep['seed']}",
            f"n_planets           : {rep['n_planets']}",
        ],
    )
    pm.write(path, hdr, "\n".join(sec))


REPO = "/Users/anne/Research/occurrence/age-claude"
FIG_DIR = os.path.join(REPO, "paper/figures")
# Root holding the comparison trees; point --comp_root at runs/simulated_ensemble
# to build the figures from the pooled deep ensembles instead of single runs.
COMP_ROOT = os.path.join(REPO, "runs")
N_WALKERS = 32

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

C_MCMC, C_SBI = "#E64B35", "#3C5488"


def _seed_key(fpath):
    return int(os.path.basename(fpath).split("_")[-1].split(".")[0])


def compute_stats(files):
    """Per-seed z-scores, width ratios, and autocorrelation times."""
    all_stats, taus = [], []
    for f in files:
        d = np.load(f, allow_pickle=True)
        labels = list(d["free_params"])
        mc, sb = d["mcmc_samples"], d["sbi_samples"]

        nsteps_kept = mc.shape[0] // N_WALKERS
        chain = mc.reshape(nsteps_kept, N_WALKERS, len(labels))
        tau = emcee.autocorr.integrated_time(chain, quiet=True)
        taus.append(tau)

        mc_mean, mc_std = mc.mean(0), mc.std(0)
        sb_mean, sb_std = sb.mean(0), sb.std(0)
        z = (mc_mean - sb_mean) / np.sqrt(mc_std**2 + sb_std**2)
        # Std-normalised offset of each posterior mean from truth; averaged over
        # parameters and over the two methods it ranks how "on-truth" a seed is.
        tt = d["true_theta"]
        bias = 0.5 * (
            np.abs(mc_mean - tt) / mc_std + np.abs(sb_mean - tt) / sb_std
        ).mean()
        all_stats.append(
            dict(
                seed=int(d["seed"]),
                n_planets=int(d["n_planets"]),
                z=z,
                ratio=sb_std / mc_std,
                bias=bias,
                tau=tau,
            )
        )
        print(
            f"  seed {int(d['seed']):2d}  npl={int(d['n_planets']):4d}  "
            f"max|z|={np.abs(z).max():.2f}  bias={bias:.2f}  "
            f"width ratio SBI/MCMC: {(sb_std / mc_std).min():.2f}"
            f"-{(sb_std / mc_std).max():.2f}  "
            f"max tau={tau.max():.0f} (chain/tau={nsteps_kept / tau.max():.0f})"
        )
    return all_stats, np.array(taus), nsteps_kept


def _match_counts(mc, sb, rng_seed=0):
    """Thin whichever sample set is larger down to the size of the smaller one so
    both posteriors are drawn at the same Monte Carlo resolution."""
    n = min(len(mc), len(sb))
    rng = np.random.default_rng(rng_seed)
    if len(mc) > n:
        mc = mc[rng.choice(len(mc), n, replace=False)]
    if len(sb) > n:
        sb = sb[rng.choice(len(sb), n, replace=False)]
    return mc, sb


def comp_dir(comp_root, model):
    """Directory holding one model's comparison npz files.

    Single runs live in the flat <root>/simulated_<model>/; ensemble runs in the
    parallel <root>/simulated_ensemble/<model>/, mirroring how eval results
    split across runs/production/<model> and runs/ensemble/<model>.
    """
    if os.path.basename(comp_root) == "simulated_ensemble":
        return os.path.join(comp_root, model)
    return os.path.join(comp_root, f"simulated_{model}")


def is_ensemble(files):
    """Read ensemble-ness back off the saved comparison runs, the way
    pm.is_ensemble reads it off an eval config.json."""
    d = np.load(files[0], allow_pickle=True)
    return bool(d["ensemble"]) if "ensemble" in d.files else False


def make_figure(model, dual_titles, n_stars=85000, suffix="", comp_root=COMP_ROOT):
    """Build the representative-seed corner plot for one model.

    Point comp_root at runs/simulated_ensemble to build the figure from the
    pooled deep-ensemble posteriors written by `compare_simulated.py
    --ensemble`; whether a run is ensembled is read from the npz itself.
    """
    src = comp_dir(comp_root, model)
    files = sorted(
        glob.glob(os.path.join(src, "comp_plot", f"{n_stars:05d}_*.npz")),
        key=_seed_key,
    )
    if not files:
        print(f"[SKIP] {model} @ {n_stars}: no comparison npz under {src}/comp_plot")
        return

    ensemble = is_ensemble(files)
    tag = " (ensemble)" if ensemble else ""
    print(f"\n=== {model}{tag} @ N*={n_stars}: {len(files)} comparison runs ===")
    all_stats, taus, nsteps_kept = compute_stats(files)
    Z = np.array([s["z"] for s in all_stats])
    R = np.array([s["ratio"] for s in all_stats])

    # Representative seed = the one whose posterior means sit closest to the true
    # values (averaged over parameters and over MCMC/SBI, in units of posterior
    # sigma). Aggregate agreement stats below still use every seed.
    maxz = np.abs(Z).max(axis=1)
    bias = np.array([s["bias"] for s in all_stats])
    rep_idx = int(np.argmin(bias))
    print(
        f"  aggregate: mean|z|={np.abs(Z).mean():.2f} "
        f"[{_verdict(np.abs(Z).mean(), *Z_BANDS)}]  "
        f"max|z|={np.abs(Z).max():.2f} [{_verdict(np.abs(Z).max(), *Z_BANDS)}]  "
        f"width ratio {R.mean():.2f} "
        f"[{_verdict(abs(R.mean() - 1), *WIDTH_BANDS)}]  "
        f"min chain/tau={nsteps_kept / taus.max():.0f} "
        f"[{_verdict(nsteps_kept / taus.max(), *TAU_BANDS, larger_is_better=True)}]"
    )
    print(
        f"  representative seed: {all_stats[rep_idx]['seed']} "
        f"(bias={bias[rep_idx]:.2f} sigma, max|z|={maxz[rep_idx]:.2f})"
    )

    d = np.load(files[rep_idx], allow_pickle=True)
    tt = d["true_theta"]
    labels = list(d["free_params"])
    disp = [PARAM_DISPLAY.get(p, p) for p in labels]
    mc, sb = d["mcmc_samples"], d["sbi_samples"]
    n_params = len(labels)

    write_mcmc_metrics(
        model,
        n_stars,
        all_stats,
        taus,
        nsteps_kept,
        rep_idx,
        labels,
        tt,
        mc,
        sb,
        ensemble=ensemble,
    )

    # Contour/KDE noise scales with sample count, so an unmatched pair makes the
    # smaller set look spuriously ragged. Thin the larger one to match.
    mc, sb = _match_counts(mc, sb)
    print(f"  plotting {len(mc)} MCMC / {len(sb)} SBI samples")

    # The figure grows with n_params, so scale text with it to keep the apparent
    # size on the page roughly constant.
    fs = 1.0 if n_params <= 4 else 1.5

    common = dict(
        plot_density=False,
        plot_datapoints=False,
        fill_contours=False,
        levels=(0.68, 0.95),
        # smooth=1.0,
        show_titles=False,
        label_kwargs={"fontsize": 17 * fs},
        figsize=(3.5, 2.45)
    )
    fig = corner.corner(
        mc,
        labels=disp,
        color=C_MCMC,
        hist_kwargs={"density": True, "linewidth": 2},
        contour_kwargs={"linewidths": 2, "colors": [C_MCMC]},
        **common,
    )
    corner.corner(
        sb,
        fig=fig,
        color=C_SBI,
        hist_kwargs={"density": True, "color": C_SBI, "linewidth": 2},
        contour_kwargs={"linewidths": 2, "colors": [C_SBI]},
        **common,
    )

    axes = np.array(fig.axes).reshape(n_params, n_params)
    for i in range(n_params):
        for j in range(n_params):
            ax = axes[i, j]
            if j > i:
                ax.set_visible(False)
                continue
            if j < i:
                ax.axvline(tt[j], color="k", ls="--", lw=1.0)
                ax.axhline(tt[i], color="k", ls="--", lw=1.0)
                ax.yaxis.set_major_locator(plt.MaxNLocator(4, prune="both"))
            else:
                ax.axvline(tt[i], color="k", ls="--", lw=1.0)
                if dual_titles:
                    ax.set_title(
                        f"MCMC: ${mc[:, i].mean():.3f} \\pm {mc[:, i].std():.3f}$\n"
                        f"SBI: ${sb[:, i].mean():.3f} \\pm {sb[:, i].std():.3f}$",
                        fontsize=14 * fs,
                        pad=10,
                    )
            ax.tick_params(direction="in", which="both", labelsize=13 * fs)
            ax.xaxis.set_major_locator(plt.MaxNLocator(4, prune="both"))
            # corner pins label positions with set_label_coords, so labelpad has
            # no effect; push them out by hand to clear the enlarged tick labels.
            if fs > 1.0:
                if i == n_params - 1:
                    ax.xaxis.set_label_coords(0.5, -0.55)
                if j == 0 and i > 0:
                    ax.yaxis.set_label_coords(-0.55, 0.5)

    fig.subplots_adjust(hspace=0.08, wspace=0.08)
    handles = [
        Line2D([], [], color=C_MCMC, lw=2.2, label="MCMC"),
        Line2D([], [], color=C_SBI, lw=2.2, label="SBI"),
        Line2D([], [], color="k", ls="--", lw=1.6, label="Truth"),
    ]
    # Anchor to the (blank) top-right panel rather than to the figure, so the
    # legend tucks against the corner block at any n_params.
    fig.legend(
        handles=handles,
        fontsize=16 * fs,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.0),
        bbox_transform=axes[0, -1].transAxes,
        frameon=False,
        labelspacing=0.4,
        handlelength=1.6,
        handletextpad=0.6,
        borderaxespad=0.0,
    )
    # Figure name is stable whichever source built it (as in the ladder
    # plotters); the metrics file records which one it was.
    out = os.path.join(FIG_DIR, f"fig_mcmc_comparison_{model}{suffix}.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--comp_root",
        default=COMP_ROOT,
        help="Root holding the comparison trees (default: runs). Use "
        "runs/simulated_ensemble to build from the pooled deep ensembles.",
    )
    ap.add_argument("--fig_dir", default=FIG_DIR, help="Output directory")
    args = ap.parse_args()

    FIG_DIR = args.fig_dir
    os.makedirs(FIG_DIR, exist_ok=True)
    kw = dict(comp_root=args.comp_root)

    # Kepler-scale (85,000 stars): the paper figures
    make_figure("2param", dual_titles=True, **kw)
    make_figure("4param", dual_titles=True, **kw)
    make_figure("6param", dual_titles=False, **kw)
    # PLATO prime sample (17,000 stars): exploratory, not yet in the text
    make_figure("2param", dual_titles=True, n_stars=17000, suffix="_17000", **kw)
    make_figure("4param", dual_titles=True, n_stars=17000, suffix="_17000", **kw)
