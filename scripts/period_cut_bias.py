"""Bias from cutting observed planets at P < P_cut when the model was trained on 1-500 d.

The simulator (and so every trained model) draws periods over 1-500 d. This
script simulates synthetic catalogs on the real stellar age subsamples (young /
old, all stars and F stars only), keeps each detected planet's period, and
infers every catalog with an ensemble twice: with all planets, and with only
P < P_cut. Because the same catalog is used both ways, the shifts are paired.

Usage:
    python period_cut_bias.py [--n_trial 200] [--p_cut 100]

Prints per-sample shifts in posterior-mean w0 and occ_rate, then the induced
bias on Delta w0 (young - old). Writes a CSV of the per-sample table.

See period_cut_dw0.py for the injected-Delta-w0 and real-data comparisons.
"""

import argparse
from types import SimpleNamespace

import numpy as np
import pandas as pd

from sbiocc.ensemble import load_ensemble
from sbiocc.exoplanet_simulator import _sample_periods
from sbiocc import occ_model as om

STARS = "stellarCatalogs/dr25-berger-lu-bouma-merged.csv"
COMP = "completeness/out20260429_merged_25x25_stack.fits.gz"
PLANETS = "koiCatalogs/dr25-merged-PCs.csv"
ENS = "runs/ensemble/2param"
F_TEFF = (6000, 7300)


def add_common_args(parser):
    parser.add_argument("--stellar_fname", default=STARS)
    parser.add_argument("--comp_fname", default=COMP)
    parser.add_argument("--ensemble_dir", default=ENS)
    parser.add_argument("--age_cut", type=float, default=1.0)
    parser.add_argument("--p_cut", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=1)


def setup(args):
    """Load catalog, cube and ensemble; build the four age/Teff star masks."""
    np.random.seed(args.seed)
    df = pd.read_csv(args.stellar_fname, low_memory=False)
    completeness, c_pers, c_radii = om.load_completeness(args.comp_fname)
    ens, sim, cfg = load_ensemble(
        args.ensemble_dir, completeness, c_radii, c_pers, len(df)
    )
    age = df["Age"].values
    is_f = df["Teff"].between(*F_TEFF).values
    has_age = np.isfinite(age)
    young = has_age & (age < args.age_cut)
    old = has_age & (age >= args.age_cut)
    samples = {
        "all_young": young,
        "all_old": old,
        "F_young": is_f & young,
        "F_old": is_f & old,
    }
    for k, m in samples.items():
        print(f"{k:10s} n_stars={m.sum()}")
    return SimpleNamespace(
        df=df,
        completeness=completeness,
        ens=ens,
        sim=sim,
        edges=np.array(cfg["rp_bin_edges"]),
        samples=samples,
    )


def simulate(ctx, w0, occ, mask):
    """Mirror of ExoplanetSimulator.__call__ that also returns periods.

    Returns (noisy radii, periods) of the detected planets. Keep in step with
    exoplanet_simulator.py; main() checks the mean histograms agree.
    """
    sim, comp = ctx.sim, ctx.completeness
    f = sim._fixed
    sid = np.repeat(np.flatnonzero(mask), np.random.poisson(occ, size=mask.sum()))
    n = sid.size
    is_se = np.random.rand(n) < w0
    mu = np.where(is_se, f["mu_se"], f["mu_sn"])
    sg = np.where(is_se, f["sigma_se"], f["sigma_sn"])
    r = 10 ** np.random.normal(
        np.log10(mu), np.sqrt(np.log(1 + (sg / mu) ** 2)) / np.log(10)
    )
    per = np.empty(n)
    per[is_se] = _sample_periods(0.26, 2.5, 4.10, is_se.sum())
    per[~is_se] = _sample_periods(0.17, 1.94, 11.12, (~is_se).sum())
    keep = (r > 0.5) & (r < 22)
    r, per, sid = r[keep], per[keep], sid[keep]
    rb = np.clip(np.digitize(r, sim.c_radii), 0, comp.shape[2] - 1)
    pb = np.clip(np.digitize(per, sim.c_pers), 0, comp.shape[1] - 1)
    pdet = comp[sid, pb, rb]
    det = np.random.rand(r.size) < pdet
    frac_sigma = np.abs(0.02 + (sim.sigma_max - 0.02) * (1 - pdet[det]))
    noisy = r[det] * np.exp(np.random.normal(0, frac_sigma))
    return noisy, per[det]


def obs_dict(ctx, hists, mask):
    """Batch of workflow conditions for planet histograms on one star sample."""
    c = ctx.completeness[mask]
    ac, sc = c.mean(0).ravel(), c.std(0).ravel()
    h = np.array(hists, dtype=np.float64)
    b = len(h)
    return {
        "theta": np.zeros((b, 2)),
        "context": np.repeat(np.packbits(mask)[None], b, 0),
        "x_planets": h,
        "x_comp": np.repeat(ac[None], b, 0).astype(np.float64),
        "x_comp_std": np.repeat(sc[None], b, 0).astype(np.float64),
        "n_stars": np.full((b, 1), float(mask.sum())),
        "n_planets": h.sum(1, keepdims=True),
    }


def post_draws(ctx, conds, n_post):
    """Pooled ensemble draws for a batch of conditions, shape (B, n_post, 2).

    EnsembleWorkflow.sample assumes a single observation; this batches.
    """
    per = n_post // len(ctx.ens.members)
    return np.concatenate(
        [
            np.array(w.sample(conditions=conds, num_samples=per)["theta"])
            for w in ctx.ens.members
        ],
        axis=1,
    )


def cut_and_uncut_hists(ctx, w0, occ, mask, n_trial, p_cut):
    hu, hc = [], []
    for _ in range(n_trial):
        rad, per = simulate(ctx, w0, occ, mask)
        hu.append(np.histogram(rad, ctx.edges)[0])
        hc.append(np.histogram(rad[per < p_cut], ctx.edges)[0])
    return np.array(hu), np.array(hc)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_common_args(parser)
    parser.add_argument("--n_trial", type=int, default=200)
    parser.add_argument("--n_post", type=int, default=400)
    parser.add_argument("--w0_true", type=float, nargs="+", default=[0.35, 0.53, 0.70])
    parser.add_argument("--occ_true", type=float, default=1.80)
    parser.add_argument("--out", default="period_cut_bias.csv")
    args = parser.parse_args()
    ctx = setup(args)

    m = ctx.samples["all_old"]
    lib = np.mean(
        [ctx.sim([0.53, args.occ_true], np.packbits(m))[0] for _ in range(20)], 0
    )
    mine = np.mean(
        [
            np.histogram(simulate(ctx, 0.53, args.occ_true, m)[0], ctx.edges)[0]
            for _ in range(20)
        ],
        0,
    )
    print("sanity: mean hist library vs mirror:", lib, mine)

    rows, paired = [], {}
    for w0 in args.w0_true:
        for name, mask in ctx.samples.items():
            hu, hc = cut_and_uncut_hists(
                ctx, w0, args.occ_true, mask, args.n_trial, args.p_cut
            )
            pu = post_draws(ctx, obs_dict(ctx, hu, mask), args.n_post)
            pc = post_draws(ctx, obs_dict(ctx, hc, mask), args.n_post)
            mu_u, mu_c, sd_u = pu.mean(1), pc.mean(1), pu.std(1)
            d = mu_c[:, 0] - mu_u[:, 0]
            paired[(w0, name)] = d
            r = dict(
                w0_true=w0,
                sample=name,
                n_pl=hu.sum(1).mean(),
                n_pl_cut=hc.sum(1).mean(),
                w0_uncut=mu_u[:, 0].mean(),
                w0_cut=mu_c[:, 0].mean(),
                dw0=d.mean(),
                dw0_err=d.std() / np.sqrt(args.n_trial),
                sd_w0=sd_u[:, 0].mean(),
                occ_uncut=mu_u[:, 1].mean(),
                occ_cut=mu_c[:, 1].mean(),
                docc=(mu_c[:, 1] - mu_u[:, 1]).mean(),
                sd_occ=sd_u[:, 1].mean(),
            )
            rows.append(r)
            print(
                f"w0={w0:.2f} {name:10s} Npl {r['n_pl']:7.1f}->{r['n_pl_cut']:7.1f} "
                f"w0 {r['w0_uncut']:.3f}->{r['w0_cut']:.3f} (d={r['dw0']:+.3f}"
                f"±{r['dw0_err']:.3f}, post sd {r['sd_w0']:.3f})  "
                f"occ {r['occ_uncut']:.2f}->{r['occ_cut']:.2f}",
                flush=True,
            )

    print("\nBias on Delta w0 (young - old), cut minus uncut:")
    for w0 in args.w0_true:
        for pre in ["all", "F"]:
            d = paired[(w0, f"{pre}_young")] - paired[(w0, f"{pre}_old")]
            print(
                f"  w0={w0:.2f} {pre:3s}: {d.mean():+.3f} "
                f"± {d.std() / np.sqrt(args.n_trial):.3f}"
            )

    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
