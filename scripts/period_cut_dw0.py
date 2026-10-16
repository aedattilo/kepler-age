"""Does a P < P_cut planet cut change the age-split Delta w0?

Two checks against a 1-500 d trained ensemble:

1. Injection: synthetic catalogs with w0_young = w0_old + dw0 on the real
   young/old star samples; recovered Delta w0, its width and detection rate,
   with and without the period cut (same catalogs, paired).
2. Real data: the Kepler age split with planets in 1-500 d vs 1-P_cut d,
   at nominal ages (no age Monte Carlo; see mc_age_cut.py for that).

Delta w0 is printed as young - old in (1) and old - young in (2), matching
the sign convention of the earlier real-data results.

Usage:
    python period_cut_dw0.py [--dw0 0.12] [--w0_old 0.53] [--p_cut 100]
"""

import argparse

import numpy as np
import pandas as pd

from period_cut_bias import (
    PLANETS,
    add_common_args,
    cut_and_uncut_hists,
    obs_dict,
    post_draws,
    setup,
)


def injection(ctx, args):
    print(
        f"\n=== Injection: w0_old={args.w0_old}, w0_young={args.w0_old + args.dw0} ==="
    )
    for pre in ["all", "F"]:
        res = {}
        for name, w0 in [("young", args.w0_old + args.dw0), ("old", args.w0_old)]:
            mask = ctx.samples[f"{pre}_{name}"]
            hu, hc = cut_and_uncut_hists(
                ctx, w0, args.occ, mask, args.n_inj, args.p_cut
            )
            res[name] = {
                k: post_draws(ctx, obs_dict(ctx, h, mask), args.n_post)[..., 0]
                for k, h in [("uncut", hu), ("cut", hc)]
            }
        for k in ["uncut", "cut"]:
            d = res["young"][k] - res["old"][k]  # (n_inj, n_post)
            mu, sd = d.mean(1), d.std(1)
            print(
                f"  {pre:3s} {k:5s}: recovered dw0 = {mu.mean():.3f} "
                f"(scatter {mu.std():.3f}), mean post sd {sd.mean():.3f}, "
                f"mean signif {np.mean(mu / sd):.2f} sigma, "
                f"P(>2 sigma) = {np.mean(mu / sd > 2):.2f}"
            )


def real_data(ctx, args):
    print(f"\n=== Real data, {args.age_cut:g} Gyr split ===")
    pl = pd.read_csv(args.planet_fname, low_memory=False)
    pl = pl[(pl.corrected_prad > 0.5) & (pl.corrected_prad < 22)]
    for pre in ["all", "F"]:
        for pmax in [500.0, args.p_cut]:
            p = pl[(pl.koi_period > 1) & (pl.koi_period < pmax)]
            out = {}
            for name in ["young", "old"]:
                mask = ctx.samples[f"{pre}_{name}"]
                ids = set(ctx.df.loc[mask, "kepid"])
                radii = p.loc[p.kepid.isin(ids), "corrected_prad"]
                h = np.histogram(radii, ctx.edges)[0]
                out[name] = (
                    h,
                    post_draws(ctx, obs_dict(ctx, [h], mask), args.n_post_real)[0],
                )
            (hy, y), (ho, o) = out["young"], out["old"]
            d = o[:, 0] - y[:, 0]
            print(
                f"  {pre:3s} P<{pmax:3.0f}: young {hy} old {ho}  "
                f"w0_y {y[:, 0].mean():.3f}±{y[:, 0].std():.3f}  "
                f"w0_o {o[:, 0].mean():.3f}±{o[:, 0].std():.3f}  "
                f"dw0(old-young) {d.mean():+.3f}±{d.std():.3f} "
                f"({d.mean() / d.std():.1f} sigma)  "
                f"occ_y {y[:, 1].mean():.2f} occ_o {o[:, 1].mean():.2f}",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_common_args(parser)
    parser.add_argument("--planet_fname", default=PLANETS)
    parser.add_argument("--w0_old", type=float, default=0.53)
    parser.add_argument("--dw0", type=float, default=0.12)
    parser.add_argument("--occ", type=float, default=1.80)
    parser.add_argument("--n_inj", type=int, default=300)
    parser.add_argument("--n_post", type=int, default=1000)
    parser.add_argument("--n_post_real", type=int, default=10000)
    parser.add_argument("--skip_injection", action="store_true")
    args = parser.parse_args()
    ctx = setup(args)
    if not args.skip_injection:
        injection(ctx, args)
    real_data(ctx, args)


if __name__ == "__main__":
    main()
