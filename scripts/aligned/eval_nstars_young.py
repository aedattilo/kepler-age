"""
Young-star version of eval_nstars.py, with the completeness cube aligned to the
catalog (copy of scripts/eval_nstars_young.py; see cube_align.py).

The original indexed the cube by catalog row, but the cube's rows follow its own
KIC list, so its "young" cube was a random draw of stars, not the young ones.
This copy reorders the cube to the catalog before selecting the young rows.
Everything else is unchanged; write its output to a new root
(runs/young_aligned/) so the earlier runs/young/ results stay as they were.

Same recovery sweep, but every simulated survey is drawn from the young stellar
population instead of the full catalog. The young stars have a slightly
different completeness distribution (they are hotter and larger), so the young
axis of a min-detectable-shift grid cannot be taken from the regular sweep --
it needs its own evaluation.

Kepler has far fewer young stars than the sweep sizes being evaluated (~2k under
1 Gyr vs sweeps running to 85k), so the young rows are super-sampled: drawn with
replacement until they reach the requested pool size. Nothing is written to
disk -- this masks and indexes the existing completeness cube in memory.

Output layout is identical to eval_nstars.py, so the results load in
plot_min_shift.py, plot_sweep.py, and friends unchanged.

<model_dir> may be either a single trained model (model.keras + config.json) or
a train_ensemble.py output (ensemble.json + member_XX/); the ensemble case is
auto-detected and sampled as the pooled mixture, covering both eval_nstars.py
and eval_ensemble.py.

Usage
-----
    python eval_nstars_young.py <stellar_fname> <comp_fname> <model_dir> <out_dir>
        [--age_col Age] [--age_max 1.0]
        [--n_stars 2000 5000 10000 17000 50000 85000]
        [--n_test 500] [--n_post 500]

    # ensemble (auto-detected):
    python scripts/aligned/eval_nstars_young.py <stellar_fname> <comp_fname>
        runs/ensemble/4param runs/young_aligned/4param/eval

Output
------
    <out_dir>/
        <model>_02000/recovery_data.npz, recovery.png, sbc_ecdf.png, config.json
        <model>_05000/...
        ...
"""

import argparse
import glob
import json
import os

import numpy as np

# Thread / backend config
num_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
os.environ["OMP_NUM_THREADS"] = str(num_cpus)
os.environ["MKL_NUM_THREADS"] = str(num_cpus)
os.environ["OPENBLAS_NUM_THREADS"] = str(num_cpus)
os.environ["VECLIB_MAXIMUM_THREADS"] = str(num_cpus)
os.environ["NUMEXPR_NUM_THREADS"] = str(num_cpus)
os.environ["TF_NUM_INTRAOP_THREADS"] = str(num_cpus)
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

if "KERAS_BACKEND" not in os.environ:
    os.environ["KERAS_BACKEND"] = "tensorflow"

import pandas as pd  # noqa: E402

# Both loaders return the same (workflow, sim, cfg) contract, so the sweep below
# is identical for a single model and for a pooled ensemble.
from sbiocc.model_io import load_trained_model  # noqa: E402
from sbiocc.ensemble import load_ensemble  # noqa: E402
from sbiocc.model_configs import core_prior_bounds  # noqa: E402
from sbiocc import occ_model as om  # noqa: E402
from cube_align import load_aligned_completeness  # noqa: E402


def is_ensemble_dir(model_dir):
    """True if model_dir is a train_ensemble.py output (manifest or member_* dirs)."""
    return os.path.exists(os.path.join(model_dir, "ensemble.json")) or bool(
        glob.glob(os.path.join(model_dir, "member_*"))
    )


def young_indices(stellar_fname, age_col, age_max, age_min):
    """Row indices of the young stars in the stellar catalog.

    These index the cube only after load_aligned_completeness has reordered it
    to the catalog.
    """
    df = pd.read_csv(stellar_fname, low_memory=False)
    if age_col not in df.columns:
        raise SystemExit(
            f"Column {age_col!r} not found in {stellar_fname}. "
            f"Available: {[c for c in df.columns if 'age' in c.lower()]}"
        )
    ages = df[age_col].values
    mask = np.isfinite(ages)
    if age_max is not None:
        mask &= ages < age_max
    if age_min is not None:
        mask &= ages >= age_min
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        raise SystemExit(f"No stars selected by the {age_col} cut")
    return idx, len(df)


def super_sample(idx, pool_size, seed):
    """Draw `pool_size` rows from `idx`, with replacement once the young
    population is exhausted."""
    rng = np.random.default_rng(seed)
    if pool_size <= idx.size:
        return rng.choice(idx, size=pool_size, replace=False)
    return rng.choice(idx, size=pool_size, replace=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate trained model recovery on the young stellar "
        "population at each fixed n_stars."
    )
    parser.add_argument("stellar_fname", help="Stellar catalog CSV")
    parser.add_argument("comp_fname", help="Completeness FITS file")
    parser.add_argument(
        "model_dir",
        help="Single model (model.keras + config.json) or a train_ensemble.py "
        "output (ensemble.json + member_XX/); ensembles are auto-detected",
    )
    parser.add_argument("out_dir", help="Output directory for evaluation results")
    parser.add_argument(
        "--n_stars",
        type=int,
        nargs="+",
        default=[2000, 5000, 10000, 17000, 50000, 85000],
        help="List of n_stars values to evaluate at",
    )
    parser.add_argument(
        "--n_test", type=int, default=500, help="Recovery test simulations per n_stars"
    )
    parser.add_argument(
        "--n_post", type=int, default=500, help="Posterior samples per recovery test"
    )
    parser.add_argument(
        "--core_prior",
        action="store_true",
        help="Draw recovery thetas from the trustworthy core region instead of "
        "the full prior (model_configs.core_prior_bounds). Every test is then "
        "usable, so no core filtering is needed downstream.",
    )
    parser.add_argument(
        "--core_margin",
        type=float,
        default=0.10,
        help="Fraction trimmed from each end of each shape parameter's prior "
        "when --core_prior is set (default 0.10)",
    )
    parser.add_argument(
        "--age_col", default="Age", help="Age column in the stellar catalog"
    )
    parser.add_argument(
        "--age_max",
        type=float,
        default=1.0,
        help="Young cut: keep stars with age < AGE_MAX (default 1.0 Gyr)",
    )
    parser.add_argument(
        "--age_min",
        type=float,
        default=None,
        help="Optional lower age bound (use to build an old-only sweep instead)",
    )
    parser.add_argument(
        "--pool_size",
        type=int,
        default=None,
        help="Rows in the super-sampled young cube (default: the full catalog "
        "length, so each test draws its own subset exactly as eval_nstars.py "
        "does). Must be >= the largest --n_stars.",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Seed for the super-sampling draw"
    )
    args = parser.parse_args()

    print(f"model_dir: {args.model_dir}")
    print(f"out_dir:   {args.out_dir}")
    print(f"n_stars:   {args.n_stars}", flush=True)

    # Load catalog and completeness
    stars = pd.read_csv(args.stellar_fname, low_memory=False)
    completeness, c_pers, c_radii = load_aligned_completeness(args.comp_fname, stars)
    idx_young, n_catalog = young_indices(
        args.stellar_fname, args.age_col, args.age_max, args.age_min
    )
    if n_catalog != len(completeness):
        raise SystemExit(
            f"catalog rows ({n_catalog}) != completeness rows ({len(completeness)}); "
            "the young mask assumes they are row-aligned"
        )

    pool_size = args.pool_size or n_catalog
    if pool_size < max(args.n_stars):
        raise SystemExit(
            f"--pool_size {pool_size} is smaller than the largest --n_stars "
            f"{max(args.n_stars)}"
        )

    cut = f"{args.age_col} < {args.age_max}"
    if args.age_min is not None:
        cut = f"{args.age_min} <= {cut}"
    print(
        f"Young selection: {cut} -> {idx_young.size} of {n_catalog} stars; "
        f"super-sampled to {pool_size} rows "
        f"({'with' if pool_size > idx_young.size else 'without'} replacement, "
        f"seed {args.seed})",
        flush=True,
    )

    n_stars_total = pool_size
    completeness = completeness[super_sample(idx_young, pool_size, args.seed)]

    # Load the trained model, or the pooled ensemble, against the young cube
    use_ensemble = is_ensemble_dir(args.model_dir)
    loader = load_ensemble if use_ensemble else load_trained_model
    workflow, sim, cfg = loader(
        args.model_dir, completeness, c_radii, c_pers, n_stars_total
    )
    model_name = cfg["model_name"]
    prior_lower = np.array(cfg["prior_lower"])
    prior_upper = np.array(cfg["prior_upper"])

    if args.core_prior:
        prior_lower, prior_upper = core_prior_bounds(
            cfg["theta_labels"], args.core_margin
        )
        print("Recovery thetas drawn from the core prior:", flush=True)
        for nm, lo, hi in zip(cfg["theta_labels"], prior_lower, prior_upper):
            print(f"    {nm:10s} [{lo:.4g}, {hi:.4g}]", flush=True)
    if use_ensemble:
        print(
            f"Loaded ensemble for model: {model_name} "
            f"({len(workflow.members)} members)",
            flush=True,
        )
    else:
        print(f"Loaded model: {model_name}", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)

    for n_stars_val in args.n_stars:
        if n_stars_val > n_stars_total:
            print(f"[SKIP] n_stars={n_stars_val} > n_stars_total={n_stars_total}")
            continue

        eval_dir = os.path.join(args.out_dir, f"{model_name}_{n_stars_val:05d}")
        npz_path = os.path.join(eval_dir, "recovery_data.npz")

        if os.path.exists(npz_path):
            print(f"[SKIP] n_stars={n_stars_val} — already done")
            continue

        print(f"\nEVAL n_stars={n_stars_val}", flush=True)
        os.makedirs(eval_dir, exist_ok=True)

        # Save eval config
        eval_config = {
            "model_name": model_name,
            "theta_labels": cfg["theta_labels"],
            "prior_lower": list(map(float, prior_lower)),
            "prior_upper": list(map(float, prior_upper)),
            "core_prior": bool(args.core_prior),
            "sweep_n_stars": n_stars_val,
            "population": "young",
            "age_col": args.age_col,
            "age_max": args.age_max,
            "age_min": args.age_min,
            "n_young_stars": int(idx_young.size),
            "pool_size": int(pool_size),
            "super_sample_seed": args.seed,
            "cube_aligned": True,
        }
        if use_ensemble:
            # Same keys eval_ensemble.py writes, so paper_metrics.is_ensemble
            # picks these evals up as ensembled.
            eval_config["ensemble"] = True
            eval_config["n_members"] = len(workflow.members)
        with open(os.path.join(eval_dir, "config.json"), "w") as _f:
            json.dump(eval_config, _f, indent=2)

        # Recovery with fixed n_stars
        meta_fn_fixed = om.make_meta_fn(n_stars_total, n_stars_val, n_stars_val)

        true_theta, post_samps, n_planets_arr, n_stars_arr = om.run_recovery(
            workflow,
            sim,
            prior_lower,
            prior_upper,
            meta_fn_fixed,
            args.n_test,
            args.n_post,
        )

        np.savez(
            npz_path,
            true_theta=true_theta,
            post_samples=post_samps,
            n_planets=n_planets_arr,
            n_stars_val=np.array(n_stars_val),
        )
        print(f"  Saved {npz_path}", flush=True)

        # Recovery + SBC plots
        title = (
            f"{model_name} young  n_stars={n_stars_val}  "
            f"n_planets=[{int(n_planets_arr.min())},{int(n_planets_arr.max())}]  "
            f"median={int(np.median(n_planets_arr))}"
        )
        om.plot_recovery(eval_dir, true_theta, post_samps, cfg["theta_labels"], title)
        om.plot_recovery_nplanets(
            eval_dir,
            true_theta,
            post_samps,
            cfg["theta_labels"],
            title,
            n_planets_arr,
        )
        om.plot_recovery_volume(
            eval_dir,
            true_theta,
            post_samps,
            cfg["theta_labels"],
            title,
        )
        om.plot_bias(
            eval_dir,
            true_theta,
            post_samps,
            cfg["theta_labels"],
            title,
        )
        om.plot_recovery_param_grid(
            eval_dir,
            true_theta,
            post_samps,
            cfg["theta_labels"],
            title,
        )
        om.plot_sbc_ranks(eval_dir, true_theta, post_samps, cfg["theta_labels"], title)
        om.plot_sbc_ecdf(eval_dir, true_theta, post_samps, cfg["theta_labels"], title)

    print("\nEvaluation complete.", flush=True)
