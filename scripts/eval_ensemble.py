"""
Evaluate a deep-ensemble's posterior recovery at fixed n_stars values.

Ensemble counterpart of eval_nstars.py: identical inputs, identical outputs
(recovery_data.npz + the full diagnostic plot set + config.json per n_stars),
but the workflow is the pooled EnsembleWorkflow from ensemble.py instead of a
single trained model. eval_nstars.py is left untouched.

Usage
-----
    python eval_ensemble.py <stellar_fname> <comp_fname> <ensemble_dir> <out_dir>
        [--n_stars 500 1000 2000 5000 10000 20000 50000 90000]
        [--n_test 100] [--n_post 500]

<ensemble_dir> is a train_ensemble.py output directory (ensemble.json +
member_XX/). Results land in <out_dir>/{model}_{nstars:05d}/, matching the
layout eval_nstars.py produces for single models.
"""

import argparse
import json
import os

import numpy as np

# Thread / backend config — match eval_nstars.py (must precede keras/tf import).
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

# ensemble.load_ensemble builds the pooled EnsembleWorkflow from member dirs;
# occ_model provides run_recovery + the shared plotting functions.
from sbiocc.ensemble import load_ensemble  # noqa: E402
from sbiocc.model_configs import core_prior_bounds  # noqa: E402
from sbiocc import occ_model as om  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate ensemble recovery at each fixed n_stars."
    )
    parser.add_argument("stellar_fname", help="Stellar catalog CSV")
    parser.add_argument("comp_fname", help="Completeness FITS file")
    parser.add_argument(
        "ensemble_dir", help="train_ensemble.py output (ensemble.json + member_XX/)"
    )
    parser.add_argument("out_dir", help="Output directory for evaluation results")
    parser.add_argument(
        "--n_stars",
        type=int,
        nargs="+",
        default=[500, 1000, 2000, 5000, 10000, 20000, 50000, 90000],
        help="List of n_stars values to evaluate at",
    )
    parser.add_argument(
        "--n_test", type=int, default=100, help="Recovery test simulations per n_stars"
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
    args = parser.parse_args()

    print(f"ensemble_dir: {args.ensemble_dir}")
    print(f"out_dir:      {args.out_dir}")
    print(f"n_stars:      {args.n_stars}", flush=True)

    # Load catalog and completeness
    n_stars_total = om.load_stars(args.stellar_fname)
    completeness, c_pers, c_radii = om.load_completeness(args.comp_fname)
    print(f"n_stars_total: {n_stars_total}", flush=True)

    # Load the pooled ensemble (same (workflow, sim, cfg) contract as
    # model_io.load_trained_model, so the rest of this script is identical).
    workflow, sim, cfg = load_ensemble(
        args.ensemble_dir, completeness, c_radii, c_pers, n_stars_total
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
    print(f"Loaded ensemble for model: {model_name}", flush=True)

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

        # Save eval config (same fields as eval_nstars.py)
        eval_config = {
            "model_name": model_name,
            "theta_labels": cfg["theta_labels"],
            "prior_lower": list(map(float, prior_lower)),
            "prior_upper": list(map(float, prior_upper)),
            "core_prior": bool(args.core_prior),
            "sweep_n_stars": n_stars_val,
            "ensemble": True,
            "n_members": len(workflow.members),
        }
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

        # Recovery + SBC plots (identical set to eval_nstars.py)
        title = (
            f"{model_name} ensemble  n_stars={n_stars_val}  "
            f"n_planets=[{int(n_planets_arr.min())},{int(n_planets_arr.max())}]  "
            f"median={int(np.median(n_planets_arr))}"
        )
        om.plot_recovery(eval_dir, true_theta, post_samps, cfg["theta_labels"], title)
        om.plot_recovery_nplanets(
            eval_dir, true_theta, post_samps, cfg["theta_labels"], title, n_planets_arr
        )
        om.plot_recovery_volume(
            eval_dir, true_theta, post_samps, cfg["theta_labels"], title
        )
        om.plot_bias(eval_dir, true_theta, post_samps, cfg["theta_labels"], title)
        om.plot_recovery_param_grid(
            eval_dir, true_theta, post_samps, cfg["theta_labels"], title
        )
        om.plot_sbc_ranks(eval_dir, true_theta, post_samps, cfg["theta_labels"], title)
        om.plot_sbc_ecdf(eval_dir, true_theta, post_samps, cfg["theta_labels"], title)

    print("\nEvaluation complete.", flush=True)
