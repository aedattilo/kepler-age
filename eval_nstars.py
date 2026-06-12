"""
Evaluate a trained model's posterior recovery at each fixed n_stars value.

Loads a trained model from <model_dir>, then runs simulated recovery tests
at each n_stars value to measure how inference quality degrades as the
stellar sample shrinks.  Results can be visualized with plot_nstars_sweep.py.

Usage
-----
    python eval_nstars.py <stellar_fname> <comp_fname> <model_dir> <out_dir>
        [--n_stars 500 1000 2000 5000 10000 20000 50000 90000]
        [--n_test 100] [--n_post 500]

Output
------
    <out_dir>/
        <model>_00500/recovery_data.npz, recovery.png, sbc_ecdf.png, config.json
        <model>_01000/...
        ...
"""

import argparse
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

import tensorflow as tf  # noqa: E402
import bayesflow as bf  # noqa: E402

from summary_network import SummaryEncoderDense, SummaryEncoderGap  # noqa: E402
from exoplanet_simulator import ExoplanetSimulator  # noqa: E402
import occ_model as om  # noqa: E402


def load_trained_model(
    model_dir: str,
    completeness: np.ndarray,
    c_radii: np.ndarray,
    c_pers: np.ndarray,
    n_stars_total: int,
):
    """Load a trained model from model_dir/config.json + model.keras.

    Returns (workflow, sim, cfg) where cfg is the parsed config dict.
    """
    config_path = os.path.join(model_dir, "config.json")
    model_path = os.path.join(model_dir, "model.keras")

    with open(config_path) as f:
        cfg = json.load(f)

    rp_bin_edges = np.array(cfg["rp_bin_edges"])
    prior_lower = np.array(cfg["prior_lower"])
    prior_upper = np.array(cfg["prior_upper"])
    n_stars_max = cfg.get("n_stars_max") or n_stars_total

    # Build simulator
    sim = ExoplanetSimulator(
        n_stars_total,
        completeness,
        c_radii,
        c_pers,
        rp_bin_edges,
        **{k: v for k, v in cfg["fixed_params"].items()},
    )

    # Build workflow
    prior_fn = om.make_prior_fn(prior_lower, prior_upper)
    meta_fn = om.make_meta_fn(n_stars_total, cfg.get("n_stars_min", 1000), n_stars_max)
    likelihood_fn = om.make_likelihood_fn(sim)
    simulator = bf.make_simulator([prior_fn, meta_fn, likelihood_fn])

    adapter = (
        bf.adapters.Adapter()
        .convert_dtype(from_dtype="float64", to_dtype="float32")
        .concatenate(
            ["x_planets", "x_comp", "x_comp_std", "n_stars", "n_planets"],
            into="summary_variables",
        )
        .rename("theta", "inference_variables")
    )

    comp_shape = (len(c_pers), len(c_radii))
    planet_shape = len(rp_bin_edges) - 1
    summary_kwargs = dict(
        planet_rad_bins=rp_bin_edges,
        comp_rad_bins=c_radii,
        planet_shape=planet_shape,
        comp_shape=comp_shape,
        output_dim=cfg["output_dim"],
    )
    if cfg.get("summary_cls", "dense") == "gap":
        summary_net = SummaryEncoderGap(**summary_kwargs)
    else:
        summary_net = SummaryEncoderDense(**summary_kwargs)

    inference_net = bf.networks.CouplingFlow(depth=cfg["cf_depth"], transform="affine")

    workflow = bf.BasicWorkflow(
        simulator=simulator,
        adapter=adapter,
        inference_network=inference_net,
        summary_network=summary_net,
        standardize="inference_variables",
    )

    # Build Keras layers with a dummy forward pass, then load weights
    n_params = len(prior_lower)
    avg_c = completeness.mean(axis=0)
    std_c = completeness.std(axis=0)
    _dummy = {
        "theta": np.zeros((1, n_params), dtype=np.float64),
        "context": np.packbits(np.zeros(n_stars_total, dtype=bool))[np.newaxis],
        "x_planets": np.zeros((1, planet_shape), dtype=np.float64),
        "x_comp": avg_c.flatten()[np.newaxis].astype(np.float64),
        "x_comp_std": std_c.flatten()[np.newaxis].astype(np.float64),
        "n_stars": np.array([[1.0]]),
        "n_planets": np.array([[0.0]]),
    }
    adapted = workflow.approximator.adapter(_dummy, strict=True)
    workflow.approximator.build(
        {k: tf.TensorShape(v.shape) for k, v in adapted.items()}
    )
    workflow.approximator.load_weights(model_path)

    return workflow, sim, cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate trained model recovery at each fixed n_stars."
    )
    parser.add_argument("stellar_fname", help="Stellar catalog CSV")
    parser.add_argument("comp_fname", help="Completeness FITS file")
    parser.add_argument("model_dir", help="Directory with model.keras + config.json")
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
    args = parser.parse_args()

    print(f"model_dir: {args.model_dir}")
    print(f"out_dir:   {args.out_dir}")
    print(f"n_stars:   {args.n_stars}", flush=True)

    # Load catalog and completeness
    n_stars_total = om.load_stars(args.stellar_fname)
    completeness, c_pers, c_radii = om.load_completeness(args.comp_fname)
    print(f"n_stars_total: {n_stars_total}", flush=True)

    # Load trained model
    workflow, sim, cfg = load_trained_model(
        args.model_dir, completeness, c_radii, c_pers, n_stars_total
    )
    model_name = cfg["model_name"]
    prior_lower = np.array(cfg["prior_lower"])
    prior_upper = np.array(cfg["prior_upper"])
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
            "prior_lower": cfg["prior_lower"],
            "prior_upper": cfg["prior_upper"],
            "sweep_n_stars": n_stars_val,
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

        # Recovery + SBC plots
        title = (
            f"{model_name}  n_stars={n_stars_val}  "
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
