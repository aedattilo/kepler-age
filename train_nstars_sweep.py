"""
Sweep over n_stars at fixed occ_rate to determine the minimum planet count
required for reliable inference at each model complexity level.

Five model variants (2param–6param) are trained at each n_stars value.
Each run uses a lightweight training budget (n_train, epochs) suited for
screening rather than final production inference.

The sweep axis is n_stars (not occ_rate): by fixing occ_rate and varying
the stellar sample size, we directly probe how recovery quality degrades
as the number of detected planets shrinks.

Usage
-----
    python train_nstars_sweep.py <stellar_fname> <comp_fname> <sweep_dir>
        [--occ_rate 1.8]
        [--n_stars 500 1000 2000 5000 10000 20000 50000 90000]
        [--models 2param 3param 4param 5param 6param]
        [--n_train 32768] [--epochs 150]
        [--n_test 100] [--n_post 500]

Output layout
-------------
    <sweep_dir>/
        2param_00500/config.json, model.keras, recovery_data.npz, loss.png, ...
        2param_01000/...
        ...
        6param_90000/...

recovery_data.npz keys
----------------------
    true_theta   (n_test, n_params)
    post_samples (n_test, n_post, n_params)
    n_planets    (n_test,)
    n_stars_val  scalar  — the fixed n_stars used for this run
    occ_rate     scalar

Running in parallel
-------------------
Pass --models 2param to one terminal, --models 3param to another, etc.
Each model runs independently; skip-logic (recovery_data.npz already
present) allows safe resume.
"""

import argparse
import copy
import datetime
import json
import os
from typing import Any, Dict

import numpy as np
import keras
import matplotlib.pyplot as plt

# Thread / backend config (must come before keras/tensorflow imports)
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

import bayesflow as bf  # noqa: E402

from summary_network import (  # noqa: E402, F401
    SummaryEncoderDense,
    SummaryEncoderGap,
)
from exoplanet_simulator import ExoplanetSimulator  # noqa: E402
from model_configs import MODELS, MODEL_ORDER  # noqa: E402
import occ_model as om  # noqa: E402  — reuse training infrastructure

# ---------------------------------------------------------------------------
# Build BayesFlow workflow
# ---------------------------------------------------------------------------


def build_workflow(
    cfg: Dict[str, Any],
    sim: ExoplanetSimulator,
    run_dir: str,
    n_stars_total: int,
    n_stars_val: int,
    c_radii: np.ndarray,
    comp_shape: tuple,
) -> bf.BasicWorkflow:
    """Construct adapter + summary net + inference net + BasicWorkflow."""
    prior_fn = om.make_prior_fn(cfg["prior_lower"], cfg["prior_upper"])
    # For the sweep each run fixes n_stars_min = n_stars_max = n_stars_val
    meta_fn = om.make_meta_fn(n_stars_total, n_stars_val, n_stars_val)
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

    planet_shape = len(cfg["rp_bin_edges"]) - 1
    summary_kwargs = dict(
        planet_rad_bins=cfg["rp_bin_edges"],
        comp_rad_bins=c_radii,
        planet_shape=planet_shape,
        comp_shape=comp_shape,
        output_dim=cfg["output_dim"],
    )
    if cfg["summary_cls"] == "gap":
        summary_net = SummaryEncoderGap(**summary_kwargs)
    else:
        summary_net = SummaryEncoderDense(**summary_kwargs)

    inference_net = bf.networks.CouplingFlow(depth=cfg["cf_depth"], transform="affine")

    os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)

    workflow = bf.BasicWorkflow(
        simulator=simulator,
        adapter=adapter,
        inference_network=inference_net,
        summary_network=summary_net,
        standardize="inference_variables",
        checkpoint_filepath=os.path.join(run_dir, "checkpoints", "model.keras"),
    )
    return workflow


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sweep n_stars at fixed occ_rate.")
    parser.add_argument("stellar_fname", help="Stellar catalog CSV")
    parser.add_argument("comp_fname", help="Completeness FITS file")
    parser.add_argument("sweep_dir", help="Output directory for sweep results")
    parser.add_argument(
        "--occ_rate",
        type=float,
        default=1.8,
        help="Fixed intrinsic occurrence rate (default: 1.8)",
    )
    parser.add_argument(
        "--n_stars",
        type=int,
        nargs="+",
        default=[500, 1000, 2000, 5000, 10000, 20000, 50000, 90000],
        help="List of n_stars values to sweep",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=MODEL_ORDER,
        choices=MODEL_ORDER,
        help="Model variants to train",
    )
    parser.add_argument(
        "--train_fraction",
        type=float,
        default=0.50,
        help=(
            "Fraction of each model's production n_train to use per sweep run. "
            "Ensures more complex models still receive proportionally more training "
            "data, so poor recovery reflects data limits rather than undertraining. "
            "Default 0.25 gives: 2param→4k, 3param→32k, 4param→32k, "
            "5param→65k, 6param→65k. Must be in (0, 1]."
        ),
    )
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument(
        "--n_test", type=int, default=100, help="Recovery test simulations per run"
    )
    parser.add_argument(
        "--n_post", type=int, default=500, help="Posterior samples per recovery test"
    )
    parser.add_argument(
        "--data_dir",
        default=None,
        help=(
            "Directory of pre-generated NPZ files from simulate_training.jl. "
            "Expected naming: {model}_{n_stars:05d}_train.npz / _val.npz. "
            "Falls back to Python simulation if a file is missing."
        ),
    )
    args = parser.parse_args()

    print(f"sweep_dir:       {args.sweep_dir}")
    print(f"occ_rate:        {args.occ_rate}")
    print(f"n_stars:         {args.n_stars}")
    print(f"models:          {args.models}")
    print(f"train_fraction:  {args.train_fraction}")
    print(f"epochs:          {args.epochs}", flush=True)

    # Load catalog and completeness
    n_stars_total = om.load_stars(args.stellar_fname)
    completeness, c_pers, c_radii = om.load_completeness(args.comp_fname)
    comp_shape = (len(c_pers), len(c_radii))
    print(f"n_stars_total: {n_stars_total}", flush=True)

    os.makedirs(args.sweep_dir, exist_ok=True)

    for model_name in args.models:
        base_cfg = copy.deepcopy(MODELS[model_name])

        for n_stars_val in args.n_stars:
            if n_stars_val > n_stars_total:
                print(
                    f"[SKIP] {model_name} n_stars={n_stars_val} "
                    f"> n_stars_total={n_stars_total}"
                )
                continue

            run_dir = os.path.join(args.sweep_dir, f"{model_name}_{n_stars_val:05d}")
            npz_path = os.path.join(run_dir, "recovery_data.npz")

            if os.path.exists(npz_path):
                print(f"[SKIP] {model_name} n_stars={n_stars_val} — already done")
                continue

            print(f"\n{'='*60}")
            print(
                f"MODEL={model_name}  n_stars={n_stars_val}  occ_rate={args.occ_rate}"
            )
            print(f"run_dir: {run_dir}")
            print(f"{'='*60}", flush=True)

            os.makedirs(run_dir, exist_ok=True)

            # Build simulator with fixed occ_rate
            sim = ExoplanetSimulator(
                n_stars_total,
                completeness,
                c_radii,
                c_pers,
                base_cfg["rp_bin_edges"],
                fixed_occ_rate=args.occ_rate,
                **{
                    k: v
                    for k, v in base_cfg["fixed_params"].items()
                    if k != "fixed_occ_rate"
                },  # occ_rate fixed separately
            )

            # Save config.json (compatible with sbc.py / infer.py)
            config_to_save = {
                "model_name": model_name,
                "rp_bin_edges": base_cfg["rp_bin_edges"].tolist(),
                "fixed_params": {
                    k: v
                    for k, v in base_cfg["fixed_params"].items()
                    if k != "fixed_occ_rate"
                },
                "theta_labels": base_cfg["theta_labels"],
                "prior_lower": base_cfg["prior_lower"].tolist(),
                "prior_upper": base_cfg["prior_upper"].tolist(),
                "cf_depth": base_cfg["cf_depth"],
                "output_dim": base_cfg["output_dim"],
                "summary_cls": base_cfg["summary_cls"],
                "sweep_occ_rate": args.occ_rate,
                "sweep_n_stars": n_stars_val,
            }
            with open(os.path.join(run_dir, "config.json"), "w") as _f:
                json.dump(config_to_save, _f, indent=2)

            # Training budget: fraction of production n_train, rounded down to
            # the nearest power of 2 so Sobol sampling works correctly.
            prod_n_train = base_cfg["n_train"]
            sweep_n_train = max(
                1024,
                2 ** int(np.log2(prod_n_train * args.train_fraction)),
            )
            n_reps = base_cfg["n_repeats"]
            n_unique = sweep_n_train // n_reps
            n_val_unique = max(1024, n_unique // 8)

            # Check for pre-generated NPZ files (from Julia)
            train_npz = (
                os.path.join(args.data_dir, f"{model_name}_{n_stars_val:05d}_train.npz")
                if args.data_dir
                else None
            )
            val_npz = (
                os.path.join(args.data_dir, f"{model_name}_{n_stars_val:05d}_val.npz")
                if args.data_dir
                else None
            )

            if train_npz and os.path.exists(train_npz):
                print(f"Loading training data from {train_npz}...", flush=True)
                training_data = om.load_sim_npz(train_npz)
            else:
                print(
                    f"Generating training data "
                    f"({n_unique}×{n_reps}={sweep_n_train}, "
                    f"{args.train_fraction:.0%} of prod {prod_n_train})...",
                    flush=True,
                )
                training_data = om.simulate_sobol(
                    base_cfg["prior_lower"],
                    base_cfg["prior_upper"],
                    sim,
                    n_stars_val,
                    n_stars_val,
                    n_samples=n_unique,
                    n_repeats=n_reps,
                    n_cpus=num_cpus,
                )

            if val_npz and os.path.exists(val_npz):
                print(f"Loading validation data from {val_npz}...", flush=True)
                val_data = om.load_sim_npz(val_npz)
            else:
                print(f"Generating validation data ({n_val_unique})...", flush=True)
                val_data = om.simulate_sobol(
                    base_cfg["prior_lower"],
                    base_cfg["prior_upper"],
                    sim,
                    n_stars_val,
                    n_stars_val,
                    n_samples=n_val_unique,
                    n_repeats=1,
                    n_cpus=num_cpus,
                )

            # Build workflow
            workflow = build_workflow(
                base_cfg, sim, run_dir, n_stars_total, n_stars_val, c_radii, comp_shape
            )

            # Train
            log_dir = os.path.join(
                run_dir, "tb", datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            )
            callbacks = [
                keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=0),
                keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=30,
                    min_delta=0.0001,
                    restore_best_weights=True,
                ),
            ]

            print("Training...", flush=True)
            history = workflow.fit_offline(
                data=training_data,
                epochs=args.epochs,
                batch_size=1024,
                shuffle=True,
                validation_data=val_data,
                validation_steps=50,
                validation_freq=2,
                callbacks=callbacks,
                verbose=2,
            )

            # Loss curve
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(history.history["loss"], label="train")
            if "val_loss" in history.history:
                val_epochs = range(1, len(history.history["val_loss"]) * 2, 2)
                ax.plot(val_epochs, history.history["val_loss"], label="val")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss")
            ax.set_title(
                f"{model_name}  n_stars={n_stars_val}  occ_rate={args.occ_rate}"
            )
            ax.legend()
            fig.tight_layout()
            fig.savefig(os.path.join(run_dir, "loss.png"), dpi=150)
            plt.close(fig)

            workflow.approximator.save(os.path.join(run_dir, "model.keras"))
            print("Model saved.", flush=True)

            # Recovery — meta_fn fixed at n_stars_val
            meta_fn_fixed = om.make_meta_fn(n_stars_total, n_stars_val, n_stars_val)

            print("Running recovery...", flush=True)
            true_theta, post_samps, n_planets_arr, n_stars_arr = om.run_recovery(
                workflow,
                sim,
                base_cfg["prior_lower"],
                base_cfg["prior_upper"],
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
                occ_rate=np.array(args.occ_rate),
            )
            print(f"Saved {npz_path}", flush=True)

            # Recovery + SBC plots (reuse occ_model helpers)
            title = (
                f"{model_name}  n_stars={n_stars_val}  occ_rate={args.occ_rate}  "
                f"n_planets=[{int(n_planets_arr.min())},{int(n_planets_arr.max())}]  "
                f"median={int(np.median(n_planets_arr))}"
            )
            om.plot_recovery(
                run_dir, true_theta, post_samps, base_cfg["theta_labels"], title
            )
            om.plot_sbc_ranks(
                run_dir, true_theta, post_samps, base_cfg["theta_labels"], title
            )
            om.plot_sbc_ecdf(
                run_dir, true_theta, post_samps, base_cfg["theta_labels"], title
            )

    print("\nSweep complete.", flush=True)
