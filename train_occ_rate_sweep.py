"""
Train all three model variants (gap, sandbox, main) at multiple occ_rate values.
For each combination, saves model.keras and recovery_data.npz to a subdirectory.

No training .pkl files are written — data is generated on the fly from a smaller
training set to keep total disk use manageable.  Stars are held fixed at
n_stars_total for the sweep so that n_planets varies only with occ_rate.

Usage:
    python train_occ_rate_sweep.py <stellar_fname> <comp_fname> <sweep_dir>
        [n_occ_rates=8] [n_train=65536] [epochs=300]
        [n_test=100] [n_posterior=500]

Output layout:
    <sweep_dir>/gap_<occ_rate>/model.keras
    <sweep_dir>/gap_<occ_rate>/recovery_data.npz
    <sweep_dir>/sandbox_<occ_rate>/model.keras
    ...

recovery_data.npz keys:
    true_theta   (n_test, n_params)
    post_samples (n_test, n_posterior, n_params)
    n_planets    (n_test,)
    occ_rate     scalar
"""

import sys
import os
import datetime
from typing import Any, Dict

import numpy as np
import pandas as pd
import keras
from astropy.io import fits
from scipy.stats import qmc

# Respect SLURM allocation
num_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
# num_cpus = 10

# Force thread usage
os.environ["OMP_NUM_THREADS"] = str(num_cpus)
os.environ["MKL_NUM_THREADS"] = str(num_cpus)
os.environ["OPENBLAS_NUM_THREADS"] = str(num_cpus)
os.environ["VECLIB_MAXIMUM_THREADS"] = str(num_cpus)
os.environ["NUMEXPR_NUM_THREADS"] = str(num_cpus)

os.environ["TF_NUM_INTRAOP_THREADS"] = str(num_cpus)
os.environ["TF_NUM_INTEROP_THREADS"] = "1"

if "KERAS_BACKEND" not in os.environ:
    os.environ["KERAS_BACKEND"] = "tensorflow"

import bayesflow as bf  # noqa: E402

from summary_network import (  # noqa: F401 — registers classes for keras serialization
    SummaryEncoderDense,
    SummaryEncoderGap,
)
from exoplanet_simulator import ExoplanetSimulator as ExoSimMain  # noqa: E402
from exoplanet_simulator_gap import ExoplanetSimulator as ExoSimGap  # noqa: E402
from exoplanet_simulator_sandbox import (
    ExoplanetSimulator as ExoSimSandbox,
)  # noqa: E402

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def generate_data(sim, prior_lower, prior_upper, n_unique, context_all, n_repeats=2):
    """Sobol-sampled training/validation data without saving to disk."""
    sampler = qmc.Sobol(d=len(prior_lower), scramble=True)
    thetas = qmc.scale(sampler.random(n_unique), prior_lower, prior_upper)
    if n_repeats > 1:
        thetas = np.repeat(thetas, n_repeats, axis=0)

    rows = []
    n_total = len(thetas)
    for i, theta in enumerate(thetas):
        if i % 5000 == 0:
            print(f"    simulating {i}/{n_total}...", flush=True)
        planet_hist, avg_comp, std_comp, n_stars = sim(theta, context_all.flatten())
        rows.append(
            {
                "theta": theta,
                "context": context_all,
                "x_planets": planet_hist.flatten().astype(np.float64),
                "x_comp": avg_comp.flatten().astype(np.float64),
                "x_comp_std": std_comp.flatten().astype(np.float64),
                "n_stars": float(n_stars),
                "n_planets": float(planet_hist.sum()),
            }
        )

    return {
        "theta": np.stack([r["theta"] for r in rows]).astype(np.float64),
        "context": np.stack([r["context"] for r in rows]),
        "x_planets": np.stack([r["x_planets"] for r in rows]),
        "x_comp": np.stack([r["x_comp"] for r in rows]),
        "x_comp_std": np.stack([r["x_comp_std"] for r in rows]),
        "n_stars": np.array([r["n_stars"] for r in rows]).reshape(-1, 1),
        "n_planets": np.array([r["n_planets"] for r in rows]).reshape(-1, 1),
    }


def build_summary_net(cfg, c_radii, comp_shape):
    rp_bin_edges = cfg["rp_bin_edges"]
    planet_shape = len(rp_bin_edges) - 1
    kwargs = dict(
        planet_rad_bins=rp_bin_edges,
        comp_rad_bins=c_radii,
        planet_shape=planet_shape,
        comp_shape=comp_shape,
        output_dim=cfg["output_dim"],
    )
    if cfg["summary_cls"] == "gap":
        return SummaryEncoderGap(**kwargs)
    return SummaryEncoderDense(**kwargs)


def build_workflow(cfg, sim, run_dir, context_all, c_radii, comp_shape):
    prior_lower = cfg["prior_lower"]
    prior_upper = cfg["prior_upper"]

    def prior_fn():
        return dict(theta=np.random.uniform(prior_lower, prior_upper))

    def meta_fn():
        return dict(context=context_all)

    def likelihood_fn(theta, context):
        if not hasattr(theta, "shape"):
            theta = np.array(theta)
        planet_hist, avg_comp, std_comp, n_stars = sim(theta, context.flatten())
        return dict(
            x_planets=planet_hist.flatten(),
            x_comp=avg_comp.flatten(),
            x_comp_std=std_comp.flatten(),
            n_stars=n_stars,
            n_planets=int(planet_hist.sum()),
        )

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

    summary_net = build_summary_net(cfg, c_radii, comp_shape)
    inference_net = bf.networks.CouplingFlow(depth=cfg["cf_depth"], transform="affine")

    os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "tb"), exist_ok=True)

    workflow = bf.BasicWorkflow(
        simulator=simulator,
        adapter=adapter,
        inference_network=inference_net,
        summary_network=summary_net,
        standardize="inference_variables",
        checkpoint_filepath=os.path.join(run_dir, "checkpoints", "model.keras"),
    )
    return workflow, simulator


def run_recovery(workflow, sim, cfg, n_test_sims, n_post, context_all):
    prior_lower = cfg["prior_lower"]
    prior_upper = cfg["prior_upper"]
    n_params = len(prior_lower)

    true_theta = np.empty((n_test_sims, n_params))
    post_samples = np.empty((n_test_sims, n_post, n_params))
    n_planets_arr = np.empty(n_test_sims)

    for i in range(n_test_sims):
        if i % 20 == 0:
            print(f"    recovery {i}/{n_test_sims}...", flush=True)

        theta = np.random.uniform(prior_lower, prior_upper)
        planet_hist, avg_comp, std_comp, n_stars = sim(theta, context_all.flatten())

        single = {
            "theta": theta[np.newaxis].astype(np.float64),
            "context": context_all[np.newaxis],
            "x_planets": planet_hist.flatten()[np.newaxis].astype(np.float64),
            "x_comp": avg_comp.flatten()[np.newaxis].astype(np.float64),
            "x_comp_std": std_comp.flatten()[np.newaxis].astype(np.float64),
            "n_stars": np.array([[float(n_stars)]]),
            "n_planets": np.array([[float(planet_hist.sum())]]),
        }

        result = workflow.sample(conditions=single, num_samples=n_post)
        true_theta[i] = theta
        post_samples[i] = np.array(result["theta"]).reshape(n_post, n_params)
        n_planets_arr[i] = float(planet_hist.sum())

    return true_theta, post_samples, n_planets_arr


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # CLI args
    stellar_fname = sys.argv[1]
    comp_fname = sys.argv[2]
    sweep_dir = sys.argv[3]
    n_occ_rates = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    n_train = int(sys.argv[5]) if len(sys.argv) > 5 else 65536
    epochs = int(sys.argv[6]) if len(sys.argv) > 6 else 300
    n_test = int(sys.argv[7]) if len(sys.argv) > 7 else 100
    n_posterior = int(sys.argv[8]) if len(sys.argv) > 8 else 500

    print(f"sweep_dir:    {sweep_dir}")
    print(f"n_occ_rates:  {n_occ_rates}")
    print(f"n_train:      {n_train}")
    print(f"epochs:       {epochs}")
    print(f"n_test:       {n_test}")
    print(f"n_posterior:  {n_posterior}")

    # Load stellar catalog and completeness
    stars = pd.read_csv(stellar_fname, delimiter=",")
    n_stars_total = len(stars)
    print(f"n_stars_total: {n_stars_total}", flush=True)

    hdulist = fits.open(comp_fname)
    probtot_FGK = np.transpose(hdulist[0].data, axes=(0, 2, 1))
    prihdr = hdulist[0].header
    c_pers = np.geomspace(prihdr["MINPER"], prihdr["MAXPER"], prihdr["NPER"])
    c_radii = np.geomspace(prihdr["MINRP"], prihdr["MAXRP"], prihdr["NRP"])
    comp_shape = (len(c_pers), len(c_radii))

    # Fixed context: use all stars (removes n_stars variability from the sweep)
    context_all = np.packbits(np.ones(n_stars_total, dtype=bool))

    MODELS: Dict[str, Dict[str, Any]] = {
        "gap": {
            "sim_cls": ExoSimGap,
            "rp_bin_edges": np.array([1.0, 1.8, 4.0]),
            "prior_lower": np.array([0.05]),
            "prior_upper": np.array([0.95]),
            "cf_depth": 4,
            "output_dim": 8,
            "n_train": n_train,
            "summary_cls": "gap",
        },
        "sandbox": {
            "sim_cls": ExoSimSandbox,
            "rp_bin_edges": np.geomspace(1.0, 4.0, 16),
            "prior_lower": np.array([0.8, 1.8]),
            "prior_upper": np.array([1.8, 3.5]),
            "cf_depth": 4,
            "output_dim": 16,
            "n_train": n_train,
            "summary_cls": "dense",
        },
        "main": {
            "sim_cls": ExoSimMain,
            "rp_bin_edges": np.geomspace(1.0, 4.0, 16),
            "prior_lower": np.array([0.8, 1.8, 0.1, 0.1]),
            "prior_upper": np.array([1.8, 3.5, 1.8, 1.8]),
            "cf_depth": 16,
            "output_dim": 32,
            "n_train": n_train,
            "summary_cls": "dense",
        },
    }

    # Main sweep
    occ_rates = np.geomspace(0.25, 20.0, n_occ_rates)
    print(f"\nocc_rates: {occ_rates}", flush=True)

    os.makedirs(sweep_dir, exist_ok=True)

    for occ_rate in occ_rates:
        for model_name, cfg in MODELS.items():
            run_dir = os.path.join(sweep_dir, f"{model_name}_{occ_rate:.3f}")
            npz_path = os.path.join(run_dir, "recovery_data.npz")

            if os.path.exists(npz_path):
                print(f"\n[SKIP] {model_name} occ_rate={occ_rate:.3f} — already done")
                continue

            print(f"\n{'='*60}")
            print(f"MODEL={model_name}  occ_rate={occ_rate:.3f}")
            print(f"run_dir: {run_dir}")
            print(f"{'='*60}", flush=True)

            os.makedirs(run_dir, exist_ok=True)

            sim = cfg["sim_cls"](
                n_stars_total,
                probtot_FGK,
                c_radii,
                c_pers,
                cfg["rp_bin_edges"],
                occ_rate=occ_rate,
            )

            # Generate training data (no pkl save)
            n_unique = cfg["n_train"] // 2
            n_val_unique = max(2048, n_unique // 8)
            print(
                f"Generating training data ({n_unique}×2={cfg['n_train']})...",
                flush=True,
            )
            training_data = generate_data(
                sim, cfg["prior_lower"], cfg["prior_upper"], n_unique, context_all
            )
            print(f"Generating validation data ({n_val_unique})...", flush=True)
            val_data = generate_data(
                sim,
                cfg["prior_lower"],
                cfg["prior_upper"],
                n_val_unique,
                context_all,
                n_repeats=1,
            )

            workflow, _ = build_workflow(
                cfg, sim, run_dir, context_all, c_radii, comp_shape
            )

            log_dir = os.path.join(
                run_dir, "tb", datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            )
            callbacks = [
                keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=0),
                keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=50, min_delta=0.0001
                ),
            ]

            print("Training...", flush=True)
            workflow.fit_offline(
                data=training_data,
                epochs=epochs,
                batch_size=1028,
                shuffle=True,
                validation_data=val_data,
                validation_steps=100,
                validation_freq=2,
                callbacks=callbacks,
                verbose=2,
            )

            workflow.approximator.save(os.path.join(run_dir, "model.keras"))
            print("Model saved.", flush=True)

            print("Running recovery...", flush=True)
            true_theta, post_samps, n_planets_arr = run_recovery(
                workflow, sim, cfg, n_test, n_posterior, context_all
            )

            np.savez(
                npz_path,
                true_theta=true_theta,
                post_samples=post_samps,
                n_planets=n_planets_arr,
                occ_rate=np.array(occ_rate),
            )
            print(f"Saved {npz_path}", flush=True)

    print("\nSweep complete.", flush=True)
