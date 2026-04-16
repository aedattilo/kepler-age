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
import pickle
import datetime
from typing import Any, Dict

import numpy as np
import pandas as pd
import keras
import matplotlib.pyplot as plt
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
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

if "KERAS_BACKEND" not in os.environ:
    os.environ["KERAS_BACKEND"] = "tensorflow"

import bayesflow as bf  # noqa: E402

from summary_network import (  # noqa: E402, F401 — registers classes for keras serialization
    SummaryEncoderDense,
    SummaryEncoderGap,
)
from exoplanet_simulator import ExoplanetSimulator as ExoSim  # noqa: E402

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


def bhattacharyya_overlap(theta):
    """Bhattacharyya coefficient between SE and SN log-Gaussian radius distributions.
    Requires theta = [mu_se, mu_sn, sigma_se, sigma_sn]. Returns value in [0, 1]."""
    mu_se, mu_sn, sigma_se, sigma_sn = theta
    mu1 = np.log10(mu_se)
    mu2 = np.log10(mu_sn)
    s1 = np.sqrt(np.log1p((sigma_se / mu_se) ** 2)) / np.log(10)
    s2 = np.sqrt(np.log1p((sigma_sn / mu_sn) ** 2)) / np.log(10)
    return np.sqrt(2 * s1 * s2 / (s1**2 + s2**2)) * np.exp(
        -0.25 * (mu1 - mu2) ** 2 / (s1**2 + s2**2)
    )


def run_diagnostics(sim, true_theta, context_all, cfg, run_dir, n_diag=5):
    """Re-simulate n_diag thetas from recovery, print SE/SN counts, save radius histogram."""
    rp_bin_edges = cfg["rp_bin_edges"]
    indices = np.linspace(0, len(true_theta) - 1, n_diag, dtype=int)

    has_diag = hasattr(sim, "last_diag")
    fixed_sigma_se = sim._fixed.get("sigma_se")
    fixed_sigma_sn = sim._fixed.get("sigma_sn")
    has_bc = len(true_theta[0]) == 4 or (
        fixed_sigma_se is not None and fixed_sigma_sn is not None
    )

    if has_diag:
        width = 80 if has_bc else 68
        print(f"\n{'─'*width}", flush=True)
        print(f"{'Diagnostics: SE/SN planet counts':^{width}}", flush=True)
        print(f"{'─'*width}", flush=True)
        header = (
            f"  {'theta':30s}  {'n_true_SE':>9}  {'n_true_SN':>9}"
            f"  {'n_obs_SE':>8}  {'n_obs_SN':>8}"
        )
        if has_bc:
            header += f"  {'BC':>6}"
        print(header, flush=True)
        print("  " + "─" * (width - 2), flush=True)

    hists = []
    theta_labels = []

    for idx in indices:
        theta = true_theta[idx]
        planet_hist, _, _, _ = sim(theta, context_all.flatten())
        hists.append(planet_hist)
        label = "[" + ", ".join(f"{v:.2f}" for v in theta) + "]"
        theta_labels.append(label)

        if has_diag:
            d = sim.last_diag
            n_true_sn = d["n_true"] - d["n_true_se"]
            n_obs_sn = d["n_obs"] - d["n_obs_se"]
            row = (
                f"  {label:30s}  {d['n_true_se']:9d}  {n_true_sn:9d}"
                f"  {d['n_obs_se']:8d}  {n_obs_sn:8d}"
            )
            if has_bc:
                if len(theta) == 4:
                    theta_bc = theta
                else:
                    # Reconstruct mu_se/mu_sn in _PARAM_NAMES order,
                    # consuming theta only for non-fixed params
                    it = iter(theta)
                    p = {
                        k: (sim._fixed[k] if sim._fixed[k] is not None else next(it))
                        for k in ["w0", "mu_se", "mu_sn"]
                    }
                    theta_bc = np.array(
                        [p["mu_se"], p["mu_sn"], fixed_sigma_se, fixed_sigma_sn]
                    )
                row += f"  {bhattacharyya_overlap(theta_bc):6.3f}"
            print(row, flush=True)

    if has_diag:
        print("  " + "─" * (width - 2), flush=True)

    # Radius histogram figure
    fig, ax = plt.subplots(figsize=(7, 4))
    for hist, label in zip(hists, theta_labels):
        ax.stairs(hist, rp_bin_edges, label=label, lw=4, alpha=0.3)
    ax.set_xscale("log")
    ax.set_xlabel("Planet radius (R$_\\oplus$)")
    ax.set_ylabel("Observed planet count")
    ax.set_title(
        f"Observed radius distributions — {cfg.get('model_name', '')}  occ_rate={sim.occ_rate:.3f}"
    )
    ax.legend(fontsize=7, title="theta")
    fig.tight_layout()
    fig_path = os.path.join(run_dir, "diag_radius_hist.png")
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"Saved {fig_path}", flush=True)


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
            "rp_bin_edges": np.array([1.0, 1.8, 4.0]),
            "prior_lower": np.array([0.05]),
            "prior_upper": np.array([0.95]),
            "cf_depth": 4,
            "output_dim": 8,
            "n_train": n_train,
            "summary_cls": "gap",
            "fixed_params": {
                "sigma_max": 0.10,
                "fixed_mu_se": 1.3,
                "fixed_mu_sn": 2.4,
                "fixed_sigma_se": 0.25,
                "fixed_sigma_sn": 0.50,
            },
        },
        "sandbox": {
            "rp_bin_edges": np.geomspace(1.0, 4.0, 16),
            "prior_lower": np.array([0.8, 1.8]),
            "prior_upper": np.array([1.8, 3.5]),
            "cf_depth": 4,
            "output_dim": 16,
            "n_train": n_train,
            "summary_cls": "dense",
            "fixed_params": {
                "sigma_max": 0.10,
                "fixed_w0": 0.5,
                "fixed_sigma_se": 0.25,
                "fixed_sigma_sn": 0.50,
            },
        },
        "main": {
            "rp_bin_edges": np.geomspace(1.0, 4.0, 16),
            "prior_lower": np.array([0.8, 1.8, 0.05, 0.05]),
            "prior_upper": np.array([1.8, 3.5, 0.75, 0.75]),
            "cf_depth": 16,
            "output_dim": 32,
            "n_train": n_train,
            "summary_cls": "dense",
            "fixed_params": {
                "fixed_w0": 0.5,
            },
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

            sim = ExoSim(
                n_stars_total,
                probtot_FGK,
                c_radii,
                c_pers,
                cfg["rp_bin_edges"],
                fixed_occ_rate=occ_rate,
                **cfg["fixed_params"],
            )

            # Load or generate training/validation data
            # Data is per (model, occ_rate): each model has different priors
            # and fixed params, so datasets cannot be shared across models.
            data_stem = os.path.join(sweep_dir, f"data_{model_name}_{occ_rate:.3f}")
            train_pkl = data_stem + "_train.pkl"
            val_pkl = data_stem + "_val.pkl"

            n_unique = cfg["n_train"] // 2
            n_val_unique = max(2048, n_unique // 8)

            if os.path.exists(train_pkl) and os.path.exists(val_pkl):
                print(f"Loading training data from {train_pkl}...", flush=True)
                with open(train_pkl, "rb") as f:
                    training_data = pickle.load(f)
                print(f"Loading validation data from {val_pkl}...", flush=True)
                with open(val_pkl, "rb") as f:
                    val_data = pickle.load(f)
            else:
                print(
                    f"Generating training data ({n_unique}×2={cfg['n_train']})...",
                    flush=True,
                )
                training_data = generate_data(
                    sim, cfg["prior_lower"], cfg["prior_upper"], n_unique, context_all
                )
                with open(train_pkl, "wb") as f:  # type: ignore[assignment]
                    pickle.dump(training_data, f)
                print(f"Saved {train_pkl}", flush=True)

                print(f"Generating validation data ({n_val_unique})...", flush=True)
                val_data = generate_data(
                    sim,
                    cfg["prior_lower"],
                    cfg["prior_upper"],
                    n_val_unique,
                    context_all,
                    n_repeats=1,
                )
                with open(val_pkl, "wb") as f:  # type: ignore[assignment]
                    pickle.dump(val_data, f)
                print(f"Saved {val_pkl}", flush=True)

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
            history = workflow.fit_offline(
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

            # Save loss curve
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(history.history["loss"], label="train")
            if "val_loss" in history.history:
                val_epochs = range(1, len(history.history["val_loss"]) * 2, 2)
                ax.plot(val_epochs, history.history["val_loss"], label="val")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss")
            ax.set_title(f"{model_name}  occ_rate={occ_rate:.3f}")
            ax.legend()
            fig.tight_layout()
            fig.savefig(os.path.join(run_dir, "loss.png"), dpi=150)
            plt.close(fig)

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

            cfg["model_name"] = model_name
            run_diagnostics(sim, true_theta, context_all, cfg, run_dir)

    print("\nSweep complete.", flush=True)
