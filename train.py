"""
Train a BayesFlow NPE model for exoplanet occurrence rate inference.

Trains a single model variant from model_configs.py using either
pre-generated NPZ data or on-the-fly Python simulation.

Usage
-----
    python train.py <stellar_fname> <comp_fname> <model_name> <out_dir>
        [--data_dir DIR]         # NPZ files: {model}_train.npz / _val.npz
        [--train_fraction 1.0]   # fraction of model config's n_train
        [--epochs 500] [--batch_size 1024]

Output
------
    <out_dir>/
        model.keras    — trained weights
        config.json    — model metadata (for downstream scripts)
        loss.png       — training/validation loss curves
        checkpoints/   — Keras checkpoint files
        tb/            — TensorBoard logs
"""

import argparse
import datetime
import json
import os
from typing import Any, Dict

import numpy as np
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

import keras  # noqa: E402
import bayesflow as bf  # noqa: E402

from summary_network import SummaryEncoderDense, SummaryEncoderGap  # noqa: E402
from exoplanet_simulator import ExoplanetSimulator  # noqa: E402
from model_configs import MODELS  # noqa: E402
import occ_model as om  # noqa: E402


def build_workflow(
    cfg: Dict[str, Any],
    sim: ExoplanetSimulator,
    out_dir: str,
    n_stars_total: int,
    c_radii: np.ndarray,
    comp_shape: tuple,
) -> bf.BasicWorkflow:
    """Construct adapter + summary net + inference net + BasicWorkflow."""
    prior_fn = om.make_prior_fn(cfg["prior_lower"], cfg["prior_upper"])
    n_stars_max = cfg["n_stars_max"] or n_stars_total
    meta_fn = om.make_meta_fn(n_stars_total, cfg["n_stars_min"], n_stars_max)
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

    os.makedirs(os.path.join(out_dir, "checkpoints"), exist_ok=True)

    workflow = bf.BasicWorkflow(
        simulator=simulator,
        adapter=adapter,
        inference_network=inference_net,
        summary_network=summary_net,
        standardize="inference_variables",
        checkpoint_filepath=os.path.join(out_dir, "checkpoints", "model.keras"),
    )
    return workflow


def _load_data(data_dir, model_name, split):
    """Try to load pre-generated data from data_dir.

    Searches for (in order):
      {model}_{split}.h5, {model}_{split}.npz, {model}_{split}.pkl
    Returns None if data_dir is None or no file is found.
    """
    if data_dir is None:
        return None

    import pickle

    # HDF5: primary format for large files (no 4GB ZIP limit)
    h5_path = os.path.join(data_dir, f"{model_name}_{split}.h5")
    if os.path.exists(h5_path):
        import h5py

        print(f"Loading {split} data from {h5_path}...", flush=True)
        with h5py.File(h5_path, "r") as f:
            # Julia writes HDF5 in column-major order; transpose to get
            # (n_samples, n_features) as Python/numpy expects.
            return {
                "theta": f["theta"][:].T.astype(np.float64),
                "x_planets": f["x_planets"][:].T.astype(np.float64),
                "x_comp": f["x_comp"][:].T.astype(np.float64),
                "x_comp_std": f["x_comp_std"][:].T.astype(np.float64),
                "n_stars": f["n_stars"][:].T.astype(np.float64).reshape(-1, 1),
                "n_planets": f["n_planets"][:].T.astype(np.float64).reshape(-1, 1),
            }

    # NPZ: legacy Julia/Python format (limited to ~4GB)
    npz_path = os.path.join(data_dir, f"{model_name}_{split}.npz")
    if os.path.exists(npz_path):
        print(f"Loading {split} data from {npz_path}...", flush=True)
        return om.load_sim_npz(npz_path)

    # Pickle: legacy Python format
    long_split = {"train": "training", "val": "validation"}.get(split, split)
    for pattern in [
        f"{model_name}_{split}.pkl",
        f"{split}_{model_name}.pkl",
        f"{long_split}_{model_name}.pkl",
        f"{split}_main.pkl",
        f"{long_split}_main.pkl",
    ]:
        pkl_path = os.path.join(data_dir, pattern)
        if os.path.exists(pkl_path):
            print(f"Loading {split} data from {pkl_path}...", flush=True)
            with open(pkl_path, "rb") as f:
                d = pickle.load(f)
            d.pop("context", None)
            # Ensure consistent dtypes and shapes
            for key in ["theta", "x_planets", "x_comp", "x_comp_std"]:
                d[key] = d[key].astype(np.float64)
            d["n_stars"] = d["n_stars"].astype(np.float64).reshape(-1, 1)
            d["n_planets"] = d["n_planets"].astype(np.float64).reshape(-1, 1)
            return d

    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a BayesFlow NPE model.")
    parser.add_argument("stellar_fname", help="Stellar catalog CSV")
    parser.add_argument("comp_fname", help="Completeness FITS file")
    parser.add_argument("model_name", choices=list(MODELS.keys()), help="Model variant")
    parser.add_argument("out_dir", help="Output directory for trained model")
    parser.add_argument(
        "--data_dir",
        default=None,
        help="Directory of pre-generated NPZ files: {model}_train.npz / _val.npz",
    )
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=1024)
    args = parser.parse_args()

    cfg = MODELS[args.model_name]

    print(f"Model:           {args.model_name}")
    print(f"Output:          {args.out_dir}")
    print(f"Epochs:          {args.epochs}")
    print(f"Batch size:      {args.batch_size}", flush=True)

    # Load catalog and completeness
    n_stars_total = om.load_stars(args.stellar_fname)
    completeness, c_pers, c_radii = om.load_completeness(args.comp_fname)
    comp_shape = (len(c_pers), len(c_radii))
    print(f"n_stars_total:   {n_stars_total}", flush=True)

    if cfg["n_stars_max"] is None:
        cfg["n_stars_max"] = n_stars_total

    os.makedirs(args.out_dir, exist_ok=True)

    # Build simulator
    sim = ExoplanetSimulator(
        n_stars_total,
        completeness,
        c_radii,
        c_pers,
        cfg["rp_bin_edges"],
        **cfg["fixed_params"],
    )

    # Load training data
    training_data = _load_data(args.data_dir, args.model_name, "train")
    if training_data is None:
        raise FileNotFoundError(
            f"No training data for '{args.model_name}' in {args.data_dir!r}. "
            f"Run: julia --project=. -t auto simulate_training.jl "
            f"configs/{args.model_name}.json <output_dir>"
        )
    print(f"Training samples: {len(training_data['theta'])}", flush=True)

    val_data = _load_data(args.data_dir, args.model_name, "val")
    if val_data is None:
        raise FileNotFoundError(
            f"No validation data for '{args.model_name}' in {args.data_dir!r}. "
            f"Run: julia --project=. -t auto simulate_training.jl "
            f"configs/{args.model_name}.json <output_dir>"
        )
    print(f"Validation samples: {len(val_data['theta'])}", flush=True)

    # Save config.json (used by sbc.py, infer.py, eval_nstars.py, etc.)
    config_to_save = {
        "model_name": args.model_name,
        "rp_bin_edges": cfg["rp_bin_edges"].tolist(),
        "fixed_params": cfg["fixed_params"],
        "theta_labels": cfg["theta_labels"],
        "prior_lower": cfg["prior_lower"].tolist(),
        "prior_upper": cfg["prior_upper"].tolist(),
        "cf_depth": cfg["cf_depth"],
        "output_dim": cfg["output_dim"],
        "summary_cls": cfg["summary_cls"],
        "n_stars_min": cfg["n_stars_min"],
        "n_stars_max": cfg["n_stars_max"],
    }
    with open(os.path.join(args.out_dir, "config.json"), "w") as _f:
        json.dump(config_to_save, _f, indent=2)

    # Build workflow and train
    workflow = build_workflow(
        cfg, sim, args.out_dir, n_stars_total, c_radii, comp_shape
    )

    log_dir = os.path.join(
        args.out_dir, "tb", datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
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
        batch_size=args.batch_size,
        shuffle=True,
        validation_data=val_data,
        validation_steps=50,
        validation_freq=2,
        callbacks=callbacks,
        verbose=2,
    )

    # Save model
    model_path = os.path.join(args.out_dir, "model.keras")
    workflow.approximator.save(model_path)
    print(f"Model saved to {model_path}", flush=True)

    # Loss curve
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history.history["loss"], label="train")
    if "val_loss" in history.history:
        val_epochs = range(1, len(history.history["val_loss"]) * 2, 2)
        ax.plot(val_epochs, history.history["val_loss"], label="val")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(f"{args.model_name} — training")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "loss.png"), dpi=150)
    plt.close(fig)

    print("Done.", flush=True)
