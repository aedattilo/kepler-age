"""
Train a BayesFlow NPE model.

Defaults to KERAS_BACKEND=jax (XLA compilation, fast on CPU).
Override with KERAS_BACKEND=tensorflow for Intel GPU via oneAPI.

Usage
-----
    python train.py <stellar_fname> <comp_fname> <model_name> <out_dir>
        [--data_dir DIR]
        [--epochs 500] [--batch_size 1024] [--validation_freq 10]

Output
------
    <out_dir>/
        model.keras    — trained weights
        config.json    — model metadata + training set sizes
        history.pkl    — training/validation loss history
        loss.png       — training/validation loss curves
        checkpoints/   — Keras checkpoint files
"""

import argparse
import json
import os
import pickle
from typing import Any, Dict

import numpy as np
import matplotlib.pyplot as plt

# Thread / backend config (must come before keras imports)
num_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", 8))
os.environ["OMP_NUM_THREADS"] = str(num_cpus)
os.environ["MKL_NUM_THREADS"] = str(num_cpus)
os.environ["OPENBLAS_NUM_THREADS"] = str(num_cpus)
os.environ["VECLIB_MAXIMUM_THREADS"] = str(num_cpus)
os.environ["NUMEXPR_NUM_THREADS"] = str(num_cpus)
# XLA (JAX): enable Eigen multi-threading for CPU
os.environ["XLA_FLAGS"] = (
    os.environ.get("XLA_FLAGS", "") + " --xla_cpu_multi_thread_eigen=true"
)

if "KERAS_BACKEND" not in os.environ:
    os.environ["KERAS_BACKEND"] = "jax"

import keras  # noqa: E402
import bayesflow as bf  # noqa: E402

from sbiocc.summary_network import SummaryEncoderDense, SummaryEncoderGap  # noqa: E402
from sbiocc.exoplanet_simulator import ExoplanetSimulator  # noqa: E402
from sbiocc.model_configs import MODELS  # noqa: E402
from sbiocc import occ_model as om  # noqa: E402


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
    """Load pre-generated training data (.h5 → .npz → .pkl)."""
    if data_dir is None:
        return None

    h5_path = os.path.join(data_dir, f"{model_name}_{split}.h5")
    if os.path.exists(h5_path):
        import h5py

        print(f"Loading {split} data from {h5_path}...", flush=True)
        with h5py.File(h5_path, "r") as f:
            return {
                "theta": np.ascontiguousarray(f["theta"][:].T, dtype=np.float64),
                "x_planets": np.ascontiguousarray(
                    f["x_planets"][:].T, dtype=np.float64
                ),
                "x_comp": np.ascontiguousarray(f["x_comp"][:].T, dtype=np.float64),
                "x_comp_std": np.ascontiguousarray(
                    f["x_comp_std"][:].T, dtype=np.float64
                ),
                "n_stars": np.ascontiguousarray(
                    f["n_stars"][:].T, dtype=np.float64
                ).reshape(-1, 1),
                "n_planets": np.ascontiguousarray(
                    f["n_planets"][:].T, dtype=np.float64
                ).reshape(-1, 1),
            }

    npz_path = os.path.join(data_dir, f"{model_name}_{split}.npz")
    if os.path.exists(npz_path):
        print(f"Loading {split} data from {npz_path}...", flush=True)
        return om.load_sim_npz(npz_path)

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
            for key in ["theta", "x_planets", "x_comp", "x_comp_std"]:
                d[key] = d[key].astype(np.float64)
            d["n_stars"] = d["n_stars"].astype(np.float64).reshape(-1, 1)
            d["n_planets"] = d["n_planets"].astype(np.float64).reshape(-1, 1)
            return d

    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train a BayesFlow NPE model (JAX backend)."
    )
    parser.add_argument("stellar_fname", help="Stellar catalog CSV")
    parser.add_argument("comp_fname", help="Completeness FITS file")
    parser.add_argument("model_name", choices=list(MODELS.keys()), help="Model variant")
    parser.add_argument("out_dir", help="Output directory for trained model")
    parser.add_argument(
        "--data_dir", default=None, help="Directory of pre-generated data files"
    )
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--validation_freq", type=int, default=5)
    args = parser.parse_args()

    print(f"Backend:         {keras.backend.backend()}")
    print(f"Model:           {args.model_name}")
    print(f"Output:          {args.out_dir}")
    print(f"Epochs:          {args.epochs}")
    print(f"Batch size:      {args.batch_size}", flush=True)

    cfg = MODELS[args.model_name]

    n_stars_total = om.load_stars(args.stellar_fname)
    completeness, c_pers, c_radii = om.load_completeness(args.comp_fname)
    comp_shape = (len(c_pers), len(c_radii))
    print(f"n_stars_total:   {n_stars_total}", flush=True)

    if cfg["n_stars_max"] is None:
        cfg["n_stars_max"] = n_stars_total

    os.makedirs(args.out_dir, exist_ok=True)

    sim = ExoplanetSimulator(
        n_stars_total,
        completeness,
        c_radii,
        c_pers,
        cfg["rp_bin_edges"],
        **cfg["fixed_params"],
    )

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
        "n_train": len(training_data["theta"]),
        "n_val": len(val_data["theta"]),
        "batch_size": args.batch_size,
        "validation_freq": args.validation_freq,
    }
    with open(os.path.join(args.out_dir, "config.json"), "w") as _f:
        json.dump(config_to_save, _f, indent=2)

    workflow = build_workflow(
        cfg, sim, args.out_dir, n_stars_total, c_radii, comp_shape
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=30,
            min_delta=0.00001,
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
        # validation_steps=50,
        validation_freq=args.validation_freq,
        # callbacks=callbacks,
        verbose=2,
    )

    model_path = os.path.join(args.out_dir, "model.keras")
    workflow.approximator.save(model_path)
    print(f"Model saved to {model_path}", flush=True)

    # Save history for later plotting
    hist_path = os.path.join(args.out_dir, "history.pkl")
    hist_dict = dict(history.history)
    hist_dict["validation_freq"] = args.validation_freq
    with open(hist_path, "wb") as f:
        pickle.dump(hist_dict, f)
    print(f"History saved to {hist_path}", flush=True)

    fig, ax = plt.subplots(figsize=(7, 4))
    train_loss = history.history["loss"]
    ax.plot(range(1, len(train_loss) + 1), train_loss, label="train")
    if "val_loss" in history.history:
        val_loss = history.history["val_loss"]
        val_epochs = range(
            args.validation_freq,
            args.validation_freq * len(val_loss) + 1,
            args.validation_freq,
        )
        ax.plot(val_epochs, val_loss, label="val")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(f"{args.model_name} — training (JAX)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "loss.png"), dpi=150)
    plt.close(fig)

    print("Done.", flush=True)
