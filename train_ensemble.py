"""Train a deep ensemble of BayesFlow NPE models.

An ensemble is M independent copies of the same model, each trained from a
different random seed (different weight init + shuffle order; optionally a
bootstrap resample of the training set). At inference the per-member posteriors
are pooled (see ensemble.py), which widens the too-narrow single-network
posterior toward calibration and averages out per-member bias.

Each member is written as a standalone model directory (model.keras +
config.json), identical in layout to a train.py run, so it can be loaded by
eval_nstars.load_trained_model without special-casing.

Usage
-----
    python train_ensemble.py <stellar_fname> <comp_fname> <model_name> <out_dir>
        --data_dir DIR
        [--members 5] [--epochs 500] [--batch_size 1024]
        [--validation_freq 5] [--seed0 0] [--bootstrap]
        [--only IDX ...] [--overwrite] [--manifest_only]

Parallel training (cluster)
---------------------------
Members are independent, so train one per job with a SLURM array. Each task
trains a single member with --only $SLURM_ARRAY_TASK_ID; a dependent finalize
job writes the manifest with --manifest_only. See ensemble_array.slurm for a
ready-to-edit template.

    sbatch --array=0-4 ensemble_array.slurm      # 5 members in parallel
    # then, after the array completes:
    python train_ensemble.py ... --members 5 --manifest_only

--only trains just the listed member indices (default: all, sequential).
--overwrite retrains members that already have a model.keras (default: skip,
so re-submitting only fills gaps). --manifest_only just (re)writes
ensemble.json for an already-trained set and exits.

Output
------
    <out_dir>/
        ensemble.json          — manifest: model, member dirs, seeds
        member_00/ ... member_{M-1}/
            model.keras, config.json, history.pkl, loss.png, checkpoints/
"""

import argparse
import json
import os
import pickle

import numpy as np

# train.py sets KERAS_BACKEND=jax and thread env on import, then exposes the
# exact workflow builder + data loader we reuse here.
from train import build_workflow, _load_data  # noqa: E402
import keras  # noqa: E402
from model_configs import MODELS  # noqa: E402
from exoplanet_simulator import ExoplanetSimulator  # noqa: E402
import occ_model as om  # noqa: E402


def _member_config(cfg, args, n_train, n_val, seed, member):
    """Config dict saved per member (matches train.py, plus seed/member)."""
    return {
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
        "n_train": n_train,
        "n_val": n_val,
        "batch_size": args.batch_size,
        "validation_freq": args.validation_freq,
        "seed": seed,
        "member": member,
    }


def main():
    parser = argparse.ArgumentParser(description="Train a deep ensemble of NPE models.")
    parser.add_argument("stellar_fname")
    parser.add_argument("comp_fname")
    parser.add_argument("model_name", choices=list(MODELS.keys()))
    parser.add_argument("out_dir")
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--members", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--validation_freq", type=int, default=5)
    parser.add_argument("--seed0", type=int, default=0, help="Seed of member 0")
    parser.add_argument(
        "--bootstrap",
        action="store_true",
        help="Resample training rows with replacement per member (extra diversity).",
    )
    parser.add_argument(
        "--only",
        type=int,
        nargs="+",
        default=None,
        metavar="IDX",
        help="Train only these member indices (default: all). For SLURM arrays: "
        "--only $SLURM_ARRAY_TASK_ID.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Retrain members that already have a model.keras (default: skip).",
    )
    parser.add_argument(
        "--manifest_only",
        action="store_true",
        help="Just (re)write ensemble.json for an already-trained set and exit.",
    )
    args = parser.parse_args()

    seeds = [args.seed0 + m for m in range(args.members)]
    manifest = {
        "model_name": args.model_name,
        "n_members": args.members,
        "members": [f"member_{m:02d}" for m in range(args.members)],
        "seeds": seeds,
        "bootstrap": args.bootstrap,
    }

    def write_manifest():
        with open(os.path.join(args.out_dir, "ensemble.json"), "w") as fh:
            json.dump(manifest, fh, indent=2)

    # Finalize-only mode: no data/model loading needed, just the manifest.
    if args.manifest_only:
        os.makedirs(args.out_dir, exist_ok=True)
        write_manifest()
        print(f"Wrote manifest: {os.path.join(args.out_dir, 'ensemble.json')}")
        return

    cfg = MODELS[args.model_name]

    n_stars_total = om.load_stars(args.stellar_fname)
    completeness, c_pers, c_radii = om.load_completeness(args.comp_fname)
    comp_shape = (len(c_pers), len(c_radii))
    if cfg["n_stars_max"] is None:
        cfg["n_stars_max"] = n_stars_total

    sim = ExoplanetSimulator(
        n_stars_total,
        completeness,
        c_radii,
        c_pers,
        cfg["rp_bin_edges"],
        **cfg["fixed_params"],
    )

    # Load data once — identical across members.
    training_data = _load_data(args.data_dir, args.model_name, "train")
    val_data = _load_data(args.data_dir, args.model_name, "val")
    if training_data is None or val_data is None:
        raise FileNotFoundError(
            f"Missing train/val data for '{args.model_name}' in {args.data_dir!r}. "
            f"Run simulate_training.jl first (see train.py docstring)."
        )
    n_train = len(training_data["theta"])
    n_val = len(val_data["theta"])
    print(
        f"Ensemble: {args.members} members  |  {n_train} train / {n_val} val",
        flush=True,
    )

    os.makedirs(args.out_dir, exist_ok=True)
    to_train = set(args.only) if args.only is not None else set(range(args.members))

    for m, seed in enumerate(seeds):
        if m not in to_train:
            continue
        member_dir = os.path.join(args.out_dir, f"member_{m:02d}")
        os.makedirs(member_dir, exist_ok=True)
        if (
            os.path.exists(os.path.join(member_dir, "model.keras"))
            and not args.overwrite
        ):
            print(
                f"[skip] member {m}: model.keras exists (use --overwrite)", flush=True
            )
            continue
        print(f"\n===== member {m} (seed {seed}) -> {member_dir} =====", flush=True)

        # Seed everything (python / numpy / keras backend) for this member.
        keras.utils.set_random_seed(seed)

        member_data = training_data
        if args.bootstrap:
            rng = np.random.default_rng(seed)
            idx = rng.integers(0, n_train, size=n_train)
            member_data = {k: v[idx] for k, v in training_data.items()}

        workflow = build_workflow(
            cfg, sim, member_dir, n_stars_total, c_radii, comp_shape
        )
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=30,
                min_delta=0.00001,
                restore_best_weights=True,
            ),
        ]
        history = workflow.fit_offline(
            data=member_data,
            epochs=args.epochs,
            batch_size=args.batch_size,
            shuffle=True,
            validation_data=val_data,
            validation_freq=args.validation_freq,
            callbacks=callbacks,
            verbose=2,
        )

        workflow.approximator.save(os.path.join(member_dir, "model.keras"))
        with open(os.path.join(member_dir, "config.json"), "w") as f:
            json.dump(_member_config(cfg, args, n_train, n_val, seed, m), f, indent=2)
        hist = dict(history.history)
        hist["validation_freq"] = args.validation_freq
        with open(os.path.join(member_dir, "history.pkl"), "wb") as f:
            pickle.dump(hist, f)
        print(f"  saved member {m}", flush=True)

    # Only write the manifest when training the full set in one process; for a
    # parallel array (--only subsets), run a finalize job with --manifest_only so
    # concurrent tasks don't race on the file.
    if args.only is None:
        write_manifest()
        print(
            f"\nDone. Manifest: {os.path.join(args.out_dir, 'ensemble.json')}",
            flush=True,
        )
    else:
        print(
            f"\nDone (members {sorted(to_train)}). Run --manifest_only to finalize.",
            flush=True,
        )


if __name__ == "__main__":
    main()
