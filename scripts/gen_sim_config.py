"""
Generate JSON config files for simulate_training.jl.

Modes
-----
Single model (production training):
    python gen_sim_config.py single <model_name> <stellar_fname> <comp_fname> <outfile>
        [--validation] [--n_stars_max N] [--seed 42]

Sweep (one config per model, variable n_stars):
    python gen_sim_config.py sweep <stellar_fname> <comp_fname> <config_dir>
        [--models 2param 3param ...] [--n_stars_max N]
        [--train_fraction 0.50] [--seed 42]

Examples
--------
    # Single production config
    python gen_sim_config.py single 6param stars.csv comp.fits.gz config_6param.json
    julia -t auto simulate_training.jl config_6param.json training_6param.npz

    # All sweep configs
    python gen_sim_config.py sweep stars.csv comp.fits.gz sweep_configs/
    # Then run simulate_training.jl on each generated config
"""

import argparse
import json
import os

import numpy as np

from sbiocc.model_configs import MODELS, MODEL_ORDER, DEFAULTS, _PARAM_ORDER


def _fixed_params_for_sim(cfg, extra_fixed=None):
    """Build the fixed_params dict for Julia: all non-free physics params.

    Does NOT include sigma_max (that's separate).
    """
    free = set(cfg["theta_labels"])
    fixed = {}
    for p in _PARAM_ORDER:
        if p not in free:
            # Use the value from model_configs fixed_params (strip "fixed_" prefix)
            key = f"fixed_{p}"
            if key in cfg["fixed_params"]:
                fixed[p] = cfg["fixed_params"][key]
            else:
                fixed[p] = DEFAULTS[p]
    if extra_fixed:
        fixed.update(extra_fixed)
    return fixed


def make_single_config(
    cfg, comp_fname, stellar_fname, n_stars_max_override, seed, validation=False
):
    """Build a config dict for a single production training/validation set."""
    n_repeats = cfg["n_repeats"]
    if validation:
        n_samples = cfg["n_val"]
        n_repeats = 1
    else:
        n_samples = cfg["n_train"] // n_repeats

    n_stars_max = n_stars_max_override or cfg.get("n_stars_max") or 91_000

    return {
        "prior_lower": cfg["prior_lower"].tolist(),
        "prior_upper": cfg["prior_upper"].tolist(),
        "free_params": cfg["theta_labels"],
        "fixed_params": _fixed_params_for_sim(cfg),
        "rp_bin_edges": cfg["rp_bin_edges"].tolist(),
        "sigma_max": cfg["fixed_params"].get("sigma_max", 0.10),
        "n_stars_min": cfg["n_stars_min"],
        "n_stars_max": n_stars_max,
        "n_samples": n_samples,
        "n_repeats": n_repeats,
        "comp_fname": comp_fname,
        "stellar_fname": stellar_fname,
        "seed": seed,
    }


def make_sweep_config(
    cfg,
    comp_fname,
    stellar_fname,
    n_stars_max_override,
    train_fraction,
    seed,
    is_val=False,
):
    """Build a config dict for one sweep model (variable n_stars, occ_rate free).

    This generates a single training set per model with variable n_stars,
    matching the train-once-evaluate-many sweep approach.
    """
    prod_n_train = cfg["n_train"]
    sweep_n_train = max(1024, 2 ** int(np.log2(prod_n_train * train_fraction)))
    n_reps = cfg["n_repeats"]

    if is_val:
        n_unique = max(1024, sweep_n_train // n_reps // 8)
        n_reps = 1
    else:
        n_unique = sweep_n_train // n_reps

    n_stars_max = n_stars_max_override or cfg.get("n_stars_max") or 91_000

    return {
        "prior_lower": cfg["prior_lower"].tolist(),
        "prior_upper": cfg["prior_upper"].tolist(),
        "free_params": cfg["theta_labels"],
        "fixed_params": _fixed_params_for_sim(cfg),
        "rp_bin_edges": cfg["rp_bin_edges"].tolist(),
        "sigma_max": cfg["fixed_params"].get("sigma_max", 0.10),
        "n_stars_min": cfg["n_stars_min"],
        "n_stars_max": n_stars_max,
        "n_samples": n_unique,
        "n_repeats": n_reps,
        "comp_fname": comp_fname,
        "stellar_fname": stellar_fname,
        "seed": seed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Julia simulation configs")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    # ── Single mode ──
    p_single = subparsers.add_parser("single", help="Single production config")
    p_single.add_argument("model_name", choices=list(MODELS.keys()))
    p_single.add_argument("stellar_fname")
    p_single.add_argument("comp_fname")
    p_single.add_argument("outfile")
    p_single.add_argument("--n_stars_max", type=int, default=None)
    p_single.add_argument("--seed", type=int, default=42)
    p_single.add_argument("--validation", action="store_true")

    # ── Sweep mode ──
    p_sweep = subparsers.add_parser("sweep", help="All sweep configs")
    p_sweep.add_argument("stellar_fname")
    p_sweep.add_argument("comp_fname")
    p_sweep.add_argument("config_dir", help="Output directory for config JSONs")
    p_sweep.add_argument(
        "--models", nargs="+", default=MODEL_ORDER, choices=MODEL_ORDER
    )
    p_sweep.add_argument(
        "--n_stars_max",
        type=int,
        default=None,
        help="Override max n_stars (default: from model config)",
    )
    p_sweep.add_argument("--train_fraction", type=float, default=0.50)
    p_sweep.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.mode == "single":
        cfg = MODELS[args.model_name]
        out = make_single_config(
            cfg,
            args.comp_fname,
            args.stellar_fname,
            args.n_stars_max,
            args.seed,
            args.validation,
        )
        with open(args.outfile, "w") as f:
            json.dump(out, f, indent=2)

        total = out["n_samples"] * out["n_repeats"]
        label = "validation" if args.validation else "training"
        print(f"Config written to {args.outfile}")
        print(f"  model:      {args.model_name} ({label})")
        print(f"  n_samples:  {out['n_samples']} unique × {out['n_repeats']} = {total}")
        print(f"  n_stars:    [{out['n_stars_min']}, {out['n_stars_max']}]")

    elif args.mode == "sweep":
        os.makedirs(args.config_dir, exist_ok=True)
        count = 0

        for model_name in args.models:
            cfg = MODELS[model_name]
            for is_val, suffix in [(False, "train"), (True, "val")]:
                out = make_sweep_config(
                    cfg,
                    args.comp_fname,
                    args.stellar_fname,
                    args.n_stars_max,
                    args.train_fraction,
                    args.seed,
                    is_val=is_val,
                )
                fname = f"{model_name}_{suffix}.json"
                path = os.path.join(args.config_dir, fname)
                with open(path, "w") as f:
                    json.dump(out, f, indent=2)
                count += 1

        print(f"Wrote {count} configs to {args.config_dir}/")
        print(f"  models:  {args.models}")
        print(f"  train_fraction: {args.train_fraction}")
