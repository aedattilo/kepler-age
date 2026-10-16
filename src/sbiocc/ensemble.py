"""Deep-ensemble inference: pool the posteriors of M trained members.

Loads an ensemble produced by train_ensemble.py and draws posterior samples
from the equal-weight mixture of its members (pool per-member draws). This is
the standard deep-ensemble cure for NPE overconfidence: the mixture of several
slightly-too-narrow, mutually-offset member posteriors is broader and better
centred than any single one.

The EnsembleWorkflow exposes the same `.sample(conditions, num_samples)` API as
a single BayesFlow workflow, so it drops straight into occ_model.run_recovery
(and anything else that samples that way).

Usage (evaluate ensemble calibration at a fixed n_stars, like eval_nstars):
    python ensemble.py <ensemble_dir> <stellar_fname> <comp_fname>
        --n_stars 85000 [--n_test 500] [--n_post 500] [--out PARENT_DIR]

Writes <out>/{model}_{n_stars:05d}/{recovery_data.npz, config.json}
(default <out> = <ensemble_dir>/eval), the same layout eval_nstars.py uses, so
the results load in plot_recovery_ladder.py and friends. For the full diagnostic
plot set as well, use eval_ensemble.py.

Prints per-parameter std(z) and central coverage so you can compare the
ensemble directly against a single member.
"""

import argparse
import glob
import json
import os

import numpy as np

# model_io defaults KERAS_BACKEND to tensorflow on import and exposes the
# per-member loader we reuse; occ_model.run_recovery is backend-agnostic.
from sbiocc.model_io import load_trained_model  # noqa: E402
from sbiocc import occ_model as om  # noqa: E402


class EnsembleWorkflow:
    """Wrap M member workflows; `.sample` returns pooled mixture draws."""

    def __init__(self, members, rng=None):
        self.members = members
        self.rng = rng or np.random.default_rng()

    def sample(self, conditions, num_samples):
        per = int(np.ceil(num_samples / len(self.members)))
        chunks = []
        for w in self.members:
            r = w.sample(conditions=conditions, num_samples=per)
            chunks.append(np.array(r["theta"]).reshape(per, -1))
        pooled = np.concatenate(chunks, axis=0)
        # Random subsample to exactly num_samples -> a proper mixture sample.
        idx = self.rng.choice(pooled.shape[0], size=num_samples, replace=False)
        return {"theta": pooled[idx]}


def load_ensemble(ensemble_dir, completeness, c_radii, c_pers, n_stars_total):
    """Return (EnsembleWorkflow, sim, cfg) for a train_ensemble.py output dir."""
    manifest = os.path.join(ensemble_dir, "ensemble.json")
    if os.path.exists(manifest):
        names = json.load(open(manifest))["members"]
        member_dirs = [os.path.join(ensemble_dir, n) for n in names]
    else:
        member_dirs = sorted(glob.glob(os.path.join(ensemble_dir, "member_*")))
    if not member_dirs:
        raise FileNotFoundError(f"No members found under {ensemble_dir!r}")

    members, sim, cfg = [], None, None
    for d in member_dirs:
        print(f"  loading {d}", flush=True)
        w, sim, cfg = load_trained_model(
            d, completeness, c_radii, c_pers, n_stars_total
        )
        members.append(w)
    print(f"Loaded {len(members)}-member ensemble.", flush=True)
    return EnsembleWorkflow(members), sim, cfg


def print_calibration(true_theta, post_samples, labels):
    """Per-parameter std(z), bias/sigma, and central coverage."""
    print(
        "\nparam         std(z)   b/sig   cov68   cov90   " "[std(z)>1 = overconfident]"
    )
    for k, lab in enumerate(labels):
        tt = true_theta[:, k]
        p = post_samples[:, :, k]
        mu, sd = p.mean(axis=1), p.std(axis=1)
        z = (tt - mu) / sd
        rank = np.mean(p < tt[:, None], axis=1)
        cov68 = np.mean((rank > 0.16) & (rank < 0.84))
        cov90 = np.mean((rank > 0.05) & (rank < 0.95))
        print(
            f"  {lab:10s} {z.std():6.2f}  {z.mean():6.2f}  "
            f"{cov68:6.2f}  {cov90:6.2f}"
        )


def main():
    parser = argparse.ArgumentParser(description="Deep-ensemble posterior inference.")
    parser.add_argument("ensemble_dir")
    parser.add_argument("stellar_fname")
    parser.add_argument("comp_fname")
    parser.add_argument("--n_stars", type=int, default=85000)
    parser.add_argument("--n_test", type=int, default=500)
    parser.add_argument("--n_post", type=int, default=500)
    parser.add_argument(
        "--out",
        default=None,
        help="Parent eval dir (default: <ensemble_dir>/eval). Results go in "
        "<out>/{model}_{n_stars:05d}/, matching eval_nstars.py.",
    )
    args = parser.parse_args()

    completeness, c_pers, c_radii = om.load_completeness(args.comp_fname)
    n_stars_total = om.load_stars(args.stellar_fname)

    ens, sim, cfg = load_ensemble(
        args.ensemble_dir, completeness, c_radii, c_pers, n_stars_total
    )
    prior_lower = np.array(cfg["prior_lower"])
    prior_upper = np.array(cfg["prior_upper"])
    meta_fixed = om.make_meta_fn(n_stars_total, args.n_stars, args.n_stars)

    print(f"\nRecovery at n_stars={args.n_stars} ({args.n_test} tests)...", flush=True)
    true_theta, post_samples, n_planets, _ = om.run_recovery(
        ens, sim, prior_lower, prior_upper, meta_fixed, args.n_test, args.n_post
    )

    # Same layout as eval_nstars.py: <parent>/{model}_{n_stars:05d}/ with a
    # recovery_data.npz + config.json (so plot_recovery_ladder.py etc. load it
    # the same way as a single-model eval).
    parent = args.out or os.path.join(args.ensemble_dir, "eval")
    eval_dir = os.path.join(parent, f"{cfg['model_name']}_{args.n_stars:05d}")
    os.makedirs(eval_dir, exist_ok=True)

    eval_config = {
        "model_name": cfg["model_name"],
        "theta_labels": cfg["theta_labels"],
        "prior_lower": cfg["prior_lower"],
        "prior_upper": cfg["prior_upper"],
        "sweep_n_stars": args.n_stars,
        "ensemble": True,
        "n_members": len(ens.members),
    }
    with open(os.path.join(eval_dir, "config.json"), "w") as f:
        json.dump(eval_config, f, indent=2)

    npz_path = os.path.join(eval_dir, "recovery_data.npz")
    np.savez(
        npz_path,
        true_theta=true_theta,
        post_samples=post_samples,
        n_planets=n_planets,
        n_stars_val=np.array(args.n_stars),
    )
    print(f"Saved {npz_path}")
    print_calibration(true_theta, post_samples, cfg["theta_labels"])


if __name__ == "__main__":
    main()
