"""
power_analysis.py — Simulation-based statistical power study.

For each point in a grid of (delta_param, n_young_stars, f_contam), runs
n_trials paired inference experiments (old vs young subsample) and computes
the probability of detecting the shift at z_thresh sigma.

Three output figures answer the three key questions:
  power_pdet_vs_nyoung.png   How many stars do I need?      (P_detect vs n_young)
  power_pdet_vs_fcontam.png  How precise do ages need to be? (P_detect vs f_contam)
  power_heatmap.png          What shift is detectable?       (heatmap n_young × delta)

Usage
-----
    python power_analysis.py <comp_fname> <model_dir>
        [--param_name mu_se]
        [--delta_vals 0.05 0.1 0.2 0.3]
        [--n_young_vals 1000 3000 10000 30000]
        [--n_old 50000]
        [--f_contam_vals 0.0 0.1 0.2 0.3]
        [--n_trials 20]
        [--n_post 200]
        [--z_thresh 2.0]
        [--out_dir <model_dir>]
        [--seed 42]

Runtime estimate (CPU, no GPU)
-------------------------------
Default grid (4×4×4 = 64 points, 20 trials each):
  64 × 20 × 2 = 2 560 inference calls  ~  45–90 min on a laptop.
On a GPU node this runs ~10× faster.  Use --n_trials 5 for a quick smoke test.

Contamination model
--------------------
"Contamination fraction" f_contam means a fraction f of stars labelled as
"young" are actually old, and vice versa.  The contaminated young histogram is
drawn from a Poisson with expected value:
    (1 - f) * E[hist | theta_young, young_stars]
  + f       * E[hist | theta_old,   young_stars]
This preserves the number of stars in each sample while diluting the signal.
"""

import argparse
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

if "KERAS_BACKEND" not in os.environ:
    os.environ["KERAS_BACKEND"] = "tensorflow"

num_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
for _var in [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "TF_NUM_INTRAOP_THREADS",
]:
    os.environ[_var] = str(num_cpus)
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf  # noqa: E402
import bayesflow as bf  # noqa: E402
from astropy.io import fits  # noqa: E402

from summary_network import SummaryEncoderDense, SummaryEncoderGap  # noqa: E402
from exoplanet_simulator import ExoplanetSimulator  # noqa: E402

_PAL = ["#3FB8AF", "#7FC7AF", "#DAD8A7", "#FF9E9D", "#FF3D7F"]


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


def load_model_and_sim(model_dir, completeness, c_pers, c_radii, rp_bin_edges):
    """Load config, build simulator, build workflow, load weights."""
    config_path = os.path.join(model_dir, "config.json")
    if not os.path.exists(config_path):
        sys.exit(f"config.json not found in {model_dir}")
    with open(config_path) as f:
        cfg = json.load(f)

    fixed_params = cfg["fixed_params"]
    cf_depth = cfg["cf_depth"]
    o_dim = cfg["output_dim"]
    summary_cls = cfg["summary_cls"]
    prior_lower = np.array(cfg["prior_lower"])
    prior_upper = np.array(cfg["prior_upper"])
    n_params = len(prior_lower)
    n_stars_total = completeness.shape[0]
    planet_shape = len(rp_bin_edges) - 1

    sim = ExoplanetSimulator(
        n_stars_total, completeness, c_radii, c_pers, rp_bin_edges, **fixed_params
    )

    summary_kwargs = dict(
        planet_rad_bins=rp_bin_edges,
        comp_rad_bins=c_radii,
        planet_shape=planet_shape,
        comp_shape=(len(c_pers), len(c_radii)),
        output_dim=o_dim,
    )
    summary_net = (
        SummaryEncoderGap(**summary_kwargs)
        if summary_cls == "gap"
        else SummaryEncoderDense(**summary_kwargs)
    )

    adapter = (
        bf.adapters.Adapter()
        .convert_dtype(from_dtype="float64", to_dtype="float32")
        .concatenate(
            ["x_planets", "x_comp", "x_comp_std", "n_stars", "n_planets"],
            into="summary_variables",
        )
        .rename("theta", "inference_variables")
    )

    def _prior():
        return dict(theta=np.random.uniform(prior_lower, prior_upper))

    def _meta():
        return dict(context=np.packbits(np.zeros(n_stars_total, dtype=bool)))

    def _likelihood(theta, context):
        h, ac, sc, ns = sim(theta, context.flatten())
        return dict(
            x_planets=h.flatten(),
            x_comp=ac.flatten(),
            x_comp_std=sc.flatten(),
            n_stars=ns,
            n_planets=int(h.sum()),
        )

    workflow = bf.BasicWorkflow(
        simulator=bf.make_simulator([_prior, _meta, _likelihood]),
        adapter=adapter,
        inference_network=bf.networks.CouplingFlow(depth=cf_depth, transform="affine"),
        summary_network=summary_net,
        standardize="inference_variables",
    )

    model_path = os.path.join(model_dir, "model.keras")
    if not os.path.exists(model_path):
        sys.exit(f"model.keras not found in {model_dir}")

    avg_c = completeness.mean(axis=0)
    std_c = completeness.std(axis=0)
    dummy = {
        "theta": np.zeros((1, n_params), dtype=np.float64),
        "context": np.packbits(np.zeros(n_stars_total, dtype=bool))[np.newaxis],
        "x_planets": np.zeros((1, planet_shape), dtype=np.float64),
        "x_comp": avg_c.flatten()[np.newaxis].astype(np.float64),
        "x_comp_std": std_c.flatten()[np.newaxis].astype(np.float64),
        "n_stars": np.array([[1.0]]),
        "n_planets": np.array([[0.0]]),
    }
    adapted = workflow.approximator.adapter(dummy, strict=True)
    workflow.approximator.build({k: tf.TensorShape(v.shape) for k, v in adapted.items()})
    workflow.approximator.load_weights(model_path)
    print(f"Loaded weights from {model_path}")

    return workflow, sim, cfg, prior_lower, prior_upper, n_params


# ---------------------------------------------------------------------------
# Simulation helpers
# ---------------------------------------------------------------------------


def make_context(indices, n_stars_total):
    """Pack a boolean mask from an array of row indices."""
    c = np.zeros(n_stars_total, dtype=bool)
    c[indices] = True
    return np.packbits(c)


def simulate(sim, theta, indices, n_stars_total):
    """Run simulator for a subset of stars; return (hist, avg_comp, std_comp, n_stars)."""
    context = make_context(indices, n_stars_total)
    hist, avg_comp, std_comp, n_stars = sim(theta, context.flatten())
    return hist.flatten().astype(float), avg_comp.flatten(), std_comp.flatten(), n_stars


def mix_histograms(hist_pure, hist_contam, f, rng):
    """Poisson draw from the contamination-mixed expected histogram."""
    expected = (1.0 - f) * hist_pure + f * hist_contam
    return rng.poisson(np.maximum(expected, 0.0)).astype(float)


def build_obs_dict(hist, avg_comp, std_comp, n_stars, n_params, n_stars_total):
    """Assemble the conditions dict for workflow.sample()."""
    return {
        "theta": np.zeros((1, n_params), dtype=np.float64),
        "context": np.packbits(np.zeros(n_stars_total, dtype=bool))[np.newaxis],
        "x_planets": hist[np.newaxis].astype(np.float64),
        "x_comp": avg_comp[np.newaxis].astype(np.float64),
        "x_comp_std": std_comp[np.newaxis].astype(np.float64),
        "n_stars": np.array([[float(n_stars)]]),
        "n_planets": np.array([[float(hist.sum())]]),
    }


def infer(workflow, obs_dict, n_post, n_params):
    """Return posterior samples, shape (n_post, n_params)."""
    result = workflow.sample(conditions=obs_dict, num_samples=n_post)
    return np.array(result["theta"]).reshape(n_post, n_params)


def z_score(samp_old, samp_young, param_idx):
    """(median_young − median_old) / sqrt(std_old² + std_young²)."""
    med_o = np.median(samp_old[:, param_idx])
    med_y = np.median(samp_young[:, param_idx])
    std_o = np.std(samp_old[:, param_idx])
    std_y = np.std(samp_young[:, param_idx])
    denom = np.sqrt(std_o**2 + std_y**2)
    return (med_y - med_o) / denom if denom > 1e-12 else 0.0


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def make_plots(out_dir, p_detect, mean_npl, delta_vals, n_young_vals, f_contam_vals,
               param_name, z_thresh):
    # ── Figure 1: P_detect vs n_young, curves per delta, f_contam=0 ──────────
    fc0 = 0
    fig, ax = plt.subplots(figsize=(5, 3.8))
    for i_d, delta in enumerate(delta_vals):
        ax.plot(
            n_young_vals,
            p_detect[i_d, :, fc0],
            "-o",
            color=_PAL[i_d % len(_PAL)],
            label=f"Δ = {delta:.2f}",
        )
    ax.axhline(0.9, color="k", ls="--", lw=0.8, label="90% threshold")
    ax.set_xlabel("N young stars")
    ax.set_ylabel("P(detect)")
    ax.set_title(f"How many stars? — shift in {param_name}, f_contam = 0")
    ax.legend(frameon=False, fontsize=8)
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    p = os.path.join(out_dir, "power_pdet_vs_nyoung.png")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {p}")

    # ── Figure 2: P_detect vs f_contam, curves per n_young, fixed middle delta ─
    mid_d = len(delta_vals) // 2
    fig, ax = plt.subplots(figsize=(5, 3.8))
    for i_ny, n_young in enumerate(n_young_vals):
        ax.plot(
            f_contam_vals,
            p_detect[mid_d, i_ny, :],
            "-o",
            color=_PAL[i_ny % len(_PAL)],
            label=f"N_young = {n_young:,}",
        )
    ax.axhline(0.9, color="k", ls="--", lw=0.8, label="90% threshold")
    ax.set_xlabel("Contamination fraction f")
    ax.set_ylabel("P(detect)")
    ax.set_title(
        f"Age precision required — Δ{param_name} = {delta_vals[mid_d]:.2f}\n"
        f"({z_thresh}σ detection threshold)"
    )
    ax.legend(frameon=False, fontsize=8)
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    p = os.path.join(out_dir, "power_pdet_vs_fcontam.png")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {p}")

    # ── Figure 3: Heatmap P_detect(n_young, delta) for each f_contam ──────────
    n_fc = len(f_contam_vals)
    fig, axes = plt.subplots(1, n_fc, figsize=(3.5 * n_fc, 3.5), squeeze=False)
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "rdgn", ["#FF3D7F", "#DAD8A7", "#3FB8AF"]
    )
    for i_fc, f_contam in enumerate(f_contam_vals):
        ax = axes[0, i_fc]
        data = p_detect[:, :, i_fc]  # (n_delta, n_young)
        im = ax.imshow(
            data,
            origin="lower",
            aspect="auto",
            vmin=0,
            vmax=1,
            cmap=cmap,
            extent=[n_young_vals[0], n_young_vals[-1], delta_vals[0], delta_vals[-1]],
        )
        # Mark the 90% contour
        try:
            ax.contour(
                np.array(n_young_vals),
                np.array(delta_vals),
                data,
                levels=[0.9],
                colors="k",
                linewidths=1.2,
                linestyles="--",
            )
        except Exception:
            pass
        ax.set_xlabel("N young stars")
        ax.set_ylabel(f"Δ{param_name}")
        ax.set_title(f"f_contam = {f_contam:.2f}")
        plt.colorbar(im, ax=ax, label="P(detect)")
    fig.suptitle(
        f"Detection power — shift in {param_name}  ({z_thresh}σ threshold)",
        fontsize=10,
    )
    fig.tight_layout()
    p = os.path.join(out_dir, "power_heatmap.png")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {p}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Simulation-based statistical power study for old/young comparison."
    )
    parser.add_argument("comp_fname", help="Completeness FITS cube.")
    parser.add_argument(
        "model_dir",
        help="Trained model directory (contains model.keras, config.json).",
    )
    parser.add_argument(
        "--param_name",
        default=None,
        help="Parameter to shift between old and young (default: first mu_* in theta_labels).",
    )
    parser.add_argument(
        "--delta_vals",
        nargs="+",
        type=float,
        default=[0.05, 0.1, 0.2, 0.3],
        help="Shift values in the target parameter (same units as prior).",
    )
    parser.add_argument(
        "--n_young_vals",
        nargs="+",
        type=int,
        default=[1000, 3000, 10000, 30000],
        help="Young subsample sizes to test.",
    )
    parser.add_argument(
        "--n_old",
        type=int,
        default=50000,
        help="Fixed old subsample size (default: 50000).",
    )
    parser.add_argument(
        "--f_contam_vals",
        nargs="+",
        type=float,
        default=[0.0, 0.1, 0.2, 0.3],
        help="Contamination fractions to test.",
    )
    parser.add_argument("--n_trials", type=int, default=20,
                        help="Trials per grid point (default: 20; use 5 for a smoke test).")
    parser.add_argument("--n_post", type=int, default=200,
                        help="Posterior draws per inference call (default: 200).")
    parser.add_argument("--z_thresh", type=float, default=2.0,
                        help="Detection threshold in sigma (default: 2.0).")
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = args.out_dir or args.model_dir
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # ------------------------------------------------------------------
    # Load completeness and model
    # ------------------------------------------------------------------
    with fits.open(args.comp_fname) as hdul:
        completeness = np.transpose(hdul[0].data, axes=(0, 2, 1))
        hdr = hdul[0].header
        c_pers = np.geomspace(hdr["MINPER"], hdr["MAXPER"], hdr["NPER"])
        c_radii = np.geomspace(hdr["MINRP"], hdr["MAXRP"], hdr["NRP"])
    completeness[completeness < 1e-6] = 1e-6
    n_stars_total = completeness.shape[0]

    with open(os.path.join(args.model_dir, "config.json")) as f:
        rp_bin_edges = np.array(json.load(f)["rp_bin_edges"])

    workflow, sim, cfg, prior_lower, prior_upper, n_params = load_model_and_sim(
        args.model_dir, completeness, c_pers, c_radii, rp_bin_edges
    )
    theta_labels = cfg["theta_labels"]

    # ------------------------------------------------------------------
    # Identify target parameter
    # ------------------------------------------------------------------
    if args.param_name is None:
        param_name = next(
            (lb for lb in theta_labels if lb.startswith("mu_")), theta_labels[0]
        )
    else:
        param_name = args.param_name
    if param_name not in theta_labels:
        sys.exit(f"'{param_name}' not in theta_labels {theta_labels}")
    param_idx = theta_labels.index(param_name)

    print(f"\nModel parameters : {theta_labels}")
    print(f"Shifting         : {param_name}  (index {param_idx})")
    print(f"Prior range      : [{prior_lower[param_idx]:.3f}, {prior_upper[param_idx]:.3f}]")
    print(f"n_stars_total    : {n_stars_total}")
    print(f"n_old            : {args.n_old}")

    n_old = min(args.n_old, n_stars_total)
    n_grid = len(args.delta_vals) * len(args.n_young_vals) * len(args.f_contam_vals)
    n_infer = n_grid * args.n_trials * 2
    print(f"\nGrid size : {n_grid} points × {args.n_trials} trials × 2 = {n_infer:,} inferences")
    print("(Use --n_trials 5 for a quick smoke test)\n")

    # ------------------------------------------------------------------
    # Power grid
    # ------------------------------------------------------------------
    p_detect = np.full(
        (len(args.delta_vals), len(args.n_young_vals), len(args.f_contam_vals)), np.nan
    )
    mean_npl = np.zeros_like(p_detect)
    done = 0

    for i_d, delta in enumerate(args.delta_vals):
        for i_ny, n_young in enumerate(args.n_young_vals):
            if n_young > n_stars_total:
                print(f"  Skipping n_young={n_young} > n_stars_total={n_stars_total}")
                continue

            for i_fc, f_contam in enumerate(args.f_contam_vals):
                detections = []
                npl_list = []

                for _trial in range(args.n_trials):
                    # Draw base theta (old) from prior
                    theta_old = rng.uniform(prior_lower, prior_upper)

                    # Young theta: shift target parameter, clip to prior
                    theta_young = theta_old.copy()
                    theta_young[param_idx] = float(np.clip(
                        theta_old[param_idx] + delta,
                        prior_lower[param_idx],
                        prior_upper[param_idx],
                    ))

                    # Independent random subsets for old and young
                    young_idx = rng.choice(n_stars_total, size=n_young, replace=False)
                    old_idx = rng.choice(n_stars_total, size=n_old, replace=False)

                    # Pure simulations
                    hy, ac_y, sc_y, ns_y = simulate(sim, theta_young, young_idx, n_stars_total)
                    ho, ac_o, sc_o, ns_o = simulate(sim, theta_old, old_idx, n_stars_total)

                    # Contamination: re-simulate with swapped theta, same stellar context
                    if f_contam > 0:
                        hy_contam, _, _, _ = simulate(sim, theta_old, young_idx, n_stars_total)
                        ho_contam, _, _, _ = simulate(sim, theta_young, old_idx, n_stars_total)
                        hist_obs_y = mix_histograms(hy, hy_contam, f_contam, rng)
                        hist_obs_o = mix_histograms(ho, ho_contam, f_contam, rng)
                    else:
                        hist_obs_y = hy
                        hist_obs_o = ho

                    npl_list.append(float(hist_obs_y.sum()))

                    # Inference
                    try:
                        obs_y = build_obs_dict(hist_obs_y, ac_y, sc_y, ns_y,
                                               n_params, n_stars_total)
                        obs_o = build_obs_dict(hist_obs_o, ac_o, sc_o, ns_o,
                                               n_params, n_stars_total)
                        samp_y = infer(workflow, obs_y, args.n_post, n_params)
                        samp_o = infer(workflow, obs_o, args.n_post, n_params)
                        Z = z_score(samp_o, samp_y, param_idx)
                        detections.append(abs(Z) > args.z_thresh)
                    except Exception as e:
                        print(f"    inference failed (trial {_trial}): {e}")
                        detections.append(False)

                p_detect[i_d, i_ny, i_fc] = float(np.mean(detections))
                mean_npl[i_d, i_ny, i_fc] = float(np.mean(npl_list))
                done += 1
                print(
                    f"  [{done:3d}/{n_grid}] Δ={delta:.2f}  n_young={n_young:6d}"
                    f"  f={f_contam:.2f}"
                    f"  → P_det={p_detect[i_d,i_ny,i_fc]:.2f}"
                    f"  (mean n_pl_young={mean_npl[i_d,i_ny,i_fc]:.0f})",
                    flush=True,
                )

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    npz_path = os.path.join(out_dir, "power_results.npz")
    np.savez(
        npz_path,
        p_detect=p_detect,
        mean_npl_young=mean_npl,
        delta_vals=np.array(args.delta_vals),
        n_young_vals=np.array(args.n_young_vals),
        f_contam_vals=np.array(args.f_contam_vals),
        param_name=param_name,
        z_thresh=args.z_thresh,
        n_trials=args.n_trials,
        n_post=args.n_post,
        n_old=n_old,
    )
    print(f"\nSaved {npz_path}")

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------
    make_plots(
        out_dir, p_detect, mean_npl,
        args.delta_vals, args.n_young_vals, args.f_contam_vals,
        param_name, args.z_thresh,
    )
    print("\nDone.")


if __name__ == "__main__":
    main()
