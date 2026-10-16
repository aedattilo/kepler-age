"""Load a trained single-model workflow (model.keras + config.json) for inference."""

import json
import os

import numpy as np

if "KERAS_BACKEND" not in os.environ:
    os.environ["KERAS_BACKEND"] = "tensorflow"

import tensorflow as tf  # noqa: E402
import bayesflow as bf  # noqa: E402

from sbiocc import occ_model as om  # noqa: E402
from sbiocc.exoplanet_simulator import ExoplanetSimulator  # noqa: E402
from sbiocc.summary_network import SummaryEncoderDense, SummaryEncoderGap  # noqa: E402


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
