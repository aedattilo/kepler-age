"""
Model configurations loaded from model_configs.json.

All priors, defaults, and architecture parameters live in model_configs.json.
This module reads that file and builds the Python data structures used by
train.py, eval_nstars.py, sbc.py, infer.py, and the plotting scripts.
"""

import json
import os
from typing import Any, Dict

import numpy as np

# ── Load the JSON source of truth ───────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(_HERE, "model_configs.json")) as _f:
    _JSON = json.load(_f)

# ── Re-export top-level values used by other scripts ────────────────────────
_PARAM_ORDER: list = _JSON["param_order"]
DEFAULTS: Dict[str, float] = {
    k: v for k, v in _JSON["defaults"].items() if k != "_comment"
}
PRIOR_BOUNDS: Dict[str, tuple] = {
    k: tuple(v) for k, v in _JSON["priors"].items() if k != "_comment"
}

_BIN_EDGES: Dict[str, np.ndarray] = {
    name: np.array(edges)
    for name, edges in _JSON["rp_bin_edges"].items()
    if name != "_comment"
}


def _build_config(model_name: str, model_def: Dict[str, Any]) -> Dict[str, Any]:
    """Build a model config dict from a model_configs.json model entry."""
    free_params = model_def["free_params"]
    theta_labels = [p for p in _PARAM_ORDER if p in free_params]

    prior_lower = np.array([PRIOR_BOUNDS[p][0] for p in theta_labels])
    prior_upper = np.array([PRIOR_BOUNDS[p][1] for p in theta_labels])

    fixed_params: Dict[str, Any] = {}
    for p in _PARAM_ORDER:
        if p not in free_params:
            fixed_params[f"fixed_{p}"] = DEFAULTS[p]
    fixed_params["sigma_max"] = _JSON["sigma_max"]

    rp_bin_edges = _BIN_EDGES[model_def["rp_bins"]]

    return {
        "prior_lower": prior_lower,
        "prior_upper": prior_upper,
        "theta_labels": theta_labels,
        "fixed_params": fixed_params,
        "cf_depth": model_def["cf_depth"],
        "output_dim": model_def["output_dim"],
        "summary_cls": model_def["summary_cls"],
        "rp_bin_edges": rp_bin_edges,
        "n_stars_min": model_def["n_stars_min"],
        "n_stars_max": model_def["n_stars_max"],
        # n_train / n_val / n_repeats come from the per-model run config (configs/*.json),
        # not from here. These are set to None so downstream code that checks them
        # (like gen_sim_config.py) still works.
        "n_train": None,
        "n_val": None,
        "n_repeats": 1,
    }


# ── Build MODELS dict ────────────────────────────────────────────────────────
MODELS: Dict[str, Dict[str, Any]] = {
    name: _build_config(name, defn)
    for name, defn in _JSON["models"].items()
    if name != "_comment"
}

MODEL_ORDER = [name for name in _JSON["models"] if name != "_comment"]

# ── Display helpers ──────────────────────────────────────────────────────────
MODEL_LABELS: Dict[str, str] = {
    "2param": r"2-param ($w_0, \eta$)",
    "3param": r"3-param ($w_0, \mu_\mathrm{SN}, \eta$)",
    "4param": r"4-param ($w_0, \mu_\mathrm{SE}, \mu_\mathrm{SN}, \eta$)",
    "5param": r"5-param ($w_0, \mu_\mathrm{SE}, \mu_\mathrm{SN}, \sigma_\mathrm{SN}, \eta$)",
    "6param": r"6-param (all)",
}

PARAM_DISPLAY: Dict[str, str] = {
    "w0": r"$w_0$",
    "mu_se": r"$\mu_\mathrm{SE}$",
    "mu_sn": r"$\mu_\mathrm{SN}$",
    "sigma_se": r"$\sigma_\mathrm{SE}$",
    "sigma_sn": r"$\sigma_\mathrm{SN}$",
    "occ_rate": r"$\eta$",
}

COLORS: Dict[str, str] = {
    "2param": "#E64B35",
    "3param": "#4DBBD5",
    "4param": "#00A087",
    "5param": "#3C5488",
    "6param": "#F39B7F",
}
