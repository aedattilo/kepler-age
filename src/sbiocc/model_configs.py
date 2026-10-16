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

# Per-parameter one-sided cuts for the "core" (trustworthy) region of the
# recovery tests, applied *in addition to* the default inner (1 - 2*margin)
# band. mu_SE and sigma_SE are difficult to constrain because of the low
# detection completeness for super-Earths, so their trustworthy range is
# further restricted to mu_SE > 1.0 R_earth and sigma_SE < 0.5. Each entry is
# (lower, upper); None means "no extra cut on that side".
CORE_BOUNDS: Dict[str, tuple] = {
    "mu_se": (1.0, None),
    "sigma_se": (None, 0.5),
}


def core_mask(
    true_theta: np.ndarray, param_names: list, margin: float = 0.10
) -> np.ndarray:
    """Boolean mask of the trustworthy "core" region of a recovery test.

    A test point is in the core when every shape parameter lies within its
    trustworthy range. The last parameter (occ_rate/eta) is excluded because
    it is well-constrained across its full prior range. Every shape parameter
    is trimmed to the inner (1 - 2*margin) band of the sampled range;
    parameters in CORE_BOUNDS are additionally restricted by their one-sided
    cuts (the tighter of the two bounds wins on each side).
    """
    true_theta = np.asarray(true_theta)
    in_core = np.ones(len(true_theta), dtype=bool)
    for k in range(true_theta.shape[1] - 1):
        col = true_theta[:, k]
        lo, hi = col.min(), col.max()
        band = (hi - lo) * margin
        cmin, cmax = lo + band, hi - band
        name = param_names[k] if param_names is not None else None
        if name in CORE_BOUNDS:
            omin, omax = CORE_BOUNDS[name]
            if omin is not None:
                cmin = max(cmin, omin)
            if omax is not None:
                cmax = min(cmax, omax)
        in_core &= (col >= cmin) & (col <= cmax)
    return in_core


def core_prior_bounds(theta_labels: list, margin: float = 0.10) -> tuple:
    """(lower, upper) arrays for the core region, as a prior to sample from.

    Same region core_mask selects, but expressed as bounds up front so recovery
    tests can be drawn from it directly instead of drawn from the full prior and
    then filtered. Because theta is sampled independently uniform per parameter,
    "uniform over the full prior, conditioned on landing in the core box" is the
    same distribution as "uniform over the core box" -- so metrics computed this
    way are comparable to core-filtered metrics, with every test usable instead
    of the fraction that survived the filter (11% for 6param).

    Bounds come from PRIOR_BOUNDS, not from a realised sample, so they are fixed
    for a model and do not shrink further each time they are applied.
    """
    lower, upper = [], []
    for k, name in enumerate(theta_labels):
        lo, hi = PRIOR_BOUNDS[name]
        if k == len(theta_labels) - 1:
            # Last parameter (occ_rate/eta) is unrestricted, as in core_mask.
            lower.append(lo)
            upper.append(hi)
            continue
        band = (hi - lo) * margin
        cmin, cmax = lo + band, hi - band
        if name in CORE_BOUNDS:
            omin, omax = CORE_BOUNDS[name]
            if omin is not None:
                cmin = max(cmin, omin)
            if omax is not None:
                cmax = min(cmax, omax)
        lower.append(cmin)
        upper.append(cmax)
    return np.array(lower), np.array(upper)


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

LINES: Dict[str, str] = {
    "2param": "-",
    "3param": "-.",
    "4param": ":",
    "5param": "--",
    "6param": "-",
}

MARKERS: Dict[str, str] = {
    "2param": "o",
    "3param": "v",
    "4param": "s",
    "5param": "*",
    "6param": "d",
}
