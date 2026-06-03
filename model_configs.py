"""
Shared model configurations for the parameter complexity ladder.

Five model variants with increasing numbers of free parameters:

    2param  — w0, occ_rate
    3param  — w0, mu_sn, occ_rate
    4param  — w0, mu_se, mu_sn, occ_rate
    5param  — w0, mu_se, mu_sn, sigma_sn, occ_rate
    6param  — w0, mu_se, mu_sn, sigma_se, sigma_sn, occ_rate

Theta ordering follows exoplanet_simulator._PARAM_NAMES:
    ["w0", "mu_se", "mu_sn", "sigma_se", "sigma_sn", "occ_rate"]
Only non-fixed parameters appear in theta, in that canonical order.
"""

from typing import Any, Dict

import numpy as np

# ── Default fixed values from 6-param all FGK Berger fit ──────────
DEFAULTS: Dict[str, float] = {
    "w0": 0.53,
    "mu_se": 1.32,
    "mu_sn": 2.55,
    "sigma_se": 0.29,
    "sigma_sn": 0.48,
    "occ_rate": 1.8,
}

# ── Prior bounds (shared across all models that free a given parameter) ──
PRIOR_BOUNDS: Dict[str, tuple] = {
    "w0": (0.05, 0.95),
    "mu_se": (0.8, 1.8),
    "mu_sn": (1.8, 3.5),
    "sigma_se": (0.05, 0.75),
    "sigma_sn": (0.05, 0.75),
    "occ_rate": (1.0, 2.5),
}

# Canonical parameter order (must match exoplanet_simulator._PARAM_NAMES)
_PARAM_ORDER = ["w0", "mu_se", "mu_sn", "sigma_se", "sigma_sn", "occ_rate"]


def _build_config(
    free_params: list,
    cf_depth: int,
    output_dim: int,
    summary_cls: str,
    rp_bin_edges: np.ndarray,
    n_train: int,
    n_val: int,
    n_stars_min: int,
    n_stars_max: int | None,
    n_repeats: int = 2,
) -> Dict[str, Any]:
    """Build a model config dict from a list of free parameter names."""
    # theta ordering: keep only free params in canonical order
    theta_labels = [p for p in _PARAM_ORDER if p in free_params]

    prior_lower = np.array([PRIOR_BOUNDS[p][0] for p in theta_labels])
    prior_upper = np.array([PRIOR_BOUNDS[p][1] for p in theta_labels])

    # fixed_params: ExoplanetSimulator kwargs for non-free params
    fixed_params: Dict[str, Any] = {}
    for p in _PARAM_ORDER:
        if p not in free_params:
            fixed_params[f"fixed_{p}"] = DEFAULTS[p]
    # sigma_max is always passed for radius noise
    fixed_params["sigma_max"] = 0.10

    return {
        "prior_lower": prior_lower,
        "prior_upper": prior_upper,
        "theta_labels": theta_labels,
        "fixed_params": fixed_params,
        "cf_depth": cf_depth,
        "output_dim": output_dim,
        "summary_cls": summary_cls,
        "rp_bin_edges": rp_bin_edges,
        "n_train": n_train,
        "n_val": n_val,
        "n_repeats": n_repeats,
        "n_stars_min": n_stars_min,
        "n_stars_max": n_stars_max,  # None → set to n_stars_total at runtime
    }


# ── Radius bin edges ─────────────────────────────────────────────────
_BINS_GAP = np.array([1.0, 1.8, 4.0])
_BINS_FINE = np.geomspace(1.0, 4.0, 16)

# ── Model definitions ────────────────────────────────────────────────
MODELS: Dict[str, Dict[str, Any]] = {
    "2param": _build_config(
        free_params=["w0", "occ_rate"],
        cf_depth=4,
        output_dim=16,
        summary_cls="gap",
        rp_bin_edges=_BINS_GAP,
        n_train=65_536,
        n_val=16_384,
        n_stars_min=1_000,
        n_stars_max=91_000,
    ),
    "3param": _build_config(
        free_params=["w0", "mu_sn", "occ_rate"],
        cf_depth=6,
        output_dim=24,
        summary_cls="dense",
        rp_bin_edges=_BINS_FINE,
        n_train=131_072,
        n_val=32_768,
        n_stars_min=1_000,
        n_stars_max=91_000,
    ),
    "4param": _build_config(
        free_params=["w0", "mu_se", "mu_sn", "occ_rate"],
        cf_depth=8,
        output_dim=32,
        summary_cls="dense",
        rp_bin_edges=_BINS_FINE,
        n_train=131_072,
        n_val=32_768,
        n_stars_min=10_000,
        n_stars_max=91_000,
    ),
    "5param": _build_config(
        free_params=["w0", "mu_se", "mu_sn", "sigma_sn", "occ_rate"],
        cf_depth=12,
        output_dim=48,
        summary_cls="dense",
        rp_bin_edges=_BINS_FINE,
        n_train=262_144,
        n_val=32_768,
        n_stars_min=10_000,
        n_stars_max=91_000,
    ),
    "6param": _build_config(
        free_params=["w0", "mu_se", "mu_sn", "sigma_se", "sigma_sn", "occ_rate"],
        cf_depth=16,
        output_dim=64,
        summary_cls="dense",
        rp_bin_edges=_BINS_FINE,
        n_train=524_288,
        n_val=65_536,
        n_stars_min=80_000,
        n_stars_max=None,
        n_repeats=1,
    ),
}

MODEL_ORDER = ["2param", "3param", "4param", "5param", "6param"]

# ── Display helpers ──────────────────────────────────────────────────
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
