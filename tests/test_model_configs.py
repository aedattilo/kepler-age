"""
Tests for model_configs.py — validates that all model configurations are
internally consistent and compatible with ExoplanetSimulator.
"""

import sys
import os

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from model_configs import (
    MODELS,
    MODEL_ORDER,
    MODEL_LABELS,
    PARAM_DISPLAY,
    COLORS,
    PRIOR_BOUNDS,
    DEFAULTS,
    _PARAM_ORDER,
)
from exoplanet_simulator import ExoplanetSimulator, _PARAM_NAMES
from constants import N_PERIOD, N_RADIUS, N_STARS


# ── Canonical order matches simulator ────────────────────────────────

def test_param_order_matches_simulator():
    assert _PARAM_ORDER == list(_PARAM_NAMES)


# ── All 5 models are defined and ordered ─────────────────────────────

def test_model_order_complete():
    assert MODEL_ORDER == ["2param", "3param", "4param", "5param", "6param"]
    for name in MODEL_ORDER:
        assert name in MODELS


def test_display_dicts_cover_all_models():
    for name in MODEL_ORDER:
        assert name in MODEL_LABELS
        assert name in COLORS


def test_param_display_covers_all_params():
    for p in _PARAM_ORDER:
        assert p in PARAM_DISPLAY


# ── Per-model consistency checks ─────────────────────────────────────

@pytest.mark.parametrize("model_name", MODEL_ORDER)
def test_prior_shape_matches_labels(model_name):
    cfg = MODELS[model_name]
    n = len(cfg["theta_labels"])
    assert cfg["prior_lower"].shape == (n,)
    assert cfg["prior_upper"].shape == (n,)


@pytest.mark.parametrize("model_name", MODEL_ORDER)
def test_prior_lower_lt_upper(model_name):
    cfg = MODELS[model_name]
    assert np.all(cfg["prior_lower"] < cfg["prior_upper"])


@pytest.mark.parametrize("model_name", MODEL_ORDER)
def test_free_plus_fixed_covers_all_params(model_name):
    cfg = MODELS[model_name]
    free = set(cfg["theta_labels"])
    # fixed_params keys are like "fixed_mu_se", "sigma_max"
    fixed = {k.replace("fixed_", "") for k in cfg["fixed_params"]
             if k.startswith("fixed_")}
    covered = free | fixed
    for p in _PARAM_ORDER:
        assert p in covered, f"{p} not in free or fixed for {model_name}"


@pytest.mark.parametrize("model_name", MODEL_ORDER)
def test_theta_ordering_is_canonical(model_name):
    """Free parameters must appear in _PARAM_ORDER order."""
    cfg = MODELS[model_name]
    labels = cfg["theta_labels"]
    indices = [_PARAM_ORDER.index(p) for p in labels]
    assert indices == sorted(indices), (
        f"{model_name} theta_labels not in canonical order: {labels}"
    )


@pytest.mark.parametrize("model_name", MODEL_ORDER)
def test_n_free_params_matches_name(model_name):
    cfg = MODELS[model_name]
    expected = int(model_name.replace("param", ""))
    assert len(cfg["theta_labels"]) == expected


@pytest.mark.parametrize("model_name", MODEL_ORDER)
def test_fixed_params_are_valid_kwargs(model_name):
    """All fixed_params keys must be valid ExoplanetSimulator.__init__ kwargs."""
    cfg = MODELS[model_name]
    valid_kwargs = {
        "sigma_max", "fixed_w0", "fixed_mu_se", "fixed_mu_sn",
        "fixed_sigma_se", "fixed_sigma_sn", "fixed_occ_rate",
    }
    for k in cfg["fixed_params"]:
        assert k in valid_kwargs, f"Invalid fixed_param key '{k}' in {model_name}"


@pytest.mark.parametrize("model_name", MODEL_ORDER)
def test_rp_bin_edges_are_sorted(model_name):
    edges = MODELS[model_name]["rp_bin_edges"]
    assert np.all(np.diff(edges) > 0)


# ── Integration: can instantiate ExoplanetSimulator with each config ──

@pytest.fixture(scope="module")
def completeness():
    rng = np.random.default_rng(42)
    return rng.uniform(0, 0.5, size=(N_STARS, N_PERIOD, N_RADIUS))


@pytest.fixture(scope="module")
def grid_arrays():
    c_pers = np.geomspace(10, 300, N_PERIOD)
    c_radii = np.geomspace(0.5, 4.0, N_RADIUS)
    return c_pers, c_radii


@pytest.mark.parametrize("model_name", MODEL_ORDER)
def test_simulator_accepts_config(model_name, completeness, grid_arrays):
    """ExoplanetSimulator can be instantiated and called with each config."""
    cfg = MODELS[model_name]
    c_pers, c_radii = grid_arrays

    sim = ExoplanetSimulator(
        N_STARS,
        completeness,
        c_radii,
        c_pers,
        cfg["rp_bin_edges"],
        **cfg["fixed_params"],
    )

    theta = np.random.uniform(cfg["prior_lower"], cfg["prior_upper"])
    context = np.packbits(np.ones(N_STARS, dtype=bool))
    planet_hist, avg_comp, std_comp, n_stars = sim(theta, context)

    n_bins = len(cfg["rp_bin_edges"]) - 1
    assert planet_hist.shape == (n_bins,)
    assert n_stars == N_STARS
