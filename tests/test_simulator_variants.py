"""
Tests for ExoplanetSimulatorGap and ExoplanetSimulatorSandbox.

Mirrors the structure of test_simulator.py but covers the two variant
simulators with their respective theta shapes and histogram sizes.
All tests are pure NumPy — no Keras or BayesFlow needed.
"""

import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from constants import N_PERIOD, N_RADIUS, N_STARS
from exoplanet_simulator import ExoplanetSimulator

N_RP_BINS_GAP = 2       # [1.0, 1.8, 4.0]
N_RP_BINS_SANDBOX = 16  # geomspace(1.0, 4.0, 17)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def completeness():
    rng = np.random.default_rng(42)
    data = rng.uniform(0, 1, size=(N_STARS, N_PERIOD, N_RADIUS))
    c_pers = np.geomspace(0.5, 500, N_PERIOD)
    c_radii = np.geomspace(0.5, 32, N_RADIUS)
    return data, c_pers, c_radii


@pytest.fixture(scope="module")
def context():
    rng = np.random.default_rng(0)
    mask = np.zeros(N_STARS, dtype=bool)
    mask[rng.choice(N_STARS, 50, replace=False)] = True
    return np.packbits(mask)


@pytest.fixture(scope="module")
def sim_gap(completeness):
    data, c_pers, c_radii = completeness
    rp_bin_edges = np.array([1.0, 1.8, 4.0])
    return ExoplanetSimulator(
        N_STARS,
        data,
        c_radii,
        c_pers,
        rp_bin_edges,
        sigma_max=0.10,
        fixed_mu_se=1.3,
        fixed_mu_sn=2.4,
        fixed_sigma_se=0.25,
        fixed_sigma_sn=0.5,
        fixed_occ_rate=1.0,
    )


@pytest.fixture(scope="module")
def sim_sandbox(completeness):
    data, c_pers, c_radii = completeness
    rp_bin_edges = np.geomspace(1.0, 4.0, N_RP_BINS_SANDBOX + 1)
    return ExoplanetSimulator(
        N_STARS,
        data,
        c_radii,
        c_pers,
        rp_bin_edges,
        sigma_max=0.10,
        fixed_w0=0.5,
        fixed_sigma_se=0.25,
        fixed_sigma_sn=0.5,
        fixed_occ_rate=1.0,
    )


@pytest.fixture
def theta_gap():
    return np.array([0.75])  # w0 only


@pytest.fixture
def theta_sandbox():
    return np.array([1.3, 2.4])  # mu_se, mu_sn


# ---------------------------------------------------------------------------
# Gap simulator tests
# ---------------------------------------------------------------------------


def test_gap_output_shapes(sim_gap, context, theta_gap):
    planet_hist, avg_comp, std_comp, n_stars = sim_gap(theta_gap, context)
    assert planet_hist.shape == (N_RP_BINS_GAP,)
    assert avg_comp.shape == (N_PERIOD, N_RADIUS)
    assert std_comp.shape == (N_PERIOD, N_RADIUS)
    assert isinstance(int(n_stars), int)


def test_gap_histogram_nonnegative(sim_gap, context, theta_gap):
    planet_hist, _, _, _ = sim_gap(theta_gap, context)
    assert np.all(planet_hist >= 0)


def test_gap_completeness_range(sim_gap, context):
    avg_comp, std_comp = sim_gap.avg_completeness(context)
    assert np.all(avg_comp >= 0)
    assert np.all(avg_comp <= 1)


def test_gap_n_stars_matches_context(sim_gap, context, theta_gap):
    _, _, _, n_stars = sim_gap(theta_gap, context)
    expected = int(np.unpackbits(context, count=N_STARS).sum())
    assert int(n_stars) == expected


def test_gap_w0_bounds(sim_gap, context):
    """Extreme w0 values (0.3 and 0.95) should not crash."""
    for w0 in [0.3, 0.95]:
        hist, _, _, _ = sim_gap(np.array([w0]), context)
        assert hist.shape == (N_RP_BINS_GAP,)
        assert np.all(hist >= 0)


def test_gap_single_star(sim_gap, theta_gap):
    mask = np.zeros(N_STARS, dtype=bool)
    mask[0] = True
    ctx = np.packbits(mask)
    hist, _, _, n_stars = sim_gap(theta_gap, ctx)
    assert hist.shape == (N_RP_BINS_GAP,)
    assert int(n_stars) == 1


def test_gap_all_stars(sim_gap, theta_gap):
    ctx = np.packbits(np.ones(N_STARS, dtype=bool))
    hist, _, _, n_stars = sim_gap(theta_gap, ctx)
    assert hist.shape == (N_RP_BINS_GAP,)
    assert int(n_stars) == N_STARS


def test_gap_deterministic(sim_gap, context, theta_gap):
    np.random.seed(7)
    hist1, _, _, _ = sim_gap(theta_gap, context)
    np.random.seed(7)
    hist2, _, _, _ = sim_gap(theta_gap, context)
    np.testing.assert_array_equal(hist1, hist2)


def test_gap_empty_histogram_shape(sim_gap):
    empty = sim_gap._empty_histogram()
    assert empty.shape == (N_RP_BINS_GAP,)
    assert np.all(empty == 0)


# ---------------------------------------------------------------------------
# Sandbox simulator tests
# ---------------------------------------------------------------------------


def test_sandbox_output_shapes(sim_sandbox, context, theta_sandbox):
    planet_hist, avg_comp, std_comp, n_stars = sim_sandbox(theta_sandbox, context)
    assert planet_hist.shape == (N_RP_BINS_SANDBOX,)
    assert avg_comp.shape == (N_PERIOD, N_RADIUS)
    assert std_comp.shape == (N_PERIOD, N_RADIUS)
    assert isinstance(int(n_stars), int)


def test_sandbox_histogram_nonnegative(sim_sandbox, context, theta_sandbox):
    planet_hist, _, _, _ = sim_sandbox(theta_sandbox, context)
    assert np.all(planet_hist >= 0)


def test_sandbox_completeness_range(sim_sandbox, context):
    avg_comp, std_comp = sim_sandbox.avg_completeness(context)
    assert np.all(avg_comp >= 0)
    assert np.all(avg_comp <= 1)


def test_sandbox_n_stars_matches_context(sim_sandbox, context, theta_sandbox):
    _, _, _, n_stars = sim_sandbox(theta_sandbox, context)
    expected = int(np.unpackbits(context, count=N_STARS).sum())
    assert int(n_stars) == expected


def test_sandbox_prior_bounds(sim_sandbox, context):
    """Corner theta values within the sandbox prior should not crash."""
    for mu_se, mu_sn in [(1.0, 2.2), (1.5, 3.0)]:
        hist, _, _, _ = sim_sandbox(np.array([mu_se, mu_sn]), context)
        assert hist.shape == (N_RP_BINS_SANDBOX,)
        assert np.all(hist >= 0)


def test_sandbox_single_star(sim_sandbox, theta_sandbox):
    mask = np.zeros(N_STARS, dtype=bool)
    mask[0] = True
    ctx = np.packbits(mask)
    hist, _, _, n_stars = sim_sandbox(theta_sandbox, ctx)
    assert hist.shape == (N_RP_BINS_SANDBOX,)
    assert int(n_stars) == 1


def test_sandbox_all_stars(sim_sandbox, theta_sandbox):
    ctx = np.packbits(np.ones(N_STARS, dtype=bool))
    hist, _, _, n_stars = sim_sandbox(theta_sandbox, ctx)
    assert hist.shape == (N_RP_BINS_SANDBOX,)
    assert int(n_stars) == N_STARS


def test_sandbox_deterministic(sim_sandbox, context, theta_sandbox):
    np.random.seed(7)
    hist1, _, _, _ = sim_sandbox(theta_sandbox, context)
    np.random.seed(7)
    hist2, _, _, _ = sim_sandbox(theta_sandbox, context)
    np.testing.assert_array_equal(hist1, hist2)


def test_sandbox_empty_histogram_shape(sim_sandbox):
    empty = sim_sandbox._empty_histogram()
    assert empty.shape == (N_RP_BINS_SANDBOX,)
    assert np.all(empty == 0)
