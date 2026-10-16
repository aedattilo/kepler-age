"""
Unit tests for ExoplanetSimulator.

These tests use only NumPy — no Keras or BayesFlow needed.
All tests run in milliseconds.
"""

import numpy as np
import pytest

from constants import N_PERIOD, N_RADIUS, N_RP_BINS, N_STARS
from sbiocc.exoplanet_simulator import ExoplanetSimulator


# ---------------------------------------------------------------------------
# Output shape tests
# ---------------------------------------------------------------------------


def test_output_shapes(sim, context, theta):
    planet_hist, avg_comp, std_comp, n_stars = sim(theta, context)

    assert planet_hist.shape == (N_RP_BINS,), f"Expected ({N_RP_BINS},), got {planet_hist.shape}"
    assert avg_comp.shape == (N_PERIOD, N_RADIUS), f"Expected ({N_PERIOD}, {N_RADIUS}), got {avg_comp.shape}"
    assert std_comp.shape == (N_PERIOD, N_RADIUS), f"Expected ({N_PERIOD}, {N_RADIUS}), got {std_comp.shape}"
    assert isinstance(int(n_stars), int), "n_stars should be castable to int"


def test_empty_histogram_shape(sim):
    empty = sim._empty_histogram()
    assert empty.shape == (N_RP_BINS,)
    assert np.all(empty == 0)


# ---------------------------------------------------------------------------
# Value range tests
# ---------------------------------------------------------------------------


def test_histogram_nonnegative(sim, context, theta):
    planet_hist, _, _, _ = sim(theta, context)
    assert np.all(planet_hist >= 0), "Planet histogram counts must be non-negative"


def test_avg_completeness_range(sim, context):
    avg_comp, std_comp = sim.avg_completeness(context)
    assert np.all(avg_comp >= 0), "Average completeness must be >= 0"
    assert np.all(avg_comp <= 1), "Average completeness must be <= 1"


def test_n_stars_matches_context(sim, context):
    """n_stars returned by the simulator must equal the number of selected stars."""
    _, _, _, n_stars = sim(np.array([1.3, 2.5, 0.8, 1.0]), context)
    expected = int(np.unpackbits(context, count=N_STARS).sum())
    assert int(n_stars) == expected, f"n_stars={n_stars} but context has {expected} True bits"


# ---------------------------------------------------------------------------
# Context encoding tests
# ---------------------------------------------------------------------------


def test_context_roundtrip():
    """packbits → unpackbits should recover the original boolean mask."""
    rng = np.random.default_rng(7)
    mask = rng.integers(0, 2, size=N_STARS).astype(bool)
    packed = np.packbits(mask)
    recovered = np.unpackbits(packed, count=N_STARS).astype(bool)
    np.testing.assert_array_equal(mask, recovered)


def test_get_pop_star_count(sim, context):
    """get_pop should return the correct number of stars and matching completeness shape."""
    c, n_stars, comp = sim.get_pop(context)
    assert n_stars == int(c.sum())
    assert comp.shape == (n_stars, N_PERIOD, N_RADIUS)


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


def test_single_star_doesnt_crash(sim, theta):
    """Simulator should handle a context with exactly 1 star."""
    mask = np.zeros(N_STARS, dtype=bool)
    mask[0] = True
    context_single = np.packbits(mask)
    planet_hist, avg_comp, std_comp, n_stars = sim(theta, context_single)
    assert planet_hist.shape == (N_RP_BINS,)
    assert int(n_stars) == 1


def test_all_stars_doesnt_crash(sim, theta):
    """Simulator should handle a full-population context."""
    mask = np.ones(N_STARS, dtype=bool)
    context_all = np.packbits(mask)
    planet_hist, avg_comp, std_comp, n_stars = sim(theta, context_all)
    assert planet_hist.shape == (N_RP_BINS,)
    assert int(n_stars) == N_STARS


# ---------------------------------------------------------------------------
# Determinism test
# ---------------------------------------------------------------------------


def test_deterministic_with_seed(sim, context, theta):
    """Same numpy seed should produce identical histograms."""
    np.random.seed(123)
    hist1, _, _, _ = sim(theta, context)
    np.random.seed(123)
    hist2, _, _, _ = sim(theta, context)
    np.testing.assert_array_equal(hist1, hist2)
