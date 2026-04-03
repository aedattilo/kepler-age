"""
Tests that verify what data goes into the SummaryEncoder.

The BayesFlow adapter concatenates:
    ["x_planets", "x_comp", "x_comp_std", "n_stars", "n_planets", "context"]
into a single "summary_variables" tensor.

SummaryEncoder.call() then slices it back out as:
    summary_variables[:planet_size]              → x_planets
    summary_variables[planet_size:i_end]         → x_comp       (i_end = planet_size + comp_size)
    summary_variables[i_end:j_end]               → x_comp_std   (j_end = i_end + comp_size)
    summary_variables[j_end:j_end+1]             → n_stars
    summary_variables[j_end+1:j_end+2]           → n_planets
    summary_variables[j_end+2:]                  → context (packed bits, currently unused by network)

These tests verify that the slicing math is correct and that values are physically reasonable.
"""

import numpy as np
import pytest

from constants import N_PERIOD, N_RADIUS, N_RP_BINS, N_STARS


def _build_summary_variables(sim, context, theta):
    """
    Replicate what the BayesFlow adapter does: run the simulator and
    concatenate outputs in adapter order.
    """
    planet_hist, avg_comp, std_comp, n_stars = sim(theta, context)
    n_planets = int(planet_hist.sum())
    summary_vars = np.concatenate(
        [
            planet_hist.flatten(),
            avg_comp.flatten(),
            std_comp.flatten(),
            np.array([n_stars], dtype=float),
            np.array([n_planets], dtype=float),
            context.flatten().astype(float),
        ]
    )
    return summary_vars, planet_hist, avg_comp, std_comp, n_stars, n_planets


# ---------------------------------------------------------------------------
# Shape tests — verify what comes out of the simulator matches expected dims
# ---------------------------------------------------------------------------


def test_x_planets_shape(sim, context, theta):
    planet_hist, _, _, _ = sim(theta, context)
    assert planet_hist.flatten().shape == (N_RP_BINS,)


def test_x_comp_shape(sim, context, theta):
    _, avg_comp, _, _ = sim(theta, context)
    assert avg_comp.flatten().shape == (N_PERIOD * N_RADIUS,)


def test_x_comp_std_shape(sim, context, theta):
    _, _, std_comp, _ = sim(theta, context)
    assert std_comp.flatten().shape == (N_PERIOD * N_RADIUS,)


def test_n_stars_positive(sim, context, theta):
    _, _, _, n_stars = sim(theta, context)
    assert int(n_stars) > 0, "n_stars must be positive"


def test_context_bytes(context):
    """Context should be N_STARS / 8 bytes (128 stars → 16 bytes)."""
    assert context.shape == (N_STARS // 8,)


# ---------------------------------------------------------------------------
# Value range tests
# ---------------------------------------------------------------------------


def test_x_planets_nonnegative(sim, context, theta):
    planet_hist, _, _, _ = sim(theta, context)
    assert np.all(planet_hist >= 0), "Planet counts must be non-negative"


def test_x_comp_in_unit_interval(sim, context, theta):
    _, avg_comp, _, _ = sim(theta, context)
    assert np.all(avg_comp >= 0), "Completeness must be >= 0"
    assert np.all(avg_comp <= 1), "Completeness must be <= 1"


def test_n_planets_nonnegative(sim, context, theta):
    planet_hist, _, _, _ = sim(theta, context)
    assert int(planet_hist.sum()) >= 0


# ---------------------------------------------------------------------------
# Slicing correctness test — the most important test in this file
# ---------------------------------------------------------------------------


def test_summary_variables_slicing(sim, context, theta):
    """
    Verify that the slice indices used in SummaryEncoder.call() correctly
    recover each component from the concatenated summary_variables tensor.

    This test makes the data flow into the network explicit and testable.
    """
    summary_vars, planet_hist, avg_comp, std_comp, n_stars, n_planets = (
        _build_summary_variables(sim, context, theta)
    )

    planet_size = N_RP_BINS
    comp_size = N_PERIOD * N_RADIUS
    i_end = planet_size + comp_size
    j_end = i_end + comp_size

    # Slice 1: planet histogram
    np.testing.assert_allclose(
        summary_vars[:planet_size],
        planet_hist.flatten(),
        err_msg="x_planets slice does not match simulator output",
    )

    # Slice 2: average completeness
    np.testing.assert_allclose(
        summary_vars[planet_size:i_end],
        avg_comp.flatten(),
        err_msg="x_comp slice does not match simulator output",
    )

    # Slice 3: completeness std
    np.testing.assert_allclose(
        summary_vars[i_end:j_end],
        std_comp.flatten(),
        err_msg="x_comp_std slice does not match simulator output",
    )

    # Slice 4: n_stars
    assert summary_vars[j_end] == float(n_stars), (
        f"n_stars slice: expected {n_stars}, got {summary_vars[j_end]}"
    )

    # Slice 5: n_planets
    assert summary_vars[j_end + 1] == float(n_planets), (
        f"n_planets slice: expected {n_planets}, got {summary_vars[j_end + 1]}"
    )

    # Slice 6: context (remaining bytes)
    np.testing.assert_array_equal(
        summary_vars[j_end + 2 :].astype(np.uint8),
        context.flatten(),
        err_msg="context slice does not match original packed context",
    )


def test_total_summary_variable_length(sim, context, theta):
    """Total length of summary_variables matches expected dimensions."""
    summary_vars, _, _, _, _, _ = _build_summary_variables(sim, context, theta)
    expected_len = N_RP_BINS + 2 * (N_PERIOD * N_RADIUS) + 2 + len(context)  # +2 for n_stars, n_planets
    assert len(summary_vars) == expected_len, (
        f"Expected {expected_len} elements, got {len(summary_vars)}"
    )
