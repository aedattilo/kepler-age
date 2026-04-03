"""
Integration tests for SummaryEncoder (requires Keras/TensorFlow).

These tests are marked @pytest.mark.slow and are excluded from `make test`.
Run them with `make test-slow` or `pytest -m slow`.
"""

import os

import numpy as np
import pytest

# Set backend before any keras/bayesflow import
if "KERAS_BACKEND" not in os.environ:
    os.environ["KERAS_BACKEND"] = "tensorflow"

from constants import N_PERIOD, N_RADIUS, N_RP_BINS, N_STARS

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def encoder():
    """Build a SummaryEncoder with the same config used in occ_model.py."""
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from summary_network import SummaryEncoder

    rp_bin_edges = np.geomspace(1.0, 4.0, N_RP_BINS + 1)
    comp_rad_bins = np.geomspace(0.5, 32, N_RADIUS)
    comp_shape = (N_PERIOD, N_RADIUS)
    context_shape = N_STARS // 8

    return SummaryEncoder(
        planet_rad_bins=rp_bin_edges,
        comp_rad_bins=comp_rad_bins,
        planet_shape=N_RP_BINS,
        comp_shape=comp_shape,
        context_shape=context_shape,
        output_dim=16,
    )


@pytest.fixture(scope="module")
def synthetic_summary_variables():
    """
    Build a batch of synthetic summary_variables tensors.
    Shape: (batch, planet_size + 2*comp_size + 1 + context_bytes)
    """
    import tensorflow as tf

    rng = np.random.default_rng(99)
    batch = 4
    planet_size = N_RP_BINS
    comp_size = N_PERIOD * N_RADIUS
    context_bytes = N_STARS // 8
    total = planet_size + 2 * comp_size + 2 + context_bytes  # +2 for n_stars and n_planets

    data = rng.uniform(0, 1, size=(batch, total)).astype(np.float32)
    # Ensure the planet histogram slice is non-negative integers
    data[:, :planet_size] = np.abs(np.round(data[:, :planet_size] * 10))
    return tf.constant(data)


# ---------------------------------------------------------------------------
# Forward pass tests
# ---------------------------------------------------------------------------


def test_output_shape(encoder, synthetic_summary_variables):
    output = encoder(synthetic_summary_variables, training=False)
    batch = synthetic_summary_variables.shape[0]
    assert output.shape == (batch, 16), f"Expected ({batch}, 16), got {output.shape}"


def test_output_finite(encoder, synthetic_summary_variables):
    import tensorflow as tf

    output = encoder(synthetic_summary_variables, training=False)
    assert tf.reduce_all(tf.math.is_finite(output)).numpy(), "Output contains NaN or Inf"


# ---------------------------------------------------------------------------
# resample_to_bins tests
# ---------------------------------------------------------------------------


def test_resample_to_bins_shape(encoder):
    import tensorflow as tf

    rng = np.random.default_rng(1)
    batch = 3
    comp = tf.constant(rng.uniform(0, 1, size=(batch, N_RADIUS)).astype(np.float32))
    comp_bins = np.geomspace(0.5, 32, N_RADIUS)
    target_bins = np.geomspace(1.0, 4.0, N_RP_BINS + 1)

    result = encoder.resample_to_bins(comp, comp_bins, target_bins)
    assert result.shape == (batch, N_RP_BINS), f"Expected ({batch}, {N_RP_BINS}), got {result.shape}"


def test_resample_to_bins_nonnegative(encoder):
    import tensorflow as tf

    rng = np.random.default_rng(2)
    batch = 3
    comp = tf.constant(rng.uniform(0, 1, size=(batch, N_RADIUS)).astype(np.float32))
    comp_bins = np.geomspace(0.5, 32, N_RADIUS)
    target_bins = np.geomspace(1.0, 4.0, N_RP_BINS + 1)

    result = encoder.resample_to_bins(comp, comp_bins, target_bins)
    assert tf.reduce_all(result >= 0).numpy(), "Resampled completeness has negative values"
