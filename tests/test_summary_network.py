"""
Integration tests for SummaryEncoder, SummaryEncoderDense, and SummaryEncoderGap.

All tests are marked @pytest.mark.slow (require Keras/TensorFlow).
Run with `make test-slow` or `pytest -m slow`.
"""

import os
import sys

import numpy as np
import pytest

if "KERAS_BACKEND" not in os.environ:
    os.environ["KERAS_BACKEND"] = "tensorflow"

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from constants import N_PERIOD, N_RADIUS, N_RP_BINS, N_STARS

pytestmark = pytest.mark.slow

N_RP_BINS_GAP = 2
COMP_SHAPE = (N_PERIOD, N_RADIUS)
COMP_SIZE = N_PERIOD * N_RADIUS


def _make_summary_vars(batch, planet_size):
    """Synthetic summary_variables of shape (batch, planet_size + 2*comp_size + 2)."""
    import tensorflow as tf

    rng = np.random.default_rng(99)
    total = planet_size + 2 * COMP_SIZE + 2
    data = rng.uniform(0, 1, size=(batch, total)).astype(np.float32)
    data[:, :planet_size] = np.abs(np.round(data[:, :planet_size] * 10))
    return tf.constant(data)


# ---------------------------------------------------------------------------
# SummaryEncoder (Conv1D, legacy)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def encoder_conv():
    from summary_network import SummaryEncoder

    rp_bin_edges = np.geomspace(1.0, 4.0, N_RP_BINS + 1)
    comp_rad_bins = np.geomspace(0.5, 32, N_RADIUS)
    return SummaryEncoder(
        planet_rad_bins=rp_bin_edges,
        comp_rad_bins=comp_rad_bins,
        planet_shape=N_RP_BINS,
        comp_shape=COMP_SHAPE,
        output_dim=16,
    )


def test_conv_output_shape(encoder_conv):
    sv = _make_summary_vars(batch=4, planet_size=N_RP_BINS)
    out = encoder_conv(sv, training=False)
    assert out.shape == (4, 16)


def test_conv_output_finite(encoder_conv):
    import tensorflow as tf

    sv = _make_summary_vars(batch=4, planet_size=N_RP_BINS)
    out = encoder_conv(sv, training=False)
    assert tf.reduce_all(tf.math.is_finite(out)).numpy()


def test_conv_resample_shape(encoder_conv):
    import tensorflow as tf

    rng = np.random.default_rng(1)
    comp = tf.constant(rng.uniform(0, 1, size=(3, N_RADIUS)).astype(np.float32))
    result = encoder_conv.resample_to_bins(
        comp,
        np.geomspace(0.5, 32, N_RADIUS),
        np.geomspace(1.0, 4.0, N_RP_BINS + 1),
    )
    assert result.shape == (3, N_RP_BINS)


def test_conv_resample_nonnegative(encoder_conv):
    import tensorflow as tf

    rng = np.random.default_rng(2)
    comp = tf.constant(rng.uniform(0, 1, size=(3, N_RADIUS)).astype(np.float32))
    result = encoder_conv.resample_to_bins(
        comp,
        np.geomspace(0.5, 32, N_RADIUS),
        np.geomspace(1.0, 4.0, N_RP_BINS + 1),
    )
    assert tf.reduce_all(result >= 0).numpy()


# ---------------------------------------------------------------------------
# SummaryEncoderDense (sandbox model)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def encoder_dense():
    from summary_network import SummaryEncoderDense

    rp_bin_edges = np.geomspace(1.0, 4.0, N_RP_BINS + 1)
    comp_rad_bins = np.geomspace(0.5, 32, N_RADIUS)
    return SummaryEncoderDense(
        planet_rad_bins=rp_bin_edges,
        comp_rad_bins=comp_rad_bins,
        planet_shape=N_RP_BINS,
        comp_shape=COMP_SHAPE,
        output_dim=32,
    )


def test_dense_output_shape(encoder_dense):
    sv = _make_summary_vars(batch=4, planet_size=N_RP_BINS)
    out = encoder_dense(sv, training=False)
    assert out.shape == (4, 32)


def test_dense_output_finite(encoder_dense):
    import tensorflow as tf

    sv = _make_summary_vars(batch=4, planet_size=N_RP_BINS)
    out = encoder_dense(sv, training=False)
    assert tf.reduce_all(tf.math.is_finite(out)).numpy()


def test_dense_output_in_tanh_range(encoder_dense):
    """Final activation is tanh so all outputs should be in (-1, 1)."""
    import tensorflow as tf

    sv = _make_summary_vars(batch=8, planet_size=N_RP_BINS)
    out = encoder_dense(sv, training=False)
    assert tf.reduce_all(out > -1).numpy()
    assert tf.reduce_all(out < 1).numpy()


def test_dense_zero_planets_finite(encoder_dense):
    """All-zero planet histogram (no detections) should not produce NaN."""
    import tensorflow as tf

    sv = _make_summary_vars(batch=2, planet_size=N_RP_BINS).numpy()
    sv[:, :N_RP_BINS] = 0.0  # zero out planet counts
    out = encoder_dense(tf.constant(sv), training=False)
    assert tf.reduce_all(tf.math.is_finite(out)).numpy()


def test_dense_resample_shape(encoder_dense):
    import tensorflow as tf

    rng = np.random.default_rng(1)
    comp = tf.constant(rng.uniform(0, 1, size=(3, N_RADIUS)).astype(np.float32))
    result = encoder_dense.resample_to_bins(
        comp,
        np.geomspace(0.5, 32, N_RADIUS),
        np.geomspace(1.0, 4.0, N_RP_BINS + 1),
    )
    assert result.shape == (3, N_RP_BINS)


# ---------------------------------------------------------------------------
# SummaryEncoderGap (gap model — 2-bin histogram)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def encoder_gap():
    from summary_network import SummaryEncoderGap

    rp_bin_edges = np.array([1.0, 1.8, 4.0])
    comp_rad_bins = np.geomspace(0.5, 32, N_RADIUS)
    return SummaryEncoderGap(
        planet_rad_bins=rp_bin_edges,
        comp_rad_bins=comp_rad_bins,
        planet_shape=N_RP_BINS_GAP,
        comp_shape=COMP_SHAPE,
        output_dim=16,
    )


def test_gap_output_shape(encoder_gap):
    sv = _make_summary_vars(batch=4, planet_size=N_RP_BINS_GAP)
    out = encoder_gap(sv, training=False)
    assert out.shape == (4, 16)


def test_gap_output_finite(encoder_gap):
    import tensorflow as tf

    sv = _make_summary_vars(batch=4, planet_size=N_RP_BINS_GAP)
    out = encoder_gap(sv, training=False)
    assert tf.reduce_all(tf.math.is_finite(out)).numpy()


def test_gap_output_in_tanh_range(encoder_gap):
    import tensorflow as tf

    sv = _make_summary_vars(batch=8, planet_size=N_RP_BINS_GAP)
    out = encoder_gap(sv, training=False)
    assert tf.reduce_all(out > -1).numpy()
    assert tf.reduce_all(out < 1).numpy()


def test_gap_zero_planets_finite(encoder_gap):
    """Zero detections in both bins should not produce NaN (tests idem division guard)."""
    import tensorflow as tf

    sv = _make_summary_vars(batch=2, planet_size=N_RP_BINS_GAP).numpy()
    sv[:, :N_RP_BINS_GAP] = 0.0
    out = encoder_gap(tf.constant(sv), training=False)
    assert tf.reduce_all(tf.math.is_finite(out)).numpy()


def test_gap_near_zero_completeness_finite(encoder_gap):
    """Near-zero completeness in the gap bins should not produce NaN."""
    import tensorflow as tf

    sv = _make_summary_vars(batch=2, planet_size=N_RP_BINS_GAP).numpy()
    # Zero out completeness entries
    planet_size = N_RP_BINS_GAP
    sv[:, planet_size : planet_size + COMP_SIZE] = 1e-9
    out = encoder_gap(tf.constant(sv), training=False)
    assert tf.reduce_all(tf.math.is_finite(out)).numpy()


def test_gap_resample_shape(encoder_gap):
    import tensorflow as tf

    rng = np.random.default_rng(1)
    comp = tf.constant(rng.uniform(0, 1, size=(3, N_RADIUS)).astype(np.float32))
    result = encoder_gap.resample_to_bins(
        comp,
        np.geomspace(0.5, 32, N_RADIUS),
        np.array([1.0, 1.8, 4.0]),
    )
    assert result.shape == (3, N_RP_BINS_GAP)
