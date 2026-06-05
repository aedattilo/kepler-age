"""
Tests for summary_network.py (backend-agnostic keras.ops version).

Checks:
  - Output shapes are correct for each network class
  - Outputs are finite and within tanh range [-1, 1]
  - Outputs are deterministic (same result on repeated calls with same weights)
  - Forward pass timing (use -s flag to print results)

For cross-backend speed comparison run this file under each backend:
    KERAS_BACKEND=tensorflow pytest tests/test_jax_comparison.py -v -s -m slow
    KERAS_BACKEND=jax         pytest tests/test_jax_comparison.py -v -s -m slow
"""

import os
import sys
import time

import numpy as np
import pytest

if "KERAS_BACKEND" not in os.environ:
    os.environ["KERAS_BACKEND"] = "tensorflow"

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from constants import N_PERIOD, N_RADIUS, N_RP_BINS

pytestmark = pytest.mark.slow

COMP_SHAPE = (N_PERIOD, N_RADIUS)
COMP_SIZE = N_PERIOD * N_RADIUS
BATCH = 32
N_WARMUP = 3
N_TIMED = 20


def _make_inputs(batch, planet_size, seed=42):
    rng = np.random.default_rng(seed)
    total = planet_size + 2 * COMP_SIZE + 2
    data = rng.uniform(0.0, 1.0, size=(batch, total)).astype(np.float32)
    data[:, :planet_size] = np.abs(np.round(rng.uniform(0, 10, size=(batch, planet_size))))
    data[:, -2] = rng.integers(1000, 90000, size=batch).astype(np.float32)
    data[:, -1] = rng.integers(0, 3000, size=batch).astype(np.float32)
    data[:, planet_size : planet_size + 2 * COMP_SIZE] = rng.uniform(
        0.01, 1.0, size=(batch, 2 * COMP_SIZE)
    ).astype(np.float32)
    return data


def _time_forward(net, inputs, n_warmup=N_WARMUP, n_timed=N_TIMED):
    for _ in range(n_warmup):
        net(inputs)
    t0 = time.perf_counter()
    for _ in range(n_timed):
        net(inputs)
    return (time.perf_counter() - t0) / n_timed * 1000  # ms per call


@pytest.fixture(scope="module")
def rp_bin_edges():
    return np.geomspace(1.0, 4.0, N_RP_BINS + 1)


@pytest.fixture(scope="module")
def gap_bin_edges():
    return np.array([1.0, 1.8, 4.0])


@pytest.fixture(scope="module")
def comp_rad_bins():
    return np.linspace(0.5, 4.5, N_RADIUS + 1)


# ---------------------------------------------------------------------------
# SummaryEncoderDense
# ---------------------------------------------------------------------------

class TestSummaryEncoderDense:

    def test_output_shape(self, rp_bin_edges, comp_rad_bins):
        from summary_network import SummaryEncoderDense
        net = SummaryEncoderDense(
            planet_rad_bins=rp_bin_edges, comp_rad_bins=comp_rad_bins,
            planet_shape=N_RP_BINS, comp_shape=COMP_SHAPE, output_dim=64,
        )
        out = net(_make_inputs(BATCH, N_RP_BINS))
        assert out.shape == (BATCH, 64)

    def test_output_valid(self, rp_bin_edges, comp_rad_bins):
        from summary_network import SummaryEncoderDense
        net = SummaryEncoderDense(
            planet_rad_bins=rp_bin_edges, comp_rad_bins=comp_rad_bins,
            planet_shape=N_RP_BINS, comp_shape=COMP_SHAPE, output_dim=64,
        )
        out = np.array(net(_make_inputs(BATCH, N_RP_BINS)))
        assert np.all(np.isfinite(out)), "Output contains NaN or Inf"
        assert np.all(np.abs(out) <= 1.0 + 1e-5), "tanh output outside [-1, 1]"

    def test_deterministic(self, rp_bin_edges, comp_rad_bins):
        from summary_network import SummaryEncoderDense
        net = SummaryEncoderDense(
            planet_rad_bins=rp_bin_edges, comp_rad_bins=comp_rad_bins,
            planet_shape=N_RP_BINS, comp_shape=COMP_SHAPE, output_dim=64,
        )
        x = _make_inputs(BATCH, N_RP_BINS)
        out1 = np.array(net(x, training=False))
        out2 = np.array(net(x, training=False))
        np.testing.assert_array_equal(out1, out2)

    def test_timing(self, rp_bin_edges, comp_rad_bins, capsys):
        from summary_network import SummaryEncoderDense
        net = SummaryEncoderDense(
            planet_rad_bins=rp_bin_edges, comp_rad_bins=comp_rad_bins,
            planet_shape=N_RP_BINS, comp_shape=COMP_SHAPE, output_dim=64,
        )
        x = _make_inputs(BATCH, N_RP_BINS)
        net(x)  # build
        ms = _time_forward(net, x)
        with capsys.disabled():
            print(
                f"\n  SummaryEncoderDense forward pass"
                f" (batch={BATCH}, n={N_TIMED}, backend={os.environ.get('KERAS_BACKEND')}):"
                f" {ms:.2f} ms/call"
            )


# ---------------------------------------------------------------------------
# SummaryEncoderGap
# ---------------------------------------------------------------------------

class TestSummaryEncoderGap:

    def test_output_shape(self, gap_bin_edges, comp_rad_bins):
        from summary_network import SummaryEncoderGap
        net = SummaryEncoderGap(
            planet_rad_bins=gap_bin_edges, comp_rad_bins=comp_rad_bins,
            planet_shape=2, comp_shape=COMP_SHAPE, output_dim=16,
        )
        out = net(_make_inputs(BATCH, 2))
        assert out.shape == (BATCH, 16)

    def test_output_valid(self, gap_bin_edges, comp_rad_bins):
        from summary_network import SummaryEncoderGap
        net = SummaryEncoderGap(
            planet_rad_bins=gap_bin_edges, comp_rad_bins=comp_rad_bins,
            planet_shape=2, comp_shape=COMP_SHAPE, output_dim=16,
        )
        out = np.array(net(_make_inputs(BATCH, 2)))
        assert np.all(np.isfinite(out)), "Output contains NaN or Inf"
        assert np.all(np.abs(out) <= 1.0 + 1e-5), "tanh output outside [-1, 1]"


# ---------------------------------------------------------------------------
# SummaryEncoder (Conv1D)
# ---------------------------------------------------------------------------

class TestSummaryEncoder:

    def test_output_shape(self, rp_bin_edges, comp_rad_bins):
        from summary_network import SummaryEncoder
        net = SummaryEncoder(
            planet_rad_bins=rp_bin_edges, comp_rad_bins=comp_rad_bins,
            planet_shape=N_RP_BINS, comp_shape=COMP_SHAPE, output_dim=64,
        )
        out = net(_make_inputs(BATCH, N_RP_BINS))
        assert out.shape == (BATCH, 64)

    def test_output_valid(self, rp_bin_edges, comp_rad_bins):
        from summary_network import SummaryEncoder
        net = SummaryEncoder(
            planet_rad_bins=rp_bin_edges, comp_rad_bins=comp_rad_bins,
            planet_shape=N_RP_BINS, comp_shape=COMP_SHAPE, output_dim=64,
        )
        out = np.array(net(_make_inputs(BATCH, N_RP_BINS)))
        assert np.all(np.isfinite(out)), "Output contains NaN or Inf"
        assert np.all(np.abs(out) <= 1.0 + 1e-5), "tanh output outside [-1, 1]"
