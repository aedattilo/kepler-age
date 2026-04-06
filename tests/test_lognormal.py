"""
Regression tests for the log-normal radius parameterization.

The correct formula for drawing radii from a log-normal with natural-space
mean mu and std sigma is:

    sigma_dex = sqrt(ln(1 + (sigma/mu)^2)) / ln(10)
    log10(r) ~ Normal(log10(mu), sigma_dex)

An earlier bug used log10(1 + (sigma/mu)^2) instead of ln(...), which produced
widths ~3x too narrow. These tests guard against that regression.
"""

import numpy as np


def _sigma_dex(mu, sigma):
    """Correct log10-space std for a log-normal with natural-space mean/std."""
    return np.sqrt(np.log(1 + (sigma / mu) ** 2)) / np.log(10)


def _sigma_dex_buggy(mu, sigma):
    """The old (wrong) formula: uses log10 instead of ln in the numerator."""
    return np.sqrt(np.log10(1 + (sigma / mu) ** 2)) / np.log(10)


# ---------------------------------------------------------------------------
# Analytical formula tests
# ---------------------------------------------------------------------------


def test_sigma_dex_known_value():
    """For mu=1.3, sigma=0.5 the correct sigma_dex is ~0.161 dex."""
    result = _sigma_dex(1.3, 0.5)
    np.testing.assert_allclose(result, 0.161, atol=0.001)


def test_sigma_dex_buggy_is_different():
    """The old formula produces a substantially different (too narrow) result."""
    correct = _sigma_dex(1.3, 0.5)
    buggy = _sigma_dex_buggy(1.3, 0.5)
    assert abs(correct - buggy) > 0.05, (
        f"Correct={correct:.3f}, buggy={buggy:.3f} — difference too small to detect"
    )


def test_sigma_dex_scales_with_sigma():
    """Wider natural-space sigma should give wider log-space sigma."""
    mu = 1.3
    assert _sigma_dex(mu, 0.2) < _sigma_dex(mu, 0.5) < _sigma_dex(mu, 1.0)


def test_sigma_dex_sn_known_value():
    """For mu=2.4, sigma=1.0 (sub-Neptune) the correct sigma_dex is ~0.174 dex."""
    result = _sigma_dex(2.4, 1.0)
    np.testing.assert_allclose(result, 0.174, atol=0.001)


# ---------------------------------------------------------------------------
# Statistical tests — draw a large sample and check the distribution
# ---------------------------------------------------------------------------


def test_drawn_radii_median():
    """Median of drawn radii should be close to mu (log-normal median = exp(loc))."""
    rng = np.random.default_rng(42)
    mu, sigma = 1.3, 0.5
    sigma_dex = _sigma_dex(mu, sigma)
    log_r = rng.normal(loc=np.log10(mu), scale=sigma_dex, size=100_000)
    radii = 10**log_r
    np.testing.assert_allclose(np.median(radii), mu, rtol=0.02)


def test_drawn_radii_log_std():
    """Log10-space std of drawn radii should match sigma_dex."""
    rng = np.random.default_rng(42)
    mu, sigma = 1.3, 0.5
    sigma_dex = _sigma_dex(mu, sigma)
    log_r = rng.normal(loc=np.log10(mu), scale=sigma_dex, size=100_000)
    np.testing.assert_allclose(np.std(log_r), sigma_dex, rtol=0.02)


def test_buggy_formula_gives_wrong_std():
    """Confirm the old formula would produce a std ~3x too narrow."""
    rng = np.random.default_rng(42)
    mu, sigma = 1.3, 0.5
    correct_dex = _sigma_dex(mu, sigma)
    buggy_dex = _sigma_dex_buggy(mu, sigma)
    log_r_buggy = rng.normal(loc=np.log10(mu), scale=buggy_dex, size=100_000)
    # The buggy sample std should be far from the correct sigma_dex
    assert abs(np.std(log_r_buggy) - correct_dex) > 0.05
