"""
Shared fixtures for all tests.

All fixtures use synthetic data so no real FITS files are needed.
Using 128 stars so that packbits/unpackbits is byte-aligned (128 / 8 = 16 bytes).
"""

import os
import sys

import numpy as np
import pytest

# Allow importing from parent directory and from tests/ directory
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.dirname(__file__))

from constants import N_PERIOD, N_RADIUS, N_RP_BINS, N_STARS
from exoplanet_simulator import ExoplanetSimulator


@pytest.fixture(scope="session")
def completeness_data():
    rng = np.random.default_rng(42)
    completeness = rng.uniform(0, 1, size=(N_STARS, N_PERIOD, N_RADIUS))
    c_pers = np.geomspace(0.5, 500, N_PERIOD)
    c_radii = np.geomspace(0.5, 32, N_RADIUS)
    rp_bin_edges = np.geomspace(1.0, 4.0, N_RP_BINS + 1)
    return completeness, c_pers, c_radii, rp_bin_edges


@pytest.fixture(scope="session")
def sim(completeness_data):
    completeness, c_pers, c_radii, rp_bin_edges = completeness_data
    return ExoplanetSimulator(
        N_STARS,
        completeness,
        c_radii,
        c_pers,
        rp_bin_edges,
        fixed_w0=0.5,
        fixed_occ_rate=1.0,
    )


@pytest.fixture(scope="session")
def context():
    """Packed-bit context mask selecting 50 of the 128 stars."""
    rng = np.random.default_rng(0)
    mask = np.zeros(N_STARS, dtype=bool)
    idx = rng.choice(N_STARS, 50, replace=False)
    mask[idx] = True
    return np.packbits(mask)


@pytest.fixture
def theta():
    """A physically reasonable parameter vector: [mu_se, mu_sn, sigma_se, sigma_sn]."""
    return np.array([1.3, 2.5, 0.8, 1.0])
