"""
Cross-validation tests for Julia (simulate_training.jl) vs Python (ExoplanetSimulator).

Tests are in two groups:

1. Pure-Python unit tests that verify the *logic* Julia must match:
   - digitize_clamp equivalence with np.digitize + np.clip
   - comp_flat C-order reshape (permutedims(comp, (1,3,2)) before reshape)
   - avg completeness via matmul

2. Integration tests (require Julia + packages) that run both simulators
   on identical inputs and compare outputs statistically.
   Marked with @pytest.mark.slow — skip with `pytest -m "not slow"`.
"""

import json
import os
import shutil
import subprocess
import tempfile

import numpy as np
import pytest

from constants import N_PERIOD, N_RADIUS, N_RP_BINS, N_STARS
from sbiocc.exoplanet_simulator import ExoplanetSimulator


# ── Check if Julia is available ──────────────────────────────────────────────

def _julia_available():
    try:
        result = subprocess.run(
            ["julia", "-e", "using FITSIO; using JSON; using Sobol; using NPZ"],
            capture_output=True, timeout=60,
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


HAS_JULIA = _julia_available()


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Pure-Python unit tests for Julia-equivalent logic
# ═══════════════════════════════════════════════════════════════════════════════


class TestDigitizeClamp:
    """Verify that Julia's digitize_clamp matches np.digitize + np.clip."""

    def _python_digitize_clamp(self, val, edges, n_bins):
        """Python equivalent of Julia digitize_clamp (returns 1-indexed)."""
        # np.digitize with right=False (default) = searchsorted(side='right')
        idx = np.digitize(val, edges)
        idx = np.clip(idx, 0, n_bins - 1)
        return idx + 1  # convert to 1-indexed

    def _julia_digitize_clamp(self, val, edges, n_bins):
        """Pure-Python reimplementation of Julia's searchsortedlast + 1."""
        # searchsortedlast: last index where edges[i] <= val (1-indexed)
        # In Python: np.searchsorted(edges, val, side='right') gives the same
        # as searchsortedlast + 1 (0-indexed), so searchsortedlast = that - 1.
        ssl = int(np.searchsorted(edges, val, side='right')) - 1  # 0-indexed
        ssl_1indexed = ssl + 1  # convert to Julia 1-indexed
        return max(1, min(ssl_1indexed + 1, n_bins))  # clamp(ssl+1, 1, n_bins)

    @pytest.mark.parametrize("edges", [
        np.geomspace(0.5, 32, 15),
        np.geomspace(0.5, 500, 15),
        np.geomspace(1.0, 4.0, 17),
        np.array([1.0, 1.8, 4.0]),
    ])
    def test_matches_across_range(self, edges):
        n_bins = len(edges)
        test_vals = np.concatenate([
            [edges[0] * 0.5],          # below range
            [edges[-1] * 2.0],         # above range
            edges,                      # on bin edges
            (edges[:-1] + edges[1:]) / 2,  # midpoints
            np.linspace(edges[0], edges[-1], 100),  # dense sweep
        ])
        for val in test_vals:
            py = self._python_digitize_clamp(val, edges, n_bins)
            jl = self._julia_digitize_clamp(val, edges, n_bins)
            assert py == jl, (
                f"Mismatch for val={val}: python={py}, julia={jl}, edges={edges[:3]}..."
            )

    def test_histogram_binning(self):
        """Histogram bin assignment: searchsortedlast on rp_bin_edges."""
        rp_bin_edges = np.geomspace(1.0, 4.0, N_RP_BINS + 1)
        n_rp_bins = len(rp_bin_edges) - 1
        test_vals = np.concatenate([
            [0.5, 0.99, 4.01, 10.0],  # out of range
            rp_bin_edges,               # on edges
            np.geomspace(1.01, 3.99, 200),
        ])
        for val in test_vals:
            # Python: np.histogram uses [edges[k], edges[k+1])
            # Julia: searchsortedlast gives k where edges[k] <= val < edges[k+1]
            py_bin = np.searchsorted(rp_bin_edges, val, side='right') - 1
            # Julia searchsortedlast is 0-indexed equivalent of above
            # In valid range: 0 <= py_bin <= n_rp_bins
            # Julia keeps if 1 <= h_bin <= n_rp_bins (1-indexed),
            # i.e. if 0 <= py_bin-0 <= n_rp_bins-1 (0-indexed equivalent)
            py_valid = (py_bin >= 1) and (py_bin <= n_rp_bins)

            jl_bin = int(np.searchsorted(rp_bin_edges, val, side='right')) - 1
            jl_valid = (jl_bin >= 1) and (jl_bin <= n_rp_bins)

            assert py_valid == jl_valid, (
                f"Validity mismatch for val={val}: py_bin={py_bin}, jl_bin={jl_bin}"
            )
            if py_valid:
                assert py_bin == jl_bin, (
                    f"Bin mismatch for val={val}: py={py_bin}, jl={jl_bin}"
                )


class TestCompFlatOrdering:
    """Verify that Julia's comp_flat reshape matches Python's."""

    def test_flat_ordering_matches(self):
        """Python reshape (n_stars, n_per*n_rad) in C-order must equal
        Julia's permutedims(comp, (1,3,2)) then reshape."""
        rng = np.random.default_rng(42)
        n_stars, n_per, n_rad = 10, 5, 7
        comp = rng.uniform(0, 1, size=(n_stars, n_per, n_rad)).astype(np.float32)

        # Python: C-order reshape
        py_flat = comp.reshape(n_stars, n_per * n_rad)

        # Julia equivalent: swap axes 2,3 (0-indexed: axes 1,2) then reshape
        # permutedims(comp, (1,3,2)) in Julia = transpose axes (per, rad)
        # In numpy: np.transpose(comp, (0, 2, 1))
        jl_for_flat = np.transpose(comp, (0, 2, 1))
        # Then Fortran-order reshape (Julia is column-major)
        jl_flat = jl_for_flat.reshape(n_stars, n_per * n_rad, order='F')

        # But wait: Julia reshape with column-major on (n_stars, n_rad, n_per)
        # flattens the last two dims in column-major order.
        # The reshape in Julia: reshape(comp_for_flat, n_stars, n_flat)
        # where comp_for_flat is (n_stars, n_rad, n_per).
        # In column-major, the second dim (n_rad) varies fastest.
        # BUT: we want (n_per*n_rad) with n_rad varying fastest,
        # which is exactly what column-major does with (n_stars, n_rad, n_per).
        # Let's verify by explicit element comparison.

        # Actually let's just replicate what Julia does faithfully:
        # Julia: permutedims(comp, (1,3,2)) gives (n_stars, n_rad, n_per)
        # Then reshape(result, n_stars, n_flat) in column-major
        # In column-major, for a 3D array (a,b,c), reshape to (a, b*c)
        # iterates b fastest: [b=1,c=1], [b=2,c=1], ..., [b=B,c=1], [b=1,c=2], ...
        # So flat[s, :] = [comp_for_flat[s, 1, 1], comp_for_flat[s, 2, 1], ...,
        #                  comp_for_flat[s, n_rad, 1], comp_for_flat[s, 1, 2], ...]
        # = [comp[s, 0, 0], comp[s, 0, 1], ..., comp[s, 0, n_rad-1],
        #    comp[s, 1, 0], ...]
        # Wait, comp_for_flat[s, r, p] = comp[s, p, r]
        # So flat[s, :] = [comp[s, 0, 0], comp[s, 0, 1], ..., comp[s, 0, n_rad-1],
        #                  comp[s, 1, 0], comp[s, 1, 1], ...]
        # That's comp[s].flatten(order='C')!

        # So Julia's approach should give the same as Python's C-order flatten.
        # Let's verify directly:
        for s in range(n_stars):
            # Julia: iterate over comp_for_flat[s, :, :] column-major
            jl_row = []
            comp_for_flat_s = comp[s].T  # (n_rad, n_per) — Julia's comp_for_flat[s,:,:]
            for p in range(n_per):
                for r in range(n_rad):
                    jl_row.append(comp_for_flat_s[r, p])
            np.testing.assert_array_equal(
                py_flat[s], np.array(jl_row, dtype=np.float32),
                err_msg=f"comp_flat mismatch for star {s}",
            )

    def test_avg_completeness_matches(self):
        """Average completeness via matmul should match direct mean."""
        rng = np.random.default_rng(42)
        n_stars, n_per, n_rad = 20, 5, 7
        comp = rng.uniform(0, 1, size=(n_stars, n_per, n_rad)).astype(np.float32)
        comp_flat = comp.reshape(n_stars, n_per * n_rad)
        comp_sq_flat = comp_flat ** 2

        # Select half the stars
        mask = np.zeros(n_stars, dtype=bool)
        mask[:10] = True
        n_sel = mask.sum()

        # Direct computation
        direct_avg = comp[mask].mean(axis=0)
        direct_std = comp[mask].std(axis=0)

        # Matmul computation (as in both Python and Julia)
        c_norm = mask.astype(np.float32) / n_sel
        avg_flat = c_norm @ comp_flat
        avg_sq_flat = c_norm @ comp_sq_flat
        std_flat = np.sqrt(np.maximum(avg_sq_flat - avg_flat ** 2, 0.0))

        avg_2d = avg_flat.reshape(n_per, n_rad)
        std_2d = std_flat.reshape(n_per, n_rad)

        np.testing.assert_allclose(avg_2d, direct_avg, atol=1e-5)
        np.testing.assert_allclose(std_2d, direct_std, atol=1e-5)


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Integration tests: run Julia + Python on same inputs
# ═══════════════════════════════════════════════════════════════════════════════


def _write_synthetic_fits(path, comp, c_pers, c_radii):
    """Write a synthetic completeness FITS file matching load_completeness format.

    comp shape: (n_stars, n_per, n_rad)
    FITS stores (NRP, NPER, n_stars) so we permute (2, 1, 0) from Python's order.
    """
    from astropy.io import fits as pyfits

    n_stars, n_per, n_rad = comp.shape
    # Python writes (n_stars, NRP, NPER) then FITS reverses to (NPER, NRP, n_stars)
    # Julia reads as (NRP, NPER, n_stars) then permutedims(3,2,1) -> (n_stars, n_per, n_rad)
    # So FITS must store data such that Julia's read gives (NRP, NPER, n_stars).
    # astropy writes C-order; FITS is Fortran-order, so axes are reversed on disk.
    # We want disk layout (NRP, NPER, n_stars) in Fortran order.
    # astropy: write array with shape (n_stars, NPER, NRP) in C-order
    # → FITS stores as (NRP, NPER, n_stars) in Fortran order ✓
    # comp is (n_stars, n_per, n_rad).
    # We need the FITS file to match the real completeness layout.
    # Real layout: astropy reads as (n_stars, n_rad, n_per), then
    # transpose(0,2,1) → (n_stars, n_per, n_rad).
    # So we write (n_stars, n_rad, n_per) to astropy, which stores it as
    # FITS Fortran (n_per, n_rad, n_stars). Julia FITSIO reads as
    # (n_per, n_rad, n_stars), then permutedims(3,1,2) → (n_stars, n_per, n_rad).
    data_for_fits = np.transpose(comp, (0, 2, 1)).astype(np.float32)

    hdr = pyfits.Header()
    hdr["NPER"] = n_per
    hdr["NRP"] = n_rad
    hdr["MINPER"] = float(c_pers[0])
    hdr["MAXPER"] = float(c_pers[-1])
    hdr["MINRP"] = float(c_radii[0])
    hdr["MAXRP"] = float(c_radii[-1])

    hdu = pyfits.PrimaryHDU(data=data_for_fits, header=hdr)
    hdu.writeto(path, overwrite=True)


def _write_synthetic_stellar_csv(path, n_stars):
    """Write a minimal stellar catalog CSV (just needs n_stars rows + header)."""
    with open(path, "w") as f:
        f.write("star_id\n")
        for i in range(n_stars):
            f.write(f"{i}\n")


def _run_julia_simulator(config_path, output_path, project_dir):
    """Run simulate_training.jl as a subprocess."""
    jl_script = os.path.join(project_dir, "simulate_training.jl")
    result = subprocess.run(
        ["julia", "--threads=1", jl_script, config_path, output_path],
        capture_output=True, text=True, timeout=120,
        cwd=project_dir,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Julia failed (rc={result.returncode}):\n"
            f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )
    return result


@pytest.mark.slow
@pytest.mark.skipif(not HAS_JULIA, reason="Julia or required packages not available")
class TestJuliaPythonCrossVal:
    """Run both simulators on identical inputs and compare outputs."""

    @pytest.fixture(scope="class")
    def shared_data(self):
        """Create synthetic data and run both simulators."""
        rng = np.random.default_rng(12345)
        n_stars = 64
        n_per = 8
        n_rad = 8
        n_rp_bins = 6
        rp_bin_edges = np.geomspace(1.0, 4.0, n_rp_bins + 1)
        c_pers = np.geomspace(1.0, 400.0, n_per)
        c_radii = np.geomspace(0.5, 20.0, n_rad)
        comp = rng.uniform(0.1, 0.9, size=(n_stars, n_per, n_rad)).astype(np.float32)

        # Fixed theta for deterministic comparison
        free_params = ["w0", "mu_sn", "occ_rate"]
        fixed_params = {
            "mu_se": 1.32,
            "sigma_se": 0.29,
            "sigma_sn": 0.48,
        }
        prior_lower = [0.2, 2.0, 1.0]
        prior_upper = [0.8, 3.2, 2.2]

        n_samples = 64  # small for testing
        n_repeats = 1
        sigma_max = 0.10
        seed = 42

        project_dir = os.path.dirname(os.path.dirname(__file__))

        with tempfile.TemporaryDirectory() as tmpdir:
            # Write synthetic data files
            fits_path = os.path.join(tmpdir, "comp.fits")
            stellar_path = os.path.join(tmpdir, "stars.csv")
            config_path = os.path.join(tmpdir, "config.json")
            jl_output_path = os.path.join(tmpdir, "jl_output.npz")

            _write_synthetic_fits(fits_path, comp, c_pers, c_radii)
            _write_synthetic_stellar_csv(stellar_path, n_stars)

            config = {
                "prior_lower": [float(x) for x in prior_lower],
                "prior_upper": [float(x) for x in prior_upper],
                "free_params": free_params,
                "fixed_params": fixed_params,
                "rp_bin_edges": [float(x) for x in rp_bin_edges],
                "sigma_max": sigma_max,
                "n_stars_min": n_stars,
                "n_stars_max": n_stars,  # fixed n_stars for comparison
                "n_samples": n_samples,
                "n_repeats": n_repeats,
                "comp_fname": fits_path,
                "stellar_fname": stellar_path,
                "seed": seed,
            }
            with open(config_path, "w") as f:
                json.dump(config, f)

            # Run Julia
            _run_julia_simulator(config_path, jl_output_path, project_dir)
            jl_data = np.load(jl_output_path)
            jl_results = {k: jl_data[k].copy() for k in jl_data.files}

            # Run Python with same Sobol thetas and seeds
            from scipy.stats import qmc
            sampler = qmc.Sobol(d=len(prior_lower), seed=seed)
            _ = sampler.fast_forward(n_samples)  # skip like Julia
            sobol_raw = sampler.random(n_samples)
            lb = np.array(prior_lower)
            ub = np.array(prior_upper)
            thetas = lb + sobol_raw * (ub - lb)

            sim = ExoplanetSimulator(
                n_stars, comp, c_radii, c_pers, rp_bin_edges,
                sigma_max=sigma_max,
                fixed_w0=None, fixed_mu_se=fixed_params["mu_se"],
                fixed_mu_sn=None, fixed_sigma_se=fixed_params["sigma_se"],
                fixed_sigma_sn=fixed_params["sigma_sn"],
                fixed_occ_rate=None,
            )

            py_planets = np.zeros((n_samples, n_rp_bins))
            py_comp = np.zeros((n_samples, n_per * n_rad))
            py_comp_std = np.zeros((n_samples, n_per * n_rad))
            py_nstars = np.zeros((n_samples, 1))
            py_nplanets = np.zeros((n_samples, 1))

            for i in range(n_samples):
                # Use same seed as Julia: seed + i + 1 (Julia loop is 1-indexed)
                np.random.seed(seed + i + 1)
                # Same star mask: all stars selected (n_stars_min == n_stars_max == n_stars)
                mask = np.ones(n_stars, dtype=bool)
                context = np.packbits(mask)

                hist, avg_c, std_c, ns = sim(thetas[i], context)
                py_planets[i] = hist
                py_comp[i] = avg_c.flatten()
                py_comp_std[i] = std_c.flatten()
                py_nstars[i, 0] = ns
                py_nplanets[i, 0] = hist.sum()

            yield {
                "jl": jl_results,
                "py_planets": py_planets,
                "py_comp": py_comp,
                "py_comp_std": py_comp_std,
                "py_nstars": py_nstars,
                "py_nplanets": py_nplanets,
                "thetas": thetas,
                "n_samples": n_samples,
                "n_rp_bins": n_rp_bins,
                "n_flat": n_per * n_rad,
                "prior_lower": prior_lower,
                "prior_upper": prior_upper,
            }

    def test_theta_in_prior_bounds(self, shared_data):
        """Julia thetas should all lie within the prior bounds.

        Note: Julia (Sobol.jl) and Python (scipy.stats.qmc.Sobol) generate
        different Sobol sequences, so we can't compare element-wise.
        Instead we verify the thetas are valid quasi-random samples.
        """
        jl_theta = shared_data["jl"]["theta"]
        lb = np.array(shared_data["prior_lower"])
        ub = np.array(shared_data["prior_upper"])
        assert np.all(jl_theta >= lb - 1e-10), "Theta below prior lower bound"
        assert np.all(jl_theta <= ub + 1e-10), "Theta above prior upper bound"
        # Verify all unique (Sobol samples shouldn't repeat)
        assert len(np.unique(jl_theta, axis=0)) == shared_data["n_samples"]

    def test_output_shapes(self, shared_data):
        """All output arrays should have matching shapes."""
        n = shared_data["n_samples"]
        n_rp = shared_data["n_rp_bins"]
        n_flat = shared_data["n_flat"]
        jl = shared_data["jl"]

        assert jl["theta"].shape == (n, 3), f"theta shape: {jl['theta'].shape}"
        assert jl["x_planets"].shape == (n, n_rp), f"x_planets shape: {jl['x_planets'].shape}"
        assert jl["x_comp"].shape == (n, n_flat), f"x_comp shape: {jl['x_comp'].shape}"
        assert jl["x_comp_std"].shape == (n, n_flat), f"x_comp_std shape: {jl['x_comp_std'].shape}"
        assert jl["n_stars"].shape[0] == n, f"n_stars shape: {jl['n_stars'].shape}"
        assert jl["n_planets"].shape[0] == n, f"n_planets shape: {jl['n_planets'].shape}"

    def test_n_stars_all_equal(self, shared_data):
        """With n_stars_min == n_stars_max, all n_stars should be identical."""
        jl_ns = shared_data["jl"]["n_stars"].flatten()
        py_ns = shared_data["py_nstars"].flatten()
        np.testing.assert_array_equal(jl_ns, py_ns,
                                      err_msg="n_stars mismatch")

    def test_avg_completeness_matches(self, shared_data):
        """Avg completeness should be identical (deterministic, same mask)."""
        jl_comp = shared_data["jl"]["x_comp"]
        py_comp = shared_data["py_comp"]
        # With all stars selected and same completeness data,
        # avg completeness is deterministic.
        np.testing.assert_allclose(jl_comp, py_comp, atol=1e-4,
                                   err_msg="Avg completeness mismatch")

    def test_std_completeness_matches(self, shared_data):
        """Std completeness should be identical."""
        jl_std = shared_data["jl"]["x_comp_std"]
        py_std = shared_data["py_comp_std"]
        np.testing.assert_allclose(jl_std, py_std, atol=1e-4,
                                   err_msg="Std completeness mismatch")

    def test_histogram_distributions_similar(self, shared_data):
        """Planet histograms won't match exactly (different RNG streams),
        but their marginal distributions should be statistically similar."""
        jl_hist = shared_data["jl"]["x_planets"]
        py_hist = shared_data["py_planets"]

        # Total detected planets per simulation should be in same ballpark
        jl_totals = jl_hist.sum(axis=1)
        py_totals = py_hist.sum(axis=1)

        # Compare means (allow 50% relative tolerance due to RNG differences)
        jl_mean = jl_totals.mean()
        py_mean = py_totals.mean()
        if py_mean > 0:
            rel_diff = abs(jl_mean - py_mean) / py_mean
            assert rel_diff < 0.5, (
                f"Mean total planets differ too much: Julia={jl_mean:.1f}, "
                f"Python={py_mean:.1f} (rel_diff={rel_diff:.2f})"
            )

        # Compare per-bin means
        jl_bin_means = jl_hist.mean(axis=0)
        py_bin_means = py_hist.mean(axis=0)
        # At least the shape of the histogram should be similar
        # (which bins have planets vs which are empty)
        jl_nonzero = jl_bin_means > 0.1
        py_nonzero = py_bin_means > 0.1
        # Most non-zero bins should overlap
        overlap = (jl_nonzero & py_nonzero).sum()
        total_nonzero = max((jl_nonzero | py_nonzero).sum(), 1)
        assert overlap / total_nonzero > 0.5, (
            f"Histogram bin patterns differ: overlap={overlap}/{total_nonzero}"
        )

    def test_n_planets_equals_histogram_sum(self, shared_data):
        """n_planets should equal the sum of the planet histogram."""
        jl_np = shared_data["jl"]["n_planets"].flatten()
        jl_hist_sum = shared_data["jl"]["x_planets"].sum(axis=1)
        np.testing.assert_array_equal(jl_np, jl_hist_sum,
                                      err_msg="Julia n_planets != histogram sum")

    def test_histograms_nonnegative(self, shared_data):
        """All histogram values should be non-negative integers."""
        jl_hist = shared_data["jl"]["x_planets"]
        assert np.all(jl_hist >= 0), "Negative histogram values"
        np.testing.assert_array_equal(jl_hist, jl_hist.astype(int),
                                      err_msg="Histogram values should be integers")


@pytest.mark.slow
@pytest.mark.skipif(not HAS_JULIA, reason="Julia or required packages not available")
class TestJuliaFitsLoading:
    """Test that Julia reads FITS completeness data correctly."""

    def test_completeness_roundtrip(self):
        """Write synthetic FITS, read in Julia, verify values match."""
        rng = np.random.default_rng(999)
        n_stars, n_per, n_rad = 8, 4, 5
        comp = rng.uniform(0, 1, size=(n_stars, n_per, n_rad)).astype(np.float32)
        c_pers = np.geomspace(1.0, 400.0, n_per)
        c_radii = np.geomspace(0.5, 20.0, n_rad)

        project_dir = os.path.dirname(os.path.dirname(__file__))

        with tempfile.TemporaryDirectory() as tmpdir:
            fits_path = os.path.join(tmpdir, "test_comp.fits")
            out_path = os.path.join(tmpdir, "comp_check.npz")
            _write_synthetic_fits(fits_path, comp, c_pers, c_radii)

            # Write a small Julia script to load and re-save the data
            jl_check = os.path.join(tmpdir, "check_fits.jl")
            with open(jl_check, "w") as f:
                f.write(f"""
include("{os.path.join(project_dir, 'simulate_training.jl').replace(chr(92), '/')}")
# The above will run main() and fail, so we need a different approach.
# Instead, just load and check directly.
""")

            # Simpler approach: write a standalone Julia snippet
            jl_check2 = os.path.join(tmpdir, "check_fits2.jl")
            with open(jl_check2, "w") as f:
                f.write(f"""
using FITSIO
using NPZ

fname = "{fits_path}"
f = FITS(fname)
data = read(f[1])
hdr = read_header(f[1])
close(f)

comp = permutedims(data, (3, 1, 2))  # (n_stars, n_per, n_rad)

n_per = Int(hdr["NPER"])
n_rad = Int(hdr["NRP"])
n_stars = size(comp, 1)

# Flatten in C-order matching Python
comp_for_flat = permutedims(Float32.(comp), (1, 3, 2))
comp_flat = reshape(comp_for_flat, n_stars, n_per * n_rad)

npzwrite("{out_path}", Dict(
    "comp_3d" => Float64.(comp),
    "comp_flat" => Float64.(comp_flat),
    "n_stars" => [n_stars],
    "n_per" => [n_per],
    "n_rad" => [n_rad],
))
""")
            result = subprocess.run(
                ["julia", jl_check2],
                capture_output=True, text=True, timeout=60,
            )
            if result.returncode != 0:
                pytest.fail(f"Julia FITS check failed:\n{result.stderr}")

            jl = np.load(out_path)
            jl_comp_3d = jl["comp_3d"]
            jl_comp_flat = jl["comp_flat"]

            # 3D completeness should match
            np.testing.assert_allclose(
                jl_comp_3d, comp.astype(np.float64), atol=1e-5,
                err_msg="3D completeness mismatch after FITS roundtrip",
            )

            # Flattened completeness should match Python's C-order flatten
            py_flat = comp.reshape(n_stars, n_per * n_rad)
            np.testing.assert_allclose(
                jl_comp_flat, py_flat.astype(np.float64), atol=1e-5,
                err_msg="Flattened completeness mismatch (C-order vs Julia permutedims)",
            )
