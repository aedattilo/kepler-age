import numpy as np

_PARAM_NAMES = ["w0", "mu_se", "mu_sn", "sigma_se", "sigma_sn", "occ_rate"]


def _build_period_cdf(beta, gamma, P0, n_grid=500):
    """Build CDF for Dattilo+2023 period distribution via trapezoidal
    integration in log-space, matching Julia's simulate_training.jl."""
    grid = np.exp(np.linspace(np.log(1.0), np.log(500.0), n_grid))
    pdf = grid**beta * (1 - np.exp(-((grid / P0) ** gamma)))
    logp = np.log(grid)
    cdf = np.zeros(n_grid)
    for i in range(1, n_grid):
        cdf[i] = cdf[i - 1] + 0.5 * (pdf[i - 1] + pdf[i]) * (logp[i] - logp[i - 1])
    return grid, cdf


# Precompute period CDFs (matches Julia's PCDF_SE / PCDF_SN)
_PCDF_SE_GRID, _PCDF_SE_CDF = _build_period_cdf(0.26, 2.5, 4.10)
_PCDF_SN_GRID, _PCDF_SN_CDF = _build_period_cdf(0.17, 1.94, 11.12)


def _sample_periods(beta, gamma, P0, n):
    """Sample n periods from the Dattilo+2023 distribution."""
    if beta == 0.26:
        grid, cdf = _PCDF_SE_GRID, _PCDF_SE_CDF
    else:
        grid, cdf = _PCDF_SN_GRID, _PCDF_SN_CDF
    u = np.random.uniform(0, cdf[-1], n)
    idx = np.searchsorted(cdf, u)
    idx = np.clip(idx, 1, len(cdf) - 1)
    t = (u - cdf[idx - 1]) / (cdf[idx] - cdf[idx - 1] + 1e-30)
    return grid[idx - 1] + t * (grid[idx] - grid[idx - 1])


class ExoplanetSimulator:

    def __init__(
        self,
        n_stars_total,
        completeness,
        c_radii,
        c_pers,
        rp_bin_edges,
        sigma_max=0.30,
        fixed_w0=None,
        fixed_mu_se=None,
        fixed_mu_sn=None,
        fixed_sigma_se=None,
        fixed_sigma_sn=None,
        fixed_occ_rate=None,
    ):
        self.n_stars_total = n_stars_total
        self.completeness = completeness
        self.c_radii = c_radii
        self.c_pers = c_pers
        self.rp_bin_edges = rp_bin_edges
        self.sigma_max = sigma_max
        self._fixed = {
            "w0": fixed_w0,
            "mu_se": fixed_mu_se,
            "mu_sn": fixed_mu_sn,
            "sigma_se": fixed_sigma_se,
            "sigma_sn": fixed_sigma_sn,
            "occ_rate": fixed_occ_rate,
        }
        self.occ_rate = fixed_occ_rate

        # Precompute flattened and squared completeness for fast mean/std via
        # matrix-vector multiply (avoids allocating an (n_stars, n_per, n_rad)
        # intermediate on every simulation call).
        n_per, n_rad = completeness.shape[1], completeness.shape[2]
        self._comp_flat = completeness.reshape(n_stars_total, n_per * n_rad).astype(
            np.float32
        )
        self._comp_sq_flat = self._comp_flat**2
        self._comp_shape = (n_per, n_rad)

    def get_pop(self, context):
        """
        Get stellar population context vector and completeness

        Parameters
        ----------
        context : array, bool
            Context mask for star selection

        Returns
        -------
        c : array, int
            Indices of stars in sample
        n_stars : int
            total number of stars being simulated
        comp : array
            3D completeness stack
        """
        c = np.array(np.unpackbits(context, count=self.n_stars_total), dtype=bool)
        n_stars = int(c.sum())
        comp = self.completeness[c]

        return c, n_stars, comp

    def avg_completeness(self, context):
        """
        Get average completeness map as a function of radius and period

        Parameters
        ----------
        context : array, bool
            Context mask for star selection

        Returns
        -------
        array : 2D completeness map
        """
        c = np.array(np.unpackbits(context, count=self.n_stars_total), dtype=bool)
        n_stars = int(c.sum())
        c_norm = c.astype(np.float32) / n_stars
        avg_flat = c_norm @ self._comp_flat
        avg_sq_flat = c_norm @ self._comp_sq_flat
        std_flat = np.sqrt(np.maximum(avg_sq_flat - avg_flat**2, 0.0))
        return avg_flat.reshape(self._comp_shape), std_flat.reshape(self._comp_shape)

    def __call__(self, theta, context):
        """
        Simulate for a single parameter vector.

        Parameters
        ----------
        theta : array
            Population parameters (only the non-fixed ones, in _PARAM_NAMES order)
        context : array, bool
            Context mask for star selection

        Returns
        -------
        array : planet histogram
        """
        theta_iter = iter(theta)
        params = {}
        for name in _PARAM_NAMES:
            if self._fixed[name] is not None:
                params[name] = self._fixed[name]
            else:
                params[name] = next(theta_iter)

        w0 = params["w0"]
        mu_se = params["mu_se"]
        mu_sn = params["mu_sn"]
        sigma_se = params["sigma_se"]
        sigma_sn = params["sigma_sn"]
        occ_rate = params["occ_rate"]

        # Unpack context once; compute avg/std completeness from the same
        # slice to avoid loading self.completeness[c] twice.
        c = np.array(np.unpackbits(context, count=self.n_stars_total), dtype=bool)
        n_stars = int(c.sum())

        # Compute avg/std completeness via matmul to avoid allocating the full
        # (n_stars, n_per, n_rad) intermediate array.
        c_norm = c.astype(np.float32) / n_stars  # (n_stars_total,)
        avg_flat = c_norm @ self._comp_flat  # (n_per*n_rad,)
        avg_sq_flat = c_norm @ self._comp_sq_flat  # (n_per*n_rad,)
        avg_comp = avg_flat.reshape(self._comp_shape)
        std_comp = np.sqrt(np.maximum(avg_sq_flat - avg_flat**2, 0.0)).reshape(
            self._comp_shape
        )

        # Generate planets per star
        n_planets_per_star = np.random.poisson(lam=occ_rate, size=n_stars)
        total_planets = n_planets_per_star.sum()

        if total_planets == 0:
            return self._empty_histogram(), avg_comp, std_comp, n_stars

        star_ids = np.repeat(np.arange(self.n_stars_total)[c], n_planets_per_star)

        is_se = np.random.rand(total_planets) < w0

        # Draw radii in log space
        mu_se_vals = np.full(total_planets, mu_se)
        mu_sn_vals = np.full(total_planets, mu_sn)

        radii = np.empty(total_planets)
        radii[is_se] = np.random.normal(
            loc=np.log10(mu_se_vals[is_se]),
            scale=np.sqrt(np.log(1 + (sigma_se / mu_se_vals[is_se]) ** 2)) / np.log(10),
            size=is_se.sum(),
        )
        radii[~is_se] = np.random.normal(
            loc=np.log10(mu_sn_vals[~is_se]),
            scale=np.sqrt(np.log(1 + (sigma_sn / mu_sn_vals[~is_se]) ** 2))
            / np.log(10),
            size=(~is_se).sum(),
        )
        radii = 10**radii

        # Period distribution from Dattilo+2023 (Howard+2012 functional form),
        # df/d(log P) = C * P^beta * (1 - exp(-(P/P0)^gamma))
        # SE (1-2 Re): beta=0.26, gamma=2.5, P0=4.10
        # SN (2-4 Re): beta=0.17, gamma=1.94, P0=11.12
        periods = np.empty(total_planets)

        if is_se.sum() > 0:
            periods[is_se] = _sample_periods(0.26, 2.5, 4.10, is_se.sum())

        if (~is_se).sum() > 0:
            periods[~is_se] = _sample_periods(0.17, 1.94, 11.12, (~is_se).sum())

        # Apply radius cuts
        mask = (radii > 0.5) & (radii < 22)
        radii = radii[mask]
        periods = periods[mask]
        is_se = is_se[mask]
        star_ids = star_ids[mask]

        if radii.size == 0:
            return self._empty_histogram(), avg_comp, std_comp, n_stars

        # Apply detection probability
        rad_bins = np.digitize(radii, self.c_radii)
        rad_bins = np.clip(rad_bins, 0, self.completeness.shape[2] - 1)
        per_bins = np.digitize(periods, self.c_pers)
        per_bins = np.clip(per_bins, 0, self.completeness.shape[1] - 1)
        p_det = self.completeness[star_ids, per_bins, rad_bins]
        detected_mask = np.random.rand(len(radii)) < p_det

        # Define min/max fractional uncertainty
        sigma_min = 0.02
        sigma_max = self.sigma_max

        # Only for detected planets
        p_det_detected = p_det[detected_mask]

        # Map completeness -> uncertainty
        frac_sigma = np.abs(sigma_min + (sigma_max - sigma_min) * (1 - p_det_detected))

        # Apply noise in log space
        noisy_radii = radii[detected_mask] * np.exp(
            np.random.normal(0, frac_sigma, size=frac_sigma.size)
        )

        # Create histogram
        planet_hist, _ = np.histogram(noisy_radii, bins=self.rp_bin_edges)

        # Diagnostics: SE fraction in true vs observed population
        n_true = len(is_se)
        n_true_se = is_se.sum()
        is_se_det = is_se[detected_mask]
        n_obs = len(is_se_det)
        n_obs_se = is_se_det.sum()
        self.last_diag = {
            "n_true": n_true,
            "n_true_se": n_true_se,
            "frac_se_true": n_true_se / n_true if n_true > 0 else np.nan,
            "n_obs": n_obs,
            "n_obs_se": n_obs_se,
            "frac_se_obs": n_obs_se / n_obs if n_obs > 0 else np.nan,
        }

        return planet_hist, avg_comp, std_comp, n_stars

    def _empty_histogram(self):
        """Return an empty histogram with correct shape."""
        return np.zeros(len(self.rp_bin_edges) - 1)
