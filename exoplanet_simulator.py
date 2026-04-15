import numpy as np


class ExoplanetSimulator:

    def __init__(
        self, n_stars_total, completeness, c_radii, c_pers, rp_bin_edges, occ_rate=1.0
    ):
        """
        Initialize the simulator with fixed data.

        Parameters
        ----------
        n_stars_total: int
                        Total number of stars
        completeness : array
            Period-radius completeness for all stars
        c_radii : array
            radius completeness bins
        c_pers : array
            period completeness bins
        rp_bin_edges : array
            Planet radius bin edges
        occ_rate : float
            Mean number of planets per star (Poisson rate)
        """
        self.n_stars_total = n_stars_total
        self.completeness = completeness
        self.c_radii = c_radii
        self.c_pers = c_pers
        self.rp_bin_edges = rp_bin_edges
        self.occ_rate = occ_rate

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
        comp = self.completeness[c]

        return np.sum(comp, axis=0) / n_stars, np.std(comp, axis=0)

    def __call__(self, theta, context):
        """
        Simulate for a single parameter vector.

        Parameters
        ----------
        theta : array, shape (12,)
            Population parameters
        context : array, bool
            Context mask for star selection

        Returns
        -------
        array : planet histogram
        """
        mu_se, mu_sn, sigma_se, sigma_sn = theta

        w0 = 0.5
        # mu_se = 1.5
        # sigma_se = 0.5
        occ_rate = self.occ_rate

        c, n_stars, comp = self.get_pop(context)
        avg_comp, std_comp = self.avg_completeness(context)

        # Generate planets per star
        n_planets_per_star = np.random.poisson(lam=occ_rate, size=n_stars)
        total_planets = n_planets_per_star.sum()
        # print(occ_rate, total_planets)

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

        # Period distribution from Dattilo+2023, df/d(log P) = C * P^beta * (1 - exp(-(P/P0)^gamma))
        # SE (1-2 Re): beta=0.26, gamma=2.5, P0=4.10
        # SN (2-4 Re): beta=0.17, gamma=1.94, P0=11.12
        per = np.geomspace(1.0, 500.0, 50)
        periods = np.empty(total_planets)

        pdf_se = per**0.26 * (1 - np.exp(-((per / 4.10) ** 2.5)))
        cum_se = np.cumsum(pdf_se)
        if is_se.sum() > 0:
            periods[is_se] = np.interp(
                np.random.uniform(cum_se[0], cum_se[-1], is_se.sum()), cum_se, per
            )

        pdf_sn = per**0.17 * (1 - np.exp(-((per / 11.12) ** 1.94)))
        cum_sn = np.cumsum(pdf_sn)
        if (~is_se).sum() > 0:
            periods[~is_se] = np.interp(
                np.random.uniform(cum_sn[0], cum_sn[-1], (~is_se).sum()), cum_sn, per
            )

        # Apply radius cuts
        mask = (radii > 0.5) & (radii < 22)
        radii = radii[mask]
        periods = periods[mask]
        is_se = is_se[mask]
        star_ids = star_ids[mask]

        # print(len(radii))
        if radii.size == 0:
            return self._empty_histogram(), avg_comp, std_comp, n_stars

        # Apply detection probability
        rad_bins = np.digitize(radii, self.c_radii)
        rad_bins = np.clip(rad_bins, 0, self.completeness.shape[2] - 1)
        per_bins = np.digitize(periods, self.c_pers)
        per_bins = np.clip(per_bins, 0, self.completeness.shape[1] - 1)
        p_det = self.completeness[star_ids, per_bins, rad_bins]
        # print(self.completeness[0][0,0], self.completeness[0][0,-1],
        # self.completeness[0][-1,0], self.completeness[0][-1,-1])
        detected_mask = np.random.rand(len(radii)) < p_det
        # print(detected_mask[is_se].sum(), detected_mask[~is_se].sum())

        # Define min/max fractional uncertainty
        sigma_min = 0.02  # 2% radius error (high completeness)
        sigma_max = 0.10  # 30% radius error (low completeness)

        # Only for detected planets
        p_det_detected = p_det[detected_mask]

        # Map completeness → uncertainty
        frac_sigma = np.abs(sigma_min + (sigma_max - sigma_min) * (1 - p_det_detected))

        # Apply noise in log space
        noisy_radii = radii[detected_mask] * np.exp(
            np.random.normal(0, frac_sigma, size=frac_sigma.size)
        )
        # print(len(noisy_radii))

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
