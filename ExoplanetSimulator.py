import numpy as np

class ExoplanetSimulator:
	# NO COMPLETENESS
    
    def __init__(self, n_stars_total, ages_total, teffs_total, 
                 rp_bin_edges, age_bin_edges, teff_bin_edges):
        """
        Initialize the simulator with fixed data.
        
        Parameters
        ----------
		n_stars_total: int
			Total number of stars
        ages_total : array
            Ages for all stars
        teffs_total : array
            Effective temperatures for all stars
        rp_bin_edges : array
            Planet radius bin edges
        age_bin_edges : array
            Age bin edges
        teff_bin_edges : array
            Teff bin edges
        """
        self.n_stars_total = n_stars_total
        self.ages_total = ages_total
        self.teffs_total = teffs_total
        self.rp_bin_edges = rp_bin_edges
        self.age_bin_edges = age_bin_edges
        self.teff_bin_edges = teff_bin_edges
        
    def __call__(self, theta, context):
        """
        Simulate for a single parameter vector.
        
        Parameters
        ----------
        theta : array, shape (12,)
            Population parameters
        c : array, bool
            Context mask for star selection
            
        Returns
        -------
        array : planet histogram
        """
        (w0, dw_age, dw_teff,
         mu_se, dmu_se_age, dmu_se_teff,
         mu_sn, dmu_sn_age, dmu_sn_teff,
         sigma_se, sigma_sn,
         occ_rate) = theta

        c = np.array(np.unpackbits(context, count=self.n_stars_total), dtype=bool)
        n_stars = int(c.sum())
        ages = self.ages_total[c]
        teffs = self.teffs_total[c]

        # Create parameter arrays for binning
        dw_age = np.linspace(0, dw_age, num=len(self.age_bin_edges)-1)
        dmu_se_age = np.linspace(0, dmu_se_age, num=len(self.age_bin_edges)-1)
        dmu_sn_age = np.linspace(0, dmu_sn_age, num=len(self.age_bin_edges)-1)

        dw_teff = np.linspace(0, dw_teff, num=len(self.teff_bin_edges)-1)
        dmu_se_teff = np.linspace(0, dmu_se_teff, num=len(self.teff_bin_edges)-1)
        dmu_sn_teff = np.linspace(0, dmu_sn_teff, num=len(self.teff_bin_edges)-1)
        
        # Generate planets per star
        n_planets_per_star = np.random.poisson(lam=occ_rate, size=n_stars)
        total_planets = n_planets_per_star.sum()
        
        if total_planets == 0:
            return self._empty_histogram()
        
        star_ids = np.repeat(np.arange(n_stars), n_planets_per_star)
        planet_ages = ages[star_ids]
        planet_teffs = teffs[star_ids]
        
        # Bin assignments
        age_bin_indices = np.digitize(planet_ages, self.age_bin_edges) - 1
        # age_bin_indices = np.clip(age_bin_indices, 0, len(dw_age)-1)
        teff_bin_indices = np.digitize(planet_teffs, self.teff_bin_edges) - 1
        # teff_bin_indices = np.clip(teff_bin_indices, 0, len(dw_teff)-1)
        
        # SE vs SN probability
        w = w0 + dw_age[age_bin_indices] + dw_teff[teff_bin_indices]
        w = np.clip(w, 0.0, 1.0)
        
        # Draw radii
        mu_se_vals = mu_se + dmu_se_age[age_bin_indices] + dmu_se_teff[teff_bin_indices]
        mu_sn_vals = mu_sn + dmu_sn_age[age_bin_indices] + dmu_sn_teff[teff_bin_indices]
        
        # SE vs SN probability
        is_se = np.random.rand(total_planets) < w

        # mu_se_vals = np.full_like(np.arange(total_planets), mu_se, dtype=float)
        # mu_sn_vals = np.full_like(np.arange(total_planets), mu_sn, dtype=float)
        
        radii = np.empty(total_planets)
        radii[is_se] = np.random.normal(loc=mu_se_vals[is_se],
                                        scale=sigma_se, size=is_se.sum())
        radii[~is_se] = np.random.normal(loc=mu_sn_vals[~is_se],
                                         scale=sigma_sn, size=(~is_se).sum())
        
        # Apply radius cuts
        mask = (radii > 0.5) & (radii < 22)
        radii = radii[mask]
        planet_ages = planet_ages[mask]
        planet_teffs = planet_teffs[mask]
        star_ids = star_ids[mask]
        
        if radii.size == 0:
            return self._empty_histogram()
        
        # Create histogram
        planet_hist, _ = np.histogramdd(
            sample=np.vstack([radii, planet_ages, planet_teffs]).T,
            bins=(self.rp_bin_edges, self.age_bin_edges, self.teff_bin_edges)
        )
        
        return planet_hist
    
    def _empty_histogram(self):
        """Return an empty histogram with correct shape."""
        return np.zeros((len(self.rp_bin_edges)-1,
                        len(self.age_bin_edges)-1,
                        len(self.teff_bin_edges)-1))