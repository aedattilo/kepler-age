import numpy as np

class ExoplanetSimulator:
    
    def __init__(self, n_stars_total, ages_total, ages_total_err, teffs_total, teffs_total_err, comp_total,
                 rp_bin_edges, age_bin_edges, teff_bin_edges, c_radii, c_pers):
        """
        Initialize the simulator with fixed data.
        
        Parameters
        ----------
		n_stars_total: int
			Total number of stars
        ages_total : array
            Ages for all stars
        ages_total_err : array
            Age uncertainties for all stars    
        teffs_total : array
            Effective temperatures for all stars
        teffs_total_err : array
            Effective temperature uncertainties for all stars
        comp_total : array
            Period-radius completeness for all stars
        rp_bin_edges : array
            Planet radius bin edges
        age_bin_edges : array
            Age bin edges
        teff_bin_edges : array
            Teff bin edges
        c_radii : array
            radius completeness bins
        c_pers : array
            period completeness bins
        """
        self.n_stars_total = n_stars_total
        self.ages_total = ages_total
        self.ages_total_err = ages_total_err
        self.teffs_total = teffs_total
        self.teffs_total_err = teffs_total_err
        self.comp_total = comp_total
        self.rp_bin_edges = rp_bin_edges
        self.age_bin_edges = age_bin_edges
        self.teff_bin_edges = teff_bin_edges
        self.c_radii = c_radii
        self.c_pers = c_pers

    def get_pop(self, context):
        
        c = np.array(np.unpackbits(context, count=self.n_stars_total), dtype=bool)
        n_stars = int(c.sum())
        ages = np.random.normal(loc=self.ages_total[c], scale=self.ages_total_err[c])
        ages[ages<0.1] = np.random.normal(loc=self.ages_total[c][ages<0.1], scale=self.ages_total_err[c][ages<0.1])
        ages = np.clip(ages, 0, 20.0)
        teffs = np.random.normal(loc=self.teffs_total[c], scale=self.teffs_total_err[c])
        teffs = np.clip(teffs, 3900, 7300)
        comp = self.comp_total[c]
        return c, n_stars, ages, teffs, comp
        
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

        c, n_stars, ages, teffs, comp = self.get_pop(context)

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
        age_bin_indices = np.clip(age_bin_indices, 0, len(dw_age)-1)
        teff_bin_indices = np.digitize(planet_teffs, self.teff_bin_edges) - 1
        teff_bin_indices = np.clip(teff_bin_indices, 0, len(dw_teff)-1)
        
        # SE vs SN probability
        w = w0 + dw_age[age_bin_indices] + dw_teff[teff_bin_indices]
        w = np.clip(w, 0.0, 1.0)
            
        is_se = np.random.rand(total_planets) < w
        
        # Draw radii in log space
        mu_se_vals = mu_se + dmu_se_age[age_bin_indices] + dmu_se_teff[teff_bin_indices]
        mu_sn_vals = mu_sn + dmu_sn_age[age_bin_indices] + dmu_sn_teff[teff_bin_indices]
        
        radii = np.empty(total_planets)
        radii[is_se] = np.random.normal(loc=np.log10(mu_se_vals[is_se]),
                                        scale=np.log10(1 + (sigma_se/mu_se_vals[is_se])**2), size=is_se.sum())
        radii[~is_se] = np.random.normal(loc=np.log10(mu_sn_vals[~is_se]),
                                         scale=np.log10(1 + (sigma_sn/mu_sn_vals[~is_se])**2), size=(~is_se).sum())
        radii = 10**radii

        # periods = np.random.uniform(1, 500, size=total_planets)
        per = np.geomspace(1, 500, 50)
        pdf_X = np.where(per > 7.6, 1., (per/7.6)**1.9)
        cum_X = np.cumsum(pdf_X)
        periods = np.interp(np.random.uniform(cum_X[0],cum_X[-1],total_planets), cum_X, per)
        
        
        # Apply radius cuts
        mask = (radii > 0.5) & (radii < 22)
        radii = radii[mask]
        periods = periods[mask]
        planet_ages = planet_ages[mask]
        planet_teffs = planet_teffs[mask]
        star_ids = star_ids[mask]
        
        if radii.size == 0:
            return self._empty_histogram()

        # Apply detection probability
        rad_bins = np.digitize(radii, self.c_radii)
        rad_bins = np.clip(rad_bins, 0, comp.shape[2]-1)
        per_bins = np.digitize(periods, self.c_pers)
        per_bins = np.clip(per_bins, 0, comp.shape[1]-1)
        p_det = comp[star_ids, per_bins, rad_bins]
        detected_mask = np.random.rand(len(radii)) < p_det
        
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