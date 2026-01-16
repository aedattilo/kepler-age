import numpy as np

def prior_fn():
    # Define bounds for 12 parameters
    # [w0, dw_age, dw_teff, mu_se, dmu_se_age, dmu_se_teff, 
    #  mu_sn, dmu_sn_age, dmu_sn_teff, sigma_se, sigma_sn, occ_rate]
    
    theta = np.array([
        np.random.uniform(0.25, 0.75),      # w0
        np.random.uniform(-0.2, 0.2),     # dw_age
        np.random.uniform(-0.2, 0.2),     # dw_teff
        np.random.uniform(1.0, 1.5),      # mu_se
        np.random.uniform(-0.5, 0.5),     # dmu_se_age
        np.random.uniform(-0.5, 0.5),     # dmu_se_teff
        np.random.uniform(2.2, 3.0),      # mu_sn
        np.random.uniform(-0.5, 0.5),     # dmu_sn_age
        np.random.uniform(-0.5, 0.5),     # dmu_sn_teff
        np.random.uniform(0.5, 1.5),     # sigma_se
        np.random.uniform(0.5, 1.5),     # sigma_sn
        np.random.uniform(0.5, 2.0)       # occ_rate
    ])
    
    return dict(theta=theta)

def likelihood_fn(theta, context):
    # theta: (12,) - single parameter vector
    # n_stars: scalar - number of stars to observe
    
    if not hasattr(theta, 'shape'):
        theta = np.array(theta)
    
    # Get the stellar population for this sample
    c = np.array(np.unpackbits(context, count=n_stars_total), dtype=bool)
    n_stars = c.sum()
    sample_ages = ages_total[c]
    sample_teffs = teffs_total[c]
    
    # Create 2D histogram of stellar population
    star_hist, _, _ = np.histogram2d(
        sample_ages, 
        sample_teffs,
        bins=(age_bin_edges, teff_bin_edges)
    )
    
    # Run simulator to get planet histogram
    planet_hist = exoplanet_sim(theta, context)
    
    # Normalize histograms
    # Planet hist: normalize by total number of stars
    # planet_hist_norm = planet_hist / n_stars
    
    # Star hist: normalize to sum to 1
    # star_hist_norm = star_hist / star_hist.sum()
    
    return dict(
        x_planets=planet_hist.flatten(),
        x_stars=star_hist.flatten(),
        context=context
    )