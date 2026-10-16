import numpy as np
from scipy.stats import norm


def get_planet_hist(sim_dict, n_rp, n_age, n_teff):
    # returns array of shape (batch_size, n_rp, n_age, n_teff)
    batch_size = sim_dict["x_planets"].shape[0]
    return sim_dict["x_planets"].reshape(batch_size, n_rp, n_age, n_teff)


def get_star_hist(sim_dict, n_age, n_teff):
    # returns array of shape (batch_size, n_age, n_teff)
    batch_size = sim_dict["x_stars"].shape[0]
    return sim_dict["x_stars"].reshape(batch_size, n_age, n_teff)


def get_theta(sim_dict):
    # returns array of shape (batch_size, 12)
    batch_size = sim_dict["theta"].shape[0]
    theta_size = sim_dict["theta"][0].shape[0]
    # print(theta_size)
    return sim_dict["theta"].reshape(batch_size, theta_size)


def get_radius_dist(sim_dict, n_rp, n_age, n_teff):
    # returns total summed radius distribution
    planet_hist = get_planet_hist(
        sim_dict, n_rp, n_age, n_teff
    )  # shape (batch_size, n_rp, n_age, n_teff)
    return planet_hist.sum(axis=(2, 3))


def get_radius_age_slice(sim_dict, n_rp, n_age, n_teff, bin_num):
    # returns radius distribution for a specific age bin
    planet_hist = get_planet_hist(sim_dict, n_rp, n_age, n_teff)
    marginalize_teff = planet_hist.sum(axis=3)  # shape (batch_size, n_rp, n_age)
    return marginalize_teff[:, :, bin_num]


def get_radius_teff_slice(sim_dict, n_rp, n_age, n_teff, bin_num):
    # returns radius distribution for a specific teff bin
    planet_hist = get_planet_hist(sim_dict, n_rp, n_age, n_teff)
    marginalize_age = planet_hist.sum(axis=2)  # shape (batch_size, n_rp, n_teff)
    return marginalize_age[:, :, bin_num]


def check_dists(
    ax, sim_draws, rp_n_bins, age_n_bins, teff_n_bins, rp_bin_edges, i, color
):
    hist = get_planet_hist(sim_draws, rp_n_bins, age_n_bins, teff_n_bins)
    theta = sim_draws["theta"][i]

    # "base" distribution
    ax[0].stairs(hist[i, :, 0, 0], rp_bin_edges, lw=2, color=color)
    ax[0].axvline(x=theta[3], color="k", alpha=0.7)
    ax[0].axvline(x=theta[6], color="k", alpha=0.7)
    ax[0].set_title("0,0")

    # age shift
    ax[1].stairs(hist[i, :, -1, 0], rp_bin_edges, lw=2, color=color)
    ax[1].axvline(x=theta[3] + theta[4], color="k", alpha=0.7)
    ax[1].axvline(x=theta[6] + theta[7], color="k", alpha=0.7)
    ax[1].set_title("Age Max")

    # teff shift
    ax[2].stairs(hist[i, :, 0, -1], rp_bin_edges, lw=2, color=color)
    ax[2].axvline(x=theta[3] + theta[5], color="k", alpha=0.7)
    ax[2].axvline(x=theta[6] + theta[8], color="k", alpha=0.7)
    ax[2].set_title("Teff Max")

    # age+teff shift
    ax[3].stairs(hist[i, :, -1, -1], rp_bin_edges, lw=2, color=color)
    ax[3].axvline(x=theta[3] + theta[4] + theta[5], color="k", alpha=0.7)
    ax[3].axvline(x=theta[6] + theta[7] + theta[8], color="k", alpha=0.7)
    ax[3].set_title("Max")


def occ_dist_intrinsic(theta, age_bin_edges, teff_bin_edges, rp_bin_edges):
    """
    Intrinsic occurrence distribution (population-independent).

    Returns
    -------
    radius_dist : array
        Occurrence rate per star as function of radius (marginalized over age/teff)
    """
    (
        w0,
        dw_age,
        dw_teff,
        mu_se,
        dmu_se_age,
        dmu_se_teff,
        mu_sn,
        dmu_sn_age,
        dmu_sn_teff,
        sigma_se,
        sigma_sn,
        eta,
    ) = theta

    n_age_bins = len(age_bin_edges) - 1
    n_teff_bins = len(teff_bin_edges) - 1
    n_rp_bins = len(rp_bin_edges) - 1

    rp_bin_centers = (rp_bin_edges[1:] + rp_bin_edges[:-1]) / 2

    # Create parameter arrays for binning
    dw_age = np.linspace(0, dw_age, num=len(age_bin_edges) - 1)
    dmu_se_age_bins = np.linspace(0, dmu_se_age, num=n_age_bins)
    dmu_sn_age_bins = np.linspace(0, dmu_sn_age, num=n_age_bins)

    dw_teff = np.linspace(0, dw_teff, num=len(teff_bin_edges) - 1)
    dmu_se_teff_bins = np.linspace(0, dmu_se_teff, num=n_teff_bins)
    dmu_sn_teff_bins = np.linspace(0, dmu_sn_teff, num=n_teff_bins)

    # Initialize 3D occurrence grid
    occ_3d = np.zeros((n_rp_bins, n_age_bins, n_teff_bins))

    # Compute occurrence for each (age, teff) bin
    for i in range(n_age_bins):
        for j in range(n_teff_bins):
            # Population parameters for this (age, teff)
            mu_se_j = mu_se + dmu_se_age_bins[i] + dmu_se_teff_bins[j]
            mu_sn_j = mu_sn + dmu_sn_age_bins[i] + dmu_sn_teff_bins[j]

            w = w0 + dw_age[i] + dw_teff[j]
            w = np.clip(w, 0.0, 1.0)

            # PDF in log-space
            pdf1 = norm.pdf(
                np.log10(rp_bin_centers),
                scale=np.log10(1 + (sigma_se / mu_se_j) ** 2),
                loc=np.log10(mu_se_j),
            )
            pdf2 = norm.pdf(
                np.log10(rp_bin_centers),
                scale=np.log10(1 + (sigma_sn / mu_sn_j) ** 2),
                loc=np.log10(mu_sn_j),
            )
            pdf_radius = w * pdf1 + (1 - w) * pdf2

            # Convert to per-bin probability
            occ_3d[:, i, j] = pdf_radius * np.diff(np.log10(rp_bin_edges))

    return occ_3d * eta


def rad_dist_intrinsic(theta, age_bin_edges, teff_bin_edges, rp_bin_edges):

    n_age_bins = len(age_bin_edges) - 1
    n_teff_bins = len(teff_bin_edges) - 1

    occ_3d = occ_dist_intrinsic(theta, age_bin_edges, teff_bin_edges, rp_bin_edges)
    # Marginalize: average over age and teff (assumes uniform stellar distribution)
    radius_dist = occ_3d.sum(axis=(1, 2)) / (n_age_bins * n_teff_bins)

    return radius_dist
