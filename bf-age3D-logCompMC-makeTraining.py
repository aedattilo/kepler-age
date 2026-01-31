import os
import sys
import pickle
import datetime

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from scipy import interpolate
from scipy.stats import norm, lognorm, binned_statistic
from astropy.io import fits


# Respect SLURM allocation
# num_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
num_cpus = 10

# Force thread usage
os.environ["OMP_NUM_THREADS"] = str(num_cpus)
os.environ["MKL_NUM_THREADS"] = str(num_cpus)
os.environ["OPENBLAS_NUM_THREADS"] = str(num_cpus)
os.environ["VECLIB_MAXIMUM_THREADS"] = str(num_cpus)
os.environ["NUMEXPR_NUM_THREADS"] = str(num_cpus)

os.environ["TF_NUM_INTRAOP_THREADS"] = str(num_cpus)
os.environ["TF_NUM_INTEROP_THREADS"] = "1"

# Set backend before importing keras/bayesflow
if "KERAS_BACKEND" not in os.environ:
	os.environ["KERAS_BACKEND"] = "tensorflow"
import keras
import bayesflow as bf
import tensorflow as tf
tf.config.run_functions_eagerly(True)

print("SLURM_CPUS_PER_TASK:", num_cpus)
print("TF intra-op:", tf.config.threading.get_intra_op_parallelism_threads())
print("TF inter-op:", tf.config.threading.get_inter_op_parallelism_threads())

from ExoplanetSimulatorLogComp_draw import *
from helper_funcs import *

stellar_fname = sys.argv[1]
comp_fname = sys.argv[2]
f_out = sys.argv[3]

def total_stellar(stellar_fname):

	stars = pd.read_csv(stellar_fname, delimiter=',')
	global n_stars_total 
	n_stars_total = len(stars)
	ages_total = stars['Age'].values.copy()
	log_ages_total = np.log10(ages_total)
	teffs_total = stars['teff'].values.copy()

	# ages_total_err = np.max((stars['E_Age'].values,
							# np.abs(stars['e_Age'].values)),
							# axis=0)
	# this is the log error for a 12.5% uncertainty
	ages_total_err = (ages_total * 0.125) / (ages_total * np.log(10))
	teffs_total_err = np.max((stars['teff_err1'].values,
							np.abs(stars['teff_err2'].values)),
							axis=0)
	return(n_stars_total, log_ages_total, ages_total_err,
			teffs_total, teffs_total_err)

def load_completeness(comp_fname):

	hdulist = fits.open(comp_fname)
	cumulative_array = hdulist[0].data
	kiclist= np.asarray(hdulist[1].data, dtype=np.int32)
	probtot_FGK = np.transpose(cumulative_array, axes=(0,2,1))
	prihdr = hdulist[0].header
	min_comp_period = prihdr["MINPER"]
	max_comp_period = prihdr["MAXPER"]
	n_comp_period = prihdr["NPER"]
	min_comp_rp = prihdr["MINRP"]
	max_comp_rp = prihdr["MAXRP"]
	n_comp_rp = prihdr["NRP"]

	x = np.geomspace(min_comp_period, max_comp_period, n_comp_period)
	y = np.geomspace(min_comp_rp, max_comp_rp, n_comp_rp)

	return probtot_FGK, x, y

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

def meta_fn():
	# Like n_obs in the linear regression example
	# Set the number of stars to observe for this batch
	n_stars = np.random.randint(5_000, n_stars_total)
	c = np.zeros(n_stars_total, dtype=bool)
	s = np.random.choice(n_stars_total, n_stars, replace=False)
	c[s] = True
	return dict(context=np.packbits(c))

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

if __name__ == '__main__':

	print("STELLAR CATALOG: %s" % stellar_fname)
	print("COMPLETENESS FILE: %s" % comp_fname)
	print("OUTPUT FILE: %s" % f_out)

	(N_STARS_TOTAL,
	ages_total, ages_total_err,
	teffs_total, teffs_total_err) = total_stellar(stellar_fname)

	completeness, x, y = load_completeness(comp_fname)

	rp_min, rp_max = 0.7, 4.0
	rp_n_bins = 15
	rp_bin_edges = np.geomspace(rp_min, rp_max, rp_n_bins + 1)
	rp_bin_c = 0.5*(rp_bin_edges[1:]+rp_bin_edges[:-1])

	age_n_bins = 3
	teff_n_bins = 4
	age_bin_edges = np.linspace(-1, 1.3, age_n_bins + 1)
	# this is just to match the training data
	# age_bin_edges = np.log10(np.array([1.0, 7.33333, 13.66666, 20.0]))
	# age_bin_edges = np.array([0.0, 1.0, 5.0, 20.])
	teff_bin_edges = np.linspace(3900, 7300, teff_n_bins + 1)

########################################################################

	exoplanet_sim = ExoplanetSimulator(
						N_STARS_TOTAL,
						ages_total, ages_total_err,
						teffs_total, teffs_total_err,
						completeness,
						rp_bin_edges,
						age_bin_edges,
						teff_bin_edges,
						x, y
					)

	(c, n_stars,
	ages, teffs, comp) = exoplanet_sim.get_pop(meta_fn()['context'])

	simulator = bf.make_simulator([prior_fn, meta_fn, likelihood_fn])

	print("CREATED SIMULATOR.")

########################################################################

	# Step 4: Define Adapter
	adapter = (
		bf.adapters.Adapter()
		.convert_dtype(from_dtype="float64", to_dtype="float32")
		.concatenate(["x_planets","x_stars"], into="summary_variables")
		.rename("theta", "inference_variables")
		# Optionally condition on n_stars:
		.rename("context", "inference_conditions")
	)

	planet_shape = (len(rp_bin_edges)-1,
					len(age_bin_edges)-1,
					len(teff_bin_edges)-1)
	star_shape = (len(age_bin_edges)-1,
				  len(teff_bin_edges)-1)

	sn_args = dict(planet_shape=planet_shape,
					star_shape=star_shape, 
					dropout_rate=0.1,
					hidden_dim=h_dim,
					output_dim=o_dim,)
	# set summary network
	if sn == 1:
		summary_net = MarginalizedFC_1D(**sn_args)
	elif sn == 2:
		summary_net = MarginalizedFC_1D2D(**sn_args)
	elif sn == 3:
		summary_net = MarginalizedFC_1D2D3D(**sn_args)
	elif sn == 4:
		summary_net = SimpleMarginalizedFC_1D2D(**sn_args)
	elif sn == 5:
		summary_net = SimpleMarginalizedFC_1D2D3D(**sn_args)
	else:
		summary_net = SimpleMarginalizedFC_1D(**sn_args)

	print("BUILT SUMMARY NETWORK. CONFIG:")
	print(summary_net.get_config())

	inference_net = bf.networks.CouplingFlow(
		num_params=12,
		depth=cf_depth,
		transform='affine',
		subnet_kwargs={'widths':[cf_width],
				}
	)

	print("BUILT INFERENCE NETWORK. CONFIG:")
	print(inference_net.get_config())

	workflow = bf.BasicWorkflow(
		simulator=simulator,
		adapter=adapter,
		inference_network=inference_net,
		summary_network=summary_net,
		standardize="all",
	)

	print("CREATED WORKFLOW.")

	print("SIMULATING TRAINING DATA.")
	training_data = workflow.simulate(2_500_000)
	with open('training-logCompMC-logAge-noErr.pkl', 'wb') as f:
			training_data = pickle.dump(f)
			print("SAVED TRAINING DATA")

	print("SIMULATING VALIDATION DATA.")
	validation_data = workflow.simulate(500_000)
	with open('validation-logCompMC-logAge-noErr.pkl', 'wb') as f:
			training_data = pickle.dump(f)
			print("SAVED VALIDATION DATA")
