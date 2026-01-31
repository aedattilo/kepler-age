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


from marginalized_networks import *
from ExoplanetSimulatorLogComp_drawLogAge import *
from helper_funcs import *

stellar_fname = sys.argv[1]
comp_fname = sys.argv[2]
f_out = sys.argv[3]
sn = int(sys.argv[4])		   # 0
h_dim = int(sys.argv[5])       # 16
o_dim = int(sys.argv[6]) 	   # 32
cf_depth = int(sys.argv[7])    # 16
cf_width = int(sys.argv[8])    # 16
epochs = int(sys.argv[9])      # 200
batch = int(sys.argv[10])       # 4096

f_out = f_out + "_" + str(sn) + str(h_dim) + str(o_dim) \
			  + "_" + str(cf_depth) + str(cf_width) \
			  + "_" + str(epochs) + str(batch)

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

def get_context_bits(sim_dict):
	# returns array of shape (batch_size, n_stars_total)
	batch_size = sim_dict['context'].shape[0]
	return sim_dict['context'].reshape(
								batch_size,
								int(np.ceil((N_STARS_TOTAL)/8))
								)

def get_context(sim_dict):
	# returns array of shape (batch_size, n_stars_total)
	batch_size = sim_dict['context'].shape[0]
	return np.array(
					np.unpackbits(
						sim_dict['context'].reshape(
							batch_size, int(np.ceil((N_STARS_TOTAL)/8))
						), count=N_STARS_TOTAL, axis=1
					), dtype=bool
			)

def occ_dist_weighted_by_sample(
		theta, context,
		age_bin_edges, teff_bin_edges, rp_bin_centers):

	total_expected = exoplanet_sim(theta, context)
	return total_expected

def rad_dist_weighted_by_sample(
		theta, context,
		age_bin_edges, teff_bin_edges, rp_bin_centers):

	total_expected = exoplanet_sim(theta, context).sum(axis=(2,1))
	return total_expected

def plot_posterior_estimates(fig, ax, post_draws, theta):
	theta_labels = ["w", "dw_age", "dw_teff",
					"mu_se", "dmu_se_age", "dmu_se_teff",
					"mu_sn", "dmu_sn_age", "dmu_sn_teff",
					"sig_se", "sig_sn", "eta"]
	var = 0
	for i in range(nrows):
		for j in range(ncols):
			ax[i,j].hist(post_draws[:, var], bins=20, histtype='step')
			ax[i,j].axvline(x=theta[var], linestyle=":")
			ax[i,j].set_title(theta_labels[var], fontsize=12)
			var+=1

	return fig, ax

def perform_inference(test_sims, workflow, n_samples):

	posterior_samples = np.empty((test_sims['theta'].shape[0],
									n_samples,
									test_sims['theta'][0].shape[0]
								))
	for i in range(test['theta'].shape[0]):
		observed_planet_hist = np.expand_dims(test_sims['x_planets'][i], axis=0)
		observed_star_hist = np.expand_dims(test_sims['x_stars'][i], axis=0)
		observed_context = np.expand_dims(test_sims['context'][i], axis=0)
	
		observed_data = dict(
			x_planets=observed_planet_hist,
			x_stars=observed_star_hist,
			context=observed_context
		)
		# print(observed_planet_hist.shape,
		#		observed_star_hist.shape,
		#		observed_context.shape)
	
		posterior_samples[i, :, :] = workflow.sample(
												conditions=observed_data,
												num_samples=n_samples)['theta']
	return posterior_samples


if __name__ == '__main__':

	print("STELLAR CATALOG: %s" % stellar_fname)
	print("COMPLETENESS FILE: %s" % comp_fname)
	print("OUTPUT FILE: %s" % f_out)
	print("SUMMARY NETWORK CHOICE: %d" % sn)
	print("SUMMARY NETWORK HIDDEN DIMENSION: %d" % h_dim)
	print("SUMMARY NETWORK OUTPUT DIMENSION: %d" % o_dim)
	print("COUPLING FLOW DEPTH: %d" % cf_depth)
	print("COUPLING FLOW width: %d" % cf_width)
	print("MAX TRAINING EPOCHS: %d" % epochs)
	print("TRAINING BATCH SIZE: %d" % batch)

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
	# age_bin_edges = np.linspace(-1, 1.3, age_n_bins + 1)
	# this is just to match the training data
	age_bin_edges = np.log10(np.array([1.0, 7.33333, 13.66666, 20.0]))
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
		# initial_learning_rate=
		checkpoint_filepath=f"logCompMC/checkpoints/{f_out}.keras"
	)

	print("CREATED WORKFLOW.")

	with open('training-logCompMC-logAge-noErr.pkl', 'rb') as f:
			training_data = pickle.load(f)
			print("LOADED IN TRAINING DATA")
	with open('validation-logCompMC-logAge-noErr.pkl', 'rb') as f:
			validation_data = pickle.load(f)
			print("LOADED IN VALIDATION DATA")

	# For quick checks, slice the data
	training_data_small = {
				key: value[:100_000]
				for key, value in training_data.items()
		}
	# validation_data = {
	# 			key: value[:10_000]
	# 			for key, value in validation_data.items()
	# 	}

	print("INITIAL TRAINING RUN.")

	history_0 = workflow.fit_offline(
		data=training_data_small, 
		epochs=10, 
		batch_size=batch,
		verbose=2
	)

	print("****** TRAINING ******")

	log_dir = os.path.join(
		"logCompMC",
		"tb",
		datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
	)

	tensorboard_callback = keras.callbacks.TensorBoard(
		log_dir=log_dir,
		histogram_freq=1,
		write_graph=True,
		update_freq="epoch"
	)

	callback = keras.callbacks.EarlyStopping(monitor='val_loss',
											patience=10,
											min_delta=0.01)

	history = workflow.fit_offline(
		data=training_data,
		initial_epoch=10,
		epochs=epochs+10,
		batch_size=batch,
		shuffle=True,
		validation_data=validation_data,
		validation_steps=100,
		validation_freq=2,
		callbacks=[tensorboard_callback, callback],
		verbose=2
	)

	print("****** COMPLETED TRAINING ******")

	workflow.approximator.save(f"logCompMC/models/{f_out}.keras")
	print(workflow.approximator.summary())

########################################################################

	num_training_steps = len(history.history['loss'])
	num_val_steps = len(history.history['val_loss'])

	plt.figure(figsize=(12, 5))
	plt.plot(np.arange(0, 10), history_0.history['loss'],
				label=f'Initial Training', linewidth=2)
	plt.plot(np.arange(10, num_training_steps+10), history.history['loss'],
				label=f'Training', linewidth=2)

	if len(np.arange(12, num_training_steps+12, 2))==num_val_steps:
		plt.plot(np.arange(12, num_training_steps+12, 2),
					history.history['val_loss'],
					label=f'Validation', linewidth=2)
	else:
		plt.plot(np.linspace(12, num_training_steps+12, num=num_val_steps),
					history.history['val_loss'],
					label=f'Validation', linewidth=2)

	plt.xlabel('Epoch')
	plt.ylabel('Loss')
	plt.title('Training Loss Comparison')
	plt.legend()
	plt.grid(alpha=0.3)
	plt.suptitle(f_out)
	plt.tight_layout()
	plt.savefig(f"logCompMC/diagnostics/loss_plots/{f_out}.png")

########################################################################

	test = simulator.sample(10)
	posterior_samples = perform_inference(test, workflow, 1000)

	nrows = 4
	ncols = 3
	fig, ax = plt.subplots(nrows, ncols, figsize=(12, 12), sharey=True)
	for i in range(10):
		_, _ = plot_posterior_estimates(fig, ax,
						posterior_samples[i], get_theta(test)[i])
	plt.title(f_out)
	plt.tight_layout()
	plt.savefig(f"logCompMC/diagnostics/post_dists/{f_out}.png")

########################################################################
