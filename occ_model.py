import os
import sys
import pickle
import datetime

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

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
import keras  # noqa: E402
import bayesflow as bf  # noqa: E402

from summary_network import SummaryEncoder  # noqa: E402
from exoplanet_simulator import ExoplanetSimulator  # noqa: E402
from helper_funcs import get_theta  # noqa: E402

stellar_fname = sys.argv[1]  # "../../completeness/test_stars.txt"
comp_fname = sys.argv[
    2
]  # "../../completeness/comp/out20260112_FGK_sample_stack.fits.gz"
f_pre = sys.argv[3]  # out0403
cf_depth = int(sys.argv[4])  # 16
o_dim = int(sys.argv[5])  # 16
epochs = int(sys.argv[6])  # 400
batch = int(sys.argv[7])  # 4096

f_out = f_pre + "_" + str(cf_depth) + "_" + str(o_dim) + "_" + str(epochs) + str(batch)

n_stars_total: int = 0  # set by total_stellar()


def total_stellar(stellar_fname):

    stars = pd.read_csv(stellar_fname, delimiter=",")
    global n_stars_total
    n_stars_total = len(stars)

    return n_stars_total


def load_completeness(comp_fname):

    hdulist = fits.open(comp_fname)
    cumulative_array = hdulist[0].data
    probtot_FGK = np.transpose(cumulative_array, axes=(0, 2, 1))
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
    # Define bounds for 6 parameters
    # [w0, mu_se, mu_sn, sigma_se, sigma_sn, occ_rate]

    theta = np.array(
        [
            # np.random.uniform(0.25, 0.75),    # w0
            np.random.uniform(1.0, 1.5),  # mu_se
            np.random.uniform(2.2, 3.0),  # mu_sn
            np.random.uniform(0.5, 1.5),  # sigma_se
            np.random.uniform(0.5, 1.5),  # sigma_sn
            # np.random.uniform(0.5, 2.0)       # occ_rate
        ]
    )

    return dict(theta=theta)


def meta_fn():
    # Like n_obs in the linear regression example
    # Set the number of stars to observe for this batch
    n_stars = np.random.randint(1_000, n_stars_total)
    c = np.zeros(n_stars_total, dtype=bool)
    s = np.random.choice(n_stars_total, n_stars, replace=False)
    c[s] = True
    return dict(context=np.packbits(c))


def likelihood_fn(theta, context):
    # theta: (4,) - single parameter vector

    if not hasattr(theta, "shape"):
        theta = np.array(theta)

    # Run simulator to get planet histogram
    planet_hist, avg_comp, std_comp, n_stars = exoplanet_sim(theta, context.flatten())

    return dict(
        x_planets=planet_hist.flatten(),
        x_comp=avg_comp.flatten(),
        x_comp_std=std_comp.flatten(),
        n_stars=n_stars,
        n_planets=int(planet_hist.sum()),
    )


def get_context_bits(sim_dict):
    # returns array of shape (batch_size, n_stars_total)
    batch_size = sim_dict["context"].shape[0]
    return sim_dict["context"].reshape(batch_size, int(np.ceil((n_stars_total) / 8)))


def get_context(sim_dict):
    # returns array of shape (batch_size, n_stars_total)
    return np.array(np.unpackbits(sim_dict["context"], count=n_stars_total), dtype=bool)


def occ_dist_weighted_by_sample(theta, context, rp_bin_centers):
    total_expected, _, _, _ = exoplanet_sim(theta, context)
    return total_expected


def rad_dist_weighted_by_sample(theta, context, rp_bin_centers):
    total_expected, _, _, _ = exoplanet_sim(theta, context)
    return total_expected


def plot_posterior_estimates(fig, ax, post_draws, theta, samps, i):
    theta_labels = ["mu_se", "mu_sn", "sigma_se", "sigma_sn"]
    var = 0
    for j in range(nrows):
        for k in range(ncols):
            ax[j, k].hist(post_draws[:, var], bins=20, histtype="step", color=f"C{i}")
            ax[j, k].axvline(x=theta[var], linestyle="-", color=f"C{i}", alpha=0.5)
            ax[j, k].axvline(
                x=samps["theta"]["mean"][i][0][var], linestyle=":", color=f"C{i}"
            )
            ax[j, k].set_title(theta_labels[var], fontsize=12)
            var += 1

    return fig, ax


def perform_inference(test_sims, workflow, n_samples):

    posterior_samples = np.empty(
        (test_sims["theta"].shape[0], n_samples, test_sims["theta"][0].shape[0])
    )
    for i in range(test_sims["theta"].shape[0]):
        observed_planet_hist = np.expand_dims(test_sims["x_planets"][i], axis=0)
        observed_comp = np.expand_dims(test_sims["x_comp"][i], axis=0)
        observed_comp_std = np.expand_dims(test_sims["x_comp_std"][i], axis=0)
        observed_context = np.expand_dims(test_sims["context"][i], axis=0)
        observed_stars = np.expand_dims(test_sims["n_stars"][i], axis=0)

        observed_data = dict(
            x_planets=observed_planet_hist,
            x_comp=observed_comp,
            x_comp_std=observed_comp_std,
            context=observed_context,
            n_stars=observed_stars,
        )
        print(observed_planet_hist.shape, observed_comp.shape, observed_context.shape)

        posterior_samples[i, :, :] = workflow.sample(
            conditions=observed_data, num_samples=n_samples
        )["theta"]
    return posterior_samples


if __name__ == "__main__":

    print("STELLAR CATALOG: %s" % stellar_fname)
    print("COMPLETENESS FILE: %s" % comp_fname)
    print("OUTPUT FILE: %s" % f_out)
    print("COUPLING FLOW DEPTH: %d" % cf_depth)
    print("OUTPUT DIMENSION: %d" % o_dim)
    print("MAX TRAINING EPOCHS: %d" % epochs)
    print("TRAINING BATCH SIZE: %d" % batch)

    N_STARS_TOTAL = total_stellar(stellar_fname)

    completeness, x, y = load_completeness(comp_fname)

    rp_min, rp_max = 1.0, 4.0
    rp_n_bins = 16
    rp_bin_edges = np.geomspace(rp_min, rp_max, rp_n_bins + 1)
    rp_bin_c = 0.5 * (rp_bin_edges[1:] + rp_bin_edges[:-1])

    ########################################################################

    exoplanet_sim = ExoplanetSimulator(n_stars_total, completeness, x, y, rp_bin_edges)

    simulator = bf.make_simulator([prior_fn, meta_fn, likelihood_fn])
    print("CREATED SIMULATOR.", flush=True)

    # Test it
    sim_draws = simulator.sample(10)
    print(
        sim_draws.keys()
    )  # Should have ['theta', 'context', 'x_planets', 'x_comp', 'x_comp_std', 'n_stars']
    print(sim_draws["theta"].shape)  # (10, 4)
    print(sim_draws["x_comp"].shape)  # (10, x*y)
    print(sim_draws["x_comp_std"].shape)  # (10, x*y)
    print(sim_draws["x_planets"].shape)  # (10, n_rp) - planet hist
    print(sim_draws["context"].shape)  # (10, n_total_stars//8)
    print(sim_draws["n_stars"].shape)  # (10, 1)

    ########################################################################

    adapter = (
        bf.adapters.Adapter()
        .convert_dtype(from_dtype="float64", to_dtype="float32")
        .concatenate(
            ["x_planets", "x_comp", "x_comp_std", "n_stars", "n_planets", "context"],
            into="summary_variables",
        )
        .rename("theta", "inference_variables")
    )

    planet_shape = len(rp_bin_edges) - 1
    comp_shape = (len(x), len(y))

    summary_net = SummaryEncoder(
        planet_rad_bins=rp_bin_edges,
        comp_rad_bins=y,
        planet_shape=planet_shape,
        comp_shape=comp_shape,
        context_shape=n_stars_total // 8,
        output_dim=o_dim,
    )
    print("BUILT SUMMARY NETWORK. CONFIG:")
    print(summary_net.get_config())

    inference_net = bf.networks.CouplingFlow(
        # num_params=sim_draws["theta"].shape[1],
        depth=cf_depth,
        transform="affine",
        # subnet_kwargs={'widths':[cf_width],
        # 		}
    )
    print("BUILT INFERENCE NETWORK. CONFIG:")
    print(inference_net.get_config())

    workflow = bf.BasicWorkflow(
        simulator=simulator,
        adapter=adapter,
        inference_network=inference_net,
        summary_network=summary_net,
        standardize="summary_variables",
        checkpoint_filepath=f"conv/checkpoints/{f_out}.keras",
    )

    print("CREATED WORKFLOW.", flush=True)

    ########################################################################

    # if data is not already made, let's make it
    # training_data = workflow.simulate(100_000)
    # validation_data = workflow.simulate(100_000)

    # with open('training.pkl', 'wb') as f:
    # 	pickle.dump(training_data, f)
    # 	print("SAVED TRAINING DATA")
    # with open('validation.pkl', 'wb') as f:
    # 	pickle.dump(validation_data, f)
    # 	print("SAVED VALIDATION DATA")

    # otherwise just open the file
    with open("training.pkl", "rb") as f:
        training_data = pickle.load(f)
        print("LOADED IN TRAINING DATA")
    with open("validation.pkl", "rb") as f:
        validation_data = pickle.load(f)
        print("LOADED IN VALIDATION DATA")

    ########################################################################

    print("****** TRAINING ******", flush=True)

    log_dir = os.path.join(
        "conv", "tb", datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    )

    tensorboard_callback = keras.callbacks.TensorBoard(
        log_dir=log_dir, histogram_freq=1, write_graph=True, update_freq="epoch"
    )

    callback = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, min_delta=0.01
    )

    history = workflow.fit_offline(
        data=training_data,
        initial_epoch=0,
        epochs=epochs,
        batch_size=batch,
        shuffle=True,
        validation_data=validation_data,
        validation_steps=100,
        validation_freq=2,
        callbacks=[tensorboard_callback, callback],
        verbose=2,
    )

    print("****** COMPLETED TRAINING ******", flush=True)

    workflow.approximator.save(f"conv/models/{f_out}.keras")
    print(workflow.approximator.summary())

    print("****** SAVED MODEL ******", flush=True)

    ########################################################################

    num_training_steps = len(history.history["loss"])
    num_val_steps = len(history.history["val_loss"])

    plt.figure(figsize=(12, 5))
    plt.plot(history.history["loss"], label="Training", linewidth=2)
    plt.plot(
        np.linspace(0, num_training_steps, num=num_val_steps),
        history.history["val_loss"],
        label="Validation",
        linewidth=2,
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss Comparison")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.title(f_out)
    plt.tight_layout()
    plt.savefig(f"conv/diagnostics/loss_plots/{f_out}.png")

    ########################################################################

    test = simulator.sample(10)
    posterior_samples = perform_inference(test, workflow, 1000)
    samps = workflow.estimate(conditions=test, num_samples=1_000)

    nrows = 2
    ncols = 2
    fig, ax = plt.subplots(nrows, ncols, figsize=(12, 7), sharey=True)
    for i in range(10):
        _, _ = plot_posterior_estimates(
            fig, ax, posterior_samples[i], get_theta(test)[i], samps, i
        )
    plt.suptitle(f_out)
    plt.tight_layout()
    plt.savefig(f"conv/diagnostics/post_dists/{f_out}.png")

    ########################################################################
