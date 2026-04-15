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

from summary_network import SummaryEncoderGap  # noqa: E402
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
# initial_epoch = int(sys.argv[8]) if len(sys.argv) > 8 else 0  # resume from epoch N

f_out = f_pre + "_" + str(cf_depth) + "_" + str(o_dim) + "_" + str(epochs)

run_dir = os.path.join("runs", f_out)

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

    c_pers = np.geomspace(min_comp_period, max_comp_period, n_comp_period)
    c_radii = np.geomspace(min_comp_rp, max_comp_rp, n_comp_rp)

    return probtot_FGK, c_pers, c_radii


PRIOR_LOWER = np.array([0.05])  # w0: super-Earth fraction
PRIOR_UPPER = np.array(
    [0.95]
)  # mu_se=1.3, mu_sn=2.4, sigma_se=0.5, sigma_sn=1.0 all fixed


def prior_fn():
    theta = np.random.uniform(PRIOR_LOWER, PRIOR_UPPER)
    return dict(theta=theta)


def simulate_sobol(n_samples, n_repeats=1):
    """
    Generate training data with Sobol-sampled theta for better prior coverage.

    n_samples: number of unique theta values (should be a power of 2)
    n_repeats: independent simulator draws per theta (different context/noise each time)
    """
    from scipy.stats import qmc

    sampler = qmc.Sobol(d=len(PRIOR_LOWER), scramble=True)
    unit_samples = sampler.random(n_samples)
    thetas = qmc.scale(unit_samples, PRIOR_LOWER, PRIOR_UPPER)

    if n_repeats > 1:
        thetas = np.repeat(thetas, n_repeats, axis=0)

    n_total = len(thetas)
    rows = []
    for i, theta in enumerate(thetas):
        if i % 10_000 == 0:
            print(f"  simulating {i}/{n_total}...", flush=True)
        context = meta_fn()["context"]
        obs = likelihood_fn(theta, context)
        rows.append({"theta": theta, "context": context, **obs})

    return {
        "theta": np.stack([r["theta"] for r in rows]).astype(np.float64),
        "context": np.stack([r["context"] for r in rows]),
        "x_planets": np.stack([r["x_planets"] for r in rows]).astype(np.float64),
        "x_comp": np.stack([r["x_comp"] for r in rows]).astype(np.float64),
        "x_comp_std": np.stack([r["x_comp_std"] for r in rows]).astype(np.float64),
        "n_stars": np.array([r["n_stars"] for r in rows], dtype=np.float64).reshape(
            -1, 1
        ),
        "n_planets": np.array([r["n_planets"] for r in rows], dtype=np.float64).reshape(
            -1, 1
        ),
    }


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
    ax.hist(post_draws[:, 0], bins=20, histtype="step", color=f"C{i}")
    ax.axvline(x=theta[0], linestyle="-", color=f"C{i}", alpha=0.5)
    ax.axvline(x=samps["theta"]["mean"][i][0][0], linestyle=":", color=f"C{i}")
    ax.set_title("w0 (super-Earth fraction)", fontsize=12)
    return fig, ax


def perform_inference(test_sims, workflow, n_samples):

    n_obs = test_sims["theta"].shape[0]
    n_params = test_sims["theta"].shape[1]
    posterior_samples = np.empty((n_obs, n_samples, n_params))

    for i in range(n_obs):
        single_obs = {k: np.expand_dims(v[i], axis=0) for k, v in test_sims.items()}
        result = workflow.sample(conditions=single_obs, num_samples=n_samples)
        posterior_samples[i, :, :] = result["theta"]

    return posterior_samples


if __name__ == "__main__":

    print("STELLAR CATALOG: %s" % stellar_fname)
    print("COMPLETENESS FILE: %s" % comp_fname)
    print("RUN DIRECTORY: %s" % run_dir)
    print("COUPLING FLOW DEPTH: %d" % cf_depth)
    print("OUTPUT DIMENSION: %d" % o_dim)
    print("MAX TRAINING EPOCHS: %d" % epochs)
    print("TRAINING BATCH SIZE: %d" % batch)

    os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "tb"), exist_ok=True)

    N_STARS_TOTAL = total_stellar(stellar_fname)

    completeness, c_pers, c_radii = load_completeness(comp_fname)

    # Two bins split at the radius gap (1.8 R_earth)
    rp_bin_edges = np.array([1.0, 1.8, 4.0])

    ########################################################################

    exoplanet_sim = ExoplanetSimulator(
        n_stars_total,
        completeness,
        c_radii,
        c_pers,
        rp_bin_edges,
        sigma_max=0.10,
        fixed_mu_se=1.3,
        fixed_mu_sn=2.4,
        fixed_sigma_se=0.25,
        fixed_sigma_sn=0.5,
        fixed_occ_rate=25.0,
    )

    simulator = bf.make_simulator([prior_fn, meta_fn, likelihood_fn])
    print("CREATED SIMULATOR.", flush=True)

    # Test it
    sim_draws = simulator.sample(10)
    print(
        sim_draws.keys()
    )  # Should have ['theta', 'context', 'x_planets', 'x_comp', 'x_comp_std', 'n_stars']
    print(sim_draws["theta"].shape)  # (10, 4)
    print(sim_draws["x_comp"].shape)  # (10, c_pers*c_radii)
    print(sim_draws["x_comp_std"].shape)  # (10, c_pers*c_radii)
    print(sim_draws["x_planets"].shape)  # (10, n_rp) - planet hist
    print(sim_draws["context"].shape)  # (10, n_total_stars//8)
    print(sim_draws["n_stars"].shape)  # (10, 1)

    ########################################################################

    adapter = (
        bf.adapters.Adapter()
        .convert_dtype(from_dtype="float64", to_dtype="float32")
        .concatenate(
            ["x_planets", "x_comp", "x_comp_std", "n_stars", "n_planets"],
            into="summary_variables",
        )
        .rename("theta", "inference_variables")
    )

    planet_shape = len(rp_bin_edges) - 1
    comp_shape = (len(c_pers), len(c_radii))

    summary_net = SummaryEncoderGap(
        planet_rad_bins=rp_bin_edges,
        comp_rad_bins=c_radii,
        planet_shape=planet_shape,
        comp_shape=comp_shape,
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
        standardize="inference_variables",
        checkpoint_filepath=os.path.join(run_dir, "checkpoints", "model.keras"),
    )

    print("CREATED WORKFLOW.", flush=True)

    # if initial_epoch > 0:
    #     resume_run = (
    #         f_pre + "_" + str(cf_depth) + "_" + str(o_dim) + "_" + str(initial_epoch)
    #     )
    #     resume_path = os.path.join("runs", resume_run, "model.keras")
    #     print(f"RESUMING FROM {resume_path} AT EPOCH {initial_epoch}", flush=True)
    #     workflow.approximator = keras.saving.load_model(resume_path)
    #     workflow.optimizer = (
    #         workflow.approximator.optimizer
    #     )  # prevent LR schedule reset

    ########################################################################

    if not os.path.exists("training_gap.pkl"):
        print("SIMULATING TRAINING DATA (Sobol)...", flush=True)
        training_data = simulate_sobol(n_samples=65_536, n_repeats=2)
        with open("training_gap.pkl", "wb") as fw:
            pickle.dump(training_data, fw)
        print("SAVED TRAINING DATA", flush=True)
    else:
        with open("training_gap.pkl", "rb") as fr:
            training_data = pickle.load(fr)
        print("LOADED TRAINING DATA", flush=True)

    if not os.path.exists("validation_gap.pkl"):
        print("SIMULATING VALIDATION DATA (Sobol)...", flush=True)
        validation_data = simulate_sobol(n_samples=8_192, n_repeats=1)
        with open("validation_gap.pkl", "wb") as fw:
            pickle.dump(validation_data, fw)
        print("SAVED VALIDATION DATA", flush=True)
    else:
        with open("validation_gap.pkl", "rb") as fr:
            validation_data = pickle.load(fr)
        print("LOADED VALIDATION DATA", flush=True)

    ########################################################################

    print("****** TRAINING ******", flush=True)

    log_dir = os.path.join(
        run_dir, "tb", datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    )

    tensorboard_callback = keras.callbacks.TensorBoard(
        log_dir=log_dir, histogram_freq=1, write_graph=True, update_freq="epoch"
    )

    callback = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=50,
        min_delta=0.0001,  # restore_best_weights=True
    )

    history = workflow.fit_offline(
        data=training_data,
        # initial_epoch=initial_epoch,
        epochs=epochs,
        # keep_optimizer=initial_epoch > 0,
        batch_size=batch,
        shuffle=True,
        validation_data=validation_data,
        validation_steps=100,
        validation_freq=2,
        callbacks=[tensorboard_callback, callback],
        verbose=2,
    )

    print("****** COMPLETED TRAINING ******", flush=True)

    workflow.approximator.save(os.path.join(run_dir, "model.keras"))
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
    plt.savefig(os.path.join(run_dir, "loss.png"))

    ########################################################################

    test = simulator.sample(10)
    posterior_samples = perform_inference(test, workflow, 1000)
    samps = workflow.estimate(conditions=test, num_samples=1_000)

    fig, ax = plt.subplots(1, 1, figsize=(6, 4))
    for i in range(10):
        _, _ = plot_posterior_estimates(
            fig, ax, posterior_samples[i], get_theta(test)[i], samps, i
        )
    plt.suptitle(f_out)
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "post_dists.png"))

    ########################################################################

    # Set the number of posterior draws you want to get
    num_samples = 2_000

    # Simulate validation data (unseen during training)
    val_sims = simulator.sample(10)

    # Obtain num_samples samples of the parameter posterior for every validation dataset
    post_draws = workflow.sample(conditions=val_sims, num_samples=num_samples)

    # post_draws is a dictionary of draws with one element per named parameters
    # post_draws.keys()

    for i in range(10):
        f = bf.diagnostics.plots.pairs_posterior(
            estimates=post_draws,
            targets=val_sims,
            dataset_id=i,
            # variable_names=par_names,
        )
        plt.show()
