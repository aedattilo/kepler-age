# Exoplanet Occurrence Rate Inference

## Project Overview

This project measures planet occurrence rates across subsamples of Kepler stars using
simulation-based Bayesian inference (BayesFlow/NPE). The core goal is to compare
occurrence rates across stellar subgroups (e.g., by age, temperature) by splitting
the Kepler catalog into user-defined subsamples and inferring population parameters
for each. The ultimate scientific deliverable is a plot of **planet radius vs. NPPS**
(Number of Planets Per Star) for each subsample, compared across subgroups to detect
shifts in the radius gap.

## Architecture

- `occ_model.py` — Main entry point. Defines BayesFlow prior/likelihood/meta
  functions, generates training data (Sobol-sampled), builds and trains the network.
- `exoplanet_simulator.py` — Forward simulator (`ExoplanetSimulator`). Given
  population parameters and a stellar context mask, draws a synthetic planet
  population and returns a radius histogram with completeness information.
- `summary_network.py` — Custom Keras summary network (`SummaryEncoderDense`).
  Compresses planet histogram, completeness map, and stellar count into a 32-d
  embedding for the normalizing flow.
- `helper_funcs.py` — Utility functions for reshaping BayesFlow simulation
  dictionaries and computing intrinsic occurrence distributions analytically.

## Parameter Space

Currently inferring 4 parameters: `mu_se`, `mu_sn`, `sigma_se`, `sigma_sn`.
The full intended model infers 6: add `w0` and `occ_rate`, which are currently
hardcoded in `exoplanet_simulator.py` (`w0=0.75`, `occ_rate=25.0`). The age/teff
dependent parameters in `helper_funcs.py` are from an earlier iteration and will
not be included.

Other hardcoded simulator values:
- Period distribution: broken power law, P^1.9 below 7.6 days, flat above
- Radius measurement noise: 2–30% fractional uncertainty, inversely scaled with
  per-star detection completeness

## From Observed Counts to NPPS

```
intrinsic planets → × completeness → observed (detected) counts
NPPS per bin = (observed counts / mean completeness per bin) / N★
```

This is approximately what the `idem` channel in the summary network computes.
`occ_rate` sets the overall normalization and is currently hardcoded; when added
to the inference, the NPPS curve will itself carry posterior uncertainty.

## summary_variables Concatenation Order

Critical for correct slicing in `summary_network.py`:

```
[x_planets (16) | x_comp (225) | x_comp_std (225) | n_stars (1) | n_planets (1)]
= 468 total
```

## Training Data

- `training.pkl` / `validation.pkl` — active datasets; loaded if they exist,
  regenerated if not. Delete to force regeneration.
- Sobol sampling requires `n_samples` to be a power of 2.
- Current sizes: 262,144 unique thetas × 2 repeats = 524,288 training; 16,384 validation.
- Framework: **BayesFlow 2.0**, TensorFlow backend (`KERAS_BACKEND=tensorflow`).
  Inference network: `bf.networks.CouplingFlow` (depth 16).

## Run Naming Convention

`runs/{prefix}_{cf_depth}_{output_dim}_{epochs}/` — e.g. `runs/out0404-sobol_16_32_300/`

Each run directory contains: `loss.png`, `post_dists.png`, `model.keras`, `checkpoints/`, `tb/`

## Known Limitations

- `sigma_se` and `sigma_sn` are hard to constrain from a 16-bin histogram with
  two overlapping Gaussians. Posterior width is set by the data, not training set size.
- SBC (simulation-based calibration) has not yet been run and should be completed
  before applying the model to real data.

## Workflow

After any code change, always run:

```
make check
```

All checks must pass before considering work complete.
