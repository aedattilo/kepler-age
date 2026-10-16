# sbiocc: exoplanet occurrence rates by stellar age with simulation-based inference

`sbiocc` measures planet occurrence rates in subsamples of Kepler stars using
neural posterior estimation (BayesFlow). A forward simulator generates synthetic
Kepler catalogs from population parameters; a network is trained to invert it;
and the trained network is applied to real planet and star data. The scientific
goal is to compare occurrence by stellar age and detect a shift in the radius gap.

This README walks through the full pipeline, from raw catalogs to paper figures.
All commands are run from the repository root.

## Contents

1. [Install](#1-install)
2. [Inputs](#2-inputs)
3. [Pipeline overview](#3-pipeline-overview)
4. [Run it](#4-run-it)
5. [Repository layout](#5-repository-layout)
6. [Citation](#6-citation)
7. [License](#7-license)

## 1. Install

Python 3.11 and Julia 1.12 are required (Julia only for training-data generation).

```bash
conda create -n age-jax python=3.11
conda activate age-jax
pip install -r requirements.txt        # pinned versions of the working environment
pip install -e . --no-deps             # install the sbiocc package from src/
```

`requirements.txt` pins the exact versions used for the results. Use
`--no-deps` for the package so pip does not re-resolve them. For development
tools (pytest, black, flake8, mypy) use `requirements-dev.txt`.

Julia dependencies are listed in `Project.toml` / `Manifest.toml`:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

`train.py` and `compare_simulated.py` default to `KERAS_BACKEND=jax`; the
evaluation and inference scripts default to `tensorflow`. Set `KERAS_BACKEND`
in your shell to override either.

## 2. Inputs

Three input files are needed. Paths below are the defaults used throughout.

| Input             | Default path                            | Contents                       |
|-------------------|-----------------------------------------|--------------------------------|
| Stellar catalog   | `stellarCatalogs/`                      | Kepler DR25 target stars       |
|                   | `dr25-berger-lu-bouma-merged.csv`       |                                |
|-------------------|-----------------------------------------|--------------------------------|
| Completeness cube | `completeness/`                         | Per-star detection completeness|
|                   | `out20260429_merged_25x25_stack.fits.gz`|  on a 25×25 period–radius grid |
|-------------------|-----------------------------------------|--------------------------------|
| Planet catalog    | `koiCatalogs/dr25-merged-PCs.csv`       | Planet candidates              |

> TODO: add download links / provenance for these files before publishing.

## 3. Pipeline overview

```
1  scripts/gen_sim_config.py     -> configs/{model}.json
2  simulate_training.jl          -> data/{model}_train.h5, {model}_val.h5
3  scripts/train.py              -> runs/production/{model}/model.keras
4  scripts/eval_nstars.py        -> .../eval/{model}_{n_stars}/recovery_data.npz
5  scripts/sbc.py                -> SBC calibration plots
6  scripts/compare_simulated.py  -> MCMC vs SBI on synthetic data
7  scripts/infer.py              -> posterior on real data
   plotting/plot_*.py            -> paper/figures/, paper/metrics/
```

Five model variants are defined in `src/sbiocc/model_configs.json`:

| Model    | Free parameters                                |
|----------|------------------------------------------------|
| `2param` | w0, occ_rate                                   |
| `3param` | w0, mu_sn, occ_rate                            |
| `4param` | w0, mu_se, mu_sn, occ_rate                     |
| `5param` | w0, mu_se, mu_sn, sigma_sn, occ_rate           |
| `6param` | w0, mu_se, mu_sn, sigma_se, sigma_sn, occ_rate |

## 4. Run it

The example uses `2param`. Substitute any model name.

```bash
STELLAR=stellarCatalogs/dr25-berger-lu-bouma-merged.csv
COMP=completeness/out20260429_merged_25x25_stack.fits.gz
PLANETS=koiCatalogs/dr25-merged-PCs.csv
MODEL=2param
```

### Step 1. Simulation config

Edit `configs/{model}.json` (data paths, `n_train`, `n_val`, `seed`; `n_train`
must be a power of 2, since sampling is Sobol). Priors and architecture live in
`src/sbiocc/model_configs.json`, the single source of truth.

To generate configs from the command line:

```bash
python scripts/gen_sim_config.py single $MODEL $STELLAR $COMP configs/$MODEL.json
python scripts/gen_sim_config.py sweep  $STELLAR $COMP configs/    # all models
```

### Step 2. Training data (Julia)

```bash
julia --project=. -t auto simulate_training.jl configs/$MODEL.json data/
# or all five models:
for m in 2param 3param 4param 5param 6param; do
    julia --project=. -t auto simulate_training.jl configs/$m.json data/
done
```

This writes `data/{model}_train.h5` and `data/{model}_val.h5`. The 6param set
(524,288 train samples) is large, so budget disk and time accordingly.

### Step 3. Train

```bash
python scripts/train.py $STELLAR $COMP $MODEL runs/production/$MODEL \
    --data_dir data/ --epochs 5000 --batch_size 2048
```

Outputs `model.keras`, `config.json`, `history.pkl` and `loss.png` in the run
directory.

### Step 4. Evaluate recovery vs. number of stars

```bash
python scripts/eval_nstars.py $STELLAR $COMP runs/production/$MODEL \
    runs/production/$MODEL/eval --core_prior \
    --n_stars 1000 2000 5000 10000 17000 40000 85000 --n_test 100 --n_post 500
```

Each `eval/{model}_{n_stars}/` holds `recovery_data.npz`, `recovery.png`,
`sbc_ecdf.png`, `sbc_ranks.png`, `bias.png` and `config.json`.

### Step 5. Simulation-based calibration

```bash
python scripts/sbc.py $COMP runs/production/$MODEL --n_sbc 500
```

### Step 6. MCMC vs. SBI on synthetic data

```bash
python scripts/compare_simulated.py $STELLAR $COMP runs/production/$MODEL $MODEL \
    --n_stars 17000 85000
# add --ensemble for a pooled-ensemble posterior
```

Writes to `runs/simulated_{model}/`.

### Step 7. Inference on real data

```bash
python scripts/infer.py $STELLAR $COMP $PLANETS runs/production/$MODEL \
    --star_id_col kepid --planet_star_id_col kepid --planet_rad_col corrected_prad \
    --n_post 2000 --out_dir runs/production/$MODEL/infer_full
```

### Paper figures

Plotting scripts read the evaluation outputs above and write figures to
`paper/figures/` and a companion `.txt` of metrics to `paper/metrics/`. Most
take `--prod_dir` / `--run`, so they work against `runs/production`,
`runs/ensemble` or `runs/young`.

| Script `plotting/`        | Figure                                           |
|---------------------------|--------------------------------------------------|
| `plot_recovery_ladder.py` | True vs. inferred recovery across all models     |
| `plot_sbc_ecdf_ladder.py` | SBC ECDF difference across all models            |
| `plot_sweep.py`           | Posterior width vs. n_stars                      |
| `plot_violin_nstars3.py`  | Residual violins by model                        |
| `plot_mcmc_comparison.py` | MCMC vs. SBI corner plots with chain diagnostics |
| `plot_min_shift.py`       | Minimum detectable shift vs. (N_young, N_old)    |
| `plot_contamination.py`   | Planets required vs. age-contamination fraction  |
| `plot_bias_forest.py`     | Bias and calibration summary                     |

For example:

```bash
python plotting/plot_recovery_ladder.py --prod_dir runs/ensemble --n_stars 85000
python plotting/plot_sweep.py --prod_dir runs/ensemble
```

Run `python plotting/<script>.py --help` for each script's options.

## 5. Repository layout

```
src/sbiocc/        library: simulator, summary networks, BayesFlow functions,
                   model configs, ensemble, model loading, MCMC, metrics writer
scripts/           pipeline steps (train, eval, sbc, infer, mc_age_cut, ...)
plotting/          paper-figure and diagnostic plots
simulate_training.jl, Project.toml, Manifest.toml   Julia training-data generator
configs/           per-model run configs
tests/             pytest suite
paper/             manuscript, figures/, metrics/
runs/              trained models and evaluations (not tracked)
data/              training sets (not tracked)
```

## 6. Citation

If you use this code or the trained models, please cite the paper and the
archived software release.

> TODO: fill in once the paper is on arXiv / accepted and the Zenodo record exists.

```bibtex
@article{TODO,
  author  = {TODO},
  title   = {TODO},
  journal = {TODO},
  year    = {TODO},
  eprint  = {TODO},
}

@software{sbiocc,
  author  = {TODO},
  title   = {sbiocc: exoplanet occurrence rates by stellar age with simulation-based inference},
  year    = {TODO},
  version = {TODO},
  doi     = {TODO},
  url     = {https://github.com/aedattilo/kepler-age},
}
```

## 7. License

The code is released under the [MIT License](LICENSE). The input catalogs
(Section 2) and any released trained models or data products carry their own
terms; see the notes accompanying each.
