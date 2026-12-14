# sbiocc: exoplanet occurrence rates by stellar age with simulation-based inference

`sbiocc` measures planet occurrence rates in subsamples of Kepler stars using neural posterior estimation (via [BayesFlow](https://bayesflow.org/v2.1.1/index.html)). A forward simulator generates synthetic Kepler catalogs from population parameters, a network is trained to invert it, and the trained network is applied to the observed Kepler data. We aim to compare occurrence by stellar age and detect a shift in the radius gap.

This repository contains all the code to run inference on any Kepler sample and to reproduce the workflow of [Dattilo & Ford](https://arxiv.org).

## To use the trained models

### 1. Download additional data from [Zenodo](https://doi.org/10.5281/zenodo.25021532)

Place the 25×25 Kepler completeness cube at `completeness/out20260429_merged_25x25_stack.fits.gz`. The cube gives per-star completeness on a period–radius grid and includes the Kepler IDs in FITS extension 1.

Extract the model archive at the repository root so the member directories are under `runs/ensemble/`. Each member has a `model.keras` file and a `config.json`.

Install the Python environment once if you have a fresh checkout.

```bash
conda create -n age-jax python=3.11
conda activate age-jax
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

### 2. Define your stellar and planet samples

| Input | Example file | Columns used by the example |
|---|---|---|
| Parent stellar catalog | `stellarCatalogs/dr25-berger-lu-bouma-merged.csv` | `kepid`, one row per star |
| Planet sample | `koiCatalogs/dr25-merged-PCs.csv` | Host `kepid` and `corrected_prad` in Earth radii, one row per planet candidate |
| Stellar subsample (optional) | A CSV you create | `kepid` for each star to include |

Supply a planet CSV with the selection you want to analyze. The inference script selects planets by host ID and bins their radii using the trained model's bin edges. With no stellar subsample file, it uses the entire parent stellar catalog.

### 3. Run `scripts/infer.py`

Pass the path to one ensemble member to use it as a standalone trained model.

```bash
python scripts/infer.py \
    stellarCatalogs/dr25-berger-lu-bouma-merged.csv \
    completeness/out20260429_merged_25x25_stack.fits.gz \
    koiCatalogs/dr25-merged-PCs.csv \
    runs/ensemble/2param/member_00 \
    --star_id_col kepid --planet_star_id_col kepid \
    --planet_rad_col corrected_prad --n_post 2000 \
    --out_dir runs/inference/2param_member_00
```

Add `--subsample_fname path/to/stars.csv` to analyze a stellar subsample. The output directory contains:

- `posterior_samples.npz` with posterior draws, parameter labels, the observed planet histogram and its bin edges, and star and planet counts.
- `posterior.png` with the posterior distributions.
- `ppc.png` with the posterior predictive check.

To pool posterior draws across all members, pass the ensemble directory to
`scripts/infer_ensemble.py`.

```bash
python scripts/infer_ensemble.py \
    stellarCatalogs/dr25-berger-lu-bouma-merged.csv \
    completeness/out20260429_merged_25x25_stack.fits.gz \
    koiCatalogs/dr25-merged-PCs.csv runs/ensemble/2param \
    --star_id_col kepid --planet_rad_col corrected_prad \
    --out_dir runs/inference/2param_ensemble
```


## Citation

If you use this code or the trained models, please cite Anne Dattilo and Eric B. Ford, *Sample Size Requirements for Detecting Age Evolution of the Planet Radius Distribution*.

<!-- Add the arXiv identifier and dataset DOI here when available. -->

```bibtex
@software{sbiocc,
  author  = {Dattilo, Anne},
  title   = {sbiocc: exoplanet occurrence rates by stellar age with simulation-based inference},
  year    = {2026},
  url     = {https://github.com/aedattilo/kepler-age},
}
```

## License

The code is released under the [MIT License](LICENSE). The input catalogs draw on Berger et al. (2020), Lu et al. (2021), Bouma et al. (2024), and Thompson et al. (2018).
