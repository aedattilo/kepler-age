# Pipeline

End-to-end workflow for exoplanet occurrence rate inference.
Run the full pipeline with `./run_pipeline.sh` or individual steps below.

## Step 1: Generate simulation configs

**Script:** `gen_sim_config.py`
**Question:** What simulation parameters should Julia use?

```bash
# Single production config
python gen_sim_config.py single 6param stars.csv comp.fits.gz config_6param.json

# All sweep configs (train + val per model)
python gen_sim_config.py sweep stars.csv comp.fits.gz sweep_configs/
```

**Output:** JSON config files consumed by `simulate_training.jl`.

## Step 2: Generate training data (Julia)

**Script:** `simulate_training.jl` (via `gen_sweep_data.sh`)
**Question:** N/A (data generation, not inference).

```bash
julia -t auto simulate_training.jl config_6param.json training_6param.npz
# Or batch:
./gen_sweep_data.sh sweep_configs/ sweep_data/
```

**Output:** NPZ files with `theta`, `x_planets`, `x_comp`, `x_comp_std`, `n_stars`, `n_planets`.

## Step 3: Train model

**Script:** `train.py`
**Question:** Can the network learn to invert the simulator?

```bash
python train.py stars.csv comp.fits.gz 5param runs/production_5param \
    --data_dir sweep_data/ --epochs 5000 --batch_size 512
```

**Input:** Stellar catalog, completeness FITS, model name, optional pre-generated NPZ data.
**Output:** `model.keras`, `config.json`, `loss.png`, `checkpoints/`, `tb/`.

## Step 4: SBC validation

**Script:** `sbc.py`
**Question:** Is the trained network well-calibrated (unbiased posteriors)?

```bash
python sbc.py stars.csv comp.fits.gz runs/production_5param --n_sbc 500
```

**Output:** SBC rank histograms and ECDF plots.

## Step 5: N_stars sweep evaluation

**Script:** `eval_nstars.py`
**Question:** How many stars are needed to constrain each parameter?

```bash
python eval_nstars.py stars.csv comp.fits.gz runs/production_5param sweeps/nstars_sweep \
    --n_stars 500 1000 2000 5000 10000 20000 50000 90000 \
    --n_test 100 --n_post 500
```

**Input:** Trained model directory.
**Output:** `{model}_{n_stars:05d}/recovery_data.npz` + recovery and SBC plots per n_stars.

## Step 6: Plot sweep results

**Script:** `plot_nstars_sweep.py`
**Question:** At what n_stars does posterior width plateau for each model?

```bash
python plot_nstars_sweep.py sweeps/nstars_sweep
```

**Output:** Summary plots (`nstars_sweep_width68.png`, `nstars_sweep_bias.png`, etc.).

## Step 7: Inference on real data

**Script:** `infer.py`
**Question:** What are the occurrence rate parameters for the full FGK sample?

```bash
python infer.py stars.csv comp.fits.gz planets.csv runs/production_5param \
    --n_post 2000 --out_dir runs/production_5param/infer_full
```

**Output:** Posterior samples and corner plots.

## Step 8: Age-split inference

**Script:** `mc_age_cut.py`
**Question:** Do old and young stars have different radius distributions?

```bash
python mc_age_cut.py stars.csv comp.fits.gz planets.csv runs/production_5param \
    --age_cut 1.0 --n_mc 200 --n_post 1000 \
    --out_dir runs/production_5param/mc_age
```

**Output:** Old/young posteriors with MC age uncertainty propagation.

## Step 9: Power analysis

**Script:** `power_analysis.py`
**Question:** How large a shift in mu_sn can we detect at a given sample size?

```bash
python power_analysis.py comp.fits.gz runs/production_5param \
    --fix_params w0=0.7 mu_sn=2.4 occ_rate=1.5 \
    --param_name mu_sn \
    --delta_vals 0.02 0.05 0.1 0.15 0.2 0.3 \
    --n_young_vals 500 1000 2000 5000 10000 \
    --out_dir runs/production_5param/power
```

**Output:** Power curves showing detectable shift vs. sample size.

## Convenience scripts

- `run_sweep.sh` — Steps 3 + 5 + 6 for all model variants (sweep mode).
- `run_pipeline.sh` — Full pipeline, steps 1-9. Use `--step N` to resume.
- `gen_sweep_data.sh` — Batch Julia data generation for all sweep configs.
