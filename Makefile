SRC = src/sbiocc/exoplanet_simulator.py src/sbiocc/helper_funcs.py \
      src/sbiocc/occ_model.py src/sbiocc/model_configs.py \
      src/sbiocc/model_io.py src/sbiocc/summary_network.py \
      scripts/sbc.py scripts/train.py scripts/eval_nstars.py \
      scripts/gen_sim_config.py scripts/infer.py scripts/mc_age_cut.py \
      scripts/power_analysis.py plotting/plot_nstars_sweep.py

.PHONY: check format lint typecheck test test-slow

check: format lint typecheck test

format:
	black $(SRC)

lint:
	flake8 --max-line-length=100 $(SRC)

typecheck:
	mypy --ignore-missing-imports $(SRC)

test:
	pytest -m "not slow" --cov=sbiocc --cov-report=term-missing

test-slow:
	pytest --cov=sbiocc --cov-report=term-missing
