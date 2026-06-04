SRC = exoplanet_simulator.py \
      helper_funcs.py occ_model.py model_configs.py \
      summary_network.py sbc.py sbc_gap.py sbc_sandbox.py \
      plot_recovery_gap.py plot_recovery_sandbox.py \
      train_occ_rate_sweep.py plot_occ_rate_sweep.py \
      train.py eval_nstars.py plot_nstars_sweep.py \
      gen_sim_config.py \
      infer.py mc_age_cut.py \
      power_analysis.py

.PHONY: check format lint typecheck test test-slow

check: format lint typecheck test

format:
	black $(SRC)

lint:
	flake8 --max-line-length=100 $(SRC)

typecheck:
	mypy --ignore-missing-imports $(SRC)

test:
	pytest -m "not slow" --cov=. --cov-report=term-missing

test-slow:
	pytest --cov=. --cov-report=term-missing
