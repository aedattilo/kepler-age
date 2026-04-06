SRC = exoplanet_simulator.py exoplanet_simulator_gap.py exoplanet_simulator_sandbox.py \
      helper_funcs.py occ_model.py occ_model_gap.py occ_model_sandbox.py \
      summary_network.py sbc.py sbc_gap.py sbc_sandbox.py \
      plot_recovery_gap.py plot_recovery_sandbox.py \
      train_occ_rate_sweep.py plot_occ_rate_sweep.py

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
