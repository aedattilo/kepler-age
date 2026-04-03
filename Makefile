SRC = exoplanet_simulator.py helper_funcs.py occ_model.py summary_network.py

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
