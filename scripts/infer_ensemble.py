"""Run pooled ensemble inference on observed stellar and planet samples.

Usage: python scripts/infer_ensemble.py STARS CUBE PLANETS ENSEMBLE_DIR

Use --help for the same sample selection and posterior options as infer.py.
The completeness cube is aligned to the stellar catalog by Kepler ID.
"""

from infer import main


if __name__ == "__main__":
    main(use_ensemble=True)
