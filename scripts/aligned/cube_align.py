"""Align the completeness cube's rows with a stellar catalog.

The cube's rows follow the KIC list in its HDU 1 (`kiclist`), not the row order of
the stellar catalog: in out20260429_merged_25x25_stack no row lines up with
dr25-berger-lu-bouma-merged.csv (found 2026-10-27). Indexing the cube by catalog
row gives every star some other star's completeness. Training is unaffected (the
simulator draws random rows), but every catalog-selected subset is.

`load_aligned_completeness` reorders the rows to the catalog and, when the catalog
has radius and logg columns, checks the result physically. At the largest radius,
where detection saturates, the cube is
the geometric transit probability and so must track each star's R*/a. KeplerPORTs
built the cube from the catalog's `radius` (Berger's Gaia radius) and `logg` (DR25),
with mass = g R^2 / G; R*/a from those same columns reproduces an aligned cube with
correlation 0.994 (1.000 on the B20 stars).
"""

import numpy as np
import pandas as pd
from astropy.io import fits

from sbiocc import occ_model as om

MIN_CORR = 0.95  # aligned: 0.994 (all rows), 1.000 (B20); misaligned: ~0.00


def cube_kiclist(comp_fname):
    """KIC of every cube row, from the cube's HDU 1."""
    with fits.open(comp_fname) as h:
        return np.asarray(h[1].data["kiclist"], dtype=np.int64)


def align_rows(completeness, kiclist, kepids):
    """Reorder cube rows to `kepids` (one row per catalog star, in catalog order)."""
    kepids = np.asarray(kepids, dtype=np.int64)
    row_of = pd.Series(np.arange(len(kiclist)), index=kiclist)
    missing = ~np.isin(kepids, kiclist)
    if missing.any():
        raise ValueError(
            f"{missing.sum()} catalog stars have no cube row, e.g. {kepids[missing][:5]}"
        )
    return completeness[row_of[kepids].values]


def alignment_corr(completeness, c_pers, stars, period=20.0):
    """Correlation of the saturated (largest-radius) cube with each star's R*/a,
    computed from the cube's own inputs (`radius`, `logg`) as KeplerPORTs does."""
    r = stars["radius"].values.astype(float)
    m = 10.0 ** stars["logg"].values.astype(float) * r**2 / 10.0**4.437  # Msun
    r_over_a = r / (215.03 * (m * (period / 365.25) ** 2) ** (1 / 3))
    geom = completeness[:, np.argmin(np.abs(c_pers - period)), -1]
    ok = np.isfinite(r_over_a) & np.isfinite(geom)
    return np.corrcoef(geom[ok], r_over_a[ok])[0, 1]


def load_aligned_completeness(comp_fname, stars, id_col="kepid", min_corr=MIN_CORR):
    """`om.load_completeness`, with rows reordered to match `stars` and checked.

    stars: the stellar catalog DataFrame, in the row order the caller indexes by.
    """
    completeness, c_pers, c_radii = om.load_completeness(comp_fname)
    kiclist = cube_kiclist(comp_fname)
    already = len(kiclist) == len(stars) and (kiclist == stars[id_col].values).all()
    if not already:
        completeness = align_rows(completeness, kiclist, stars[id_col].values)

    row_status = "already in" if already else "reordered to"
    if not {"radius", "logg"}.issubset(stars.columns):
        print(f"completeness cube: rows {row_status} catalog order by Kepler ID", flush=True)
        return completeness, c_pers, c_radii

    corr = alignment_corr(completeness, c_pers, stars)
    print(
        f"completeness cube: rows {row_status} catalog order; "
        f"corr(saturated cube, R*/a) = {corr:.3f}",
        flush=True,
    )
    if corr < min_corr:
        raise ValueError(
            f"cube still looks misaligned: corr(saturated cube, R*/a) = {corr:.3f} "
            f"< {min_corr}"
        )
    return completeness, c_pers, c_radii
