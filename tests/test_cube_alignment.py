import numpy as np
import pandas as pd
from astropy.io import fits

from scripts.aligned.cube_align import load_aligned_completeness


def test_align_cube_to_catalog_with_only_kepler_ids(tmp_path):
    cube_path = tmp_path / "completeness.fits"
    # FITS stores each grid as radius × period. Give each star a distinct grid.
    grids = np.arange(18, dtype=np.float32).reshape(3, 3, 2) / 20
    image = fits.PrimaryHDU(grids)
    image.header.update(
        MINPER=1.0, MAXPER=500.0, NPER=2, MINRP=0.5, MAXRP=22.0, NRP=3
    )
    ids = fits.BinTableHDU.from_columns(
        [fits.Column(name="kiclist", format="J", array=[101, 102, 103])]
    )
    fits.HDUList([image, ids]).writeto(cube_path)

    catalog = pd.DataFrame({"KIC": [103, 101]})
    completeness, periods, radii = load_aligned_completeness(
        cube_path, catalog, id_col="KIC"
    )

    np.testing.assert_array_equal(completeness[0], grids[2].T)
    np.testing.assert_array_equal(completeness[1], grids[0].T)
    np.testing.assert_allclose(periods, [1.0, 500.0])
    np.testing.assert_allclose(radii, [0.5, np.sqrt(0.5 * 22.0), 22.0])
