"""masks_to_vector footprints cover whole pixels."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from geoai.utils.raster import masks_to_vector


def test_footprint_matches_mask_pixels(tmp_path):
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[10:30, 10:30] = 255  # 20 x 20 px building, 1 m pixels
    path = tmp_path / "mask.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=40,
        height=40,
        count=1,
        dtype="uint8",
        crs="EPSG:32611",
        transform=from_origin(500000, 4000000, 1, 1),
    ) as dst:
        dst.write(mask, 1)

    gdf = masks_to_vector(str(path), min_object_area=10)

    assert len(gdf) == 1
    assert gdf.geometry.iloc[0].area == pytest.approx(400.0)
    assert tuple(gdf.total_bounds) == pytest.approx(
        (500010.0, 3999970.0, 500030.0, 3999990.0)
    )
