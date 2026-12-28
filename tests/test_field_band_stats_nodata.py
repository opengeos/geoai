"""Tests for nodata handling in AgricultureFieldDelineator.update_band_stats."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from geoai.extract import AgricultureFieldDelineator


@pytest.mark.parametrize("nodata", [0, -9999])
def test_update_band_stats_ignores_nodata_pixels(tmp_path, nodata):
    data = np.full((4, 32, 32), nodata, dtype=np.int16)
    for band in range(3):
        data[band, :, 16:] = (band + 1) * 1000  # right half is valid; band 4 has none

    path = str(tmp_path / "s2.tif")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=32,
        width=32,
        count=4,
        dtype="int16",
        crs="EPSG:32633",
        transform=from_origin(500000, 4600000, 10, 10),
        nodata=nodata,
    ) as dst:
        dst.write(data)

    delineator = AgricultureFieldDelineator.__new__(AgricultureFieldDelineator)
    stats = delineator.update_band_stats(path)

    assert stats["means"] == [1000.0, 2000.0, 3000.0, 0.0]
    assert stats["stds"] == [0.0, 0.0, 0.0, 1.0]
