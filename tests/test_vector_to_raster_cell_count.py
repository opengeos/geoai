"""vector_to_raster keeps the requested pixel size for decimal bounds."""

import math

import geopandas as gpd
import pytest
import rasterio
from shapely.geometry import box

from geoai.utils.raster import _cell_count, vector_to_raster


@pytest.mark.parametrize(
    "bounds, pixel_size, crs, expected_shape",
    [
        ((-122.5, 37.7, -122.4, 37.8), 0.01, "EPSG:4326", (10, 10)),
        ((0.0, 0.0, 0.3, 0.3), 0.1, "EPSG:3857", (3, 3)),
    ],
)
def test_cell_count_survives_float_rounding(
    tmp_path, bounds, pixel_size, crs, expected_shape
):
    gdf = gpd.GeoDataFrame({"v": [1]}, geometry=[box(*bounds)], crs=crs)
    out = tmp_path / "out.tif"

    arr = vector_to_raster(
        gdf, output_path=str(out), bounds=bounds, pixel_size=pixel_size
    )

    assert arr.shape == expected_shape
    with rasterio.open(out) as src:
        assert src.res == pytest.approx((pixel_size, pixel_size))
        assert tuple(src.bounds) == pytest.approx(bounds)


def test_non_divisible_extent_still_floors_on_long_grids():
    # 1000000.9995 cells is a real remainder, not float noise, so floor it.
    bounds = (0.0, 0.0, 1000000.9995, 1.0)
    gdf = gpd.GeoDataFrame({"v": [1]}, geometry=[box(*bounds)], crs="EPSG:3857")

    arr = vector_to_raster(gdf, bounds=bounds, pixel_size=1.0)

    assert arr.shape == (1, 1000000)


def test_reversed_x_bounds_with_negative_resolution_keep_their_count():
    assert _cell_count(10.0, 0.0, -1.0) == 10


def test_float_error_of_half_a_cell_or_more_falls_back_to_floor():
    # At 1e7 with 1e-8 pixels, coordinate rounding is over half a cell,
    # so a remainder of 0.6 cells cannot be told apart from noise.
    start, res = 1e7, 1e-8
    assert _cell_count(start, start + 1000.6 * res, res) == math.floor(
        (start + 1000.6 * res - start) / res
    )
