"""vector_to_raster keeps the requested pixel size for decimal bounds."""

import geopandas as gpd
import pytest
import rasterio
from shapely.geometry import box

from geoai.utils.raster import vector_to_raster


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
