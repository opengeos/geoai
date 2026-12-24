"""GeoParquet paths work wherever a vector file path is rasterized or evaluated."""

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

from geoai.utils.metrics import evaluate_vector_predictions
from geoai.utils.raster import batch_vector_to_raster, vector_to_raster


@pytest.fixture(params=[".parquet", ".pq", ".geoparquet", ".PARQUET"])
def buildings(request, tmp_path, monkeypatch):
    """Two buildings as a GeoDataFrame and as a GeoParquet file."""
    gdf = gpd.GeoDataFrame(
        {"class": [1, 2]},
        geometry=[box(0, 0, 4, 4), box(6, 6, 9, 9)],
        crs="EPSG:32633",
    )
    path = tmp_path / f"buildings{request.param}"
    gdf.to_parquet(path)

    # Some GDAL builds can read Parquet, so make sure GDAL isn't used at all
    def _fail_read_file(*args, **kwargs):
        raise AssertionError("GeoParquet inputs should use gpd.read_parquet")

    monkeypatch.setattr(gpd, "read_file", _fail_read_file)
    return gdf, str(path)


def test_vector_to_raster(buildings):
    gdf, path = buildings
    kwargs = {"attribute_field": "class", "pixel_size": 1, "bounds": [0, 0, 10, 10]}

    result = vector_to_raster(path, **kwargs)

    np.testing.assert_array_equal(result, vector_to_raster(gdf, **kwargs))
    assert np.unique(result).tolist() == [0, 1, 2]


def test_batch_vector_to_raster(buildings, tmp_path):
    _, path = buildings

    outputs = batch_vector_to_raster(
        path,
        str(tmp_path / "out"),
        attribute_field="class",
        bounds_list=[[0, 0, 5, 5], [5, 5, 10, 10]],
        pixel_size=1,
    )

    assert len(outputs) == 2


def test_evaluate_vector_predictions(buildings):
    _, path = buildings

    result = evaluate_vector_predictions(path, path)

    assert (result["tp"], result["fp"], result["fn"]) == (2, 0, 0)
