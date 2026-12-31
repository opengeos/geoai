"""region_groups treats nodata as background and does not put it on the labels."""

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import rioxarray
from rasterio.transform import from_origin

from geoai.utils.geometry import region_groups


@pytest.mark.parametrize(
    "dtype, nodata",
    [
        ("float32", -9999.0),
        ("float32", float("nan")),
        ("int16", -9999),
        ("uint16", 65535),
        ("uint8", 255),
        ("uint8", 2),
    ],
)
@pytest.mark.parametrize("opened", [False, True])
def test_input_with_nodata(tmp_path, dtype, nodata, opened):
    arr = np.zeros((40, 40), dtype=dtype)
    arr[2:12, 2:12] = 1
    arr[20:35, 2:17] = 1
    arr[:, 30:] = nodata
    path = tmp_path / "mask.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=40,
        height=40,
        count=1,
        dtype=dtype,
        nodata=nodata,
        crs="EPSG:32611",
        transform=from_origin(500000, 4000000, 10, 10),
    ) as dst:
        dst.write(arr, 1)

    image = rioxarray.open_rasterio(path, masked=True) if opened else str(path)
    out_image = str(tmp_path / "labels.tif")
    out_vector = str(tmp_path / "regions.gpkg")
    labels, df = region_groups(image, out_image=out_image, out_vector=out_vector)

    assert df["area"].tolist() == [100.0, 225.0]
    assert np.unique(labels.values).tolist() == [0, 1, 2]
    assert sorted(gpd.read_file(out_vector).area.tolist()) == [10000.0, 22500.0]
    with rasterio.open(out_image) as src:
        assert src.nodata is None
        np.testing.assert_array_equal(src.read(1), labels.values)


@pytest.mark.parametrize("nodata", [-9999, float("nan")])
@pytest.mark.parametrize("dtype", ["bool", "uint8"])
def test_thresholded_raster(tmp_path, dtype, nodata):
    # The comparison keeps the nodata attribute, which does not fit in either dtype
    arr = np.full((40, 40), 0.1, dtype="float32")
    arr[2:12, 2:12] = 0.9
    arr[20:35, 2:17] = 0.8
    arr[:, 30:] = nodata
    path = tmp_path / "prediction.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=40,
        height=40,
        count=1,
        dtype="float32",
        nodata=nodata,
        crs="EPSG:32611",
        transform=from_origin(500000, 4000000, 10, 10),
    ) as dst:
        dst.write(arr, 1)

    mask = (rioxarray.open_rasterio(path) > 0.5).astype(dtype)
    out_vector = str(tmp_path / "regions.gpkg")
    _, df = region_groups(mask, out_vector=out_vector)

    assert df["area"].tolist() == [100.0, 225.0]
    assert sorted(gpd.read_file(out_vector).area.tolist()) == [10000.0, 22500.0]
