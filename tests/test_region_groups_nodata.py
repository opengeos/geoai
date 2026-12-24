"""region_groups treats nodata pixels as background and can still write its outputs."""

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import rioxarray as rxr
from rasterio.transform import from_origin

from geoai.utils.geometry import region_groups

NODATA = [("int16", -9999), ("uint8", 255), ("float32", -9999), ("float32", np.nan)]


def _write_mask(path, dtype, nodata):
    """Write two regions of 25 and 100 pixels below a strip of nodata."""
    arr = np.zeros((40, 40), dtype=dtype)
    arr[10:15, 5:10] = 1
    arr[25:35, 20:30] = 1
    arr[:4, :] = nodata
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=40,
        width=40,
        count=1,
        dtype=dtype,
        crs="EPSG:32633",
        transform=from_origin(500000, 5000000, 1, 1),
        nodata=nodata,
    ) as dst:
        dst.write(arr, 1)


@pytest.mark.parametrize("dtype, nodata", NODATA)
def test_nodata_is_background(tmp_path, dtype, nodata):
    path = tmp_path / "mask.tif"
    out_image = tmp_path / "labels.tif"
    out_vector = tmp_path / "regions.gpkg"
    _write_mask(path, dtype, nodata)

    labels, df = region_groups(
        str(path),
        properties=["label", "area"],
        out_image=str(out_image),
        out_vector=str(out_vector),
    )

    assert sorted(df["area"]) == [25, 100]
    assert not labels.values[:4].any()
    with rasterio.open(out_image) as src:
        np.testing.assert_array_equal(src.read(1), labels.values)
        np.testing.assert_array_equal(src.read_masks(1) > 0, labels.values > 0)
    assert sorted(gpd.read_file(out_vector)["area"]) == [25, 100]


@pytest.mark.parametrize("masked", [False, True])
def test_nodata_dataarray_is_not_modified(tmp_path, masked):
    path = tmp_path / "mask.tif"
    out_image = tmp_path / "labels.tif"
    _write_mask(path, "int16", -9999)
    with rxr.open_rasterio(path, masked=masked) as da:
        before = da.copy(deep=True)
        _, df = region_groups(
            da, properties=["label", "area"], out_image=str(out_image)
        )

        assert sorted(df["area"]) == [25, 100]
        np.testing.assert_array_equal(da.values, before.values)
        assert da.encoding == before.encoding
        assert da.rio.encoded_nodata == before.rio.encoded_nodata
    assert out_image.exists()
