"""region_groups treats nodata as background and does not put it on the labels."""

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import rioxarray
import xarray as xr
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


@pytest.mark.parametrize("opened", [False, True])
def test_zero_nodata_is_kept(tmp_path, opened):
    """The labels keep a nodata value of 0, also for a masked DataArray."""
    arr = np.zeros((40, 40), dtype="uint8")
    arr[2:12, 2:12] = 1
    path = tmp_path / "mask.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=40,
        height=40,
        count=1,
        dtype="uint8",
        nodata=0,
        crs="EPSG:32611",
        transform=from_origin(500000, 4000000, 10, 10),
    ) as dst:
        dst.write(arr, 1)

    image = rioxarray.open_rasterio(path, masked=True) if opened else str(path)
    out_image = str(tmp_path / "labels.tif")
    labels, df = region_groups(image, out_image=out_image)

    assert df["area"].tolist() == [100.0]
    assert labels.rio.nodata == 0
    with rasterio.open(out_image) as src:
        assert src.nodata == 0


@pytest.mark.parametrize("with_image", [False, True])
@pytest.mark.parametrize("extension", ["gpkg", "geojson"])
def test_only_nodata_gives_empty_vector(tmp_path, extension, with_image):
    """A raster without regions gives an empty vector file instead of an error."""
    path = tmp_path / "mask.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=40,
        height=40,
        count=1,
        dtype="uint8",
        nodata=255,
        crs="EPSG:32611",
        transform=from_origin(500000, 4000000, 10, 10),
    ) as dst:
        dst.write(np.full((40, 40), 255, dtype="uint8"), 1)

    out_image = str(tmp_path / "labels.tif") if with_image else None
    out_vector = str(tmp_path / f"regions.{extension}")
    labels, df = region_groups(str(path), out_image=out_image, out_vector=out_vector)

    assert not labels.values.any()
    assert len(df) == 0
    assert {"label", "area", "geometry"} <= set(df.columns)
    assert len(gpd.read_file(out_vector)) == 0


def test_mask_in_masked_dataarray(tmp_path):
    """An encoded nodata value that does not fit in the dtype is ignored."""
    arr = np.zeros((40, 40), dtype="float32")
    arr[2:12, 2:12] = 1
    path = tmp_path / "prediction.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=40,
        height=40,
        count=1,
        dtype="float32",
        nodata=-9999,
        crs="EPSG:32611",
        transform=from_origin(500000, 4000000, 10, 10),
    ) as dst:
        dst.write(arr, 1)

    mask = rioxarray.open_rasterio(path, masked=True)
    mask.values = (mask.values > 0.5).astype("uint8")
    out_image = str(tmp_path / "labels.tif")
    _, df = region_groups(mask, out_image=out_image)

    assert df["area"].tolist() == [100.0]
    with rasterio.open(out_image) as src:
        assert src.nodata is None


def test_small_enclosed_nodata_is_filled(tmp_path):
    """Nodata enclosed by a region follows the hole filling threshold."""
    arr = np.zeros((40, 40), dtype="uint8")
    arr[2:22, 2:22] = 1
    arr[5:7, 5:7] = 255
    arr[10:16, 10:16] = 255
    path = tmp_path / "mask.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=40,
        height=40,
        count=1,
        dtype="uint8",
        nodata=255,
        crs="EPSG:32611",
        transform=from_origin(500000, 4000000, 10, 10),
    ) as dst:
        dst.write(arr, 1)

    _, df = region_groups(str(path), min_size=10)

    assert df["area"].tolist() == [364.0]


@pytest.mark.parametrize(
    "name", ["_FillValue", "missing_value", "fill_value", "nodata"]
)
def test_nodata_attributes_are_not_put_on_labels(name):
    """Every attribute that rioxarray reads as nodata is cleared."""
    arr = np.zeros((40, 40), dtype="uint8")
    arr[2:12, 2:12] = 1
    arr[20:35, 2:17] = 1
    arr[:, 30:] = 2
    image = xr.DataArray(arr, dims=("y", "x"), attrs={name: 2})

    labels, df = region_groups(image)

    assert df["area"].tolist() == [100.0, 225.0]
    assert labels.copy().rio.nodata is None
    assert image.attrs == {name: 2}
