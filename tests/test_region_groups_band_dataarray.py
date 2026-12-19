"""region_groups accepts a single-band DataArray straight from open_rasterio."""

import numpy as np
import rasterio
import rioxarray
from rasterio.transform import from_origin

from geoai.utils.geometry import region_groups


def test_single_band_dataarray_matches_file_path(tmp_path):
    arr = np.zeros((40, 40), dtype=np.uint8)
    arr[2:12, 2:12] = 1
    arr[20:35, 20:35] = 1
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
        dst.write(arr, 1)

    da = rioxarray.open_rasterio(path)
    assert da.shape == (1, 40, 40)

    labels_da, df_da = region_groups(da, properties=["label", "area"])
    labels_path, df_path = region_groups(str(path), properties=["label", "area"])

    assert labels_da.shape == (40, 40)
    np.testing.assert_array_equal(labels_da.values, labels_path.values)
    assert df_da["area"].tolist() == df_path["area"].tolist() == [100.0, 225.0]


def test_single_row_raster_keeps_its_spatial_axes(tmp_path):
    # Both background gaps are >= min_size (10), so no hole is filled
    arr = np.zeros((1, 40), dtype=np.uint8)
    arr[0, 12:29] = 1
    path = tmp_path / "row.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=40,
        height=1,
        count=1,
        dtype="uint8",
        crs="EPSG:32611",
        transform=from_origin(500000, 4000000, 1, 1),
    ) as dst:
        dst.write(arr, 1)

    da = rioxarray.open_rasterio(path)
    out = tmp_path / "labels.tif"

    labels, df = region_groups(da, properties=["label", "area"], out_image=str(out))

    assert labels.shape == (1, 40)
    assert df["area"].tolist() == [17.0]
    with rasterio.open(out) as src:
        assert src.shape == (1, 40)
        assert src.transform == from_origin(500000, 4000000, 1, 1)


def test_single_row_raster_path_and_intensity_image(tmp_path):
    arr = np.zeros((1, 40), dtype=np.uint8)
    arr[0, 12:29] = 1
    intensity = np.full((1, 40), 5.0, dtype=np.float32)

    mask_path = tmp_path / "row_mask.tif"
    intensity_path = tmp_path / "row_intensity.tif"
    profile = {
        "driver": "GTiff",
        "width": 40,
        "height": 1,
        "count": 1,
        "crs": "EPSG:32611",
        "transform": from_origin(500000, 4000000, 1, 1),
    }
    with rasterio.open(mask_path, "w", dtype="uint8", **profile) as dst:
        dst.write(arr, 1)
    with rasterio.open(intensity_path, "w", dtype="float32", **profile) as dst:
        dst.write(intensity, 1)

    out = tmp_path / "row_labels.tif"
    labels_path, df_path = region_groups(
        str(mask_path),
        properties=["label", "area", "intensity_mean"],
        intensity_image=str(intensity_path),
        out_image=str(out),
    )
    assert labels_path.shape == (1, 40)
    assert df_path["area"].tolist() == [17.0]
    assert df_path["intensity_mean"].tolist() == [5.0]
    assert df_path["intensity_median"].tolist() == [5.0]
    with rasterio.open(out) as src:
        assert src.shape == (1, 40)

    with (
        rioxarray.open_rasterio(mask_path) as mask_da,
        rioxarray.open_rasterio(intensity_path) as intensity_da,
    ):
        labels_da, df_da = region_groups(
            mask_da,
            properties=["label", "area", "intensity_mean"],
            intensity_image=intensity_da,
        )
    assert labels_da.shape == (1, 40)
    np.testing.assert_array_equal(labels_da.values, labels_path.values)
    assert df_da["intensity_mean"].tolist() == [5.0]
    assert df_da["intensity_median"].tolist() == [5.0]
