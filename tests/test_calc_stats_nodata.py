"""Tests that calc_stats ignores nodata pixels."""

from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from geoai.utils.raster import calc_stats

NODATA = -200


def _dataset(tmp_path, *arrays, nodata=NODATA):
    """Write each (bands, height, width) array to a file and wrap them as a dataset."""
    items = []
    for i, array in enumerate(arrays):
        path = tmp_path / f"{i}.tif"
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            count=array.shape[0],
            height=array.shape[1],
            width=array.shape[2],
            dtype=array.dtype,
            crs="EPSG:32617",
            transform=from_origin(0, 0, 1, 1),
            nodata=nodata,
        ) as dst:
            dst.write(array)
        items.append(SimpleNamespace(object=str(path)))
    index = SimpleNamespace(
        bounds=(0, 0, 1, 1), intersection=lambda bounds, objects: items
    )
    return SimpleNamespace(index=index)


def test_nodata_pixels_are_ignored(tmp_path):
    array = np.full((1, 10, 10), 100, dtype="float32")
    array[0, :2] = NODATA
    mean, std = calc_stats(_dataset(tmp_path, array))
    np.testing.assert_allclose(mean, [100])
    np.testing.assert_allclose(std, [0])


def test_empty_file_does_not_change_the_average(tmp_path):
    full = np.full((1, 10, 10), 100, dtype="float32")
    empty = np.full((1, 10, 10), NODATA, dtype="float32")
    mean, _ = calc_stats(_dataset(tmp_path, full, empty))
    np.testing.assert_allclose(mean, [100])


def test_no_valid_pixels_raises(tmp_path):
    empty = np.full((1, 10, 10), NODATA, dtype="float32")
    with pytest.raises(ValueError, match="no valid"):
        calc_stats(_dataset(tmp_path, empty))


def test_result_is_unchanged_without_nodata(tmp_path):
    array = np.arange(200, dtype="float32").reshape(2, 10, 10)
    mean, std = calc_stats(_dataset(tmp_path, array, nodata=None), divide_by=10)
    flat = array.reshape(2, -1) / 10
    np.testing.assert_allclose(mean, flat.mean(axis=1), rtol=1e-6)
    np.testing.assert_allclose(std, flat.std(axis=1), rtol=1e-6)
