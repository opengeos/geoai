"""Offline unit tests for the offset parameter of geoai.tools.timeseries."""

from __future__ import annotations

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin

from geoai.tools.timeseries import calculate_spectral_index_timeseries


def _write_scene(path, red, nir, nodata=0) -> str:
    profile = {
        "driver": "GTiff",
        "height": red.shape[0],
        "width": red.shape[1],
        "count": 2,
        "dtype": "uint16",
        "crs": "EPSG:32630",
        "transform": from_origin(250000, 3700000, 10, 10),
        "nodata": nodata,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(red.astype("uint16"), 1)
        dst.write(nir.astype("uint16"), 2)
    return str(path)


def test_offset_is_subtracted_before_scaling(tmp_path):
    # Sentinel-2 L2A baseline 04.00+ stores reflectance * 10000 + 1000.
    # Scene 1: red 0.04, nir 0.35 -> NDVI 0.7949
    # Scene 2: red 0.14, nir 0.45 -> NDVI 0.5254
    scene1 = _write_scene(
        tmp_path / "s2_2023_a.tif", np.full((4, 4), 1400), np.full((4, 4), 4500)
    )
    scene2 = _write_scene(
        tmp_path / "s2_2023_b.tif", np.full((4, 4), 2400), np.full((4, 4), 5500)
    )
    output_path = tmp_path / "ndvi.tif"

    calculate_spectral_index_timeseries(
        [scene1, scene2],
        str(output_path),
        index_type="NDVI",
        red_band=1,
        nir_band=2,
        scale_factor=10000.0,
        offset=1000.0,
        verbose=False,
    )

    with rasterio.open(output_path) as src:
        ndvi = src.read()
    np.testing.assert_allclose(ndvi[0], (0.35 - 0.04) / (0.35 + 0.04), rtol=1e-5)
    np.testing.assert_allclose(ndvi[1], (0.45 - 0.14) / (0.45 + 0.14), rtol=1e-5)


def test_offset_defaults_to_zero(tmp_path):
    # Without the +1000 baseline offset the raw values are plain reflectance * 10000.
    scene1 = _write_scene(
        tmp_path / "s2_2021_a.tif", np.full((4, 4), 400), np.full((4, 4), 3500)
    )
    scene2 = _write_scene(
        tmp_path / "s2_2021_b.tif", np.full((4, 4), 500), np.full((4, 4), 3600)
    )
    default_out = tmp_path / "ndvi_default.tif"
    zero_out = tmp_path / "ndvi_zero.tif"

    calculate_spectral_index_timeseries(
        [scene1, scene2],
        str(default_out),
        index_type="NDVI",
        red_band=1,
        nir_band=2,
        scale_factor=10000.0,
        verbose=False,
    )
    calculate_spectral_index_timeseries(
        [scene1, scene2],
        str(zero_out),
        index_type="NDVI",
        red_band=1,
        nir_band=2,
        scale_factor=10000.0,
        offset=0.0,
        verbose=False,
    )

    with rasterio.open(default_out) as src:
        ndvi_default = src.read()
    with rasterio.open(zero_out) as src:
        ndvi_zero = src.read()
    np.testing.assert_allclose(
        ndvi_default[0], (0.35 - 0.04) / (0.35 + 0.04), rtol=1e-5
    )
    np.testing.assert_allclose(ndvi_default, ndvi_zero)


def test_nodata_pixels_stay_nan_with_offset(tmp_path):
    red = np.full((4, 4), 1400)
    nir = np.full((4, 4), 4500)
    red[0, 0] = 0
    nir[0, 0] = 0
    scene1 = _write_scene(tmp_path / "nodata.tif", red, nir, nodata=0)
    scene2 = _write_scene(
        tmp_path / "clean.tif", np.full((4, 4), 1400), np.full((4, 4), 4500)
    )
    output_path = tmp_path / "ndvi.tif"

    calculate_spectral_index_timeseries(
        [scene1, scene2],
        str(output_path),
        index_type="NDVI",
        red_band=1,
        nir_band=2,
        nodata=0,
        scale_factor=10000.0,
        offset=1000.0,
        verbose=False,
    )

    with rasterio.open(output_path) as src:
        ndvi = src.read()
    assert np.isnan(ndvi[0, 0, 0])
    np.testing.assert_allclose(ndvi[0, 1, 1], (0.35 - 0.04) / (0.35 + 0.04), rtol=1e-5)
    np.testing.assert_allclose(ndvi[1, 1, 1], (0.35 - 0.04) / (0.35 + 0.04), rtol=1e-5)
