#!/usr/bin/env python

"""Tests for the Google/AlphaEarth embedding download metadata.

The year checks and local GeoTIFF fixture run without network access.
"""

import pytest

from geoai.embeddings import (
    _AEF_AVAILABLE_YEARS,
    _AEF_LATEST_YEAR,
    EMBEDDING_DATASETS,
    download_google_satellite_embedding,
)


def test_available_years_cover_full_published_range():
    """The index publishes 2017-2025; 2017 and 2025 were both missing."""
    assert _AEF_AVAILABLE_YEARS == list(range(2017, 2026))


def test_available_years_include_2017():
    """Regression test for issue #849."""
    assert 2017 in _AEF_AVAILABLE_YEARS


def test_latest_year_tracks_available_years():
    assert _AEF_LATEST_YEAR == max(_AEF_AVAILABLE_YEARS)


def test_available_years_match_catalog_temporal_extent():
    """The registry and the download guard must not drift apart."""
    extent = EMBEDDING_DATASETS["google_satellite"]["temporal_extent"]
    start, end = (int(part) for part in extent.split("-"))
    assert [start, end] == [_AEF_AVAILABLE_YEARS[0], _AEF_AVAILABLE_YEARS[-1]]


@pytest.mark.parametrize("year", [2016, 2026])
def test_unavailable_year_is_rejected(year):
    """Years outside the published range still fail fast, before any download."""
    with pytest.raises(ValueError, match="not available"):
        download_google_satellite_embedding(bbox=(0.0, 0.0, 0.01, 0.01), years=year)


@pytest.mark.parametrize("failure", ["write", "close"])
def test_interrupted_geotiff_can_be_retried(tmp_path, monkeypatch, failure):
    from contextlib import contextmanager
    from pathlib import Path
    from unittest.mock import Mock

    import geopandas as gpd
    import numpy as np
    import rasterio
    from rasterio.transform import Affine
    from shapely.geometry import box

    cache = tmp_path / ".cache" / "geoai"
    cache.mkdir(parents=True)
    (cache / "aef_index.parquet").touch()
    # expanduser("~") reads HOME on POSIX and USERPROFILE on Windows.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))

    bbox = (1, 1, 3, 3)
    tile_url = "https://example.com/tile.tif"
    index = gpd.GeoDataFrame(
        {"year": [2024], "path": [tile_url], "crs": ["EPSG:4326"]},
        geometry=[box(*bbox)],
    )
    monkeypatch.setattr(gpd, "read_parquet", lambda _: index)

    rasterio_open = rasterio.open
    tile = tmp_path / "tile.tif"
    pixels = np.array([[1, 2], [3, 4]], dtype="int8")
    with rasterio_open(
        tile,
        "w",
        driver="GTiff",
        width=2,
        height=2,
        count=1,
        dtype="int8",
        crs="EPSG:4326",
        transform=Affine(1, 0, 1, 0, 1, 1),
    ) as dst:
        dst.write(pixels, 1)

    def local_open(path, mode="r", **kwargs):
        if path == f"/vsicurl/{tile_url}":
            path = tile
        return rasterio_open(path, mode, **kwargs)

    @contextmanager
    def interrupted_open(path, mode="r", **kwargs):
        if mode == "w":
            Path(path).write_bytes(b"partial TIFF")
            writer = Mock()
            if failure == "write":
                writer.write.side_effect = OSError("interrupted")
            yield writer
            raise OSError("interrupted")
        with local_open(path, mode, **kwargs) as dataset:
            yield dataset

    output_dir = tmp_path / "output"
    output = output_dir / "aef_2024.tif"
    kwargs = dict(
        bbox=bbox,
        output_dir=str(output_dir),
        years=2024,
        bands=["A00"],
        crs=None,
        dequantize=False,
    )
    with monkeypatch.context() as patch:
        patch.setattr(rasterio, "open", interrupted_open)
        with pytest.raises(OSError, match="interrupted"):
            download_google_satellite_embedding(**kwargs)

    monkeypatch.setattr(rasterio, "open", local_open)
    assert download_google_satellite_embedding(**kwargs) == [str(output)]
    with rasterio_open(output) as dataset:
        np.testing.assert_array_equal(dataset.read(1), np.flipud(pixels))
        assert dataset.descriptions == ("A00",)
    assert list(output_dir.iterdir()) == [output]
