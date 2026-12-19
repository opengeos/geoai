"""Regression tests for create_spatial_splits with a TorchGeo GeoDataset."""

import numpy as np
import rasterio
from rasterio.transform import from_origin

from geoai.utils.sampling import create_raster_dataset, create_spatial_splits


def test_create_spatial_splits_accepts_torchgeo_geodataset(tmp_path):
    """A GeoDataset gives the same bounds as the GeoTIFF it was built from."""
    tif = tmp_path / "image.tif"
    with rasterio.open(
        tif,
        "w",
        driver="GTiff",
        width=100,
        height=50,
        count=1,
        dtype="uint8",
        crs="EPSG:32617",
        transform=from_origin(1000, 2000, 1, 1),
    ) as dst:
        dst.write(np.zeros((1, 50, 100), dtype="uint8"))

    dataset = create_raster_dataset(str(tmp_path))

    splits = create_spatial_splits(dataset)

    assert splits["bounds"] == (1000.0, 1950.0, 1100.0, 2000.0)
    assert splits["bounds"] == create_spatial_splits(str(tif))["bounds"]
