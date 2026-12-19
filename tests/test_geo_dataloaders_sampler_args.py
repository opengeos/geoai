"""create_geo_dataloaders passes stride and length to every split."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from geoai.utils.sampling import create_geo_dataloaders, create_raster_dataset


@pytest.fixture
def dataset(tmp_path):
    with rasterio.open(
        tmp_path / "image.tif",
        "w",
        driver="GTiff",
        width=256,
        height=256,
        count=1,
        dtype="uint8",
        crs="EPSG:32617",
        transform=from_origin(0, 256, 1, 1),
    ) as dst:
        dst.write(np.zeros((1, 256, 256), dtype="uint8"))
    return create_raster_dataset(str(tmp_path))


def test_grid_train_sampler_uses_stride(dataset):
    loaders = create_geo_dataloaders(dataset, size=64, stride=32, train_sampler="grid")

    assert loaders["train"].sampler.stride == (32.0, 32.0)
    assert len(loaders["train"].sampler) == 49


def test_random_eval_samplers_use_length(dataset):
    loaders = create_geo_dataloaders(
        dataset, dataset, dataset, size=64, length=5, eval_sampler="random"
    )

    assert len(loaders["val"].sampler) == 5
    assert len(loaders["test"].sampler) == 5
