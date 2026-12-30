"""Tests for max_object_area in AgricultureFieldDelineator.process_sentinel_raster."""

import numpy as np
import rasterio
import torch
from rasterio.transform import from_origin

from geoai.extract import AgricultureFieldDelineator


def _two_fields(images):
    """Stand-in model: one 10x10 pixel field and one 30x30 pixel field per tile.

    Args:
        images: Batch of image tiles.

    Returns:
        One Mask R-CNN style prediction dict per tile.
    """
    masks = torch.zeros((2, 1, 64, 64))
    masks[0, 0, 5:15, 5:15] = 1
    masks[1, 0, 25:55, 25:55] = 1
    prediction = {
        "masks": masks,
        "scores": torch.tensor([0.9, 0.9]),
        "labels": torch.tensor([1, 1]),
    }
    return [prediction] * len(images)


def test_process_sentinel_raster_applies_max_object_area(tmp_path):
    """Fields larger than max_object_area are dropped; the default keeps all.

    Args:
        tmp_path: Pytest temporary directory.
    """
    path = str(tmp_path / "s2.tif")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=64,
        width=64,
        count=3,
        dtype="uint16",
        crs="EPSG:32633",
        transform=from_origin(500000, 4600000, 10, 10),
    ) as dst:
        dst.write(np.ones((3, 64, 64), dtype=np.uint16))

    # Skip __init__, which downloads model weights
    delineator = AgricultureFieldDelineator.__new__(AgricultureFieldDelineator)
    delineator.__dict__.update(
        model=_two_fields,
        device=torch.device("cpu"),
        band_selection=[0, 1, 2],
        use_ndvi=False,
        sentinel_band_stats={"means": [0.0] * 3, "stds": [1.0] * 3},
        chip_size=(64, 64),
        overlap=0.0,
        confidence_threshold=0.5,
        nms_iou_threshold=0.5,
        mask_threshold=0.5,
        min_object_area=1,
        max_object_area=None,
        simplify_tolerance=0.0,
    )
    options = {"filter_edges": False, "update_stats": False}

    everything = delineator.process_sentinel_raster(path, **options)
    small_only = delineator.process_sentinel_raster(
        path, max_object_area=500, **options
    )

    # Areas in square metres: pixels are 10 m
    assert sorted(everything.area) == [10_000.0, 90_000.0]
    assert list(small_only.area) == [10_000.0]
