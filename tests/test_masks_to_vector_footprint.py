"""masks_to_vector footprints cover whole pixels."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.affinity import affine_transform

from geoai.utils.raster import masks_to_vector


def test_footprint_matches_mask_pixels(tmp_path):
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[10:30, 10:30] = 255  # 20 x 20 px building, 1 m pixels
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
        dst.write(mask, 1)

    gdf = masks_to_vector(str(path), min_object_area=10)

    assert len(gdf) == 1
    assert gdf.geometry.iloc[0].area == pytest.approx(400.0)
    assert tuple(gdf.total_bounds) == pytest.approx(
        (500010.0, 3999970.0, 500030.0, 3999990.0), rel=0, abs=1e-6
    )


def _write_mask(path, mask, transform):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=mask.shape[1],
        height=mask.shape[0],
        count=1,
        dtype="uint8",
        crs="EPSG:32611",
        transform=transform,
    ) as dst:
        dst.write(mask, 1)


def test_simplify_tolerance_is_in_pixels_for_non_square_pixels(tmp_path):
    # A disc whose outline has more than 50 vertices, so it gets simplified.
    yy, xx = np.mgrid[:60, :60]
    mask = (((yy - 30) ** 2 + (xx - 30) ** 2) < 20**2).astype(np.uint8) * 255

    square = from_origin(0, 60, 1, 1)
    stretched = from_origin(0, 6, 10, 0.1)
    _write_mask(tmp_path / "square.tif", mask, square)
    _write_mask(tmp_path / "stretched.tif", mask, stretched)

    poly_square = masks_to_vector(str(tmp_path / "square.tif")).geometry.iloc[0]
    poly_stretched = masks_to_vector(str(tmp_path / "stretched.tif")).geometry.iloc[0]

    # The same pixels give the same outline, only scaled.
    expected = affine_transform(poly_square, [10, 0, 0, 0.1, 0, 0])
    assert len(poly_stretched.exterior.coords) == len(expected.exterior.coords)
    assert poly_stretched.symmetric_difference(expected).area == pytest.approx(
        0.0, abs=1e-6
    )
