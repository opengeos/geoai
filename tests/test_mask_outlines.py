"""Vectorized outlines cover whole pixels (follow-up to #1125)."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

TRANSFORM = from_origin(500000, 4000000, 1, 1)
# A 20 x 20 px square at 1 m pixels covers exactly these bounds.
SQUARE_BOUNDS = (500010.0, 3999970.0, 500030.0, 3999990.0)


def _square_mask(size=40):
    mask = np.zeros((size, size), dtype=np.uint8)
    mask[10:30, 10:30] = 255
    return mask


def _write(path, data):
    data = data if data.ndim == 3 else data[np.newaxis]
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=data.shape[2],
        height=data.shape[1],
        count=data.shape[0],
        dtype="uint8",
        crs="EPSG:32611",
        transform=TRANSFORM,
    ) as dst:
        dst.write(data)
    return str(path)


def _detector(cls):
    detector = cls.__new__(cls)
    detector.simplify_tolerance = 1.0
    detector.mask_threshold = 0.5
    detector.min_object_area = 10
    detector.max_object_area = None
    detector.nms_iou_threshold = 0.5
    return detector


def test_mask_outlines_trace_pixel_edges_with_offset():
    from geoai.utils.raster import _mask_outlines

    outlines = _mask_outlines(_square_mask()[10:30, 10:30], offset=(10, 10))

    assert len(outlines) == 1
    assert outlines[0].bounds == (10.0, 10.0, 30.0, 30.0)
    assert outlines[0].area == 400.0


def test_mask_outlines_keep_only_the_outer_ring():
    from geoai.utils.raster import _mask_outlines

    mask = _square_mask()
    mask[18:22, 18:22] = 0  # a hole

    outlines = _mask_outlines(mask)

    assert len(outlines) == 1
    assert len(outlines[0].interiors) == 0
    assert outlines[0].area == 400.0


def test_object_detector_mask_to_polygons_cover_whole_pixels():
    from shapely.geometry import Polygon

    from geoai.extract import ObjectDetector

    polygons = _detector(ObjectDetector).mask_to_polygons(_square_mask())

    assert len(polygons) == 1
    poly = Polygon(polygons[0])
    assert poly.bounds == (10.0, 10.0, 30.0, 30.0)
    assert poly.area == 400.0


def test_object_detector_masks_to_vector_covers_whole_pixels(tmp_path):
    from geoai.extract import ObjectDetector

    path = _write(tmp_path / "mask.tif", _square_mask())

    gdf = _detector(ObjectDetector).masks_to_vector(path, regularize=False)

    assert len(gdf) == 1
    assert gdf.geometry.iloc[0].area == pytest.approx(400.0)
    assert tuple(gdf.total_bounds) == pytest.approx(SQUARE_BOUNDS, rel=0, abs=1e-6)


def test_vectorize_masks_box_covers_whole_pixels(tmp_path):
    from geoai.extract import CarDetector

    mask = _square_mask()
    conf = np.where(mask > 0, 230, 0).astype(np.uint8)
    path = _write(tmp_path / "cars.tif", np.stack([mask, conf]))

    gdf = CarDetector.__new__(CarDetector).vectorize_masks(
        path, confidence_threshold=0.5, min_object_area=10
    )

    assert len(gdf) == 1
    assert gdf.geometry.iloc[0].area == pytest.approx(400.0)
    assert tuple(gdf.total_bounds) == pytest.approx(SQUARE_BOUNDS, rel=0, abs=1e-6)


def test_grounded_sam_mask_to_polygons_cover_whole_pixels():
    from geoai.segment import GroundedSAM

    sam = GroundedSAM.__new__(GroundedSAM)
    tile = np.zeros((40, 40), dtype=np.uint8)
    tile[0:20, 0:20] = 1  # placed at (10, 10) in the full image by the offsets

    polygons = sam._mask_to_polygons(
        tile, TRANSFORM, x_offset=10, y_offset=10, min_area=10
    )

    assert len(polygons) == 1
    geom = polygons[0]["geometry"]
    assert geom.area == pytest.approx(400.0)
    assert geom.bounds == pytest.approx(SQUARE_BOUNDS, rel=0, abs=1e-6)
    assert polygons[0]["area_pixels"] == pytest.approx(400.0)


def test_mask_outlines_binarize_float_and_multivalue_masks():
    from geoai.utils.raster import _mask_outlines

    float_mask = np.zeros((40, 40), dtype=np.float32)
    float_mask[10:30, 10:30] = 0.5
    float_outlines = _mask_outlines(float_mask)
    assert len(float_outlines) == 1
    assert float_outlines[0].area == 400.0

    multi_mask = np.zeros((40, 40), dtype=np.uint16)
    multi_mask[10:30, 10:20] = 1
    multi_mask[10:30, 20:30] = 256
    multi_outlines = _mask_outlines(multi_mask)
    assert len(multi_outlines) == 1
    assert multi_outlines[0].bounds == (10.0, 10.0, 30.0, 30.0)
    assert multi_outlines[0].area == 400.0


def test_mask_outlines_suppress_nested_island_inside_hole():
    from geoai.utils.raster import _mask_outlines

    mask = np.zeros((80, 80), dtype=np.uint8)
    mask[10:70, 10:70] = 255
    mask[20:60, 20:60] = 0
    mask[30:50, 30:50] = 255  # nested island inside the hole

    outlines = _mask_outlines(mask)

    assert len(outlines) == 1
    assert outlines[0].bounds == (10.0, 10.0, 70.0, 70.0)
    assert outlines[0].area == 3600.0


def test_corner_touching_blocks_stay_valid_in_grounded_sam():
    from geoai.segment import GroundedSAM

    sam = GroundedSAM.__new__(GroundedSAM)
    mask = np.zeros((60, 60), dtype=np.uint8)
    mask[10:30, 10:30] = 255
    mask[30:50, 30:50] = 255

    polygons = sam._mask_to_polygons(mask, TRANSFORM, min_area=10)

    assert len(polygons) == 2
    assert all(p["geometry"].is_valid for p in polygons)
    assert sum(p["geometry"].area for p in polygons) == pytest.approx(800.0)


def test_masks_to_vector_applies_min_area_per_outline(tmp_path):
    from geoai.extract import ObjectDetector
    from geoai.utils.raster import masks_to_vector

    # Two 8x8 blocks touching only at a corner: 128 px total, 64 px each.
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[10:18, 10:18] = 255
    mask[18:26, 18:26] = 255
    path = _write(tmp_path / "corner_pair.tif", mask)

    gdf_raster = masks_to_vector(path, min_object_area=100)
    assert len(gdf_raster) == 0

    gdf_extract = _detector(ObjectDetector).masks_to_vector(
        path, min_object_area=100, regularize=False
    )
    assert gdf_extract is None
