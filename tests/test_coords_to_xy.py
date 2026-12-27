"""Tests for geoai.utils.conversion.coords_to_xy."""

import math

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from affine import Affine
from rasterio.transform import from_origin
from rasterio.warp import transform, transform_bounds

from geoai.utils.conversion import bbox_to_xy, coords_to_xy, rowcol_to_xy


@pytest.fixture
def raster(tmp_path):
    # 30 x 20 pixels, 10 m resolution, upper-left corner at (500000, 4000000).
    path = tmp_path / "grid.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=20,
        width=30,
        count=1,
        dtype="uint8",
        crs="EPSG:32633",
        transform=from_origin(500000, 4000000, 10, 10),
    ) as dst:
        dst.write(np.zeros((1, 20, 30), dtype="uint8"))
    return str(path)


def test_2d_out_of_bounds_points_are_dropped(raster):
    coords = np.array([[500005, 3999995], [500025, 3999975], [999999, 3999995]])
    out, oob = coords_to_xy(
        raster, coords, coord_crs="EPSG:32633", return_out_of_bounds=True
    )
    assert out.tolist() == [[0, 0], [2, 2]]
    assert oob == [2]


def test_3d_input_with_out_of_bounds_point(raster):
    coords = np.array([[500005, 3999995], [500025, 3999975], [999999, 3999995]])
    out, oob = coords_to_xy(
        raster,
        coords.reshape(-1, 1, 2),
        coord_crs="EPSG:32633",
        return_out_of_bounds=True,
    )
    assert out.tolist() == [[[0, 0]], [[2, 2]]]
    assert oob == [2]


def test_3d_input_all_in_bounds_keeps_shape(raster):
    coords = np.array([[500005, 3999995], [500025, 3999975]]).reshape(-1, 1, 2)
    out = coords_to_xy(raster, coords, coord_crs="EPSG:32633")
    assert out.shape == (2, 1, 2)
    assert out.tolist() == [[[0, 0]], [[2, 2]]]


def test_3d_input_all_out_of_bounds(raster):
    coords = np.array([[999999, 3999995]]).reshape(-1, 1, 2)
    out, oob = coords_to_xy(
        raster, coords, coord_crs="EPSG:32633", return_out_of_bounds=True
    )
    assert out.shape == (0, 1, 2)
    assert oob == [0]


@pytest.mark.parametrize(
    "coords, expected_shape",
    [
        ([], (0, 2)),
        (np.empty((0, 2)), (0, 2)),
        (np.empty((0, 1, 2)), (0, 1, 2)),
        (np.empty((1, 0, 2)), (1, 0, 2)),
    ],
)
def test_empty_input_returns_empty_coordinates_without_opening_raster(
    coords, expected_shape
):
    out, oob = coords_to_xy("does-not-exist.tif", coords, return_out_of_bounds=True)

    assert out.shape == expected_shape
    assert out.dtype.kind in "iu"
    assert oob == []


@pytest.mark.parametrize(
    "coords",
    [
        np.empty((0,)),
        np.empty((0, 1)),
        np.empty((0, 1, 3)),
        np.ones((2,)),
        np.ones((1, 3)),
        np.ones((1, 1, 1, 2)),
    ],
)
def test_invalid_numpy_shape_raises_value_error_before_opening_raster(coords):
    with pytest.raises(ValueError, match="coords must have shape"):
        coords_to_xy("does-not-exist.tif", coords)


def test_3d_grouped_input_with_out_of_bounds_point(raster):
    coords = np.array(
        [
            [[500005, 3999995], [999999, 3999995]],
            [[500025, 3999975], [500035, 3999975]],
        ]
    )
    out, oob = coords_to_xy(
        raster, coords, coord_crs="EPSG:32633", return_out_of_bounds=True
    )
    assert out.tolist() == [[0, 0], [2, 2], [3, 2]]
    assert oob == [1]

    out = coords_to_xy(raster, coords[1:], coord_crs="EPSG:32633")
    assert out.tolist() == [[[2, 2], [3, 2]]]


def test_bbox_to_xy_accepts_full_raster_extent(raster):
    result = bbox_to_xy(
        raster,
        [500000, 3999800, 500300, 4000000],
        coord_crs="EPSG:32633",
    )

    assert result == [0, 0, 30, 20]


@pytest.mark.parametrize(
    "bbox",
    [
        [500000, 3999800, 500305, 4000000],
        [500000, 3999795, 500300, 4000000],
    ],
)
def test_bbox_to_xy_rejects_fractional_far_edges_past_raster_extent(raster, bbox):
    result = bbox_to_xy(raster, bbox, coord_crs="EPSG:32633")

    assert result is None


def test_bbox_to_xy_accepts_extent_with_float_error(tmp_path):
    path = tmp_path / "fine.tif"
    transform = from_origin(0, 37.8, 0.001, 0.001)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=10,
        height=20,
        count=1,
        dtype="uint8",
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(np.zeros((1, 20, 10), dtype="uint8"))
        bounds = list(dst.bounds)

    assert bbox_to_xy(str(path), bounds) == [0, 0, 10, 20]


@pytest.mark.parametrize(
    "bbox",
    [
        [499999.99999999, 3999800, 500300, 4000000.00000001],
        [500000, 3999800.00000001, 500299.99999999, 4000000],
    ],
)
def test_bbox_to_xy_snaps_roundoff_at_raster_edges(raster, bbox):
    assert bbox_to_xy(raster, bbox, coord_crs="EPSG:32633") == [0, 0, 30, 20]


@pytest.mark.parametrize(
    "bbox",
    [
        [499995, 3999800, 500300, 4000000],
        [500000, 3999800, 500300, 4000005],
    ],
)
def test_bbox_to_xy_rejects_fractional_near_edges_before_rounding(raster, bbox):
    assert bbox_to_xy(raster, bbox, coord_crs="EPSG:32633", op=math.ceil) is None


def test_bbox_to_xy_south_up_raster(tmp_path):
    path = tmp_path / "south_up.tif"
    south_up = Affine(10, 0, 500000, 0, 10, 3999800)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=20,
        width=30,
        count=1,
        dtype="uint8",
        crs="EPSG:32633",
        transform=south_up,
    ) as dst:
        dst.write(np.zeros((1, 20, 30), dtype="uint8"))

    assert bbox_to_xy(
        str(path), [500000, 3999800, 500300, 4000000], coord_crs="EPSG:32633"
    ) == [0, 0, 30, 20]
    assert bbox_to_xy(
        str(path), [500020, 3999820, 500080, 3999880], coord_crs="EPSG:32633"
    ) == [2, 2, 8, 8]


def test_bbox_to_xy_rotated_raster_encloses_all_four_corners(tmp_path):
    path = tmp_path / "rot45.tif"
    rot = (
        Affine.translation(500000, 4000000)
        * Affine.rotation(45)
        * Affine.scale(10, -10)
    )
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=20,
        width=20,
        count=1,
        dtype="uint8",
        crs="EPSG:32633",
        transform=rot,
    ) as dst:
        dst.write(np.zeros((1, 20, 20), dtype="uint8"))

    cx, cy = rot * (10, 10)
    box_inside = [cx - 20, cy - 20, cx + 20, cy + 20]
    result = bbox_to_xy(str(path), box_inside, coord_crs="EPSG:32633")
    assert result == [7, 7, 12, 12]

    # Reprojected WGS84 bbox matches direct 4-corner conversion.
    lon, lat = transform(
        "EPSG:32633",
        "EPSG:4326",
        [cx - 20, cx + 20],
        [cy - 20, cy + 20],
    )
    reproj_bbox = [min(lon), min(lat), max(lon), max(lat)]
    reproj_result = bbox_to_xy(str(path), reproj_bbox, coord_crs="EPSG:4326")
    assert reproj_result == result

    # Non-finite coordinates in a reprojected batch are skipped without raising.
    mixed = [reproj_bbox, [float("nan"), min(lat), max(lon), max(lat)]]
    assert bbox_to_xy(str(path), mixed, coord_crs="EPSG:4326") == result

    # Off-diagonal corner sticks past row < 0 while (minx, miny) and (maxx, maxy) stay inside.
    edge_x, edge_y = rot * (10, 2)
    overhang_box = [edge_x - 30, edge_y - 30, edge_x + 30, edge_y + 30]
    assert bbox_to_xy(str(path), overhang_box, coord_crs="EPSG:32633") is None


def test_bbox_to_xy_90_degree_rotated_raster(tmp_path):
    path = tmp_path / "rot90.tif"
    rot90 = (
        Affine.translation(500000, 4000000)
        * Affine.rotation(90)
        * Affine.scale(10, -10)
    )
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=20,
        width=20,
        count=1,
        dtype="uint8",
        crs="EPSG:32633",
        transform=rot90,
    ) as dst:
        dst.write(np.zeros((1, 20, 20), dtype="uint8"))

    assert bbox_to_xy(
        str(path), [500000, 4000000, 500200, 4000200], coord_crs="EPSG:32633"
    ) == [0, 0, 20, 20]
    assert bbox_to_xy(
        str(path), [500020, 4000030, 500080, 4000110], coord_crs="EPSG:32633"
    ) == [3, 2, 11, 8]


def test_rowcol_kwargs_work_when_coord_crs_differs(raster):
    # Centre of pixel (col 2, row 3), given in lon/lat instead of the raster CRS.
    lon, lat = transform("EPSG:32633", "EPSG:4326", [500025], [3999965])
    out = coords_to_xy(raster, [[lon[0], lat[0]]], coord_crs="EPSG:4326", op=math.floor)
    assert out.tolist() == [[2, 3]]


def test_coords_to_xy_no_crs_raster_keeps_raster_coords(tmp_path):
    path = tmp_path / "nocrs.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=10,
        width=10,
        count=1,
        dtype="uint8",
        transform=from_origin(500000, 4000000, 10, 10),
    ) as dst:
        dst.write(np.zeros((1, 10, 10), dtype="uint8"))

    out = coords_to_xy(str(path), [[500005, 3999995], [500025, 3999975]])
    assert out.tolist() == [[0, 0], [2, 2]]
    out_none = coords_to_xy(str(path), [[500005, 3999995]], coord_crs=None)
    assert out_none.tolist() == [[0, 0]]


def test_coords_to_xy_none_coord_crs_skips_reprojection(raster):
    out = coords_to_xy(raster, [[500005, 3999995], [500025, 3999975]], coord_crs=None)
    assert out.tolist() == [[0, 0], [2, 2]]


def test_rowcol_to_xy_transforms_points_to_destination_crs(raster):
    result = rowcol_to_xy(raster, rows=[0], cols=[0], dst_crs="EPSG:4326")
    xs, ys = transform("EPSG:32633", "EPSG:4326", [500005], [3999995])

    assert result[0] == pytest.approx([xs[0], ys[0]])


def test_rowcol_to_xy_keeps_points_in_matching_crs(raster):
    result = rowcol_to_xy(raster, rows=[0], cols=[0], dst_crs="EPSG:32633")

    assert result == [[500005, 3999995]]


def test_rowcol_to_xy_transforms_returned_boxes_to_destination_crs(raster):
    result = rowcol_to_xy(raster, boxes=[[0, 0, 2, 2]], dst_crs="EPSG:4326")
    expected = transform_bounds(
        "EPSG:32633", "EPSG:4326", 500005, 3999975, 500025, 3999995
    )

    assert result[0] == pytest.approx(expected)


def test_rowcol_to_xy_reprojected_reversed_box_has_same_envelope(raster):
    ordered = rowcol_to_xy(raster, boxes=[[0, 0, 2, 2]], dst_crs="EPSG:4326")
    reversed_corners = rowcol_to_xy(raster, boxes=[[2, 2, 0, 0]], dst_crs="EPSG:4326")

    assert reversed_corners[0] == pytest.approx(ordered[0])


def test_rowcol_to_xy_keeps_returned_boxes_in_matching_crs(raster):
    result = rowcol_to_xy(raster, boxes=[[0, 0, 2, 2]], dst_crs="EPSG:32633")

    assert result == [[500005, 3999975, 500025, 3999995]]


def test_rowcol_to_xy_same_crs_reversed_box_has_same_envelope(raster):
    ordered = rowcol_to_xy(raster, boxes=[[0, 0, 2, 2]], dst_crs="EPSG:32633")
    reversed_corners = rowcol_to_xy(raster, boxes=[[2, 2, 0, 0]], dst_crs="EPSG:32633")

    assert reversed_corners == ordered


def test_rowcol_to_xy_rotated_raster_box_encloses_all_four_corners(tmp_path):
    path = tmp_path / "rotated.tif"
    rot = (
        Affine.translation(500000, 4000000)
        * Affine.rotation(45)
        * Affine.scale(10, -10)
    )
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=10,
        width=10,
        count=1,
        dtype="uint8",
        crs="EPSG:32633",
        transform=rot,
    ) as dst:
        dst.write(np.zeros((1, 10, 10), dtype="uint8"))

    # All four corners in raster CRS.
    cx, cy = rasterio.transform.xy(rot, [0, 0, 2, 2], [0, 2, 2, 0])
    expected_src = [float(min(cx)), float(min(cy)), float(max(cx)), float(max(cy))]

    same_crs = rowcol_to_xy(str(path), boxes=[[0, 0, 2, 2]], dst_crs="EPSG:32633")
    assert same_crs[0] == pytest.approx(expected_src)
    assert same_crs[0][3] > same_crs[0][1]

    reprojected = rowcol_to_xy(str(path), boxes=[[0, 0, 2, 2]], dst_crs="EPSG:4326")
    tx, ty = transform("EPSG:32633", "EPSG:4326", cx, cy)
    minx, miny, maxx, maxy = reprojected[0]
    for x, y in zip(tx, ty):
        assert minx - 1e-9 <= x <= maxx + 1e-9
        assert miny - 1e-9 <= y <= maxy + 1e-9


def test_rowcol_to_xy_no_crs_raster_keeps_raster_coords(tmp_path):
    path = tmp_path / "nocrs.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=10,
        width=10,
        count=1,
        dtype="uint8",
        transform=from_origin(500000, 4000000, 10, 10),
    ) as dst:
        dst.write(np.zeros((1, 10, 10), dtype="uint8"))

    assert rowcol_to_xy(str(path), rows=[0], cols=[0], dst_crs="EPSG:4326") == [
        [500005, 3999995]
    ]
    assert rowcol_to_xy(str(path), boxes=[[0, 0, 2, 2]], dst_crs="EPSG:4326") == [
        [500005, 3999975, 500025, 3999995]
    ]


def test_rowcol_to_xy_output_with_none_dst_crs_uses_raster_crs(raster, tmp_path):
    out_path = tmp_path / "boxes.gpkg"
    result = rowcol_to_xy(
        raster, boxes=[[0, 0, 2, 2]], output=str(out_path), dst_crs=None
    )

    assert result is None
    gdf = gpd.read_file(out_path)
    assert gdf.crs == "EPSG:32633"
    assert list(gdf.total_bounds) == pytest.approx([500005, 3999975, 500025, 3999995])


def test_rowcol_to_xy_boxes_accepts_two_element_zs(raster):
    expected = rowcol_to_xy(raster, boxes=[[0, 0, 2, 2]], dst_crs="EPSG:32633")
    actual = rowcol_to_xy(raster, boxes=[[0, 0, 2, 2]], zs=[0, 0], dst_crs="EPSG:32633")

    assert actual == expected


def test_samgeo_predict_reports_boxes_outside_raster(raster):
    """SamGeo.predict raises a clear error when no box lies in the raster."""
    from geoai.sam import SamGeo

    sam = object.__new__(SamGeo)
    sam.source = raster
    sam.predictor = None

    with pytest.raises(ValueError, match="No input boxes lie within the raster"):
        sam.predict(boxes=[[0, 0, 10, 10]], point_crs="EPSG:32633")
