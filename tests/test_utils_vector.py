"""Focused tests for vector utility functions."""

import json
from types import SimpleNamespace

import geopandas as gpd
import pytest
from affine import Affine
from rasterio.crs import CRS
from shapely.geometry import box, mapping

from geoai.utils import vector as vector_utils
from geoai.utils.vector import (
    export_tiles_to_geojson,
    get_vector_info,
    print_vector_info,
)


def _source(transform):
    return SimpleNamespace(
        transform=transform,
        crs=CRS.from_epsg(3857),
        width=10,
        height=8,
    )


def test_export_tiles_to_geojson_uses_full_affine_for_rotated_tile(tmp_path):
    transform = Affine(2.0, 1.0, 100.0, 0.5, -2.0, 200.0)
    tile = {"index": 0, "x": 2, "y": 3, "width": 4, "height": 2}
    output = tmp_path / "rotated.geojson"

    export_tiles_to_geojson([tile], _source(transform), str(output))

    geometry = json.loads(output.read_text())["features"][0]["geometry"]
    expected_corners = [
        transform * (2, 3),
        transform * (6, 3),
        transform * (6, 5),
        transform * (2, 5),
        transform * (2, 3),
    ]
    assert geometry["type"] == "Polygon"
    assert geometry["coordinates"][0] == [list(point) for point in expected_corners]


def test_export_tiles_to_geojson_north_up_output_unchanged(tmp_path):
    transform = Affine(2, 0, 100, 0, -3, 200)
    tile = {
        "index": 7,
        "x": 2,
        "y": 1,
        "width": 4,
        "height": 3,
        "has_features": True,
    }
    output = tmp_path / "north-up.geojson"

    export_tiles_to_geojson([tile], _source(transform), str(output), stride=2)

    main_output = (
        '{"type": "FeatureCollection", "features": [{"type": "Feature", '
        '"geometry": {"type": "Polygon", "coordinates": [[[112.0, 188.0], '
        "[112.0, 197.0], [104.0, 197.0], [104.0, 188.0], [112.0, 188.0]]]}, "
        '"properties": {"index": 7, "has_features": true, "tile_width_px": 4, '
        '"tile_height_px": 3, "stride_px": 2, "overlap_px": 2, "x": 2, '
        '"y": 1, "width": 4, "height": 3}}], "properties": {"crs": '
        '"EPSG:3857", "total_tiles": 1, "source_raster_dimensions": [10, 8]}}'
    )
    assert output.read_bytes() == main_output.encode()
    geometry = json.loads(output.read_text())["features"][0]["geometry"]
    assert geometry == json.loads(json.dumps(mapping(box(104.0, 188.0, 112.0, 197.0))))


def test_export_tiles_to_geojson_accepts_tuple_north_up_transform(tmp_path):
    transform = (2, 0, 100, 0, -3, 200)
    tile = {"index": 0, "x": 2, "y": 1, "width": 4, "height": 3}
    output = tmp_path / "tuple-north-up.geojson"

    export_tiles_to_geojson([tile], _source(transform), str(output))

    geometry = json.loads(output.read_text())["features"][0]["geometry"]
    assert geometry == json.loads(json.dumps(mapping(box(104.0, 188.0, 112.0, 197.0))))


def test_export_tiles_to_geojson_accepts_tuple_rotated_transform(tmp_path):
    transform = (2.0, 1.0, 100.0, 0.5, -2.0, 200.0)
    tile = {"index": 0, "x": 2, "y": 3, "width": 4, "height": 2}
    tuple_output = tmp_path / "tuple-rotated.geojson"
    affine_output = tmp_path / "affine-rotated.geojson"

    export_tiles_to_geojson([tile], _source(transform), str(tuple_output))
    export_tiles_to_geojson([tile], _source(Affine(*transform)), str(affine_output))

    tuple_geometry = json.loads(tuple_output.read_text())["features"][0]["geometry"]
    affine_geometry = json.loads(affine_output.read_text())["features"][0]["geometry"]
    assert tuple_geometry == affine_geometry


def test_export_tiles_to_geojson_preserves_supplied_bounds(tmp_path):
    transform = Affine.rotation(30)
    tile = {
        "index": 3,
        "x": 20,
        "y": 30,
        "size": 5,
        "bounds": (1.5, 2.5, 7.5, 9.5),
    }
    output = tmp_path / "bounds.geojson"

    export_tiles_to_geojson([tile], _source(transform), str(output))

    geometry = json.loads(output.read_text())["features"][0]["geometry"]
    assert geometry == json.loads(json.dumps(mapping(box(*tile["bounds"]))))


@pytest.mark.parametrize(
    "filename",
    [
        "buildings.parquet",
        "buildings.pq",
        "buildings.geoparquet",
        "BUILDINGS.GEOPARQUET",
    ],
)
def test_get_vector_info_reads_geoparquet_extension(tmp_path, monkeypatch, filename):
    path = tmp_path / filename
    gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs="EPSG:4326").to_parquet(path)

    def _fail_read_file(*args, **kwargs):
        raise AssertionError("GeoParquet files should use gpd.read_parquet")

    monkeypatch.setattr(vector_utils.gpd, "read_file", _fail_read_file)

    assert get_vector_info(str(path))["feature_count"] == 1


def test_get_vector_info_excludes_custom_geometry_column(tmp_path):
    path = tmp_path / "buildings.geoparquet"
    gdf = gpd.GeoDataFrame(
        {"height": [12.5], "footprint": [box(0, 0, 1, 1)]},
        geometry="footprint",
        crs="EPSG:4326",
    )
    gdf.to_parquet(path)

    info = get_vector_info(str(path))
    assert info["attribute_count"] == 1
    assert info["attribute_names"] == ["height"]
    assert list(info["attribute_stats"].keys()) == ["height"]


def test_print_vector_info_preview_reads_geoparquet(tmp_path, monkeypatch):
    path = tmp_path / "buildings.geoparquet"
    gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs="EPSG:4326").to_parquet(path)

    def _fail_read_file(*args, **kwargs):
        raise AssertionError("GeoParquet preview should use gpd.read_parquet")

    shown = []
    monkeypatch.setattr(vector_utils.gpd, "read_file", _fail_read_file)
    monkeypatch.setattr(
        vector_utils.plt,
        "show",
        lambda: (shown.append(True), vector_utils.plt.close("all")),
    )

    print_vector_info(str(path), show_preview=True)
    assert shown == [True]


@pytest.mark.parametrize(
    "options", [{"mode": "a"}, {"engine": "pyogrio", "append": True}]
)
def test_write_vector_appends_to_existing_geopackage(tmp_path, options):
    if "engine" in options:
        pytest.importorskip("pyogrio")
    path = tmp_path / "parcels.gpkg"
    parcels = gpd.GeoDataFrame(
        {"name": ["west", "east"]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
        crs="EPSG:4326",
    )
    vector_utils.write_vector(parcels.iloc[:1], path, layer="lots")
    vector_utils.write_vector(parcels.iloc[1:], path, layer="lots", **options)

    result = gpd.read_file(path, layer="lots")
    assert sorted(result["name"]) == ["east", "west"]


def test_write_vector_failed_append_preserves_destination(tmp_path, monkeypatch):
    path = tmp_path / "parcels.gpkg"
    parcels = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs="EPSG:4326")
    vector_utils.write_vector(parcels, path)
    original = path.read_bytes()

    def fail_write(self, filename, **kwargs):
        with open(filename, "ab") as dst:
            dst.write(b"partial write")
        raise OSError("append failed")

    monkeypatch.setattr(gpd.GeoDataFrame, "to_file", fail_write)
    with pytest.raises(OSError, match="append failed"):
        vector_utils.write_vector(parcels, path, mode="a")

    assert path.read_bytes() == original
    assert not list(tmp_path.glob(".geoai_vec_*"))
